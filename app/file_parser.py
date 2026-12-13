"""Извлечение текста из вакансий: TXT, PDF, DOCX и ручной ввод.

Файлы обрабатываются в памяти: содержимое никогда не сохраняется на диск,
а имя загруженного файла используется только для отображения и проверки
расширения (пути из него не строятся).
"""

from __future__ import annotations

import codecs
import io
import logging
import re
import unicodedata
from dataclasses import dataclass

from docx import Document
from docx.oxml.ns import qn
from docx.table import Table
from docx.text.paragraph import Paragraph
from pypdf import PdfReader
from pypdf.errors import PdfReadError

from app.config import settings

logger = logging.getLogger(__name__)

ALLOWED_EXTENSIONS = frozenset({".txt", ".pdf", ".docx"})

_EXTENSION_SOURCE_TYPES = {".txt": "txt", ".pdf": "pdf", ".docx": "docx"}

# MIME-типы, которые браузеры и ОС реально присылают для этих форматов.
_ALLOWED_MIME_TYPES = {
    ".txt": frozenset({"text/plain", "application/octet-stream"}),
    ".pdf": frozenset({"application/pdf", "application/x-pdf", "application/octet-stream"}),
    ".docx": frozenset({
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "application/zip",
        "application/octet-stream",
    }),
}

_SAFE_FILENAME_LIMIT = 200


class VacancyExtractionError(Exception):
    """Ошибка извлечения текста с HTTP-статусом для API."""

    def __init__(self, message: str, status_code: int = 422) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


@dataclass(frozen=True)
class ExtractedDocument:
    """Результат извлечения текста вакансии."""

    text: str
    source_type: str
    filename: str | None = None

    @property
    def character_count(self) -> int:
        return len(self.text)


# ---------------------------------------------------------------------------
# Общие проверки
# ---------------------------------------------------------------------------

def sanitize_filename(raw_name: str | None, fallback: str = "document") -> str:
    """Оставляет от имени только безопасный базовый компонент.

    Защита от path traversal: ``../../etc/passwd.txt`` превращается в
    ``passwd.txt``. Имя нигде не используется для доступа к файловой системе,
    но и в ответе оно не должно содержать путей и управляющих символов.
    """
    if not raw_name:
        return fallback

    name = unicodedata.normalize("NFC", str(raw_name))
    name = name.replace("\\", "/")
    name = name.rsplit("/", 1)[-1]          # убираем каталоги, включая ..
    name = name.replace("\x00", "")
    name = re.sub(r"[\r\n\t]+", " ", name)   # управляющие символы
    name = re.sub(r'[<>:"|?*]', "_", name)   # запрещённые в именах символы
    name = name.strip().strip(".")
    name = name[:_SAFE_FILENAME_LIMIT]

    return name or fallback


def _get_extension(filename: str) -> str:
    dot = filename.rfind(".")
    return filename[dot:].lower() if dot != -1 else ""


def _normalize_mime(content_type: str | None) -> str:
    return (content_type or "").split(";", 1)[0].strip().lower()


def _validate_mime(extension: str, content_type: str | None) -> None:
    mime = _normalize_mime(content_type)
    if not mime:  # некоторые клиенты не передают тип — ориентируемся на сигнатуру
        return
    if mime not in _ALLOWED_MIME_TYPES[extension]:
        raise VacancyExtractionError(
            f"Тип содержимого {mime!r} не соответствует формату {extension}.",
            415,
        )


def normalize_text(text: str) -> str:
    """Приводит текст к стабильному виду, сохраняя логические переносы строк."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\x00", "")
    lines = [line.rstrip() for line in text.split("\n")]
    text = "\n".join(lines)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _enforce_text_limit(text: str) -> str:
    if len(text) > settings.max_text_length:
        length = f"{len(text):,}".replace(",", " ")
        limit = f"{settings.max_text_length:,}".replace(",", " ")
        raise VacancyExtractionError(
            f"Текст вакансии слишком длинный: {length} символов при лимите {limit}. "
            "Сократите текст и попробуйте снова.",
            413,
        )
    return text


def _finalize_text(text: str) -> str:
    normalized = normalize_text(text)
    if not normalized:
        raise VacancyExtractionError("Документ не содержит извлекаемого текста.", 422)
    return _enforce_text_limit(normalized)


# ---------------------------------------------------------------------------
# TXT
# ---------------------------------------------------------------------------

def _decode_txt(data: bytes) -> str:
    """UTF-8/BOM → UTF-16 (по BOM) → Windows-1251 как запасной вариант."""
    if data.startswith(codecs.BOM_UTF8):
        return data.decode("utf-8-sig")
    if data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return data.decode("utf-16")
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return data.decode("cp1251")


def _extract_txt(data: bytes) -> str:
    try:
        return _decode_txt(data)
    except UnicodeDecodeError as exc:
        raise VacancyExtractionError(
            "Не удалось определить кодировку файла. Сохраните TXT в UTF-8 или Windows-1251.",
            422,
        ) from exc


# ---------------------------------------------------------------------------
# PDF
# ---------------------------------------------------------------------------

def _extract_pdf(data: bytes) -> str:
    if not data[:1024].lstrip().startswith(b"%PDF-"):
        raise VacancyExtractionError("Файл не является корректным PDF.", 422)

    try:
        reader = PdfReader(io.BytesIO(data))

        if reader.is_encrypted:
            try:
                decrypted = bool(reader.decrypt(""))
            except Exception:  # noqa: BLE001 — pypdf бросает разные типы
                decrypted = False
            if not decrypted:
                raise VacancyExtractionError(
                    "PDF защищён паролем. Загрузите незашифрованную копию документа.",
                    422,
                )

        chunks: list[str] = []
        for page_number, page in enumerate(reader.pages, start=1):
            try:
                page_text = page.extract_text() or ""
            except Exception:  # noqa: BLE001 — одна битая страница не должна ронять разбор
                logger.warning("Не удалось извлечь текст со страницы %s PDF", page_number, exc_info=True)
                page_text = ""
            if page_text.strip():
                chunks.append(page_text.strip("\n"))

        if not chunks:
            raise VacancyExtractionError(
                "В PDF не найден текстовый слой. Вероятно, документ является сканом; "
                "распознавание изображений (OCR) не поддерживается.",
                422,
            )

        return "\n\n".join(chunks)

    except VacancyExtractionError:
        raise
    except (PdfReadError, ValueError) as exc:
        raise VacancyExtractionError(
            "Не удалось прочитать PDF: файл повреждён или имеет неизвестную структуру.",
            422,
        ) from exc
    except Exception as exc:  # noqa: BLE001 — повреждённые PDF могут давать любые ошибки
        logger.warning("Неожиданная ошибка при чтении PDF", exc_info=True)
        raise VacancyExtractionError(
            "Не удалось прочитать PDF: файл повреждён или имеет неизвестную структуру.",
            422,
        ) from exc


# ---------------------------------------------------------------------------
# DOCX
# ---------------------------------------------------------------------------

def _extract_docx(data: bytes) -> str:
    if not data.startswith(b"PK"):
        raise VacancyExtractionError("Файл не является корректным DOCX.", 422)

    try:
        document = Document(io.BytesIO(data))
    except Exception as exc:  # noqa: BLE001 — битый zip/docx может дать любую ошибку
        logger.warning("Не удалось открыть DOCX", exc_info=True)
        raise VacancyExtractionError(
            "Не удалось прочитать DOCX: файл повреждён или не является документом Word.",
            422,
        ) from exc

    blocks: list[str] = []

    # Идём по элементам body в исходном порядке, чтобы сохранить структуру:
    # параграфы и таблицы идут так же, как в документе.
    for child in document.element.body.iterchildren():
        if child.tag == qn("w:p"):
            paragraph_text = Paragraph(child, document).text.strip()
            if paragraph_text:
                blocks.append(paragraph_text)
        elif child.tag == qn("w:tbl"):
            table = Table(child, document)
            rows: list[str] = []
            for row in table.rows:
                cells = [re.sub(r"\s+", " ", cell.text).strip() for cell in row.cells]
                row_text = " | ".join(cell for cell in cells if cell)
                if row_text:
                    rows.append(row_text)
            if rows:
                blocks.append("\n".join(rows))

    return "\n".join(blocks)


# ---------------------------------------------------------------------------
# Публичный API модуля
# ---------------------------------------------------------------------------

def extract_from_file(filename: str | None, content_type: str | None, data: bytes) -> ExtractedDocument:
    """Проверяет загруженный файл и извлекает из него текст."""
    safe_name = sanitize_filename(filename)
    extension = _get_extension(safe_name)

    if extension not in ALLOWED_EXTENSIONS:
        raise VacancyExtractionError(
            "Неподдерживаемый формат файла. Допустимы TXT, PDF и DOCX.",
            415,
        )

    _validate_mime(extension, content_type)

    if not data:
        raise VacancyExtractionError("Файл пустой.", 422)

    if len(data) > settings.max_upload_size:
        max_mb = settings.max_upload_size / (1024 * 1024)
        raise VacancyExtractionError(f"Файл больше {max_mb:g} МБ.", 413)

    if extension == ".txt":
        text = _extract_txt(data)
    elif extension == ".pdf":
        text = _extract_pdf(data)
    else:
        text = _extract_docx(data)

    return ExtractedDocument(
        text=_finalize_text(text),
        source_type=_EXTENSION_SOURCE_TYPES[extension],
        filename=safe_name,
    )


def extract_from_text(text: str | None) -> ExtractedDocument:
    """Валидирует текст, введённый вручную."""
    if text is None:
        raise VacancyExtractionError("Добавьте файл вакансии или вставьте её текст.", 400)

    normalized = normalize_text(text)
    if not normalized:
        raise VacancyExtractionError("Текст вакансии пуст.", 400)

    return ExtractedDocument(
        text=_enforce_text_limit(normalized),
        source_type="text",
    )
