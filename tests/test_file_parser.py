"""Тесты извлечения текста из TXT, PDF и DOCX."""

from __future__ import annotations

import codecs

import pytest

from app.config import settings
from app.file_parser import (
    VacancyExtractionError,
    extract_from_file,
    extract_from_text,
    sanitize_filename,
)


def _read(path) -> bytes:
    return path.read_bytes()


def _write(tmp_path, name: str, data: bytes):
    path = tmp_path / name
    path.write_bytes(data)
    return path


# ---------------------------------------------------------------------------
# TXT
# ---------------------------------------------------------------------------

def test_txt_utf8_with_bom(tmp_path):
    path = _write(tmp_path, "vacancy.txt", codecs.BOM_UTF8 + "Вакансия: Python-разработчик\nТребования".encode("utf-8"))

    document = extract_from_file("vacancy.txt", "text/plain", _read(path))

    assert document.source_type == "txt"
    assert document.filename == "vacancy.txt"
    assert document.text == "Вакансия: Python-разработчик\nТребования"
    assert document.character_count == len(document.text)
    assert "\ufeff" not in document.text


def test_txt_windows_1251_fallback(tmp_path):
    path = _write(tmp_path, "vacancy.txt", "Требуется разработчик Python".encode("cp1251"))

    document = extract_from_file("vacancy.txt", None, _read(path))

    assert document.text == "Требуется разработчик Python"


def test_txt_utf16_with_bom(tmp_path):
    path = _write(tmp_path, "vacancy.txt", "Вакансия в формате UTF-16".encode("utf-16"))

    document = extract_from_file("vacancy.txt", "text/plain", _read(path))

    assert document.text == "Вакансия в формате UTF-16"


def test_txt_empty_file(tmp_path):
    path = _write(tmp_path, "empty.txt", b"")

    with pytest.raises(VacancyExtractionError) as exc_info:
        extract_from_file("empty.txt", "text/plain", _read(path))

    assert exc_info.value.status_code == 422
    assert "пуст" in exc_info.value.message.lower()


def test_txt_whitespace_only(tmp_path):
    path = _write(tmp_path, "blank.txt", b"   \n\t  \n")

    with pytest.raises(VacancyExtractionError) as exc_info:
        extract_from_file("blank.txt", "text/plain", _read(path))

    assert exc_info.value.status_code == 422
    assert "не содержит" in exc_info.value.message.lower()


def test_txt_undecodable_bytes(tmp_path):
    # 0x98 и 0x81 не определены ни в cp1251, ни в UTF-8.
    path = _write(tmp_path, "broken.txt", b"\x98\x81\x98")

    with pytest.raises(VacancyExtractionError) as exc_info:
        extract_from_file("broken.txt", "text/plain", _read(path))

    assert exc_info.value.status_code == 422
    assert "кодировк" in exc_info.value.message.lower()


def test_txt_text_length_limit(tmp_path):
    path = _write(tmp_path, "long.txt", b"a" * (settings.max_text_length + 1))

    with pytest.raises(VacancyExtractionError) as exc_info:
        extract_from_file("long.txt", "text/plain", _read(path))

    assert exc_info.value.status_code == 413
    assert "лимите" in exc_info.value.message.lower()


# ---------------------------------------------------------------------------
# PDF
# ---------------------------------------------------------------------------

def test_pdf_text_layer_preserved(tmp_path, make_pdf):
    path = _write(
        tmp_path,
        "vacancy.pdf",
        make_pdf(["Senior Python Developer", "Requirements: FastAPI"]),
    )

    document = extract_from_file("vacancy.pdf", "application/pdf", _read(path))

    assert document.source_type == "pdf"
    assert "Senior Python Developer" in document.text
    assert "Requirements: FastAPI" in document.text
    assert "\n" in document.text  # логические переносы строк сохранены


def test_pdf_without_text_layer_is_reported_as_scan(tmp_path, make_pdf):
    path = _write(tmp_path, "scan.pdf", make_pdf(empty_page=True))

    with pytest.raises(VacancyExtractionError) as exc_info:
        extract_from_file("scan.pdf", "application/pdf", _read(path))

    assert exc_info.value.status_code == 422
    assert "текстовый слой" in exc_info.value.message.lower()
    assert "скан" in exc_info.value.message.lower()


def test_pdf_corrupted(tmp_path):
    path = _write(tmp_path, "broken.pdf", b"%PDF-1.4\nthis is not a real pdf")

    with pytest.raises(VacancyExtractionError) as exc_info:
        extract_from_file("broken.pdf", "application/pdf", _read(path))

    assert exc_info.value.status_code == 422
    assert "PDF" in exc_info.value.message


def test_pdf_wrong_signature(tmp_path):
    path = _write(tmp_path, "fake.pdf", b"Just some text, not a PDF")

    with pytest.raises(VacancyExtractionError) as exc_info:
        extract_from_file("fake.pdf", "application/pdf", _read(path))

    assert exc_info.value.status_code == 422
    assert "не является корректным PDF" in exc_info.value.message


# ---------------------------------------------------------------------------
# DOCX
# ---------------------------------------------------------------------------

def test_docx_paragraphs_and_tables_in_order(tmp_path, make_docx):
    path = make_docx([
        ("p", "О компании"),
        ("p", "Ищем Python-разработчика"),
        ("t", [["Стек", "Уровень"], ["Python", "Senior"], ["FastAPI", "Middle"]]),
        ("p", "Условия: удалённая работа"),
    ])

    document = extract_from_file(
        "vacancy.docx",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        _read(path),
    )

    assert document.source_type == "docx"
    assert "О компании" in document.text
    assert "Python | Senior" in document.text
    assert "FastAPI | Middle" in document.text
    assert "Условия: удалённая работа" in document.text
    assert document.text.index("О компании") < document.text.index("Python | Senior")
    assert document.text.index("Python | Senior") < document.text.index("Условия: удалённая работа")


def test_docx_corrupted(tmp_path):
    path = _write(tmp_path, "broken.docx", b"PK\x03\x04definitely not a docx")

    with pytest.raises(VacancyExtractionError) as exc_info:
        extract_from_file(
            "broken.docx",
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            _read(path),
        )

    assert exc_info.value.status_code == 422
    assert "DOCX" in exc_info.value.message


def test_docx_wrong_signature(tmp_path):
    path = _write(tmp_path, "fake.docx", b"plain text")

    with pytest.raises(VacancyExtractionError) as exc_info:
        extract_from_file("fake.docx", None, _read(path))

    assert exc_info.value.status_code == 422
    assert "не является корректным DOCX" in exc_info.value.message


# ---------------------------------------------------------------------------
# Имя файла, формат, размер, MIME
# ---------------------------------------------------------------------------

def test_sanitize_filename_blocks_path_traversal():
    assert sanitize_filename("../../../etc/passwd.txt") == "passwd.txt"
    assert sanitize_filename(r"C:\Windows\system32\vacancy.pdf") == "vacancy.pdf"
    assert sanitize_filename("..\\..\\evil.docx") == "evil.docx"
    assert sanitize_filename("") == "document"
    assert sanitize_filename("... ") == "document"


def test_unsupported_extension(tmp_path):
    path = _write(tmp_path, "vacancy.exe", b"MZ...")

    with pytest.raises(VacancyExtractionError) as exc_info:
        extract_from_file("vacancy.exe", "application/octet-stream", _read(path))

    assert exc_info.value.status_code == 415
    assert "Неподдерживаемый формат" in exc_info.value.message


def test_mime_type_mismatch(tmp_path, make_pdf):
    path = _write(tmp_path, "vacancy.pdf", make_pdf(["Vacancy"]))

    with pytest.raises(VacancyExtractionError) as exc_info:
        extract_from_file("vacancy.pdf", "image/png", _read(path))

    assert exc_info.value.status_code == 415
    assert "не соответствует" in exc_info.value.message


def test_file_size_limit(tmp_path):
    path = _write(tmp_path, "huge.txt", b"x" * (settings.max_upload_size + 1))

    with pytest.raises(VacancyExtractionError) as exc_info:
        extract_from_file("huge.txt", "text/plain", _read(path))

    assert exc_info.value.status_code == 413
    assert "МБ" in exc_info.value.message


def test_file_size_limit_checked_before_parsing(make_pdf):
    with pytest.raises(VacancyExtractionError) as exc_info:
        extract_from_file("huge.pdf", "application/pdf", b"%PDF-" + b"0" * settings.max_upload_size)

    assert exc_info.value.status_code == 413


# ---------------------------------------------------------------------------
# Ручной ввод
# ---------------------------------------------------------------------------

def test_manual_text_success():
    document = extract_from_text("  Вакансия\r\nPython-разработчик\r\n  ")

    assert document.source_type == "text"
    assert document.filename is None
    assert document.text == "Вакансия\nPython-разработчик"
    assert document.character_count == len(document.text)


def test_manual_text_empty():
    with pytest.raises(VacancyExtractionError) as exc_info:
        extract_from_text("   \n\t ")

    assert exc_info.value.status_code == 400
    assert "пуст" in exc_info.value.message.lower()


def test_manual_text_none():
    with pytest.raises(VacancyExtractionError) as exc_info:
        extract_from_text(None)

    assert exc_info.value.status_code == 400


def test_manual_text_length_limit():
    with pytest.raises(VacancyExtractionError) as exc_info:
        extract_from_text("x" * (settings.max_text_length + 1))

    assert exc_info.value.status_code == 413
