"""Локальная Markdown-база знаний: чтение и валидация документов.

На этом этапе модуль только читает документы и проверяет метаданные.
Embeddings, поиск и retrieval не реализуются.
"""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

import yaml

KNOWLEDGE_CATEGORIES = (
    "programming",
    "backend",
    "databases",
    "devops",
    "infrastructure",
    "ai",
)

REQUIRED_METADATA_FIELDS = (
    "title",
    "technology",
    "category",
    "documentation_url",
    "language",
)

_LANGUAGE_RE = re.compile(r"^[a-z]{2,5}(?:-[A-Za-z0-9]+)?$")


class KnowledgeBaseError(Exception):
    """Фатальная ошибка базы знаний (например, отсутствует каталог)."""


class KnowledgeDocumentError(Exception):
    """Ошибка одного документа: метаданные, кодировка, пустое содержимое."""


@dataclass(frozen=True)
class KnowledgeDocument:
    """Провалидированный Markdown-документ базы знаний."""

    id: str
    path: Path
    relative_path: str
    title: str
    technology: str
    category: str
    documentation_url: str
    language: str
    content: str
    content_sha256: str


@dataclass(frozen=True)
class SkippedDocument:
    """Документ, который не прошёл проверку."""

    path: str
    reason: str


@dataclass(frozen=True)
class KnowledgeScanResult:
    """Результат обхода каталога базы знаний."""

    documents: list[KnowledgeDocument]
    skipped: list[SkippedDocument]
    duplicates: dict[str, list[KnowledgeDocument]]

    @property
    def document_count(self) -> int:
        return len(self.documents)


def normalize_technology(name: str) -> str:
    """Ключ для сравнения технологий без учёта регистра и лишних пробелов."""
    return re.sub(r"\s+", " ", name).strip().casefold()


def content_sha256(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def parse_front_matter(text: str) -> tuple[dict[str, object], str]:
    """Разделяет YAML front matter и тело Markdown-документа."""
    lines = text.splitlines()

    if not lines or lines[0].strip() != "---":
        raise KnowledgeDocumentError("Отсутствуют YAML-метаданные (front matter).")

    closing_index = next(
        (index for index in range(1, len(lines)) if lines[index].strip() == "---"),
        None,
    )
    if closing_index is None:
        raise KnowledgeDocumentError("YAML-метаданные не закрыты разделителем ---.")

    raw_yaml = "\n".join(lines[1:closing_index])
    body = "\n".join(lines[closing_index + 1:])

    try:
        metadata = yaml.safe_load(raw_yaml) if raw_yaml.strip() else None
    except yaml.YAMLError as exc:
        raise KnowledgeDocumentError(f"Некорректный YAML: {exc}") from exc

    if not isinstance(metadata, dict):
        raise KnowledgeDocumentError("YAML-метаданные должны быть объектом с полями.")

    return metadata, body


def validate_metadata(metadata: dict[str, object]) -> dict[str, str]:
    """Проверяет обязательные поля и возвращает нормализованные значения."""
    values: dict[str, str] = {}

    for field_name in REQUIRED_METADATA_FIELDS:
        if field_name not in metadata:
            raise KnowledgeDocumentError(f"В метаданных отсутствует поле «{field_name}».")

        value = metadata[field_name]
        if not isinstance(value, str) or not value.strip():
            raise KnowledgeDocumentError(f"Поле «{field_name}» должно быть непустой строкой.")
        values[field_name] = value.strip()

    if values["category"] not in KNOWLEDGE_CATEGORIES:
        allowed = ", ".join(KNOWLEDGE_CATEGORIES)
        raise KnowledgeDocumentError(
            f"Недопустимая категория «{values['category']}». Допустимы: {allowed}."
        )

    parsed_url = urlparse(values["documentation_url"])
    if parsed_url.scheme not in ("http", "https") or not parsed_url.netloc:
        raise KnowledgeDocumentError(
            f"Некорректный URL документации: {values['documentation_url']!r}."
        )

    if not _LANGUAGE_RE.fullmatch(values["language"]):
        raise KnowledgeDocumentError(
            f"Некорректный код языка: {values['language']!r}."
        )

    return values


def load_document(path: str | Path, knowledge_dir: str | Path) -> KnowledgeDocument:
    """Читает и валидирует один Markdown-документ."""
    document_path = Path(path)
    base_dir = Path(knowledge_dir)

    try:
        raw_bytes = document_path.read_bytes()
    except OSError as exc:
        raise KnowledgeDocumentError(f"Не удалось прочитать файл: {exc}") from exc

    try:
        text = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise KnowledgeDocumentError("Файл не является корректным UTF-8.") from exc

    if not text.strip():
        raise KnowledgeDocumentError("Документ пуст.")

    metadata, body = parse_front_matter(text)
    values = validate_metadata(metadata)

    content = body.strip()
    if not content:
        raise KnowledgeDocumentError("Документ не содержит текста после метаданных.")

    try:
        relative_path = document_path.resolve().relative_to(base_dir.resolve()).as_posix()
    except ValueError as exc:
        raise KnowledgeDocumentError("Документ находится вне каталога базы знаний.") from exc

    document_id = str(Path(relative_path).with_suffix("")).replace("\\", "/")

    return KnowledgeDocument(
        id=document_id,
        path=document_path,
        relative_path=relative_path,
        title=values["title"],
        technology=values["technology"],
        category=values["category"],
        documentation_url=values["documentation_url"],
        language=values["language"],
        content=content,
        content_sha256=content_sha256(content),
    )


def iter_document_paths(knowledge_dir: str | Path) -> list[Path]:
    """Возвращает все Markdown-файлы базы знаний в стабильном порядке."""
    root = Path(knowledge_dir)

    if not root.exists():
        raise KnowledgeBaseError(f"Каталог базы знаний не найден: {root}")
    if not root.is_dir():
        raise KnowledgeBaseError(f"Путь базы знаний не является каталогом: {root}")

    paths = [
        path
        for path in root.rglob("*.md")
        if not any(part.startswith(".") for part in path.relative_to(root).parts)
    ]
    return sorted(paths, key=lambda item: item.as_posix().casefold())


def find_duplicates(documents: list[KnowledgeDocument]) -> dict[str, list[KnowledgeDocument]]:
    """Находит документы с одинаковой технологией или одинаковым содержимым."""
    by_technology: dict[str, list[KnowledgeDocument]] = defaultdict(list)
    by_content: dict[str, list[KnowledgeDocument]] = defaultdict(list)

    for document in documents:
        by_technology[normalize_technology(document.technology)].append(document)
        by_content[document.content_sha256].append(document)

    duplicates: dict[str, list[KnowledgeDocument]] = {}

    for technology, docs in by_technology.items():
        if len(docs) > 1:
            duplicates[f"technology:{technology}"] = docs

    for digest, docs in by_content.items():
        if len(docs) > 1:
            duplicates[f"content:{digest[:12]}"] = docs

    return duplicates


def _relative_label(path: Path, knowledge_dir: Path) -> str:
    try:
        return path.resolve().relative_to(knowledge_dir.resolve()).as_posix()
    except ValueError:
        return str(path)


def scan_knowledge_base(knowledge_dir: str | Path) -> KnowledgeScanResult:
    """Обходит каталог, валидирует документы и ищет дубликаты."""
    root = Path(knowledge_dir)
    documents: list[KnowledgeDocument] = []
    skipped: list[SkippedDocument] = []

    for path in iter_document_paths(root):
        try:
            documents.append(load_document(path, root))
        except KnowledgeDocumentError as exc:
            skipped.append(SkippedDocument(path=_relative_label(path, root), reason=str(exc)))

    documents.sort(
        key=lambda document: (
            document.category,
            document.technology.casefold(),
            document.title.casefold(),
        )
    )

    return KnowledgeScanResult(
        documents=documents,
        skipped=skipped,
        duplicates=find_duplicates(documents),
    )


def list_documents(knowledge_dir: str | Path) -> list[KnowledgeDocument]:
    """Список корректных документов базы знаний."""
    return scan_knowledge_base(knowledge_dir).documents
