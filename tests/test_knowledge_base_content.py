"""Проверка содержимого поставляемой базы знаний."""

from __future__ import annotations

from app.config import settings
from app.knowledge_manager import scan_knowledge_base

EXPECTED_TECHNOLOGIES = {
    "Python": "programming",
    "FastAPI": "backend",
    "REST": "backend",
    "SQL": "databases",
    "PostgreSQL": "databases",
    "Docker": "devops",
    "Kubernetes": "devops",
    "Git": "devops",
    "CI/CD": "devops",
    "Redis": "databases",
    "Apache Kafka": "infrastructure",
    "MCP": "ai",
    "LLM": "ai",
    "RAG": "ai",
    "Embeddings": "ai",
    "HTTP": "infrastructure",
}

REQUIRED_SECTIONS = (
    "## Назначение",
    "## Основные концепции",
    "## Как работает",
    "## Где применяется",
    "## Что важно знать разработчику",
    "## Вопросы на собеседовании",
    "## Практические примеры",
    "## Официальная документация",
)


def test_project_knowledge_base_is_complete_and_valid():
    scan = scan_knowledge_base(settings.knowledge_dir)

    assert scan.skipped == []
    assert scan.duplicates == {}
    assert scan.document_count == len(EXPECTED_TECHNOLOGIES)

    actual = {document.technology: document.category for document in scan.documents}
    assert actual == EXPECTED_TECHNOLOGIES

    for document in scan.documents:
        assert document.language == "ru"
        assert document.documentation_url.startswith("https://"), document.relative_path
        assert "example.com" not in document.documentation_url
        assert "TODO" not in document.content
        assert len(document.content) > 1000, document.relative_path

        for section in REQUIRED_SECTIONS:
            assert section in document.content, f"{document.relative_path}: нет секции {section}"

        assert document.content.startswith("# "), document.relative_path


def test_knowledge_document_ids_and_paths_are_unique():
    scan = scan_knowledge_base(settings.knowledge_dir)

    ids = [document.id for document in scan.documents]
    paths = [document.relative_path for document in scan.documents]

    assert len(ids) == len(set(ids))
    assert len(paths) == len(set(paths))
