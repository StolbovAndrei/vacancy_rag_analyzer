"""Тесты менеджера локальной Markdown-базы знаний."""

from __future__ import annotations

import codecs

import pytest

from app.knowledge_manager import (
    KnowledgeBaseError,
    KnowledgeDocumentError,
    find_duplicates,
    iter_document_paths,
    list_documents,
    load_document,
    normalize_technology,
    parse_front_matter,
    scan_knowledge_base,
    validate_metadata,
)


def test_load_valid_document(make_knowledge_doc, tmp_path):
    path = make_knowledge_doc(body="Python используется для backend-разработки.")

    document = load_document(path, tmp_path)

    assert document.id == "programming/python"
    assert document.relative_path == "programming/python.md"
    assert document.title == "Python"
    assert document.technology == "Python"
    assert document.category == "programming"
    assert document.documentation_url == "https://docs.python.org/3/"
    assert document.language == "ru"
    assert "backend-разработки" in document.content
    assert len(document.content_sha256) == 64


def test_document_with_utf8_bom(make_knowledge_doc, tmp_path):
    path = make_knowledge_doc()
    path.write_bytes(codecs.BOM_UTF8 + path.read_bytes())

    document = load_document(path, tmp_path)

    assert document.title == "Python"
    assert not document.title.startswith("﻿")


def test_parse_front_matter_returns_metadata_and_body():
    metadata, body = parse_front_matter(
        "---\n"
        "title: FastAPI\n"
        "technology: FastAPI\n"
        "category: backend\n"
        "documentation_url: https://fastapi.tiangolo.com/\n"
        "language: ru\n"
        "---\n"
        "\n"
        "# FastAPI\n"
        "\n"
        "Текст.\n"
    )

    assert metadata["technology"] == "FastAPI"
    assert "# FastAPI" in body


def test_missing_front_matter(make_knowledge_doc, tmp_path):
    path = make_knowledge_doc(raw=b"# Python\n\nText without metadata")

    with pytest.raises(KnowledgeDocumentError) as exc_info:
        load_document(path, tmp_path)

    assert "YAML-метаданные" in str(exc_info.value)


def test_unclosed_front_matter(make_knowledge_doc, tmp_path):
    path = make_knowledge_doc(raw=b"---\ntitle: Python\n# no closing delimiter")

    with pytest.raises(KnowledgeDocumentError) as exc_info:
        load_document(path, tmp_path)

    assert "не закрыты" in str(exc_info.value)


def test_empty_file(make_knowledge_doc, tmp_path):
    path = make_knowledge_doc(raw=b"")

    with pytest.raises(KnowledgeDocumentError) as exc_info:
        load_document(path, tmp_path)

    assert "пуст" in str(exc_info.value).lower()


def test_invalid_yaml(make_knowledge_doc, tmp_path):
    path = make_knowledge_doc(raw=b"---\ntitle: [broken\n---\nbody")

    with pytest.raises(KnowledgeDocumentError) as exc_info:
        load_document(path, tmp_path)

    assert "YAML" in str(exc_info.value)


def test_missing_required_metadata_field(make_knowledge_doc, tmp_path):
    path = make_knowledge_doc(
        raw=(
            b"---\n"
            b"title: Python\n"
            b"category: programming\n"
            b"documentation_url: https://docs.python.org/3/\n"
            b"language: ru\n"
            b"---\nbody"
        )
    )

    with pytest.raises(KnowledgeDocumentError) as exc_info:
        load_document(path, tmp_path)

    assert "technology" in str(exc_info.value)


def test_invalid_category(make_knowledge_doc, tmp_path):
    path = make_knowledge_doc(category="unknown-category")

    with pytest.raises(KnowledgeDocumentError) as exc_info:
        load_document(path, tmp_path)

    assert "категория" in str(exc_info.value).lower()


@pytest.mark.parametrize("url", ["not-a-url", "ftp://example.com/docs", "https://"])
def test_invalid_documentation_url(make_knowledge_doc, tmp_path, url):
    path = make_knowledge_doc(documentation_url=url)

    with pytest.raises(KnowledgeDocumentError) as exc_info:
        load_document(path, tmp_path)

    assert "URL" in str(exc_info.value)


def test_empty_body(make_knowledge_doc, tmp_path):
    path = make_knowledge_doc(
        raw=(
            b"---\n"
            b"title: Python\n"
            b"technology: Python\n"
            b"category: programming\n"
            b"documentation_url: https://docs.python.org/3/\n"
            b"language: ru\n"
            b"---\n"
            b"\n   \n"
        )
    )

    with pytest.raises(KnowledgeDocumentError) as exc_info:
        load_document(path, tmp_path)

    assert "не содержит текста" in str(exc_info.value)


def test_invalid_encoding(make_knowledge_doc, tmp_path):
    path = make_knowledge_doc(raw=b"---\ntitle: X\n---\n\xff\xfe broken bytes")

    with pytest.raises(KnowledgeDocumentError) as exc_info:
        load_document(path, tmp_path)

    assert "UTF-8" in str(exc_info.value)


def test_validate_metadata_returns_normalized_values():
    values = validate_metadata({
        "title": "  Python  ",
        "technology": "Python",
        "category": "programming",
        "documentation_url": "https://docs.python.org/3/",
        "language": "ru",
    })

    assert values["title"] == "Python"


def test_scan_skips_invalid_documents(make_knowledge_doc, tmp_path):
    make_knowledge_doc()
    make_knowledge_doc(relative_path="backend/empty.md", raw=b"")
    make_knowledge_doc(relative_path="backend/no-metadata.md", raw=b"# No metadata")

    result = scan_knowledge_base(tmp_path)

    assert result.document_count == 1
    assert len(result.skipped) == 2
    assert {item.path for item in result.skipped} == {"backend/empty.md", "backend/no-metadata.md"}


def test_duplicates_by_technology(make_knowledge_doc, tmp_path):
    make_knowledge_doc(technology="Python", body="Первое описание.")
    make_knowledge_doc(
        relative_path="backend/python_copy.md",
        technology="python",
        category="backend",
        body="Второе описание.",
    )

    result = scan_knowledge_base(tmp_path)
    duplicates = find_duplicates(result.documents)

    assert "technology:python" in duplicates
    assert len(duplicates["technology:python"]) == 2
    assert result.duplicates


def test_duplicates_by_content(make_knowledge_doc, tmp_path):
    make_knowledge_doc(technology="Tool A", title="Shared", body="Одинаковый текст.")
    make_knowledge_doc(
        relative_path="backend/shared.md",
        technology="Tool B",
        title="Shared",
        category="backend",
        body="Одинаковый текст.",
    )

    duplicates = find_duplicates(scan_knowledge_base(tmp_path).documents)

    content_keys = [key for key in duplicates if key.startswith("content:")]
    assert content_keys
    assert len(duplicates[content_keys[0]]) == 2


def test_iter_document_paths_ignores_hidden_and_non_markdown(make_knowledge_doc, tmp_path):
    make_knowledge_doc()
    make_knowledge_doc(relative_path=".hidden/secret.md", raw=b"hidden")
    make_knowledge_doc(relative_path="backend/notes.txt", raw=b"notes")

    paths = iter_document_paths(tmp_path)

    assert [path.name for path in paths] == ["python.md"]


def test_missing_knowledge_directory(tmp_path):
    with pytest.raises(KnowledgeBaseError):
        scan_knowledge_base(tmp_path / "missing")


def test_list_documents_sorted(make_knowledge_doc, tmp_path):
    make_knowledge_doc(relative_path="programming/python.md", technology="Python")
    make_knowledge_doc(
        relative_path="backend/fastapi.md",
        technology="FastAPI",
        category="backend",
        title="FastAPI",
        documentation_url="https://fastapi.tiangolo.com/",
    )

    documents = list_documents(tmp_path)

    assert [document.technology for document in documents] == ["FastAPI", "Python"]


def test_normalize_technology():
    assert normalize_technology("  Apache   Kafka ") == "apache kafka"
    assert normalize_technology("PYTHON") == "python"
