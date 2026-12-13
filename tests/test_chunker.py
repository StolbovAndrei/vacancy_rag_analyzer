"""Тесты разбиения документов на чанки."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from app.chunker import chunk_document, chunk_documents
from app.knowledge_manager import KnowledgeDocument

SENTENCE_RE = re.compile(r"(?<=[.!?…])\s+")


def make_document(content: str, *, doc_id: str = "backend/test") -> KnowledgeDocument:
    return KnowledgeDocument(
        id=doc_id,
        path=Path("/tmp/test.md"),
        relative_path=f"{doc_id}.md",
        title="Test Technology",
        technology="Test Technology",
        category="backend",
        documentation_url="https://fastapi.tiangolo.com/",
        language="ru",
        content=content,
        content_sha256="0" * 64,
    )


def test_short_sections_are_not_split():
    content = (
        "# Test Technology\n\n"
        "Введение в технологию.\n\n"
        "## Назначение\n"
        "Короткое описание.\n\n"
        "## Как работает\n"
        "Ещё одно короткое описание.\n"
    )

    chunks = chunk_document(make_document(content), chunk_size=2500, overlap=300)

    assert len(chunks) == 3
    sections = [chunk.section for chunk in chunks]
    assert sections == ["Test Technology", "Назначение", "Как работает"]
    assert all(chunk.text.strip() for chunk in chunks)


def test_headings_are_preserved_in_chunks():
    content = "# Test Technology\n\n## Основные концепции\n\nПонятие первое. Понятие второе.\n"

    chunks = chunk_document(make_document(content), chunk_size=2500, overlap=300)

    assert len(chunks) == 1
    assert chunks[0].text.startswith("## Основные концепции")
    assert chunks[0].section == "Основные концепции"
    assert "Понятие первое." in chunks[0].text


def test_long_section_is_split_with_overlap_and_no_loss():
    sentences = [
        f"Предложение {index} содержит описание технологии и практический пример."
        for index in range(1, 41)
    ]
    content = "# Test Technology\n\n## Длинный раздел\n\n" + " ".join(sentences) + "\n"
    document = make_document(content)

    chunks = chunk_document(document, chunk_size=400, overlap=100)

    assert len(chunks) > 1
    assert all(chunk.section == "Длинный раздел" for chunk in chunks)
    assert all("## Длинный раздел" in chunk.text for chunk in chunks)
    assert all(chunk.text.strip() for chunk in chunks)
    assert len({chunk.id for chunk in chunks}) == len(chunks)

    joined = " ".join(chunk.text for chunk in chunks)
    for sentence in sentences:
        assert sentence in joined

    for previous, following in zip(chunks, chunks[1:]):
        previous_sentences = SENTENCE_RE.split(previous.text)
        last_sentence = previous_sentences[-1].strip()
        assert last_sentence in following.text

    allowed = 400 + 100 + len("## Длинный раздел\n\n") + 20
    assert all(len(chunk.text) <= allowed for chunk in chunks)


def test_document_without_headings_gets_one_chunk():
    content = "Просто текст без заголовков. Второе предложение документа."

    chunks = chunk_document(make_document(content), chunk_size=2500, overlap=300)

    assert len(chunks) == 1
    assert chunks[0].section == "Введение"
    assert chunks[0].text == content


def test_heading_like_lines_inside_code_fence_do_not_split_section():
    content = (
        "# Test Technology\n\n"
        "## Пример\n\n"
        "```python\n"
        "# это комментарий, а не заголовок\n"
        "print('hello')\n"
        "```\n\n"
        "Текст после примера.\n"
    )

    chunks = chunk_document(make_document(content), chunk_size=2500, overlap=300)

    assert len(chunks) == 1
    assert chunks[0].section == "Пример"
    assert "# это комментарий, а не заголовок" in chunks[0].text
    assert "Текст после примера." in chunks[0].text


def test_indented_code_comment_is_not_a_heading():
    content = (
        "# Test Technology\n\n"
        "## Раздел\n\n"
        "    # indented code comment\n\n"
        "Основной текст.\n"
    )

    chunks = chunk_document(make_document(content), chunk_size=2500, overlap=300)

    assert len(chunks) == 1
    assert chunks[0].section == "Раздел"


def test_empty_document_or_heading_only_returns_no_chunks():
    chunks = chunk_document(
        make_document("# Test Technology\n\n## Пустой раздел\n"),
        chunk_size=2500,
        overlap=300,
    )

    assert chunks == []


def test_chunk_metadata_is_preserved():
    document = make_document("# Test Technology\n\n## Раздел\n\nТекст.\n", doc_id="backend/fastapi")

    chunk = chunk_document(document, chunk_size=2500, overlap=300)[0]

    assert chunk.document_id == "backend/fastapi"
    assert chunk.title == "Test Technology"
    assert chunk.category == "backend"
    assert chunk.documentation_url == "https://fastapi.tiangolo.com/"
    assert chunk.id.startswith("backend/fastapi#chunk-")


def test_invalid_chunk_parameters():
    document = make_document("# T\n\n## S\n\nText.\n")

    with pytest.raises(ValueError):
        chunk_document(document, chunk_size=100, overlap=100)
    with pytest.raises(ValueError):
        chunk_document(document, chunk_size=100, overlap=-1)
    with pytest.raises(ValueError):
        chunk_document(document, chunk_size=0, overlap=0)


def test_chunk_documents_combines_multiple_documents():
    documents = [
        make_document("# A\n\n## S\n\nПервый.\n", doc_id="programming/a"),
        make_document("# B\n\n## S\n\nВторой.\n", doc_id="backend/b"),
    ]

    chunks = chunk_documents(documents, chunk_size=2500, overlap=300)

    assert len(chunks) == 2
    assert {chunk.document_id for chunk in chunks} == {"programming/a", "backend/b"}
