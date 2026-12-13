"""Тесты сборки и атомарной записи индекса embeddings."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app import index_builder
from app.chunker import TextChunk
from app.index_builder import IndexBuildError, build_index, write_index_atomic


def make_chunk(chunk_id: str = "doc#chunk-001", document_id: str = "backend/fastapi") -> TextChunk:
    return TextChunk(
        id=chunk_id,
        document_id=document_id,
        title="FastAPI",
        category="backend",
        section="Назначение",
        documentation_url="https://fastapi.tiangolo.com/",
        text="FastAPI — асинхронный веб-фреймворк.",
    )


def test_build_index_structure():
    chunks = [
        make_chunk("backend/fastapi#chunk-001", "backend/fastapi"),
        make_chunk("backend/rest#chunk-001", "backend/rest"),
    ]

    index = build_index(
        chunks,
        [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]],
        embedding_model="embeddinggemma:300m",
        knowledge_dir="knowledge",
        chunk_size=2500,
        chunk_overlap=300,
        skipped=[{"path": "bad.md", "reason": "пусто"}],
    )

    assert index["schema_version"] == 2
    assert index["embedding_model"] == "embeddinggemma:300m"
    assert index["embedding_dimension"] == 3
    assert index["document_count"] == 2
    assert index["chunk_count"] == 2
    assert index["chunk_size"] == 2500
    assert index["chunk_overlap"] == 300
    assert index["skipped"] == [{"path": "bad.md", "reason": "пусто"}]

    entry = index["chunks"][0]
    assert set(entry) == {
        "id",
        "document_id",
        "title",
        "category",
        "section",
        "documentation_url",
        "text",
        "embedding",
    }
    assert entry["embedding"] == [0.1, 0.2, 0.3]


def test_chunk_and_embedding_count_mismatch():
    with pytest.raises(IndexBuildError):
        build_index(
            [make_chunk()],
            [[0.1], [0.2]],
            embedding_model="m",
            knowledge_dir="knowledge",
            chunk_size=2500,
            chunk_overlap=300,
        )


def test_different_dimensions_are_rejected():
    with pytest.raises(IndexBuildError):
        build_index(
            [make_chunk("a#1"), make_chunk("b#1", "b")],
            [[0.1, 0.2], [0.3, 0.4, 0.5]],
            embedding_model="m",
            knowledge_dir="knowledge",
            chunk_size=2500,
            chunk_overlap=300,
        )


def test_duplicate_chunk_ids_are_rejected():
    with pytest.raises(IndexBuildError):
        build_index(
            [make_chunk("same#1"), make_chunk("same#1", "other")],
            [[0.1], [0.2]],
            embedding_model="m",
            knowledge_dir="knowledge",
            chunk_size=2500,
            chunk_overlap=300,
        )


def test_empty_chunk_text_is_rejected():
    chunk = TextChunk(
        id="a#1",
        document_id="a",
        title="A",
        category="backend",
        section="S",
        documentation_url="https://example.com/",
        text="   ",
    )

    with pytest.raises(IndexBuildError):
        build_index(
            [chunk],
            [[0.1]],
            embedding_model="m",
            knowledge_dir="knowledge",
            chunk_size=2500,
            chunk_overlap=300,
        )


def test_non_numeric_embedding_is_rejected():
    with pytest.raises(IndexBuildError):
        build_index(
            [make_chunk()],
            [[0.1, "bad"]],
            embedding_model="m",
            knowledge_dir="knowledge",
            chunk_size=2500,
            chunk_overlap=300,
        )


def test_write_index_atomic_replaces_previous_file(tmp_path):
    output = tmp_path / "index.json"
    output.write_text("old index", encoding="utf-8")

    index = {"schema_version": 2, "chunks": [], "note": "Вакансия"}
    write_index_atomic(output, index)

    assert json.loads(output.read_text(encoding="utf-8")) == index
    assert "Вакансия" in output.read_text(encoding="utf-8")
    assert {path.name for path in tmp_path.iterdir()} == {"index.json"}


def test_write_index_atomic_keeps_previous_on_failure(tmp_path, monkeypatch):
    output = tmp_path / "index.json"
    output.write_text("previous working index", encoding="utf-8")

    def fail_replace(source, destination):
        raise OSError("replace failed")

    monkeypatch.setattr(index_builder.os, "replace", fail_replace)

    with pytest.raises(OSError):
        write_index_atomic(output, {"chunks": []})

    assert output.read_text(encoding="utf-8") == "previous working index"
    assert {path.name for path in tmp_path.iterdir()} == {"index.json"}
