"""Тесты health-состояния RAG (индекс и embedding-модель)."""

from __future__ import annotations

import asyncio
import dataclasses
import json
from pathlib import Path

from app import retriever
from app.chunker import TextChunk
from app.config import settings
from app.index_builder import build_index, write_index_atomic


def make_chunk(chunk_id: str, document_id: str) -> TextChunk:
    return TextChunk(
        id=chunk_id,
        document_id=document_id,
        title=document_id,
        category="backend",
        section="Назначение",
        documentation_url="https://example.com/docs",
        text=f"Текст {document_id}.",
    )


def write_index(path: Path, chunks: list[TextChunk] | None = None) -> None:
    chunks = chunks or [make_chunk("a#1", "a")]
    index = build_index(
        chunks,
        [[0.1, 0.2, 0.3] for _ in chunks],
        embedding_model=settings.embedding_model,
        knowledge_dir="knowledge",
        chunk_size=2500,
        chunk_overlap=300,
    )
    write_index_atomic(path, index)


def configure(monkeypatch, path: Path) -> None:
    monkeypatch.setattr(
        retriever,
        "settings",
        dataclasses.replace(settings, vector_index_path=path),
    )
    retriever.clear_index_cache()


def patch_embedding(monkeypatch, ok: bool = True, message: str | None = None) -> None:
    async def fake():
        return ok, message

    monkeypatch.setattr(retriever, "check_embedding_model", fake)


def test_rag_health_ready(monkeypatch, tmp_path):
    path = tmp_path / "index.json"
    write_index(path, [make_chunk("a#1", "a"), make_chunk("b#1", "b")])
    configure(monkeypatch, path)
    patch_embedding(monkeypatch, ok=True)

    health = asyncio.run(retriever.check_rag_health())

    assert health.status == "ready"
    assert health.document_count == 2
    assert health.chunk_count == 2
    assert health.embedding_model == settings.embedding_model
    assert health.message is None


def test_rag_health_index_missing(monkeypatch, tmp_path):
    path = tmp_path / "missing.json"
    configure(monkeypatch, path)
    patch_embedding(monkeypatch, ok=True)

    health = asyncio.run(retriever.check_rag_health())

    assert health.status == "index_missing"
    assert "rebuild_index.py" in health.message
    assert health.document_count is None


def test_rag_health_index_incompatible(monkeypatch, tmp_path):
    path = tmp_path / "index.json"
    path.write_text(json.dumps({"schema_version": 1, "chunks": []}), encoding="utf-8")
    configure(monkeypatch, path)
    patch_embedding(monkeypatch, ok=True)

    health = asyncio.run(retriever.check_rag_health())

    assert health.status == "index_incompatible"
    assert health.message


def test_rag_health_corrupted_index(monkeypatch, tmp_path):
    path = tmp_path / "index.json"
    path.write_text("not json", encoding="utf-8")
    configure(monkeypatch, path)
    patch_embedding(monkeypatch, ok=True)

    health = asyncio.run(retriever.check_rag_health())

    assert health.status == "index_incompatible"
    assert "поврежд" in health.message.lower()


def test_rag_health_embedding_model_missing(monkeypatch, tmp_path):
    path = tmp_path / "index.json"
    write_index(path)
    configure(monkeypatch, path)
    patch_embedding(
        monkeypatch,
        ok=False,
        message="Embedding-модель не установлена. Выполните: ollama pull embeddinggemma:300m",
    )

    health = asyncio.run(retriever.check_rag_health())

    assert health.status == "embedding_model_missing"
    assert "ollama pull" in health.message


def test_rag_health_empty_index(monkeypatch, tmp_path):
    path = tmp_path / "index.json"
    path.write_text(json.dumps({
        "schema_version": 2,
        "embedding_model": settings.embedding_model,
        "embedding_dimension": 3,
        "chunks": [],
    }), encoding="utf-8")
    configure(monkeypatch, path)
    patch_embedding(monkeypatch, ok=True)

    health = asyncio.run(retriever.check_rag_health())

    assert health.status == "index_incompatible"
    assert health.chunk_count == 0
    assert "пуст" in health.message.lower()
