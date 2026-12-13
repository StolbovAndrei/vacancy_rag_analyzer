"""Сборка и атомарная запись локального индекса embeddings."""

from __future__ import annotations

import json
import math
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from app.chunker import TextChunk

INDEX_SCHEMA_VERSION = 2


class IndexBuildError(Exception):
    """Индекс не прошёл проверку целостности."""


def validate_index_data(
    chunks: list[TextChunk],
    embeddings: list[list[float]],
) -> int:
    """Проверяет чанки и векторы; возвращает размерность embeddings."""
    if not chunks:
        raise IndexBuildError("Нет чанков для индексации.")
    if len(chunks) != len(embeddings):
        raise IndexBuildError(
            f"Количество чанков ({len(chunks)}) не совпадает "
            f"с количеством embeddings ({len(embeddings)})."
        )

    dimension: int | None = None
    seen_ids: set[str] = set()

    for chunk, vector in zip(chunks, embeddings):
        if not chunk.text.strip():
            raise IndexBuildError(f"Чанк {chunk.id} пуст.")
        if chunk.id in seen_ids:
            raise IndexBuildError(f"Повторяющийся id чанка: {chunk.id}.")
        seen_ids.add(chunk.id)

        if not isinstance(vector, list) or not vector:
            raise IndexBuildError(f"Пустой embedding у чанка {chunk.id}.")
        if dimension is None:
            dimension = len(vector)
        elif len(vector) != dimension:
            raise IndexBuildError(
                f"Разная размерность embeddings: {dimension} и {len(vector)}."
            )

        for value in vector:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise IndexBuildError(f"Нечисловое значение embedding у чанка {chunk.id}.")
            if not math.isfinite(float(value)):
                raise IndexBuildError(f"NaN/Inf в embedding чанка {chunk.id}.")

    if dimension is None or dimension <= 0:
        raise IndexBuildError("Не удалось определить размерность embeddings.")

    return dimension


def build_index(
    chunks: list[TextChunk],
    embeddings: list[list[float]],
    *,
    embedding_model: str,
    knowledge_dir: str,
    chunk_size: int,
    chunk_overlap: int,
    skipped: list[dict[str, str]] | None = None,
) -> dict[str, object]:
    """Собирает JSON-индекс из чанков и их embeddings."""
    dimension = validate_index_data(chunks, embeddings)

    entries = [
        {
            "id": chunk.id,
            "document_id": chunk.document_id,
            "title": chunk.title,
            "category": chunk.category,
            "section": chunk.section,
            "documentation_url": chunk.documentation_url,
            "text": chunk.text,
            "embedding": [float(value) for value in vector],
        }
        for chunk, vector in zip(chunks, embeddings)
    ]

    document_count = len({chunk.document_id for chunk in chunks})

    return {
        "schema_version": INDEX_SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "embedding_model": embedding_model,
        "embedding_dimension": dimension,
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "knowledge_dir": knowledge_dir,
        "document_count": document_count,
        "chunk_count": len(entries),
        "chunks": entries,
        "skipped": skipped or [],
    }


def write_index_atomic(output_path: str | Path, index: dict[str, object]) -> None:
    """Пишет индекс во временный файл и атомарно заменяет целевой."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    file_descriptor, temp_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=str(path.parent),
    )

    try:
        with os.fdopen(file_descriptor, "w", encoding="utf-8") as handle:
            json.dump(index, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())

        os.replace(temp_name, path)
    except BaseException:
        try:
            os.unlink(temp_name)
        except OSError:
            pass
        raise
