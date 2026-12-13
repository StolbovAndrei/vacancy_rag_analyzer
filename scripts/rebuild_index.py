#!/usr/bin/env python3
"""Пересборка локального индекса базы знаний с embeddings.

Алгоритм:
  1. прочитать и проверить Markdown-документы;
  2. разбить их на чанки;
  3. получить embeddings через локальную Ollama (/api/embed);
  4. проверить целостность индекса;
  5. атомарно записать storage/index.json.

Коды завершения:
  0 — индекс собран без пропусков;
  1 — индекс собран, но часть документов пропущена;
  2 — фатальная ошибка, предыдущий индекс не изменён.
"""

from __future__ import annotations

import argparse
import asyncio
import fcntl
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.chunker import TextChunk, chunk_document  # noqa: E402
from app.config import settings  # noqa: E402
from app.embeddings import EmbeddingError, generate_embeddings  # noqa: E402
from app.index_builder import (  # noqa: E402
    IndexBuildError,
    build_index,
    write_index_atomic,
)
from app.knowledge_manager import (  # noqa: E402
    KnowledgeBaseError,
    KnowledgeScanResult,
    SkippedDocument,
    normalize_technology,
    scan_knowledge_base,
)


def display_path(path: Path) -> str:
    """Путь относительно корня проекта, если это возможно."""
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(path)


def select_chunks(
    scan: KnowledgeScanResult,
    chunk_size: int,
    chunk_overlap: int,
) -> tuple[list[TextChunk], list[SkippedDocument]]:
    """Пропускает дубликаты и разбивает документы на чанки."""
    skipped = list(scan.skipped)
    seen_technologies: set[str] = set()
    seen_content: set[str] = set()
    chunks: list[TextChunk] = []

    for document in scan.documents:
        technology_key = normalize_technology(document.technology)

        if technology_key in seen_technologies:
            skipped.append(SkippedDocument(
                path=document.relative_path,
                reason=f"дубликат технологии «{document.technology}»",
            ))
            continue

        if document.content_sha256 in seen_content:
            skipped.append(SkippedDocument(
                path=document.relative_path,
                reason="дубликат содержимого",
            ))
            continue

        seen_technologies.add(technology_key)
        seen_content.add(document.content_sha256)

        document_chunks = chunk_document(
            document,
            chunk_size=chunk_size,
            overlap=chunk_overlap,
        )
        if not document_chunks:
            skipped.append(SkippedDocument(
                path=document.relative_path,
                reason="не удалось создать chunks",
            ))
            continue

        chunks.extend(document_chunks)

    return chunks, skipped


def acquire_lock(output_path: Path):
    """Не даёт запустить две переиндексации одновременно."""
    lock_path = output_path.parent / ".rebuild.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    handle = lock_path.open("w", encoding="utf-8")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        return None
    return handle


def release_lock(handle) -> None:
    try:
        fcntl.flock(handle, fcntl.LOCK_UN)
    finally:
        handle.close()


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Пересобрать индекс базы знаний с embeddings через Ollama.",
    )
    parser.add_argument(
        "--knowledge-dir",
        type=Path,
        default=settings.knowledge_dir,
        help="Каталог базы знаний (по умолчанию из KNOWLEDGE_DIR)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=settings.vector_index_path,
        help="Путь к JSON-индексу (по умолчанию из VECTOR_INDEX_PATH)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    knowledge_dir = args.knowledge_dir.expanduser()
    output_path = args.output.expanduser()

    try:
        lock_handle = acquire_lock(output_path)
    except OSError as exc:
        print(f"Ошибка подготовки lock-файла: {exc}", file=sys.stderr)
        return 2

    if lock_handle is None:
        print(
            "Ошибка: переиндексация уже выполняется. Дождитесь завершения.",
            file=sys.stderr,
        )
        return 2

    started = time.perf_counter()

    try:
        if (
            settings.chunk_size <= 0
            or settings.chunk_overlap < 0
            or settings.chunk_overlap >= settings.chunk_size
        ):
            print(
                "Ошибка конфигурации: CHUNK_SIZE должен быть положительным, "
                "а CHUNK_OVERLAP — меньше CHUNK_SIZE. Индекс не изменён.",
                file=sys.stderr,
            )
            return 2

        try:
            scan = scan_knowledge_base(knowledge_dir)
        except KnowledgeBaseError as exc:
            print(f"Ошибка: {exc}", file=sys.stderr)
            return 2

        if not scan.documents:
            print(
                "Ошибка: не найдено ни одного корректного документа. Индекс не изменён.",
                file=sys.stderr,
            )
            return 2

        chunks, skipped = select_chunks(
            scan,
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )

        if not chunks:
            print(
                "Ошибка: не удалось создать ни одного чанка. Индекс не изменён.",
                file=sys.stderr,
            )
            return 2

        try:
            embeddings = asyncio.run(generate_embeddings([chunk.text for chunk in chunks]))
        except EmbeddingError as exc:
            print(f"Ошибка embeddings: {exc.message}", file=sys.stderr)
            print("Предыдущий индекс не изменён.", file=sys.stderr)
            return 2

        try:
            index = build_index(
                chunks,
                embeddings,
                embedding_model=settings.embedding_model,
                knowledge_dir=display_path(knowledge_dir),
                chunk_size=settings.chunk_size,
                chunk_overlap=settings.chunk_overlap,
                skipped=[{"path": item.path, "reason": item.reason} for item in skipped],
            )
        except IndexBuildError as exc:
            print(f"Ошибка целостности индекса: {exc}", file=sys.stderr)
            print("Предыдущий индекс не изменён.", file=sys.stderr)
            return 2

        try:
            write_index_atomic(output_path, index)
        except OSError as exc:
            print(f"Ошибка записи индекса: {exc}", file=sys.stderr)
            return 2

        elapsed = time.perf_counter() - started
        found_documents = scan.document_count + len(scan.skipped)

        print(f"Найдено документов: {found_documents}")
        print(f"Пропущено документов: {len(skipped)}")
        print(f"Создано chunks: {len(chunks)}")
        print(f"Создано embeddings: {len(embeddings)}")
        print(f"Размерность вектора: {index['embedding_dimension']}")
        print(f"Модель: {index['embedding_model']}")
        print(f"Время выполнения: {elapsed:.1f} с")
        print(f"Индекс: {display_path(output_path)}")

        for item in skipped:
            print(f"  - {item.path}: {item.reason}", file=sys.stderr)

        return 1 if skipped else 0
    finally:
        release_lock(lock_handle)


if __name__ == "__main__":
    raise SystemExit(main())
