"""Семантический поиск по локальному JSON-индексу embeddings.

Модуль не интегрирован в анализ вакансий: он предоставляет функции
retrieve() и retrieve_multi() для будущего RAG-этапа.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from app.config import settings
from app.embeddings import EmbeddingError, check_embedding_model, generate_embeddings
from app.schemas import RagHealth

logger = logging.getLogger(__name__)

SUPPORTED_INDEX_VERSION = 2
REBUILD_COMMAND = "python scripts/rebuild_index.py"
QUERY_KEEP_ALIVE = "5m"


class RetrievalError(Exception):
    """Ошибка загрузки индекса, запроса или несовместимости данных."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


@dataclass(frozen=True)
class RetrievedChunk:
    """Результат семантического поиска."""

    title: str
    document_id: str
    category: str
    section: str
    text: str
    documentation_url: str
    similarity_score: float


@dataclass(frozen=True)
class _IndexedChunk:
    id: str
    document_id: str
    title: str
    category: str
    section: str
    text: str
    documentation_url: str
    embedding: list[float]
    norm: float


@dataclass(frozen=True)
class _LoadedIndex:
    model: str
    dimension: int
    chunks: list[_IndexedChunk]


@dataclass(frozen=True)
class _CacheEntry:
    signature: tuple[int, int]
    model: str
    index: _LoadedIndex


@dataclass(frozen=True)
class _RankedChunk:
    chunk: _IndexedChunk
    score: float


_CACHE: dict[Path, _CacheEntry] = {}
_CACHE_LOCK: asyncio.Lock | None = None
_CACHE_LOCK_LOOP: object | None = None


def _get_cache_lock() -> asyncio.Lock:
    """Lock на текущий event loop (тесты запускают несколько asyncio.run)."""
    global _CACHE_LOCK, _CACHE_LOCK_LOOP

    loop = asyncio.get_running_loop()
    if _CACHE_LOCK is None or _CACHE_LOCK_LOOP is not loop:
        _CACHE_LOCK = asyncio.Lock()
        _CACHE_LOCK_LOOP = loop
    return _CACHE_LOCK


def clear_index_cache() -> None:
    """Сбрасывает кеш; следующий поиск перечитает индекс с диска."""
    _CACHE.clear()


def _coerce_finite(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label}: значение не является числом.")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{label}: NaN или бесконечность.")
    return number


def cosine_similarity(first: list[float], second: list[float]) -> float:
    """Cosine similarity на стандартном Python.

    Нулевые векторы дают 0.0; разная размерность — ValueError.
    """
    if not isinstance(first, list) or not isinstance(second, list):
        raise ValueError("Векторы должны быть списками чисел.")
    if len(first) != len(second):
        raise ValueError(
            f"Разная размерность векторов: {len(first)} и {len(second)}."
        )
    if not first:
        return 0.0

    dot = 0.0
    norm_first = 0.0
    norm_second = 0.0

    for index, (left, right) in enumerate(zip(first, second)):
        left_value = _coerce_finite(left, f"Первый вектор, элемент {index}")
        right_value = _coerce_finite(right, f"Второй вектор, элемент {index}")
        dot += left_value * right_value
        norm_first += left_value * left_value
        norm_second += right_value * right_value

    if norm_first == 0.0 or norm_second == 0.0:
        return 0.0

    return dot / (math.sqrt(norm_first) * math.sqrt(norm_second))


def _vector_norm(vector: list[float]) -> float:
    return math.sqrt(sum(value * value for value in vector))


def _load_index_file(path: Path, expected_model: str) -> _LoadedIndex:
    """Читает и полностью валидирует индекс. Вызывается в отдельном потоке."""
    try:
        raw_text = path.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise RetrievalError(
            f"Индекс не найден: {path}. Запустите: {REBUILD_COMMAND}"
        ) from exc
    except (OSError, UnicodeDecodeError) as exc:
        raise RetrievalError(f"Не удалось прочитать индекс {path}: {exc}") from exc

    try:
        payload = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise RetrievalError(
            f"Индекс повреждён (некорректный JSON). Запустите: {REBUILD_COMMAND}"
        ) from exc

    if not isinstance(payload, dict):
        raise RetrievalError(
            f"Индекс имеет неверный формат. Запустите: {REBUILD_COMMAND}"
        )

    version = payload.get("schema_version")
    if version != SUPPORTED_INDEX_VERSION:
        raise RetrievalError(
            f"Несовместимая версия индекса: {version!r}. "
            f"Запустите: {REBUILD_COMMAND}"
        )

    model = payload.get("embedding_model")
    if not isinstance(model, str) or not model.strip():
        raise RetrievalError(
            f"В индексе отсутствует embedding_model. Запустите: {REBUILD_COMMAND}"
        )
    if model != expected_model:
        raise RetrievalError(
            f"Индекс собран моделью «{model}», а в EMBEDDING_MODEL указана "
            f"«{expected_model}». Пересоберите индекс: {REBUILD_COMMAND}"
        )

    dimension = payload.get("embedding_dimension")
    if isinstance(dimension, bool) or not isinstance(dimension, int) or dimension <= 0:
        raise RetrievalError(
            f"Некорректная embedding_dimension в индексе. Запустите: {REBUILD_COMMAND}"
        )

    raw_chunks = payload.get("chunks")
    if not isinstance(raw_chunks, list):
        raise RetrievalError(
            f"В индексе отсутствует список chunks. Запустите: {REBUILD_COMMAND}"
        )

    chunks: list[_IndexedChunk] = []
    seen_ids: set[str] = set()

    def index_error(message: str) -> RetrievalError:
        return RetrievalError(f"{message} Запустите: {REBUILD_COMMAND}")

    for position, raw_chunk in enumerate(raw_chunks, start=1):
        if not isinstance(raw_chunk, dict):
            raise index_error(f"Чанк #{position} имеет неверный формат.")

        def required_text(field: str) -> str:
            value = raw_chunk.get(field)
            if not isinstance(value, str) or not value.strip():
                raise index_error(
                    f"Чанк #{position}: отсутствует или пусто поле «{field}»."
                )
            return value

        chunk_id = required_text("id")
        if chunk_id in seen_ids:
            raise index_error(f"Чанк #{position}: повторяющийся id «{chunk_id}».")
        seen_ids.add(chunk_id)

        text = required_text("text")
        documentation_url = raw_chunk.get("documentation_url")
        if not isinstance(documentation_url, str):
            raise index_error(
                f"Чанк #{position}: поле documentation_url должно быть строкой."
            )

        embedding_raw = raw_chunk.get("embedding")
        if not isinstance(embedding_raw, list) or not embedding_raw:
            raise index_error(f"Чанк #{position}: отсутствует embedding.")
        if len(embedding_raw) != dimension:
            raise index_error(
                f"Чанк #{position}: размерность {len(embedding_raw)} "
                f"не совпадает с embedding_dimension {dimension}."
            )

        try:
            embedding = [
                _coerce_finite(value, f"Чанк #{position}, embedding")
                for value in embedding_raw
            ]
        except ValueError as exc:
            raise index_error(str(exc)) from exc

        chunks.append(_IndexedChunk(
            id=chunk_id,
            document_id=required_text("document_id"),
            title=required_text("title"),
            category=required_text("category"),
            section=required_text("section"),
            text=text,
            documentation_url=documentation_url,
            embedding=embedding,
            norm=_vector_norm(embedding),
        ))

    return _LoadedIndex(model=model, dimension=dimension, chunks=chunks)


async def _get_index() -> _LoadedIndex:
    """Возвращает индекс из кеша или перечитывает его при изменении файла."""
    path = Path(settings.vector_index_path).expanduser().resolve()
    expected_model = settings.embedding_model

    try:
        stat = path.stat()
    except FileNotFoundError as exc:
        raise RetrievalError(
            f"Индекс не найден: {path}. Запустите: {REBUILD_COMMAND}"
        ) from exc
    except OSError as exc:
        raise RetrievalError(f"Не удалось проверить индекс {path}: {exc}") from exc

    signature = (stat.st_mtime_ns, stat.st_size)
    cached = _CACHE.get(path)
    if cached and cached.signature == signature and cached.model == expected_model:
        return cached.index

    async with _get_cache_lock():
        cached = _CACHE.get(path)
        if cached and cached.signature == signature and cached.model == expected_model:
            return cached.index

        index = await asyncio.to_thread(_load_index_file, path, expected_model)
        _CACHE[path] = _CacheEntry(
            signature=signature,
            model=expected_model,
            index=index,
        )
        return index


async def _embed_queries(queries: list[str]) -> list[list[float]]:
    try:
        return await generate_embeddings(queries, keep_alive=QUERY_KEEP_ALIVE)
    except EmbeddingError as exc:
        raise RetrievalError(
            f"Не удалось получить embedding запроса: {exc.message}"
        ) from exc


def _validate_query_vector(vector: object, dimension: int) -> list[float]:
    if not isinstance(vector, list) or not vector:
        raise RetrievalError("Ollama вернула пустой embedding запроса.")
    if len(vector) != dimension:
        raise RetrievalError(
            f"Размерность embedding запроса ({len(vector)}) не совпадает "
            f"с индексом ({dimension}). Пересоберите индекс: {REBUILD_COMMAND}"
        )

    values: list[float] = []
    for index, value in enumerate(vector):
        try:
            values.append(_coerce_finite(value, f"embedding запроса, элемент {index}"))
        except ValueError as exc:
            raise RetrievalError(f"Некорректный embedding запроса: {exc}") from exc
    return values


def _rank_chunks(
    index: _LoadedIndex,
    query_vector: list[float],
    category: str | None,
) -> list[_RankedChunk]:
    category_filter = (category or "").strip().lower() or None
    query_norm = _vector_norm(query_vector)
    ranked: list[_RankedChunk] = []

    for chunk in index.chunks:
        if category_filter and chunk.category.lower() != category_filter:
            continue

        if query_norm == 0.0 or chunk.norm == 0.0:
            score = 0.0
        else:
            dot = sum(
                query_value * chunk_value
                for query_value, chunk_value in zip(query_vector, chunk.embedding)
            )
            score = dot / (query_norm * chunk.norm)

        if score >= settings.retrieval_min_score:
            ranked.append(_RankedChunk(chunk=chunk, score=score))

    ranked.sort(key=lambda item: (-item.score, item.chunk.id))
    return ranked


def _to_result(ranked: _RankedChunk) -> RetrievedChunk:
    chunk = ranked.chunk
    return RetrievedChunk(
        title=chunk.title,
        document_id=chunk.document_id,
        category=chunk.category,
        section=chunk.section,
        text=chunk.text,
        documentation_url=chunk.documentation_url,
        similarity_score=ranked.score,
    )


def _merge_rankings(
    rankings: list[list[_RankedChunk]],
    top_k: int,
    max_per_document: int,
) -> list[_RankedChunk]:
    """Round-robin по темам с ограничением на документ."""
    selected: list[_RankedChunk] = []
    seen_ids: set[str] = set()
    document_counts: dict[str, int] = defaultdict(int)
    cursors = [0] * len(rankings)

    while len(selected) < top_k:
        added = False

        for ranking_index, ranking in enumerate(rankings):
            if len(selected) >= top_k:
                break

            while cursors[ranking_index] < len(ranking):
                candidate = ranking[cursors[ranking_index]]
                cursors[ranking_index] += 1

                if candidate.chunk.id in seen_ids:
                    continue
                if document_counts[candidate.chunk.document_id] >= max_per_document:
                    continue

                selected.append(candidate)
                seen_ids.add(candidate.chunk.id)
                document_counts[candidate.chunk.document_id] += 1
                added = True
                break

        if not added:
            break

    return selected


async def retrieve(
    query: str,
    top_k: int = 5,
    category: str | None = None,
) -> list[RetrievedChunk]:
    """Семантический поиск по одному запросу."""
    if not isinstance(query, str) or not query.strip():
        raise RetrievalError("Поисковый запрос пуст.")
    if top_k <= 0:
        return []

    index = await _get_index()
    if not index.chunks:
        return []

    vectors = await _embed_queries([query.strip()])
    if len(vectors) != 1:
        raise RetrievalError("Ollama вернула неожиданное количество embeddings для запроса.")

    query_vector = _validate_query_vector(vectors[0], index.dimension)
    ranked = _rank_chunks(index, query_vector, category)
    return [_to_result(item) for item in ranked[:top_k]]


async def retrieve_multi(
    queries: list[str],
    top_k: int = 5,
    category: str | None = None,
    max_per_document: int = 2,
) -> list[RetrievedChunk]:
    """Поиск по нескольким темам с гарантией разнообразия документов."""
    if not isinstance(queries, (list, tuple)) or not queries:
        raise RetrievalError("Передайте непустой список тем для поиска.")
    if max_per_document < 1:
        raise RetrievalError("max_per_document должен быть не меньше 1.")
    if top_k <= 0:
        return []

    normalized: list[str] = []
    seen_queries: set[str] = set()
    for query in queries:
        if not isinstance(query, str) or not query.strip():
            raise RetrievalError("Каждая тема должна быть непустой строкой.")
        stripped = query.strip()
        key = stripped.casefold()
        if key not in seen_queries:
            seen_queries.add(key)
            normalized.append(stripped)

    index = await _get_index()
    if not index.chunks:
        return []

    vectors = await _embed_queries(normalized)
    if len(vectors) != len(normalized):
        raise RetrievalError("Ollama вернула неожиданное количество embeddings.")

    query_vectors = [
        _validate_query_vector(vector, index.dimension)
        for vector in vectors
    ]
    rankings = [_rank_chunks(index, vector, category) for vector in query_vectors]

    merged = _merge_rankings(rankings, top_k, max_per_document)
    return [_to_result(item) for item in merged]


async def check_rag_health() -> RagHealth:
    """Проверяет индекс и embedding-модель без embedding-запросов."""
    index_path = Path(settings.vector_index_path).expanduser()
    status = "ready"
    message: str | None = None
    document_count: int | None = None
    chunk_count: int | None = None

    try:
        index = await _get_index()
        document_count = len({chunk.document_id for chunk in index.chunks})
        chunk_count = len(index.chunks)
        if not index.chunks:
            status = "index_incompatible"
            message = f"Индекс пуст. Пересоберите его: {REBUILD_COMMAND}"
    except RetrievalError as exc:
        message = exc.message
        if "не найден" in message.lower():
            status = "index_missing"
        else:
            status = "index_incompatible"

    embedding_ok, embedding_message = await check_embedding_model()
    if status == "ready" and not embedding_ok:
        status = "embedding_model_missing"
        message = embedding_message

    return RagHealth(
        status=status,
        message=message,
        index_path=str(index_path),
        document_count=document_count,
        chunk_count=chunk_count,
        embedding_model=settings.embedding_model,
    )


async def list_document_titles() -> list[str]:
    """Уникальные названия документов из кэшированного индекса."""
    index = await _get_index()
    titles: list[str] = []
    seen: set[str] = set()

    for chunk in index.chunks:
        if chunk.title not in seen:
            seen.add(chunk.title)
            titles.append(chunk.title)

    return titles
