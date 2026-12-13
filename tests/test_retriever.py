"""Тесты семантического поиска, cosine similarity и кеша индекса."""

from __future__ import annotations

import asyncio
import dataclasses
import json
from pathlib import Path

import pytest

from app import retriever
from app.chunker import TextChunk
from app.config import settings
from app.embeddings import EmbeddingUnavailableError
from app.index_builder import build_index, write_index_atomic
from app.retriever import (
    RetrievalError,
    cosine_similarity,
    retrieve,
    retrieve_multi,
)


def make_chunk(
    chunk_id: str,
    document_id: str,
    title: str,
    *,
    section: str = "Назначение",
    category: str = "backend",
    text: str | None = None,
    url: str = "https://example.com/docs",
) -> TextChunk:
    return TextChunk(
        id=chunk_id,
        document_id=document_id,
        title=title,
        category=category,
        section=section,
        documentation_url=url,
        text=text or f"{title}: раздел {section}.",
    )


def write_valid_index(
    tmp_path: Path,
    chunks: list[TextChunk],
    vectors: list[list[float]],
    *,
    model: str | None = None,
    filename: str = "index.json",
) -> tuple[Path, dict]:
    index = build_index(
        chunks,
        vectors,
        embedding_model=model or settings.embedding_model,
        knowledge_dir="knowledge",
        chunk_size=2500,
        chunk_overlap=300,
    )
    path = tmp_path / filename
    write_index_atomic(path, index)
    return path, index


def configure(monkeypatch, path: Path, *, min_score: float = 0.25) -> None:
    config = dataclasses.replace(
        settings,
        vector_index_path=path,
        retrieval_min_score=min_score,
    )
    monkeypatch.setattr(retriever, "settings", config)
    retriever.clear_index_cache()


def mock_embeddings(monkeypatch, vector=None, mapping=None):
    calls: list[list[str]] = []

    async def fake(texts, *, keep_alive=0):
        calls.append(list(texts))
        if mapping is not None:
            return [mapping[text] for text in texts]
        return [vector for _ in texts]

    monkeypatch.setattr(retriever, "generate_embeddings", fake)
    return calls


def sample_index(tmp_path: Path) -> tuple[Path, dict]:
    chunks = [
        make_chunk("backend/fastapi#chunk-001", "backend/fastapi", "FastAPI"),
        make_chunk("backend/fastapi#chunk-002", "backend/fastapi", "FastAPI", section="Как работает"),
        make_chunk(
            "programming/python#chunk-001",
            "programming/python",
            "Python",
            category="programming",
            url="https://docs.python.org/3/",
        ),
        make_chunk(
            "databases/postgresql#chunk-001",
            "databases/postgresql",
            "PostgreSQL",
            category="databases",
            url="https://www.postgresql.org/docs/",
        ),
        make_chunk(
            "devops/docker#chunk-001",
            "devops/docker",
            "Docker",
            category="devops",
            url="https://docs.docker.com/",
        ),
    ]
    vectors = [
        [1.0, 0.0, 0.0],
        [0.9, 0.1, 0.0],
        [0.8, 0.6, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ]
    return write_valid_index(tmp_path, chunks, vectors)


# ---------------------------------------------------------------------------
# Cosine similarity
# ---------------------------------------------------------------------------

def test_cosine_identical_vectors():
    assert cosine_similarity([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]) == pytest.approx(1.0)


def test_cosine_orthogonal_and_opposite_vectors():
    assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)
    assert cosine_similarity([1.0, 0.0], [-1.0, 0.0]) == pytest.approx(-1.0)


def test_cosine_zero_vectors_return_zero():
    assert cosine_similarity([0.0, 0.0], [1.0, 2.0]) == 0.0
    assert cosine_similarity([1.0, 2.0], [0.0, 0.0]) == 0.0
    assert cosine_similarity([], []) == 0.0


def test_cosine_dimension_mismatch():
    with pytest.raises(ValueError):
        cosine_similarity([1.0, 2.0], [1.0])


@pytest.mark.parametrize("vector", [[1.0, "bad"], [1.0, float("nan")], [True, 1.0]])
def test_cosine_invalid_values(vector):
    with pytest.raises(ValueError):
        cosine_similarity([1.0, 1.0], vector)


# ---------------------------------------------------------------------------
# Загрузка индекса и ошибки
# ---------------------------------------------------------------------------

def test_missing_index_is_reported(monkeypatch, tmp_path):
    configure(monkeypatch, tmp_path / "missing.json")
    mock_embeddings(monkeypatch, [1.0, 0.0, 0.0])

    with pytest.raises(RetrievalError) as exc_info:
        asyncio.run(retrieve("Python"))

    assert "rebuild_index.py" in exc_info.value.message


def test_corrupted_json_is_reported(monkeypatch, tmp_path):
    path = tmp_path / "index.json"
    path.write_text("not a json", encoding="utf-8")
    configure(monkeypatch, path)
    mock_embeddings(monkeypatch, [1.0, 0.0, 0.0])

    with pytest.raises(RetrievalError) as exc_info:
        asyncio.run(retrieve("Python"))

    assert "поврежд" in exc_info.value.message.lower()
    assert "rebuild_index.py" in exc_info.value.message


def test_index_with_different_model_is_rejected(monkeypatch, tmp_path):
    path, _ = write_valid_index(
        tmp_path,
        [make_chunk("a#1", "a", "A")],
        [[1.0, 0.0, 0.0]],
        model="another-embedding-model",
    )
    configure(monkeypatch, path)
    calls = mock_embeddings(monkeypatch, [1.0, 0.0, 0.0])

    with pytest.raises(RetrievalError) as exc_info:
        asyncio.run(retrieve("Python"))

    assert "EMBEDDING_MODEL" in exc_info.value.message
    assert calls == []


def test_unsupported_index_version_is_rejected(monkeypatch, tmp_path):
    path, index = sample_index(tmp_path)
    index["schema_version"] = 1
    path.write_text(json.dumps(index), encoding="utf-8")
    configure(monkeypatch, path)
    mock_embeddings(monkeypatch, [1.0, 0.0, 0.0])

    with pytest.raises(RetrievalError) as exc_info:
        asyncio.run(retrieve("Python"))

    assert "версия" in exc_info.value.message.lower()


def test_chunk_dimension_mismatch_is_rejected(monkeypatch, tmp_path):
    path, index = sample_index(tmp_path)
    index["chunks"][0]["embedding"] = [1.0, 0.0]
    path.write_text(json.dumps(index), encoding="utf-8")
    configure(monkeypatch, path)
    mock_embeddings(monkeypatch, [1.0, 0.0, 0.0])

    with pytest.raises(RetrievalError) as exc_info:
        asyncio.run(retrieve("Python"))

    assert "размерность" in exc_info.value.message.lower()


def test_invalid_embedding_value_is_rejected(monkeypatch, tmp_path):
    path, index = sample_index(tmp_path)
    index["chunks"][0]["embedding"] = ["bad", 0.0, 0.0]
    path.write_text(json.dumps(index), encoding="utf-8")
    configure(monkeypatch, path)
    mock_embeddings(monkeypatch, [1.0, 0.0, 0.0])

    with pytest.raises(RetrievalError):
        asyncio.run(retrieve("Python"))


def test_empty_chunk_text_is_rejected(monkeypatch, tmp_path):
    path, index = sample_index(tmp_path)
    index["chunks"][0]["text"] = "   "
    path.write_text(json.dumps(index), encoding="utf-8")
    configure(monkeypatch, path)
    mock_embeddings(monkeypatch, [1.0, 0.0, 0.0])

    with pytest.raises(RetrievalError):
        asyncio.run(retrieve("Python"))


def test_empty_index_returns_empty_list_without_embedding(monkeypatch, tmp_path):
    path = tmp_path / "index.json"
    path.write_text(json.dumps({
        "schema_version": 2,
        "embedding_model": settings.embedding_model,
        "embedding_dimension": 3,
        "chunks": [],
    }), encoding="utf-8")
    configure(monkeypatch, path)
    calls = mock_embeddings(monkeypatch, [1.0, 0.0, 0.0])

    assert asyncio.run(retrieve("Python")) == []
    assert calls == []


def test_query_embedding_dimension_mismatch(monkeypatch, tmp_path):
    path, _ = sample_index(tmp_path)
    configure(monkeypatch, path)
    mock_embeddings(monkeypatch, [1.0, 0.0])

    with pytest.raises(RetrievalError) as exc_info:
        asyncio.run(retrieve("Python"))

    assert "размерность" in exc_info.value.message.lower()


def test_query_embedding_failure_is_wrapped(monkeypatch, tmp_path):
    path, _ = sample_index(tmp_path)
    configure(monkeypatch, path)

    async def failing(texts, *, keep_alive=0):
        raise EmbeddingUnavailableError("Ollama недоступна.")

    monkeypatch.setattr(retriever, "generate_embeddings", failing)

    with pytest.raises(RetrievalError) as exc_info:
        asyncio.run(retrieve("Python"))

    assert "embedding" in exc_info.value.message.lower()


# ---------------------------------------------------------------------------
# Поиск
# ---------------------------------------------------------------------------

def test_ideal_match_returns_all_required_fields(monkeypatch, tmp_path):
    path, _ = sample_index(tmp_path)
    configure(monkeypatch, path)
    mock_embeddings(monkeypatch, [1.0, 0.0, 0.0])

    results = asyncio.run(retrieve("FastAPI", top_k=1))

    assert len(results) == 1
    result = results[0]
    assert result.title == "FastAPI"
    assert result.document_id == "backend/fastapi"
    assert result.category == "backend"
    assert result.section == "Назначение"
    assert result.text
    assert result.documentation_url == "https://example.com/docs"
    assert result.similarity_score == pytest.approx(1.0)
    assert set(dataclasses.asdict(result)) == {
        "title",
        "document_id",
        "category",
        "section",
        "text",
        "documentation_url",
        "similarity_score",
    }


def test_results_are_sorted_and_top_k_limits_output(monkeypatch, tmp_path):
    path, _ = sample_index(tmp_path)
    configure(monkeypatch, path)
    mock_embeddings(monkeypatch, [1.0, 0.0, 0.0])

    all_results = asyncio.run(retrieve("FastAPI", top_k=10))
    limited = asyncio.run(retrieve("FastAPI", top_k=2))

    assert len(all_results) == 3  # ниже порога результаты не добавляются
    assert len(limited) == 2
    scores = [result.similarity_score for result in all_results]
    assert scores == sorted(scores, reverse=True)
    assert all_results[0].title == "FastAPI"
    assert all_results[1].similarity_score < all_results[0].similarity_score


def test_score_is_not_rounded_inside_retriever(monkeypatch, tmp_path):
    path, _ = sample_index(tmp_path)
    configure(monkeypatch, path)
    mock_embeddings(monkeypatch, [1.0, 0.0, 0.0])

    results = asyncio.run(retrieve("FastAPI", top_k=2))

    second_score = results[1].similarity_score
    assert second_score == pytest.approx(0.9 / (0.9 ** 2 + 0.1 ** 2) ** 0.5)
    assert second_score != round(second_score, 4)


def test_min_score_filters_low_relevance(monkeypatch, tmp_path):
    path, _ = sample_index(tmp_path)
    configure(monkeypatch, path, min_score=0.999)
    mock_embeddings(monkeypatch, [1.0, 0.0, 0.0])

    results = asyncio.run(retrieve("FastAPI", top_k=10))

    assert len(results) == 1
    assert results[0].similarity_score == pytest.approx(1.0)


def test_category_filter(monkeypatch, tmp_path):
    path, _ = sample_index(tmp_path)
    configure(monkeypatch, path)
    mock_embeddings(monkeypatch, [0.0, 1.0, 0.0])

    results = asyncio.run(retrieve("PostgreSQL", top_k=5, category="databases"))

    assert len(results) == 1
    assert results[0].title == "PostgreSQL"


def test_zero_query_vector_returns_no_results(monkeypatch, tmp_path):
    path, _ = sample_index(tmp_path)
    configure(monkeypatch, path)
    mock_embeddings(monkeypatch, [0.0, 0.0, 0.0])

    assert asyncio.run(retrieve("Unknown", top_k=5)) == []


def test_zero_chunk_vector_is_handled(monkeypatch, tmp_path):
    path, _ = write_valid_index(
        tmp_path,
        [make_chunk("zero#1", "zero", "Zero")],
        [[0.0, 0.0, 0.0]],
    )
    configure(monkeypatch, path, min_score=0.0)
    mock_embeddings(monkeypatch, [1.0, 0.0, 0.0])

    results = asyncio.run(retrieve("Zero", top_k=5))

    assert len(results) == 1
    assert results[0].similarity_score == 0.0


def test_empty_query_is_rejected(monkeypatch, tmp_path):
    path, _ = sample_index(tmp_path)
    configure(monkeypatch, path)
    mock_embeddings(monkeypatch, [1.0, 0.0, 0.0])

    with pytest.raises(RetrievalError):
        asyncio.run(retrieve("   "))


# ---------------------------------------------------------------------------
# Несколько тем
# ---------------------------------------------------------------------------

def test_multi_topic_search_includes_different_technologies(monkeypatch, tmp_path):
    path, _ = sample_index(tmp_path)
    configure(monkeypatch, path)
    mock_embeddings(
        monkeypatch,
        mapping={"FastAPI": [1.0, 0.0, 0.0], "Docker": [0.0, 0.0, 1.0]},
    )

    results = asyncio.run(retrieve_multi(["FastAPI", "Docker"], top_k=4))

    titles = [result.title for result in results]
    assert "FastAPI" in titles
    assert "Docker" in titles
    assert titles[0] == "FastAPI"
    assert titles[1] == "Docker"
    assert len({result.document_id for result in results}) > 1


def test_multi_topic_per_document_cap(monkeypatch, tmp_path):
    chunks = [
        make_chunk("a#1", "doc-a", "A", section="S1"),
        make_chunk("a#2", "doc-a", "A", section="S2"),
        make_chunk("a#3", "doc-a", "A", section="S3"),
        make_chunk("a#4", "doc-a", "A", section="S4"),
        make_chunk("b#1", "doc-b", "B", section="S1"),
        make_chunk("b#2", "doc-b", "B", section="S2"),
    ]
    vectors = [
        [1.0, 0.0, 0.0],
        [0.99, 0.1, 0.0],
        [0.98, 0.15, 0.0],
        [0.97, 0.2, 0.0],
        [0.8, 0.6, 0.0],
        [0.75, 0.66, 0.0],
    ]
    path, _ = write_valid_index(tmp_path, chunks, vectors)
    configure(monkeypatch, path)
    mock_embeddings(monkeypatch, mapping={"FastAPI": [1.0, 0.0, 0.0]})

    results = asyncio.run(retrieve_multi(
        ["FastAPI"],
        top_k=10,
        max_per_document=2,
    ))

    counts: dict[str, int] = {}
    for result in results:
        counts[result.document_id] = counts.get(result.document_id, 0) + 1

    assert counts["doc-a"] == 2
    assert counts["doc-b"] == 2
    assert len(results) == 4


def test_multi_topic_validation(monkeypatch, tmp_path):
    path, _ = sample_index(tmp_path)
    configure(monkeypatch, path)
    mock_embeddings(monkeypatch, [1.0, 0.0, 0.0])

    with pytest.raises(RetrievalError):
        asyncio.run(retrieve_multi([]))
    with pytest.raises(RetrievalError):
        asyncio.run(retrieve_multi(["FastAPI", "  "]))
    with pytest.raises(RetrievalError):
        asyncio.run(retrieve_multi(["FastAPI"], max_per_document=0))


# ---------------------------------------------------------------------------
# Кеш индекса
# ---------------------------------------------------------------------------

def test_index_is_cached_and_reloaded_after_change(monkeypatch, tmp_path):
    chunks = [make_chunk("a#1", "doc-a", "A")]
    path, _ = write_valid_index(tmp_path, chunks, [[1.0, 0.0, 0.0]])
    configure(monkeypatch, path)
    mock_embeddings(monkeypatch, [1.0, 0.0, 0.0])

    original_loader = retriever._load_index_file
    loads: list[Path] = []

    def counting_loader(index_path, expected_model):
        loads.append(index_path)
        return original_loader(index_path, expected_model)

    monkeypatch.setattr(retriever, "_load_index_file", counting_loader)

    async def scenario():
        first = await retrieve("FastAPI", top_k=1)
        second = await retrieve("FastAPI", top_k=1)

        updated_chunks = [
            make_chunk("a#1", "doc-a", "A"),
            make_chunk("b#1", "doc-b", "B", section="Другое"),
        ]
        write_valid_index(
            tmp_path,
            updated_chunks,
            [[1.0, 0.0, 0.0], [0.9, 0.1, 0.0]],
        )
        third = await retrieve("FastAPI", top_k=5)
        return first, second, third

    first, second, third = asyncio.run(scenario())

    assert len(first) == len(second) == 1
    assert len(loads) == 2  # кеш + перезагрузка после изменения файла
    assert len(third) == 2
