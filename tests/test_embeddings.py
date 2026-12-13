"""Тесты генерации embeddings через мокнутый HTTP API Ollama."""

from __future__ import annotations

import asyncio
import dataclasses
import json

import httpx
import pytest

from app import embeddings
from app.config import settings


def configure(monkeypatch, **changes):
    monkeypatch.setattr(embeddings, "settings", dataclasses.replace(settings, **changes))


def install_client(monkeypatch, handler):
    monkeypatch.setattr(
        embeddings,
        "_create_client",
        lambda timeout: httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )


def success_handler(calls: list[dict], dimension: int = 3):
    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        calls.append(payload)
        vectors = [[0.1 + index, -0.2, 0.3][:dimension] for index, _ in enumerate(payload["input"])]
        return httpx.Response(200, json={"model": payload["model"], "embeddings": vectors})

    return handler


def test_generate_embeddings_batches_and_payload(monkeypatch):
    configure(monkeypatch, embedding_batch_size=2)
    calls: list[dict] = []
    install_client(monkeypatch, success_handler(calls))

    result = asyncio.run(embeddings.generate_embeddings(["a", "b", "c", "d", "e"]))

    assert len(result) == 5
    assert all(len(vector) == 3 for vector in result)
    assert [len(call["input"]) for call in calls] == [2, 2, 1]
    assert calls[-1]["keep_alive"] == 0
    assert "keep_alive" not in calls[0]
    assert all(call["truncate"] is False for call in calls)
    assert all(call["model"] == settings.embedding_model for call in calls)


def test_empty_input_returns_empty_list_without_http(monkeypatch):
    calls: list[dict] = []
    install_client(monkeypatch, success_handler(calls))

    result = asyncio.run(embeddings.generate_embeddings([]))

    assert result == []
    assert calls == []


def test_empty_text_is_rejected(monkeypatch):
    calls: list[dict] = []
    install_client(monkeypatch, success_handler(calls))

    with pytest.raises(embeddings.EmbeddingInputError):
        asyncio.run(embeddings.generate_embeddings(["ok", "   "]))

    assert calls == []


def test_empty_response_is_rejected(monkeypatch):
    install_client(
        monkeypatch,
        lambda request: httpx.Response(200, json={"embeddings": []}),
    )

    with pytest.raises(embeddings.EmbeddingResponseError):
        asyncio.run(embeddings.generate_embeddings(["text"]))


def test_missing_embeddings_field(monkeypatch):
    install_client(monkeypatch, lambda request: httpx.Response(200, json={"model": "x"}))

    with pytest.raises(embeddings.EmbeddingResponseError) as exc_info:
        asyncio.run(embeddings.generate_embeddings(["text"]))

    assert "embeddings" in exc_info.value.message


def test_vector_count_mismatch(monkeypatch):
    install_client(
        monkeypatch,
        lambda request: httpx.Response(200, json={"embeddings": [[0.1, 0.2]]}),
    )

    with pytest.raises(embeddings.EmbeddingResponseError) as exc_info:
        asyncio.run(embeddings.generate_embeddings(["one", "two"]))

    assert "не совпадает" in exc_info.value.message


def test_different_vector_dimensions(monkeypatch):
    install_client(
        monkeypatch,
        lambda request: httpx.Response(
            200,
            json={"embeddings": [[0.1, 0.2], [0.1, 0.2, 0.3]]},
        ),
    )

    with pytest.raises(embeddings.EmbeddingResponseError) as exc_info:
        asyncio.run(embeddings.generate_embeddings(["one", "two"]))

    assert "размерность" in exc_info.value.message.lower()


def test_empty_vector_is_rejected(monkeypatch):
    install_client(
        monkeypatch,
        lambda request: httpx.Response(200, json={"embeddings": [[]]}),
    )

    with pytest.raises(embeddings.EmbeddingResponseError) as exc_info:
        asyncio.run(embeddings.generate_embeddings(["text"]))

    assert "пустой" in exc_info.value.message.lower()


def test_non_numeric_vector_value(monkeypatch):
    install_client(
        monkeypatch,
        lambda request: httpx.Response(200, json={"embeddings": [[0.1, "bad"]]}),
    )

    with pytest.raises(embeddings.EmbeddingResponseError):
        asyncio.run(embeddings.generate_embeddings(["text"]))


def test_non_finite_vector_value(monkeypatch):
    install_client(
        monkeypatch,
        lambda request: httpx.Response(200, content=b'{"embeddings": [[Infinity]]}'),
    )

    with pytest.raises(embeddings.EmbeddingResponseError):
        asyncio.run(embeddings.generate_embeddings(["text"]))


def test_ollama_unavailable(monkeypatch):
    def handler(request):
        raise httpx.ConnectError("Connection refused")

    install_client(monkeypatch, handler)

    with pytest.raises(embeddings.EmbeddingUnavailableError) as exc_info:
        asyncio.run(embeddings.generate_embeddings(["text"]))

    assert exc_info.value.status_code == 503


def test_ollama_timeout(monkeypatch):
    def handler(request):
        raise httpx.ReadTimeout("timed out")

    install_client(monkeypatch, handler)

    with pytest.raises(embeddings.EmbeddingTimeoutError) as exc_info:
        asyncio.run(embeddings.generate_embeddings(["text"]))

    assert exc_info.value.status_code == 504


def test_model_missing(monkeypatch):
    install_client(
        monkeypatch,
        lambda request: httpx.Response(
            404,
            json={"error": 'model "embeddinggemma:300m" not found, try pulling it first'},
        ),
    )

    with pytest.raises(embeddings.EmbeddingModelMissingError) as exc_info:
        asyncio.run(embeddings.generate_embeddings(["text"]))

    assert "ollama pull" in exc_info.value.message


def test_http_error(monkeypatch):
    install_client(
        monkeypatch,
        lambda request: httpx.Response(500, json={"error": "internal error"}),
    )

    with pytest.raises(embeddings.EmbeddingResponseError) as exc_info:
        asyncio.run(embeddings.generate_embeddings(["text"]))

    assert exc_info.value.status_code == 502


def test_dimension_consistency_across_batches(monkeypatch):
    configure(monkeypatch, embedding_batch_size=1)
    dimensions = iter([2, 3])

    def handler(request: httpx.Request) -> httpx.Response:
        dimension = next(dimensions)
        return httpx.Response(
            200,
            json={"embeddings": [[0.1] * dimension]},
        )

    install_client(monkeypatch, handler)

    with pytest.raises(embeddings.EmbeddingResponseError) as exc_info:
        asyncio.run(embeddings.generate_embeddings(["one", "two"]))

    assert "размерность" in exc_info.value.message.lower()


def test_context_length_error_is_explained(monkeypatch):
    install_client(
        monkeypatch,
        lambda request: httpx.Response(
            400,
            json={"error": "the input length exceeds the context length"},
        ),
    )

    with pytest.raises(embeddings.EmbeddingInputError) as exc_info:
        asyncio.run(embeddings.generate_embeddings(["long text"]))

    assert "усечение" in exc_info.value.message.lower()
    assert "CHUNK_SIZE" in exc_info.value.message


def test_custom_keep_alive_is_sent_for_query_embeddings(monkeypatch):
    configure(monkeypatch, embedding_batch_size=2)
    calls: list[dict] = []
    install_client(monkeypatch, success_handler(calls))

    asyncio.run(embeddings.generate_embeddings(
        ["first", "second", "third"],
        keep_alive="5m",
    ))

    assert calls[-1]["keep_alive"] == "5m"
    assert "keep_alive" not in calls[0]


def test_check_embedding_model_online(monkeypatch):
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        return httpx.Response(200, json={"models": [{"name": settings.embedding_model}]})

    install_client(monkeypatch, handler)

    ok, message = asyncio.run(embeddings.check_embedding_model())

    assert ok is True
    assert message is None
    assert calls == ["/api/tags"]


def test_check_embedding_model_missing(monkeypatch):
    install_client(
        monkeypatch,
        lambda request: httpx.Response(200, json={"models": [{"name": "qwen3:4b"}]}),
    )

    ok, message = asyncio.run(embeddings.check_embedding_model())

    assert ok is False
    assert "ollama pull" in message


def test_check_embedding_model_offline(monkeypatch):
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Connection refused")

    install_client(monkeypatch, handler)

    ok, message = asyncio.run(embeddings.check_embedding_model())

    assert ok is False
    assert "Ollama" in message


def test_release_embedding_model_sends_keep_alive_zero(monkeypatch):
    calls: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(json.loads(request.content))
        return httpx.Response(200, json={"embeddings": [[0.1, 0.2]]})

    install_client(monkeypatch, handler)

    asyncio.run(embeddings.release_embedding_model())

    assert calls[-1]["keep_alive"] == 0
    assert calls[-1]["model"] == settings.embedding_model
    assert calls[-1]["truncate"] is False


def test_release_embedding_model_ignores_errors(monkeypatch):
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Connection refused")

    install_client(monkeypatch, handler)

    asyncio.run(embeddings.release_embedding_model())
