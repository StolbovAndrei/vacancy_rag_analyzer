"""Интеграционные тесты /api/health и /api/analyze с замоканной Ollama."""

from __future__ import annotations

import asyncio
import json

import httpx
from fastapi.testclient import TestClient

import app.main as main_module
from app import analyzer
from app.config import settings
from app.main import app
from app.schemas import OllamaStatus, VacancyAnalysis

client = TestClient(app)


def mock_client_factory(handler):
    def factory(timeout):
        return httpx.AsyncClient(transport=httpx.MockTransport(handler))

    return factory


def chat_handler(responses):
    calls: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(json.loads(request.content))
        item = responses[min(len(calls), len(responses)) - 1]
        if isinstance(item, Exception):
            raise item
        if isinstance(item, httpx.Response):
            return item
        return httpx.Response(
            200,
            json={"message": {"role": "assistant", "content": item}},
        )

    return handler, calls


def tags_handler(response):
    def handler(request: httpx.Request) -> httpx.Response:
        if isinstance(response, Exception):
            raise response
        return response

    return handler


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------

def test_health_online(monkeypatch):
    monkeypatch.setattr(
        analyzer,
        "_create_client",
        mock_client_factory(tags_handler(httpx.Response(200, json={"models": [{"name": "qwen3:4b"}]}))),
    )

    response = client.get("/api/health")

    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["version"] == "1.0.0"
    assert data["ollama"]["status"] == "online"
    assert data["ollama"]["model"] == settings.ollama_model


def test_health_model_missing(monkeypatch):
    monkeypatch.setattr(
        analyzer,
        "_create_client",
        mock_client_factory(tags_handler(httpx.Response(200, json={"models": [{"name": "llama3:8b"}]}))),
    )

    response = client.get("/api/health")

    assert response.status_code == 200
    ollama = response.json()["ollama"]
    assert ollama["status"] == "model_missing"
    assert "ollama pull qwen3:4b" in ollama["message"]


def test_health_offline(monkeypatch):
    monkeypatch.setattr(
        analyzer,
        "_create_client",
        mock_client_factory(tags_handler(httpx.ConnectError("Connection refused"))),
    )

    response = client.get("/api/health")

    assert response.status_code == 200
    ollama = response.json()["ollama"]
    assert ollama["status"] == "offline"
    assert ollama["message"]


# ---------------------------------------------------------------------------
# Analyze
# ---------------------------------------------------------------------------

def test_analyze_text_success(monkeypatch, analysis_payload):
    handler, calls = chat_handler([json.dumps(analysis_payload, ensure_ascii=False)])
    monkeypatch.setattr(analyzer, "_create_client", mock_client_factory(handler))

    response = client.post("/api/analyze", data={"text": "Python Backend Developer"})

    assert response.status_code == 200
    data = response.json()
    assert set(data) == {
        "general_info",
        "responsibilities",
        "required_requirements",
        "preferred_requirements",
        "technology_stack",
        "resume_keywords",
        "technology_guide",
    }
    assert data["general_info"]["position"] == "Python Backend Developer"
    assert data["general_info"]["salary_min"] == 150000
    assert data["required_requirements"]
    assert data["preferred_requirements"]
    assert data["technology_guide"][0]["documentation_url"] == "https://docs.python.org/3/"
    assert len(calls) == 1


def test_analyze_json_text_success(monkeypatch, analysis_payload):
    handler, _ = chat_handler([json.dumps(analysis_payload, ensure_ascii=False)])
    monkeypatch.setattr(analyzer, "_create_client", mock_client_factory(handler))

    response = client.post("/api/analyze", json={"text": "Python Backend Developer"})

    assert response.status_code == 200
    assert response.json()["general_info"]["seniority"] == "Middle+"


def test_analyze_txt_file_success(monkeypatch, tmp_path, analysis_payload):
    handler, _ = chat_handler([json.dumps(analysis_payload, ensure_ascii=False)])
    monkeypatch.setattr(analyzer, "_create_client", mock_client_factory(handler))

    path = tmp_path / "vacancy.txt"
    path.write_bytes("Python Backend Developer, FastAPI, PostgreSQL".encode("utf-8"))

    with path.open("rb") as file_handle:
        response = client.post(
            "/api/analyze",
            files={"file": ("vacancy.txt", file_handle, "text/plain")},
        )

    assert response.status_code == 200
    assert response.json()["general_info"]["experience"] == "3–5 лет"


def test_analyze_ollama_offline(monkeypatch):
    handler, _ = chat_handler([httpx.ConnectError("Connection refused")])
    monkeypatch.setattr(analyzer, "_create_client", mock_client_factory(handler))

    response = client.post("/api/analyze", data={"text": "Вакансия"})

    assert response.status_code == 503
    detail = response.json()["detail"]
    assert "Ollama" in detail
    assert "Traceback" not in detail


def test_analyze_model_missing(monkeypatch):
    handler, _ = chat_handler([
        httpx.Response(404, json={"error": 'model "qwen3:4b" not found, try pulling it first'}),
    ])
    monkeypatch.setattr(analyzer, "_create_client", mock_client_factory(handler))

    response = client.post("/api/analyze", data={"text": "Вакансия"})

    assert response.status_code == 503
    assert "ollama pull qwen3:4b" in response.json()["detail"]


def test_analyze_invalid_json_twice(monkeypatch):
    handler, calls = chat_handler(["not json", "still not json"])
    monkeypatch.setattr(analyzer, "_create_client", mock_client_factory(handler))

    response = client.post("/api/analyze", data={"text": "Вакансия"})

    assert response.status_code == 502
    assert "некорректный структурированный ответ" in response.json()["detail"]
    assert len(calls) == 2


def test_analyze_too_long_text(monkeypatch):
    handler, calls = chat_handler(["unused"])
    monkeypatch.setattr(analyzer, "_create_client", mock_client_factory(handler))

    limit = min(settings.ollama_max_input_chars, settings.max_text_length)
    response = client.post("/api/analyze", data={"text": "x" * (limit + 1)})

    assert response.status_code == 413
    assert "слишком длинный" in response.json()["detail"]
    assert calls == []


def test_analyze_empty_text():
    response = client.post("/api/analyze", data={"text": "   "})

    assert response.status_code == 400
    assert "пуст" in response.json()["detail"].lower()


def test_analyze_no_input():
    response = client.post("/api/analyze", data={"other": "value"})

    assert response.status_code == 400
    assert "Добавьте файл" in response.json()["detail"]


def test_analyze_corrupted_pdf(monkeypatch):
    handler, calls = chat_handler(["unused"])
    monkeypatch.setattr(analyzer, "_create_client", mock_client_factory(handler))

    response = client.post(
        "/api/analyze",
        files={"file": ("broken.pdf", b"%PDF-1.4\nbroken", "application/pdf")},
    )

    assert response.status_code == 422
    assert "PDF" in response.json()["detail"]
    assert calls == []


def test_concurrent_analysis_returns_429_and_health_stays_responsive(monkeypatch, analysis_payload):
    release = asyncio.Event()
    started = asyncio.Event()

    async def slow_analyze(text, additional_context=None):
        started.set()
        await release.wait()
        return VacancyAnalysis.model_validate(analysis_payload)

    async def fake_check_ollama():
        return OllamaStatus(
            status="online",
            model=settings.ollama_model,
            base_url=settings.ollama_base_url,
        )

    monkeypatch.setattr(main_module, "analyze_vacancy", slow_analyze)
    monkeypatch.setattr(main_module, "check_ollama", fake_check_ollama)

    async def scenario():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as async_client:
            first = asyncio.create_task(
                async_client.post("/api/analyze", data={"text": "Python Developer"})
            )
            await asyncio.wait_for(started.wait(), timeout=2)

            second = await async_client.post("/api/analyze", data={"text": "Python Developer"})
            health = await async_client.get("/api/health")

            release.set()
            first_response = await first
            return first_response, second, health

    first_response, second, health = asyncio.run(scenario())

    assert first_response.status_code == 200
    assert second.status_code == 429
    assert "уже выполняется" in second.json()["detail"]
    assert second.headers.get("retry-after") == "5"
    assert health.status_code == 200
    assert health.json()["status"] == "ok"
