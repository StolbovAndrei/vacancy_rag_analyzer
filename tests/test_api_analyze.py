"""Интеграционные тесты /api/health и /api/analyze с замоканным RAG-пайплайном."""

from __future__ import annotations

import asyncio

import httpx
from fastapi.testclient import TestClient

import app.main as main_module
from app.analyzer import (
    AnalysisFormatError,
    AnalysisInputTooLongError,
    OllamaModelMissingError,
    OllamaUnavailableError,
)
from app.config import settings
from app.main import app
from app.schemas import GuideSource, OllamaStatus, RagHealth, VacancyAnalysis

client = TestClient(app)


def analysis_model(payload, *, with_sources: bool = False) -> VacancyAnalysis:
    analysis = VacancyAnalysis.model_validate(payload)
    guide = []

    for item in analysis.technology_guide:
        update = {
            "documentation_url": (
                "https://docs.python.org/3/" if item.name == "Python" else None
            ),
        }
        if with_sources and item.name == "Python":
            update.update({
                "requirement_type": "required",
                "sources": [GuideSource(
                    document_title="Python",
                    section="Назначение",
                    similarity_score=0.8123456,
                )],
            })
        guide.append(item.model_copy(update=update))

    return analysis.model_copy(update={"technology_guide": guide})


def patch_pipeline(monkeypatch, result=None, error=None):
    async def fake(text):
        if error is not None:
            raise error
        return result

    monkeypatch.setattr(main_module, "analyze_vacancy_with_rag", fake)
    return fake


def patch_health(monkeypatch, ollama_status="online", rag_status="ready"):
    async def fake_ollama():
        message = None
        if ollama_status == "offline":
            message = "Ollama недоступна."
        elif ollama_status == "model_missing":
            message = "Модель qwen3:4b не установлена."
        return OllamaStatus(
            status=ollama_status,
            model=settings.ollama_model,
            base_url=settings.ollama_base_url,
            message=message,
        )

    async def fake_rag():
        message = None
        if rag_status == "index_missing":
            message = "Индекс не найден. Запустите: python scripts/rebuild_index.py"
        elif rag_status == "index_incompatible":
            message = "Требуется переиндексация."
        elif rag_status == "embedding_model_missing":
            message = "Embedding-модель недоступна."
        return RagHealth(
            status=rag_status,
            message=message,
            index_path=str(settings.vector_index_path),
            document_count=16,
            chunk_count=128,
            embedding_model=settings.embedding_model,
        )

    monkeypatch.setattr(main_module, "check_ollama", fake_ollama)
    monkeypatch.setattr(main_module, "check_rag_health", fake_rag)


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------

def test_health_online(monkeypatch):
    patch_health(monkeypatch, ollama_status="online", rag_status="ready")

    response = client.get("/api/health")

    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["version"] == "1.0.0"
    assert data["ollama"]["status"] == "online"
    assert data["rag"]["status"] == "ready"
    assert data["rag"]["chunk_count"] == 128


def test_health_model_missing(monkeypatch):
    patch_health(monkeypatch, ollama_status="model_missing", rag_status="ready")

    response = client.get("/api/health")

    assert response.status_code == 200
    assert response.json()["ollama"]["status"] == "model_missing"


def test_health_offline(monkeypatch):
    patch_health(monkeypatch, ollama_status="offline", rag_status="embedding_model_missing")

    response = client.get("/api/health")

    assert response.status_code == 200
    assert response.json()["ollama"]["status"] == "offline"
    assert response.json()["rag"]["status"] == "embedding_model_missing"


def test_health_reports_missing_index(monkeypatch):
    patch_health(monkeypatch, ollama_status="online", rag_status="index_missing")

    response = client.get("/api/health")

    assert response.status_code == 200
    rag = response.json()["rag"]
    assert rag["status"] == "index_missing"
    assert "rebuild_index.py" in rag["message"]


# ---------------------------------------------------------------------------
# Analyze
# ---------------------------------------------------------------------------

def test_analyze_text_success(monkeypatch, analysis_payload):
    patch_pipeline(monkeypatch, analysis_model(analysis_payload))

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
    assert data["technology_guide"][0]["documentation_url"] == "https://docs.python.org/3/"


def test_analyze_returns_rag_sources(monkeypatch, analysis_payload):
    patch_pipeline(monkeypatch, analysis_model(analysis_payload, with_sources=True))

    response = client.post("/api/analyze", data={"text": "Python Backend Developer"})

    assert response.status_code == 200
    guide = response.json()["technology_guide"]
    python_item = next(item for item in guide if item["name"] == "Python")
    assert python_item["requirement_type"] == "required"
    assert python_item["sources"] == [{
        "document_title": "Python",
        "section": "Назначение",
        "similarity_score": 0.8123456,
    }]


def test_analyze_json_text_success(monkeypatch, analysis_payload):
    patch_pipeline(monkeypatch, analysis_model(analysis_payload))

    response = client.post("/api/analyze", json={"text": "Python Backend Developer"})

    assert response.status_code == 200
    assert response.json()["general_info"]["seniority"] == "Middle+"


def test_analyze_txt_file_success(monkeypatch, tmp_path, analysis_payload):
    patch_pipeline(monkeypatch, analysis_model(analysis_payload))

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
    patch_pipeline(monkeypatch, error=OllamaUnavailableError("Ollama недоступна."))

    response = client.post("/api/analyze", data={"text": "Вакансия"})

    assert response.status_code == 503
    detail = response.json()["detail"]
    assert "Ollama" in detail
    assert "Traceback" not in detail


def test_analyze_model_missing(monkeypatch):
    patch_pipeline(monkeypatch, error=OllamaModelMissingError(
        "Модель qwen3:4b не установлена. Выполните: ollama pull qwen3:4b"
    ))

    response = client.post("/api/analyze", data={"text": "Вакансия"})

    assert response.status_code == 503
    assert "ollama pull qwen3:4b" in response.json()["detail"]


def test_analyze_invalid_structured_response(monkeypatch):
    patch_pipeline(monkeypatch, error=AnalysisFormatError(
        "Модель вернула некорректный структурированный ответ."
    ))

    response = client.post("/api/analyze", data={"text": "Вакансия"})

    assert response.status_code == 502
    assert "структурированный" in response.json()["detail"]


def test_analyze_too_long_text(monkeypatch):
    patch_pipeline(monkeypatch, error=AnalysisInputTooLongError(
        "Текст вакансии слишком длинный для анализа."
    ))

    response = client.post("/api/analyze", data={"text": "Вакансия"})

    assert response.status_code == 413
    assert "слишком длинный" in response.json()["detail"]


def test_analyze_empty_text():
    response = client.post("/api/analyze", data={"text": "   "})

    assert response.status_code == 400
    assert "пуст" in response.json()["detail"].lower()


def test_analyze_no_input():
    response = client.post("/api/analyze", data={"other": "value"})

    assert response.status_code == 400
    assert "Добавьте файл" in response.json()["detail"]


def test_analyze_corrupted_pdf(monkeypatch):
    calls = patch_pipeline(monkeypatch)

    response = client.post(
        "/api/analyze",
        files={"file": ("broken.pdf", b"%PDF-1.4\nbroken", "application/pdf")},
    )

    assert response.status_code == 422
    assert "PDF" in response.json()["detail"]


def test_concurrent_analysis_returns_429_and_health_stays_responsive(
    monkeypatch,
    analysis_payload,
):
    release = asyncio.Event()
    started = asyncio.Event()
    result = analysis_model(analysis_payload)

    async def slow_analysis(text):
        started.set()
        await release.wait()
        return result

    async def fake_ollama():
        return OllamaStatus(
            status="online",
            model=settings.ollama_model,
            base_url=settings.ollama_base_url,
        )

    async def fake_rag():
        return RagHealth(
            status="ready",
            index_path=str(settings.vector_index_path),
            document_count=16,
            chunk_count=128,
            embedding_model=settings.embedding_model,
        )

    monkeypatch.setattr(main_module, "analyze_vacancy_with_rag", slow_analysis)
    monkeypatch.setattr(main_module, "check_ollama", fake_ollama)
    monkeypatch.setattr(main_module, "check_rag_health", fake_rag)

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
