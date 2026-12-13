"""Тесты анализатора: Ollama, промпт, structured output, ссылки."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from app import analyzer
from app.analyzer import (
    AnalysisError,
    AnalysisFormatError,
    AnalysisInputTooLongError,
    AnalysisTimeoutError,
    OllamaModelMissingError,
    OllamaUnavailableError,
)
from app.config import settings
from app.schemas import VacancyAnalysis


def mock_client_factory(handler):
    """Возвращает фабрику AsyncClient с MockTransport — без реальной сети."""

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
            json={
                "model": settings.ollama_model,
                "message": {"role": "assistant", "content": item},
                "done": True,
            },
        )

    return handler, calls


def tags_handler(response):
    def handler(request: httpx.Request) -> httpx.Response:
        if isinstance(response, Exception):
            raise response
        return response

    return handler


# ---------------------------------------------------------------------------
# Проверка Ollama
# ---------------------------------------------------------------------------

def test_check_ollama_online(monkeypatch):
    handler = tags_handler(httpx.Response(
        200,
        json={"models": [{"name": "llama3:8b"}, {"name": "qwen3:4b"}]},
    ))
    monkeypatch.setattr(analyzer, "_create_client", mock_client_factory(handler))

    status = asyncio.run(analyzer.check_ollama())

    assert status.status == "online"
    assert status.message is None
    assert status.model == settings.ollama_model


def test_check_ollama_model_missing(monkeypatch):
    handler = tags_handler(httpx.Response(200, json={"models": [{"name": "llama3:8b"}]}))
    monkeypatch.setattr(analyzer, "_create_client", mock_client_factory(handler))

    status = asyncio.run(analyzer.check_ollama())

    assert status.status == "model_missing"
    assert f"ollama pull {settings.ollama_model}" in status.message


def test_check_ollama_offline(monkeypatch):
    handler = tags_handler(httpx.ConnectError("Connection refused"))
    monkeypatch.setattr(analyzer, "_create_client", mock_client_factory(handler))

    status = asyncio.run(analyzer.check_ollama())

    assert status.status == "offline"
    assert status.message


# ---------------------------------------------------------------------------
# Успешный анализ и структура запроса
# ---------------------------------------------------------------------------

def test_analyze_success_and_request_payload(monkeypatch, analysis_payload):
    handler, calls = chat_handler([json.dumps(analysis_payload, ensure_ascii=False)])
    monkeypatch.setattr(analyzer, "_create_client", mock_client_factory(handler))

    result = asyncio.run(analyzer.analyze_vacancy("Требуется Python Backend Developer"))

    assert isinstance(result, VacancyAnalysis)
    assert result.general_info.position == "Python Backend Developer"
    assert len(result.responsibilities) == 2
    assert result.required_requirements[0] == "Python 3.10+"

    urls = {item.name: item.documentation_url for item in result.technology_guide}
    assert urls["Python"] == "https://docs.python.org/3/"
    assert urls["FastAPI"] == "https://fastapi.tiangolo.com/"
    assert urls["Postgres"] == "https://www.postgresql.org/docs/"
    assert urls["SomeUnknownTool"] is None  # неизвестная ссылка → null

    body = calls[0]
    assert body["model"] == settings.ollama_model
    assert body["stream"] is False
    assert body["think"] is False
    assert body["options"] == {
        "temperature": settings.ollama_temperature,
        "num_ctx": settings.ollama_num_ctx,
    }
    assert body["format"]["type"] == "object"
    assert "general_info" in body["format"]["properties"]
    assert body["messages"][0]["role"] == "system"
    assert "недоверенные данные" in body["messages"][0]["content"].lower()
    assert body["messages"][1]["role"] == "user"
    assert "<vacancy>" in body["messages"][1]["content"]


def test_analyze_with_additional_context(monkeypatch, analysis_payload):
    handler, calls = chat_handler([json.dumps(analysis_payload, ensure_ascii=False)])
    monkeypatch.setattr(analyzer, "_create_client", mock_client_factory(handler))

    asyncio.run(analyzer.analyze_vacancy(
        "Требуется Python-разработчик",
        additional_context="Справочный материал про FastAPI",
    ))

    user_message = calls[0]["messages"][1]["content"]
    assert "<reference_materials>" in user_message
    assert "Справочный материал про FastAPI" in user_message


# ---------------------------------------------------------------------------
# Повторная попытка и ошибки формата
# ---------------------------------------------------------------------------

def test_analyze_retries_after_invalid_json(monkeypatch, analysis_payload):
    handler, calls = chat_handler([
        "Это не JSON",
        json.dumps(analysis_payload, ensure_ascii=False),
    ])
    monkeypatch.setattr(analyzer, "_create_client", mock_client_factory(handler))

    result = asyncio.run(analyzer.analyze_vacancy("Вакансия Python-разработчика"))

    assert isinstance(result, VacancyAnalysis)
    assert len(calls) == 2
    retry_messages = calls[1]["messages"]
    assert retry_messages[-2]["role"] == "assistant"
    assert retry_messages[-1]["role"] == "user"
    assert "не прошёл проверку" in retry_messages[-1]["content"]


def test_analyze_retries_after_schema_mismatch(monkeypatch, analysis_payload):
    broken_payload = {"general_info": {"position": None}}
    handler, calls = chat_handler([
        json.dumps(broken_payload),
        json.dumps(analysis_payload, ensure_ascii=False),
    ])
    monkeypatch.setattr(analyzer, "_create_client", mock_client_factory(handler))

    result = asyncio.run(analyzer.analyze_vacancy("Вакансия Python-разработчика"))

    assert isinstance(result, VacancyAnalysis)
    assert len(calls) == 2
    assert "general_info" in calls[1]["messages"][-1]["content"]


def test_analyze_fails_after_two_invalid_responses(monkeypatch):
    handler, calls = chat_handler(["not json", "still not json"])
    monkeypatch.setattr(analyzer, "_create_client", mock_client_factory(handler))

    with pytest.raises(AnalysisFormatError) as exc_info:
        asyncio.run(analyzer.analyze_vacancy("Вакансия"))

    assert exc_info.value.status_code == 502
    assert len(calls) == 2


def test_analyze_empty_model_content(monkeypatch):
    handler, _ = chat_handler([httpx.Response(200, json={"message": {"content": "   "}})])
    monkeypatch.setattr(analyzer, "_create_client", mock_client_factory(handler))

    with pytest.raises(AnalysisFormatError):
        asyncio.run(analyzer.analyze_vacancy("Вакансия"))


# ---------------------------------------------------------------------------
# HTTP-ошибки Ollama
# ---------------------------------------------------------------------------

def test_analyze_ollama_offline(monkeypatch):
    handler, _ = chat_handler([httpx.ConnectError("Connection refused")])
    monkeypatch.setattr(analyzer, "_create_client", mock_client_factory(handler))

    with pytest.raises(OllamaUnavailableError) as exc_info:
        asyncio.run(analyzer.analyze_vacancy("Вакансия"))

    assert exc_info.value.status_code == 503


def test_analyze_model_missing_http(monkeypatch):
    handler, _ = chat_handler([
        httpx.Response(404, json={"error": 'model "qwen3:4b" not found, try pulling it first'}),
    ])
    monkeypatch.setattr(analyzer, "_create_client", mock_client_factory(handler))

    with pytest.raises(OllamaModelMissingError) as exc_info:
        asyncio.run(analyzer.analyze_vacancy("Вакансия"))

    assert exc_info.value.status_code == 503
    assert "ollama pull qwen3:4b" in exc_info.value.message


def test_analyze_timeout(monkeypatch):
    handler, _ = chat_handler([httpx.ReadTimeout("timed out")])
    monkeypatch.setattr(analyzer, "_create_client", mock_client_factory(handler))

    with pytest.raises(AnalysisTimeoutError) as exc_info:
        asyncio.run(analyzer.analyze_vacancy("Вакансия"))

    assert exc_info.value.status_code == 504
    assert "отведённое время" in exc_info.value.message


def test_analyze_http_500(monkeypatch):
    handler, _ = chat_handler([httpx.Response(500, json={"error": "internal error"})])
    monkeypatch.setattr(analyzer, "_create_client", mock_client_factory(handler))

    with pytest.raises(AnalysisError) as exc_info:
        asyncio.run(analyzer.analyze_vacancy("Вакансия"))

    assert exc_info.value.status_code == 502
    assert "HTTP 500" in exc_info.value.message


def test_analyze_context_overflow_from_ollama(monkeypatch):
    handler, _ = chat_handler([
        httpx.Response(400, json={"error": "the input length exceeds the context length"}),
    ])
    monkeypatch.setattr(analyzer, "_create_client", mock_client_factory(handler))

    with pytest.raises(AnalysisInputTooLongError):
        asyncio.run(analyzer.analyze_vacancy("Вакансия"))


# ---------------------------------------------------------------------------
# Ограничения входа
# ---------------------------------------------------------------------------

def test_analyze_rejects_too_long_text_without_request(monkeypatch):
    handler, calls = chat_handler(["unused"])
    monkeypatch.setattr(analyzer, "_create_client", mock_client_factory(handler))

    text = "x" * (min(settings.ollama_max_input_chars, settings.max_text_length) + 1)

    with pytest.raises(AnalysisInputTooLongError) as exc_info:
        asyncio.run(analyzer.analyze_vacancy(text))

    assert exc_info.value.status_code == 413
    assert calls == []


def test_analyze_rejects_empty_text(monkeypatch):
    handler, calls = chat_handler(["unused"])
    monkeypatch.setattr(analyzer, "_create_client", mock_client_factory(handler))

    with pytest.raises(AnalysisError) as exc_info:
        asyncio.run(analyzer.analyze_vacancy("   "))

    assert exc_info.value.status_code == 400
    assert calls == []


# ---------------------------------------------------------------------------
# Справочник ссылок
# ---------------------------------------------------------------------------

def test_documentation_links_resolution():
    assert analyzer.resolve_documentation_url("Python") == "https://docs.python.org/3/"
    assert analyzer.resolve_documentation_url("Python 3.12") == "https://docs.python.org/3/"
    assert analyzer.resolve_documentation_url("Python 3.10+") == "https://docs.python.org/3/"
    assert analyzer.resolve_documentation_url("postgres") == "https://www.postgresql.org/docs/"
    assert analyzer.resolve_documentation_url("k8s") == "https://kubernetes.io/docs/home/"
    assert analyzer.resolve_documentation_url("Sklearn") == "https://scikit-learn.org/stable/user_guide.html"
    assert analyzer.resolve_documentation_url("JavaScript ES6+") == \
        "https://developer.mozilla.org/en-US/docs/Web/JavaScript"
    assert analyzer.resolve_documentation_url("CI/CD на GitLab CI") == "https://docs.gitlab.com/ee/ci/"
    assert analyzer.resolve_documentation_url("Redux") == "https://redux.js.org/"
    assert analyzer.resolve_documentation_url("Jest") == "https://jestjs.io/docs/getting-started"
    assert analyzer.resolve_documentation_url("Argo CD") == "https://argo-cd.readthedocs.io/"
    assert analyzer.resolve_documentation_url("Totally Unknown Tech") is None


def test_request_structured_returns_guide_draft(monkeypatch):
    from app.schemas import GuideDraftResponse

    content = json.dumps({
        "items": [{
            "name": "Python",
            "short_definition": "Язык программирования.",
            "what_to_learn": ["asyncio"],
            "interview_topics": ["GIL"],
        }],
    }, ensure_ascii=False)
    handler, calls = chat_handler([content])
    monkeypatch.setattr(analyzer, "_create_client", mock_client_factory(handler))

    messages = [{"role": "user", "content": "Составь справку"}]
    result = asyncio.run(analyzer.request_structured(
        messages,
        GuideDraftResponse,
        keep_alive="5m",
    ))

    assert result.items[0].name == "Python"
    assert result.items[0].what_to_learn == ["asyncio"]
    assert calls[0]["keep_alive"] == "5m"
    assert "items" in calls[0]["format"]["properties"]
