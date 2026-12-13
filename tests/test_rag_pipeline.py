"""Тесты RAG-оркестрации: retrieval, справочник и fallback без RAG."""

from __future__ import annotations

import asyncio

from app import rag_pipeline
from app.analyzer import AnalysisFormatError, OllamaUnavailableError
from app.retriever import RetrievalError, RetrievedChunk
from app.schemas import (
    GuideDraftItem,
    GuideDraftResponse,
    TechnologyItem,
    VacancyAnalysis,
)


def make_result(
    title: str,
    document_id: str,
    section: str,
    text: str,
    score: float,
    documentation_url: str = "https://example.com/docs",
) -> RetrievedChunk:
    return RetrievedChunk(
        title=title,
        document_id=document_id,
        category="backend",
        section=section,
        text=text,
        documentation_url=documentation_url,
        similarity_score=score,
    )


def base_analysis(payload) -> VacancyAnalysis:
    return VacancyAnalysis.model_validate(payload)


def install_pipeline(
    monkeypatch,
    base,
    *,
    retrieval=None,
    retrieval_error=None,
    draft=None,
    draft_error=None,
):
    calls = {"queries": [], "release": 0, "guide_messages": None, "keep_alive": "not-called"}

    async def fake_analysis(text, additional_context=None, *, keep_alive=None):
        calls["keep_alive"] = keep_alive
        return base

    async def fake_retrieve(query, top_k=5, category=None):
        calls["queries"].append((query, top_k))
        if retrieval_error is not None:
            raise retrieval_error
        if retrieval is None:
            return []
        return retrieval.get(query, [])

    async def fake_release():
        calls["release"] += 1

    async def fake_request(messages, model_type, *, keep_alive=None):
        calls["guide_messages"] = messages
        if draft_error is not None:
            raise draft_error
        return draft

    async def fake_titles():
        return []

    monkeypatch.setattr(rag_pipeline, "analyze_vacancy", fake_analysis)
    monkeypatch.setattr(rag_pipeline, "list_document_titles", fake_titles)
    monkeypatch.setattr(rag_pipeline, "retrieve", fake_retrieve)
    monkeypatch.setattr(rag_pipeline, "release_embedding_model", fake_release)
    monkeypatch.setattr(rag_pipeline, "request_structured", fake_request)
    return calls


def test_rag_success_updates_only_guide_and_uses_real_sources(monkeypatch, analysis_payload):
    base = base_analysis(analysis_payload)
    retrieval = {
        "Python": [make_result(
            "Python",
            "programming/python",
            "Назначение",
            "Python — язык программирования.",
            0.9123456,
            "https://docs.python.org/3/",
        )],
        "FastAPI": [make_result(
            "FastAPI",
            "backend/fastapi",
            "Назначение",
            "FastAPI — асинхронный фреймворк.",
            0.8123,
            "https://fastapi.tiangolo.com/",
        )],
    }
    draft = GuideDraftResponse(items=[
        GuideDraftItem(
            name="Python",
            short_definition="Python — язык для backend и автоматизации.",
            what_to_learn=["asyncio", "типизация"],
            interview_topics=["GIL", "управление памятью"],
        ),
        GuideDraftItem(
            name="FastAPI",
            short_definition="FastAPI — ASGI-фреймворк.",
            what_to_learn=["Pydantic", "зависимости"],
            interview_topics=["ASGI", "валидация"],
        ),
    ])
    calls = install_pipeline(monkeypatch, base, retrieval=retrieval, draft=draft)

    result = asyncio.run(rag_pipeline.analyze_vacancy_with_rag("Текст вакансии"))

    assert calls["keep_alive"] == 0
    assert calls["release"] == 1
    assert ("Python", 5) in calls["queries"]
    assert ("FastAPI", 5) in calls["queries"]
    assert ("Postgres", 5) in calls["queries"]

    for field in (
        "general_info",
        "responsibilities",
        "required_requirements",
        "preferred_requirements",
        "technology_stack",
        "resume_keywords",
    ):
        assert getattr(result, field) == getattr(base, field)

    guide = {item.name: item for item in result.technology_guide}
    assert list(guide) == ["Python", "FastAPI", "Postgres", "SomeUnknownTool"]

    python_item = guide["Python"]
    assert python_item.requirement_type == "required"
    assert python_item.short_definition.startswith("Python — язык")
    assert python_item.what_to_learn == ["asyncio", "типизация"]
    assert python_item.documentation_url == "https://docs.python.org/3/"
    assert len(python_item.sources) == 1
    assert python_item.sources[0].document_title == "Python"
    assert python_item.sources[0].section == "Назначение"
    assert python_item.sources[0].similarity_score == 0.9123456

    assert guide["Postgres"].sources == []
    assert guide["Postgres"].short_definition.startswith("В локальной базе знаний")

    guide_content = calls["guide_messages"][1]["content"]
    assert "Технология: Python" in guide_content
    assert "Python — язык программирования." in guide_content
    assert "Текст вакансии" not in guide_content


def test_rag_retrieval_error_returns_base_without_sources(monkeypatch, analysis_payload):
    base = base_analysis(analysis_payload)
    calls = install_pipeline(
        monkeypatch,
        base,
        retrieval_error=RetrievalError(
            "Индекс не найден. Запустите: python scripts/rebuild_index.py"
        ),
    )

    result = asyncio.run(rag_pipeline.analyze_vacancy_with_rag("Вакансия"))

    assert result is base
    assert all(not item.sources for item in result.technology_guide)
    assert calls["release"] == 1
    assert calls["guide_messages"] is None


def test_rag_without_relevant_materials_returns_base(monkeypatch, analysis_payload):
    base = base_analysis(analysis_payload)
    calls = install_pipeline(monkeypatch, base, retrieval={})

    result = asyncio.run(rag_pipeline.analyze_vacancy_with_rag("Вакансия"))

    assert result is base
    assert calls["release"] == 1
    assert calls["guide_messages"] is None


def test_rag_guide_generation_failure_falls_back_to_base(monkeypatch, analysis_payload):
    base = base_analysis(analysis_payload)
    retrieval = {
        "Python": [make_result(
            "Python", "programming/python", "Назначение", "Python.", 0.9,
        )],
    }
    calls = install_pipeline(
        monkeypatch,
        base,
        retrieval=retrieval,
        draft_error=AnalysisFormatError("Модель вернула некорректный JSON."),
    )

    result = asyncio.run(rag_pipeline.analyze_vacancy_with_rag("Вакансия"))

    assert result is base
    assert calls["guide_messages"] is not None
    assert all(not item.sources for item in result.technology_guide)


def test_rag_partial_sources_produce_stubs_for_missing_technologies(monkeypatch, analysis_payload):
    base = base_analysis(analysis_payload)
    retrieval = {
        "Python": [make_result(
            "Python", "programming/python", "Назначение", "Python.", 0.9,
        )],
    }
    draft = GuideDraftResponse(items=[
        GuideDraftItem(
            name="Python",
            short_definition="Python — язык.",
            what_to_learn=["asyncio"],
            interview_topics=["GIL"],
        ),
    ])
    install_pipeline(monkeypatch, base, retrieval=retrieval, draft=draft)

    result = asyncio.run(rag_pipeline.analyze_vacancy_with_rag("Вакансия"))
    guide = {item.name: item for item in result.technology_guide}

    assert guide["Python"].sources
    assert guide["FastAPI"].sources == []
    assert guide["FastAPI"].short_definition.startswith("В локальной базе знаний")


def test_rag_skipped_when_no_technologies(monkeypatch, analysis_payload):
    payload = dict(analysis_payload)
    payload["technology_stack"] = []
    payload["technology_guide"] = []
    base = base_analysis(payload)
    calls = install_pipeline(monkeypatch, base)

    result = asyncio.run(rag_pipeline.analyze_vacancy_with_rag("Вакансия"))

    assert result is base
    assert calls["queries"] == []
    assert calls["release"] == 0


def test_base_analysis_failure_propagates(monkeypatch, analysis_payload):
    base = base_analysis(analysis_payload)

    async def failing_analysis(text, additional_context=None, *, keep_alive=None):
        raise OllamaUnavailableError("Ollama недоступна.")

    monkeypatch.setattr(rag_pipeline, "analyze_vacancy", failing_analysis)
    monkeypatch.setattr(rag_pipeline, "retrieve", None)

    try:
        asyncio.run(rag_pipeline.analyze_vacancy_with_rag("Вакансия"))
    except OllamaUnavailableError:
        pass
    else:
        raise AssertionError("Ожидалась ошибка Qwen3")


def test_collect_technologies_deduplicates_and_orders_by_requirement(analysis_payload):
    analysis = base_analysis(analysis_payload)
    duplicate = TechnologyItem(
        name="python",
        category="Programming Languages",
        requirement_type="preferred",
        description="Дубликат",
    )
    analysis = analysis.model_copy(update={
        "technology_stack": list(analysis.technology_stack) + [duplicate],
    })

    topics = rag_pipeline.collect_technologies(analysis)

    names = [topic.name for topic in topics]
    assert names.count("Python") == 1
    assert topics[0].name == "Python"
    assert topics[0].requirement_type == "required"
    assert names.index("SomeUnknownTool") > names.index("FastAPI")


def test_context_limits_are_respected(monkeypatch, analysis_payload):
    monkeypatch.setattr(rag_pipeline, "MAX_CONTEXT_CHUNKS", 4)
    monkeypatch.setattr(rag_pipeline, "MAX_CONTEXT_CHARS", 10000)

    topics = [
        rag_pipeline.TechnologyTopic(name=name, requirement_type="required")
        for name in ("A", "B", "C")
    ]
    per_topic = {
        topic: [
            make_result(f"{topic.name}{index}", f"doc-{topic.name}", "S",
                        f"Текст {topic.name} {index}.", 0.9 - index * 0.01)
            for index in range(5)
        ]
        for topic in topics
    }

    selected = rag_pipeline._select_context(per_topic)

    total = sum(len(items) for items in selected.values())
    assert total == 4
    assert len(selected) == 3
    assert all(len(selected[topic]) >= 1 for topic in topics)


def test_collect_technologies_deduplicates_versions(analysis_payload):
    analysis = base_analysis(analysis_payload)
    versioned = TechnologyItem(
        name="Python 3.10+",
        category="Programming Languages",
        requirement_type="required",
        description="Версия Python",
    )
    analysis = analysis.model_copy(update={
        "technology_stack": [versioned] + list(analysis.technology_stack),
    })

    topics = rag_pipeline.collect_technologies(analysis)
    names = [topic.name for topic in topics]

    assert sum(1 for name in names if name.lower().startswith("python")) == 1
    assert topics[0].name == "Python 3.10+"


def test_filter_topic_results_keeps_only_relevant_document():
    topic = rag_pipeline.TechnologyTopic(name="Python 3.10+", requirement_type="required")
    results = [
        make_result("Python", "programming/python", "Назначение", "Python.", 0.6),
        make_result("Python", "programming/python", "Официальная документация", "URL", 0.55),
        make_result("Docker", "devops/docker", "Практические примеры", "Docker.", 0.4),
    ]

    filtered = rag_pipeline._filter_topic_results(topic, results)

    assert [item.section for item in filtered] == ["Назначение"]


def test_filter_topic_results_matches_rest_api_document():
    topic = rag_pipeline.TechnologyTopic(name="REST", requirement_type="required")
    results = [
        make_result("REST API", "backend/rest_api", "Назначение", "REST.", 0.7),
    ]

    filtered = rag_pipeline._filter_topic_results(topic, results)

    assert len(filtered) == 1


def test_discover_technologies_uses_requirements_and_responsibilities(monkeypatch, analysis_payload):
    analysis = base_analysis(analysis_payload)

    async def fake_titles():
        return ["Python", "FastAPI", "PostgreSQL", "Docker", "REST API", "Apache Kafka"]

    monkeypatch.setattr(rag_pipeline, "list_document_titles", fake_titles)

    topics = asyncio.run(rag_pipeline.discover_technologies(analysis))
    by_name = {topic.name: topic.requirement_type for topic in topics}

    assert by_name["Docker"] == "preferred"
    assert by_name["REST API"] == "mentioned"
    assert "Python" not in by_name or by_name["Python"] == "required"
    assert sum(1 for name in by_name if name.lower().startswith("python")) == 1
