"""Тесты серверного формирования Markdown и endpoint /api/export/markdown."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.main import app
from app.markdown_export import analysis_to_markdown
from app.schemas import GuideSource, VacancyAnalysis

client = TestClient(app)


def _analysis(analysis_payload) -> VacancyAnalysis:
    analysis = VacancyAnalysis.model_validate(analysis_payload)
    guide = [
        item.model_copy(update={
            "documentation_url": "https://docs.python.org/3/" if item.name == "Python" else None,
        })
        for item in analysis.technology_guide
    ]
    return analysis.model_copy(update={"technology_guide": guide})


def test_markdown_contains_all_seven_sections(analysis_payload):
    markdown = analysis_to_markdown(_analysis(analysis_payload))

    for number in range(1, 8):
        assert f"## {number}." in markdown

    assert "# Анализ вакансии" in markdown
    assert "- **Должность:** Python Backend Developer" in markdown
    assert "- **Зарплата:** 150 000 — 220 000 RUB в месяц" in markdown
    assert "- **Опыт:** 3–5 лет" in markdown
    assert "### Разработка API" in markdown
    assert "- Python 3.10+" in markdown
    assert "- Docker" in markdown
    assert "### Python" in markdown
    assert "**Что изучить:**" in markdown
    assert "**Темы для собеседования:**" in markdown
    assert "Документация: https://docs.python.org/3/" in markdown


def test_markdown_uses_not_specified_for_missing_salary(analysis_payload):
    analysis_payload["general_info"].update({
        "salary_min": None,
        "salary_max": None,
        "salary_currency": None,
        "salary_period": None,
    })

    markdown = analysis_to_markdown(_analysis(analysis_payload))

    assert "- **Зарплата:** Не указана" in markdown


def test_markdown_marks_empty_lists(analysis_payload):
    analysis_payload["preferred_requirements"] = []
    analysis_payload["responsibilities"] = []
    analysis_payload["technology_stack"] = []
    analysis_payload["technology_guide"] = []
    analysis_payload["resume_keywords"] = {
        "technologies": [],
        "professional_skills": [],
        "architecture": [],
        "tools_and_practices": [],
        "domain_knowledge": [],
    }

    markdown = analysis_to_markdown(_analysis(analysis_payload))

    assert markdown.count("Не указано") >= 4


def test_markdown_ignores_unsafe_documentation_url(analysis_payload):
    analysis = VacancyAnalysis.model_validate(analysis_payload)
    guide = [
        item.model_copy(update={"documentation_url": "javascript:alert(1)"})
        for item in analysis.technology_guide
    ]
    analysis = analysis.model_copy(update={"technology_guide": guide})

    markdown = analysis_to_markdown(analysis)

    assert "javascript:" not in markdown


def test_export_markdown_endpoint(analysis_payload):
    analysis = _analysis(analysis_payload)

    response = client.post("/api/export/markdown", json=analysis.model_dump())

    assert response.status_code == 200
    data = response.json()
    assert data["filename"] == "vacancy-analysis.md"
    assert "## 7." in data["markdown"]
    assert "Документация: https://docs.python.org/3/" in data["markdown"]


def test_export_markdown_rejects_invalid_payload(analysis_payload):
    broken = {"general_info": {"position": "Python Developer"}}

    response = client.post("/api/export/markdown", json=broken)

    assert response.status_code == 422
    assert response.json()["detail"] == "Некорректные данные запроса"


def test_markdown_includes_rag_sources(analysis_payload):
    analysis = _analysis(analysis_payload)
    guide = list(analysis.technology_guide)
    guide[0] = guide[0].model_copy(update={
        "requirement_type": "required",
        "sources": [GuideSource(
            document_title="Python",
            section="Назначение",
            similarity_score=0.9123456,
        )],
    })
    analysis = analysis.model_copy(update={"technology_guide": guide})

    markdown = analysis_to_markdown(analysis)

    assert "**Тип требования:** обязательно" in markdown
    assert "**Источники RAG:**" in markdown
    assert "- Python — Назначение (score 0.9123)" in markdown
