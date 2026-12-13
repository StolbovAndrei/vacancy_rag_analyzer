"""Формирование Markdown-отчёта по результату анализа вакансии.

Модуль изолирован от FastAPI и от Ollama: на вход подаётся провалидированная
Pydantic-модель VacancyAnalysis.
"""

from __future__ import annotations

from urllib.parse import urlparse

from app.schemas import VacancyAnalysis

REQUIREMENT_LABELS = {
    "required": "обязательно",
    "preferred": "желательно",
    "mentioned": "упомянуто",
}

KEYWORD_GROUPS = [
    ("technologies", "Технологии"),
    ("professional_skills", "Профессиональные навыки"),
    ("architecture", "Архитектура"),
    ("tools_and_practices", "Инструменты и практики"),
    ("domain_knowledge", "Предметная область"),
]


def _display(value: object) -> str:
    if value is None or value == "":
        return "Не указано"
    return str(value)


def _format_salary_number(value: float) -> str:
    return f"{round(value):,}".replace(",", " ")


def _format_salary(info) -> str:
    minimum = info.salary_min
    maximum = info.salary_max

    if minimum is None and maximum is None:
        return "Не указана"

    if minimum is not None and maximum is not None:
        result = f"{_format_salary_number(minimum)} — {_format_salary_number(maximum)}"
    elif minimum is not None:
        result = f"от {_format_salary_number(minimum)}"
    else:
        result = f"до {_format_salary_number(maximum)}"

    if info.salary_currency:
        result += f" {info.salary_currency}"
    if info.salary_period:
        result += f" {info.salary_period}"
    return result


def _is_safe_http_url(value: str | None) -> bool:
    if not isinstance(value, str):
        return False
    parsed = urlparse(value)
    return parsed.scheme in ("http", "https") and bool(parsed.netloc)


def analysis_to_markdown(analysis: VacancyAnalysis) -> str:
    """Собирает Markdown-отчёт из семи блоков анализа."""
    lines: list[str] = ["# Анализ вакансии", ""]
    info = analysis.general_info

    lines.append("## 1. Общая информация о вакансии")
    lines.append("")
    info_rows = [
        ("Должность", info.position),
        ("Зарплата", _format_salary(info)),
        ("Опыт", info.experience),
        ("Тип занятости", info.employment_type),
        ("Оформление", info.contract_type),
        ("График", info.schedule),
        ("Рабочие часы", info.working_hours),
        ("Формат работы", info.work_format),
        ("Уровень", info.seniority),
    ]
    for label, value in info_rows:
        lines.append(f"- **{label}:** {_display(value)}")
    if info.summary:
        lines.extend(["", info.summary])
    lines.append("")

    lines.append("## 2. Обязанности")
    lines.append("")
    if analysis.responsibilities:
        for item in analysis.responsibilities:
            lines.extend([f"### {item.title}", "", item.description, ""])
    else:
        lines.extend(["Не указано", ""])

    for title, items in (
        ("3. Обязательные требования", analysis.required_requirements),
        ("4. Желательные требования", analysis.preferred_requirements),
    ):
        lines.append(f"## {title}")
        lines.append("")
        if items:
            lines.extend(f"- {item}" for item in items)
        else:
            lines.append("Не указано")
        lines.append("")

    lines.append("## 5. Технологический стек")
    lines.append("")
    if analysis.technology_stack:
        for tech in analysis.technology_stack:
            requirement = REQUIREMENT_LABELS.get(tech.requirement_type, tech.requirement_type)
            lines.extend([f"### {tech.name}", ""])
            lines.append(f"- Категория: {tech.category}")
            lines.append(f"- Тип требования: {requirement}")
            if tech.description:
                lines.extend(["", tech.description])
            lines.append("")
    else:
        lines.extend(["Не указано", ""])

    lines.append("## 6. Ключевые слова для резюме")
    lines.append("")
    keywords = analysis.resume_keywords
    for key, title in KEYWORD_GROUPS:
        items = getattr(keywords, key)
        if not items:
            continue
        lines.extend([f"### {title}", ""])
        for item in items:
            requirement = REQUIREMENT_LABELS.get(item.requirement_type, item.requirement_type)
            lines.append(f"- {item.keyword} ({requirement})")
        lines.append("")

    lines.append("## 7. Справочник технологий и подготовка к собеседованию")
    lines.append("")
    if analysis.technology_guide:
        for item in analysis.technology_guide:
            requirement = REQUIREMENT_LABELS.get(item.requirement_type, item.requirement_type)
            lines.extend([
                f"### {item.name}",
                "",
                f"**Тип требования:** {requirement}",
                "",
            ])
            if item.short_definition:
                lines.extend([item.short_definition, ""])
            if item.what_to_learn:
                lines.extend(["**Что изучить:**", ""])
                lines.extend(f"- {entry}" for entry in item.what_to_learn)
                lines.append("")
            if item.interview_topics:
                lines.extend(["**Темы для собеседования:**", ""])
                lines.extend(f"- {entry}" for entry in item.interview_topics)
                lines.append("")
            if _is_safe_http_url(item.documentation_url):
                lines.extend([f"Документация: {item.documentation_url}", ""])
            if item.sources:
                lines.extend(["**Источники RAG:**", ""])
                for source in item.sources:
                    lines.append(
                        f"- {source.document_title} — {source.section} "
                        f"(score {source.similarity_score:.4f})"
                    )
                lines.append("")
            else:
                lines.extend([
                    "Источники RAG: материалы не найдены в локальной базе знаний.",
                    "",
                ])
    else:
        lines.extend(["Не указано", ""])

    return "\n".join(lines).rstrip() + "\n"
