"""Pydantic-схемы API и структуры анализа вакансии."""

from typing import Literal

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Системное состояние
# ---------------------------------------------------------------------------

class OllamaStatus(BaseModel):
    """Состояние подключения к Ollama и наличия модели."""

    status: Literal["online", "offline", "model_missing", "unknown"] = Field(
        description="online — сервер и модель доступны; offline — сервер не отвечает; "
        "model_missing — модель не установлена; unknown — проверка не выполнялась"
    )
    model: str = Field(description="Имя модели, указанное в OLLAMA_MODEL")
    base_url: str = Field(description="Адрес сервера Ollama из OLLAMA_BASE_URL")
    message: str | None = Field(
        default=None,
        description="Понятное пользователю пояснение, если Ollama недоступна или модели нет",
    )


class HealthResponse(BaseModel):
    """Ответ /api/health."""

    status: Literal["ok"] = "ok"
    name: str = "Stolbov RAG System"
    version: str
    ollama: OllamaStatus
    rag: "RagHealth"


class RagHealth(BaseModel):
    """Состояние локальной базы знаний и embedding-модели."""

    status: Literal[
        "ready",
        "index_missing",
        "index_incompatible",
        "embedding_model_missing",
        "unknown",
    ] = Field(
        description="ready — индекс совместим и embedding-модель доступна; "
        "index_missing — индекс не найден; index_incompatible — нужна переиндексация; "
        "embedding_model_missing — embedding-модель недоступна",
    )
    message: str | None = Field(default=None, description="Пояснение для пользователя")
    index_path: str
    document_count: int | None = None
    chunk_count: int | None = None
    embedding_model: str


# ---------------------------------------------------------------------------
# Извлечение текста
# ---------------------------------------------------------------------------

class ExtractResponse(BaseModel):
    """Ответ /api/extract — извлечённый текст вакансии."""

    success: Literal[True] = True
    filename: str | None = Field(
        default=None,
        description="Безопасное имя файла; отсутствует при ручном вводе текста",
    )
    source_type: Literal["txt", "pdf", "docx", "text"]
    text: str
    character_count: int = Field(ge=0, description="Длина текста в символах")


class MarkdownResponse(BaseModel):
    """Ответ /api/export/markdown."""

    markdown: str
    filename: str = "vacancy-analysis.md"


# ---------------------------------------------------------------------------
# Структура анализа вакансии
# ---------------------------------------------------------------------------

RequirementType = Literal["required", "preferred", "mentioned"]
"""required — обязательное требование; preferred — желательное;
mentioned — технология упомянута без явной оценки."""

TechnologyCategory = Literal[
    "Programming Languages",
    "Backend",
    "Frontend",
    "Databases",
    "DevOps",
    "Infrastructure",
    "AI/ML",
    "Tools",
    "Methodologies",
    "Other",
]


class GeneralInfo(BaseModel):
    """Блок 1. Общая информация о вакансии.

    Для отсутствующих данных используется null; значения не выдумываются.
    """

    position: str | None = Field(description="Название должности")
    summary: str | None = Field(description="Краткое описание вакансии")
    salary_min: float | None = Field(description="Минимальная зарплата или null")
    salary_max: float | None = Field(description="Максимальная зарплата или null")
    salary_currency: str | None = Field(description="Валюта зарплаты или null")
    salary_period: str | None = Field(description="Период выплаты (в месяц, в год и т. п.) или null")
    experience: str | None = Field(description="Требуемый опыт работы или null")
    employment_type: str | None = Field(description="Тип занятости или null")
    contract_type: str | None = Field(description="Оформление или null")
    schedule: str | None = Field(description="График работы или null")
    working_hours: str | None = Field(description="Рабочие часы или null")
    work_format: str | None = Field(description="Формат работы (офис, удалённо, гибрид) или null")
    seniority: str | None = Field(description="Уровень специалиста (junior, middle, senior и т. п.) или null")


class Responsibility(BaseModel):
    """Блок 2. Одна обязанность."""

    title: str = Field(description="Краткое название обязанности")
    description: str = Field(description="Пояснение обязанности на основе текста вакансии")


class TechnologyItem(BaseModel):
    """Блок 5. Технология из стека вакансии."""

    name: str = Field(description="Название технологии в оригинальном написании")
    category: TechnologyCategory = Field(description="Категория технологии")
    requirement_type: RequirementType = Field(description="Обязательная, желательная или упомянутая технология")
    description: str = Field(description="Роль технологии в вакансии и контекст применения")


class KeywordItem(BaseModel):
    """Один ключевой термин для резюме."""

    keyword: str = Field(description="Термин, взятый из требований вакансии")
    requirement_type: RequirementType = Field(description="Обязательный, желательный или упомянутый термин")


class ResumeKeywords(BaseModel):
    """Блок 6. Ключевые слова для резюме, сгруппированные по категориям."""

    technologies: list[KeywordItem] = Field(description="Технологии")
    professional_skills: list[KeywordItem] = Field(description="Профессиональные навыки")
    architecture: list[KeywordItem] = Field(description="Архитектура и проектирование")
    tools_and_practices: list[KeywordItem] = Field(description="Инструменты и практики")
    domain_knowledge: list[KeywordItem] = Field(description="Знание предметной области")


class GuideSource(BaseModel):
    """Реально использованный фрагмент локальной базы знаний."""

    document_title: str = Field(description="Название исходного документа")
    section: str = Field(description="Раздел документа")
    similarity_score: float = Field(description="Cosine similarity с поисковым запросом")


class TechnologyGuideItem(BaseModel):
    """Блок 7. Справочник по технологии и подготовка к собеседованию."""

    name: str = Field(description="Название технологии из стека вакансии")
    requirement_type: RequirementType = Field(
        default="mentioned",
        description="Тип требования технологии в вакансии",
    )
    short_definition: str = Field(
        description="Краткое определение технологии, полезное для технического собеседования",
    )
    what_to_learn: list[str] = Field(description="Что изучить по этой технологии")
    interview_topics: list[str] = Field(description="Темы, которые могут спросить на собеседовании")
    documentation_url: str | None = Field(
        description="Официальная документация. В ответе модели всегда null: "
        "ссылки подставляет приложение из проверенного справочника",
    )
    sources: list[GuideSource] = Field(
        default_factory=list,
        description="Реальные фрагменты локальной базы знаний, использованные для справки",
    )


class GuideDraftItem(BaseModel):
    """Черновик справочного материала, который генерирует Qwen3 по RAG-контексту."""

    name: str = Field(description="Название технологии")
    short_definition: str = Field(description="Определение на основе предоставленных источников")
    what_to_learn: list[str] = Field(description="Что изучить")
    interview_topics: list[str] = Field(description="Темы для собеседования")


class GuideDraftResponse(BaseModel):
    """Ответ модели со справочными материалами по технологиям."""

    items: list[GuideDraftItem] = Field(description="Материалы по технологиям")


class VacancyAnalysis(BaseModel):
    """Полный структурированный результат анализа вакансии (семь блоков)."""

    general_info: GeneralInfo = Field(description="Блок 1. Общая информация о вакансии")
    responsibilities: list[Responsibility] = Field(description="Блок 2. Обязанности")
    required_requirements: list[str] = Field(description="Блок 3. Обязательные требования")
    preferred_requirements: list[str] = Field(description="Блок 4. Желательные требования")
    technology_stack: list[TechnologyItem] = Field(
        description="Блок 5. Все технологии, упомянутые в вакансии: обязательные, "
        "желательные и упомянутые без оценки, с типом требования",
    )
    resume_keywords: ResumeKeywords = Field(description="Блок 6. Ключевые слова для резюме")
    technology_guide: list[TechnologyGuideItem] = Field(
        description="Блок 7. Справочник технологий и подготовка к собеседованию",
    )


HealthResponse.model_rebuild()
