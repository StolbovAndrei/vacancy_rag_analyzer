"""Общие фикстуры для тестов Stolbov RAG System."""

from __future__ import annotations

import pytest
from docx import Document


def _pdf_escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def build_pdf(lines: list[str] | None = None, *, empty_page: bool = False) -> bytes:
    """Собирает минимальный корректный PDF с текстовым слоем (Helvetica)."""
    if empty_page:
        stream = ""
    else:
        content_lines = lines or ["Test vacancy"]
        operators = ["BT", "/F1 12 Tf", "72 720 Td", "14 TL"]
        for line in content_lines:
            operators.append(f"({_pdf_escape(line)}) Tj")
            operators.append("T*")
        operators.append("ET")
        stream = "\n".join(operators)

    stream_bytes = stream.encode("ascii")

    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
        b"<< /Length " + str(len(stream_bytes)).encode("ascii") + b" >>\nstream\n"
        + stream_bytes + b"\nendstream",
    ]

    output = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets: list[int] = []

    for number, body in enumerate(objects, start=1):
        offsets.append(len(output))
        output += f"{number} 0 obj\n".encode("ascii") + body + b"\nendobj\n"

    xref_position = len(output)
    output += f"xref\n0 {len(objects) + 1}\n".encode("ascii")
    output += b"0000000000 65535 f \n"
    for offset in offsets:
        output += f"{offset:010d} 00000 n \n".encode("ascii")
    output += (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref_position}\n%%EOF\n"
    ).encode("ascii")

    return bytes(output)


@pytest.fixture
def make_pdf():
    """Фабрика PDF-байтов для тестов."""
    return build_pdf


@pytest.fixture
def make_docx(tmp_path):
    """Фабрика DOCX-файлов в отдельной временной папке.

    blocks — список пар: ("p", "текст параграфа") или
    ("t", [["заголовок", "значение"], ...]).
    """

    def _make(blocks, filename: str = "vacancy.docx"):
        document = Document()

        for kind, value in blocks:
            if kind == "p":
                document.add_paragraph(value)
            elif kind == "t":
                rows = len(value)
                columns = len(value[0])
                table = document.add_table(rows=rows, cols=columns)
                for row_index, row in enumerate(value):
                    for column_index, cell_value in enumerate(row):
                        table.cell(row_index, column_index).text = cell_value
            else:
                raise ValueError(f"Неизвестный блок: {kind}")

        path = tmp_path / filename
        document.save(path)
        return path

    return _make


def valid_analysis_payload() -> dict:
    """Корректный ответ модели со всеми семью блоками."""
    return {
        "general_info": {
            "position": "Python Backend Developer",
            "summary": "Разработка backend-сервисов для финтех-продукта.",
            "salary_min": 150000,
            "salary_max": 220000,
            "salary_currency": "RUB",
            "salary_period": "в месяц",
            "experience": "3–5 лет",
            "employment_type": "Полная занятость",
            "contract_type": "ТК РФ",
            "schedule": "5/2",
            "working_hours": "10:00–19:00",
            "work_format": "Удалённо",
            "seniority": "Middle+",
        },
        "responsibilities": [
            {"title": "Разработка API", "description": "Проектирование и разработка REST API на FastAPI."},
            {"title": "Работа с базой данных", "description": "Оптимизация запросов к PostgreSQL."},
        ],
        "required_requirements": ["Python 3.10+", "FastAPI", "PostgreSQL", "Опыт от 3 лет"],
        "preferred_requirements": ["Docker", "Kubernetes", "Опыт в финтехе"],
        "technology_stack": [
            {
                "name": "Python",
                "category": "Programming Languages",
                "requirement_type": "required",
                "description": "Основной язык разработки.",
            },
            {
                "name": "FastAPI",
                "category": "Backend",
                "requirement_type": "required",
                "description": "Фреймворк для HTTP API.",
            },
            {
                "name": "Postgres",
                "category": "Databases",
                "requirement_type": "required",
                "description": "Основная база данных.",
            },
            {
                "name": "SomeUnknownTool",
                "category": "Tools",
                "requirement_type": "mentioned",
                "description": "Упомянут без подробностей.",
            },
        ],
        "resume_keywords": {
            "technologies": [{"keyword": "Python", "requirement_type": "required"}],
            "professional_skills": [{"keyword": "REST API", "requirement_type": "required"}],
            "architecture": [{"keyword": "Микросервисы", "requirement_type": "required"}],
            "tools_and_practices": [{"keyword": "Docker", "requirement_type": "preferred"}],
            "domain_knowledge": [{"keyword": "Финтех", "requirement_type": "mentioned"}],
        },
        "technology_guide": [
            {
                "name": "Python",
                "short_definition": "Высокоуровневый язык программирования.",
                "what_to_learn": ["asyncio", "типизация"],
                "interview_topics": ["GIL", "управление памятью"],
                "documentation_url": "https://evil.example/python",
            },
            {
                "name": "FastAPI",
                "short_definition": "Асинхронный веб-фреймворк для Python.",
                "what_to_learn": ["Pydantic", "зависимости"],
                "interview_topics": ["ASGI", "валидация"],
                "documentation_url": None,
            },
            {
                "name": "Postgres",
                "short_definition": "Реляционная СУБД.",
                "what_to_learn": ["индексы", "EXPLAIN"],
                "interview_topics": ["транзакции", "блокировки"],
                "documentation_url": None,
            },
            {
                "name": "SomeUnknownTool",
                "short_definition": "Инструмент, упомянутый в вакансии.",
                "what_to_learn": ["основы"],
                "interview_topics": ["опыт использования"],
                "documentation_url": "https://fake.example/tool",
            },
        ],
    }


@pytest.fixture
def analysis_payload():
    """Свежий корректный ответ модели для каждого теста."""
    return valid_analysis_payload()


@pytest.fixture
def make_knowledge_doc(tmp_path):
    """Создаёт Markdown-документ базы знаний во временном каталоге."""

    def _make(
        relative_path: str = "programming/python.md",
        *,
        title: str = "Python",
        technology: str = "Python",
        category: str = "programming",
        documentation_url: str = "https://docs.python.org/3/",
        language: str = "ru",
        body: str = "Краткое образовательное содержание документа.",
        extra_metadata: str = "",
        raw: bytes | None = None,
    ):
        path = tmp_path / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)

        if raw is not None:
            path.write_bytes(raw)
            return path

        text = (
            "---\n"
            f"title: {title}\n"
            f"technology: {technology}\n"
            f"category: {category}\n"
            f"documentation_url: {documentation_url}\n"
            f"language: {language}\n"
            f"{extra_metadata}"
            "---\n"
            "\n"
            f"# {title}\n"
            "\n"
            f"{body}\n"
        )
        path.write_text(text, encoding="utf-8")
        return path

    return _make
