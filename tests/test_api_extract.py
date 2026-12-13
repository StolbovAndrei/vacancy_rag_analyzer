"""Интеграционные тесты POST /api/extract."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.config import settings
from app.main import app

client = TestClient(app)


def test_extract_txt_multipart(tmp_path):
    path = tmp_path / "vacancy.txt"
    path.write_bytes("Аналитик данных\nSQL, Python, таблицы".encode("utf-8"))

    with path.open("rb") as file_handle:
        response = client.post(
            "/api/extract",
            files={"file": ("vacancy.txt", file_handle, "text/plain")},
        )

    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True
    assert data["filename"] == "vacancy.txt"
    assert data["source_type"] == "txt"
    assert data["text"] == "Аналитик данных\nSQL, Python, таблицы"
    assert data["character_count"] == len(data["text"])


def test_extract_pdf_multipart(tmp_path, make_pdf):
    path = tmp_path / "vacancy.pdf"
    path.write_bytes(make_pdf(["Backend Developer", "Python and PostgreSQL"]))

    with path.open("rb") as file_handle:
        response = client.post(
            "/api/extract",
            files={"file": ("vacancy.pdf", file_handle, "application/pdf")},
        )

    assert response.status_code == 200
    data = response.json()
    assert data["source_type"] == "pdf"
    assert "Python and PostgreSQL" in data["text"]
    assert data["character_count"] == len(data["text"])


def test_extract_docx_multipart(make_docx):
    path = make_docx([
        ("p", "Описание вакансии"),
        ("t", [["Навык", "Требование"], ["Python", "Обязательно"]]),
    ])

    with path.open("rb") as file_handle:
        response = client.post(
            "/api/extract",
            files={
                "file": (
                    "vacancy.docx",
                    file_handle,
                    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                )
            },
        )

    assert response.status_code == 200
    data = response.json()
    assert data["source_type"] == "docx"
    assert "Описание вакансии" in data["text"]
    assert "Python | Обязательно" in data["text"]


def test_extract_text_multipart_form():
    response = client.post("/api/extract", data={"text": "Вакансия: QA-инженер"})

    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True
    assert data["source_type"] == "text"
    assert "filename" not in data
    assert data["text"] == "Вакансия: QA-инженер"
    assert data["character_count"] == len("Вакансия: QA-инженер")


def test_extract_text_json():
    response = client.post("/api/extract", json={"text": "Вакансия: DevOps"})

    assert response.status_code == 200
    data = response.json()
    assert data["source_type"] == "text"
    assert data["text"] == "Вакансия: DevOps"


def test_extract_unsupported_extension():
    response = client.post(
        "/api/extract",
        files={"file": ("vacancy.exe", b"MZ...", "application/octet-stream")},
    )

    assert response.status_code == 415
    assert "Неподдерживаемый формат" in response.json()["detail"]


def test_extract_path_traversal_filename_is_sanitized(tmp_path):
    path = tmp_path / "passwd.txt"
    path.write_bytes(b"Some vacancy text")

    with path.open("rb") as file_handle:
        response = client.post(
            "/api/extract",
            files={"file": ("../../../../etc/passwd.txt", file_handle, "text/plain")},
        )

    assert response.status_code == 200
    assert response.json()["filename"] == "passwd.txt"
    assert "/" not in response.json()["filename"]


def test_extract_mime_mismatch(tmp_path, make_pdf):
    path = tmp_path / "vacancy.pdf"
    path.write_bytes(make_pdf(["Vacancy"]))

    with path.open("rb") as file_handle:
        response = client.post(
            "/api/extract",
            files={"file": ("vacancy.pdf", file_handle, "image/png")},
        )

    assert response.status_code == 415
    assert "не соответствует" in response.json()["detail"]


def test_extract_corrupted_pdf(tmp_path):
    path = tmp_path / "broken.pdf"
    path.write_bytes(b"%PDF-1.4\ncorrupted content")

    with path.open("rb") as file_handle:
        response = client.post(
            "/api/extract",
            files={"file": ("broken.pdf", file_handle, "application/pdf")},
        )

    assert response.status_code == 422
    assert "PDF" in response.json()["detail"]


def test_extract_scanned_pdf(tmp_path, make_pdf):
    path = tmp_path / "scan.pdf"
    path.write_bytes(make_pdf(empty_page=True))

    with path.open("rb") as file_handle:
        response = client.post(
            "/api/extract",
            files={"file": ("scan.pdf", file_handle, "application/pdf")},
        )

    assert response.status_code == 422
    assert "скан" in response.json()["detail"].lower()


def test_extract_empty_form():
    response = client.post("/api/extract", data={"other": "value"})

    assert response.status_code == 400
    assert "Добавьте файл" in response.json()["detail"]


def test_extract_missing_content_type():
    response = client.post("/api/extract")

    assert response.status_code == 415


def test_extract_empty_text():
    response = client.post("/api/extract", data={"text": "   \n  "})

    assert response.status_code == 400
    assert "пуст" in response.json()["detail"].lower()


def test_extract_json_text_wrong_type():
    response = client.post("/api/extract", json={"text": 123})

    assert response.status_code == 400
    assert "строкой" in response.json()["detail"]


def test_extract_too_large_file(tmp_path):
    path = tmp_path / "huge.txt"
    path.write_bytes(b"x" * (settings.max_upload_size + 1))

    with path.open("rb") as file_handle:
        response = client.post(
            "/api/extract",
            files={"file": ("huge.txt", file_handle, "text/plain")},
        )

    assert response.status_code == 413
    assert "МБ" in response.json()["detail"]


def test_extract_text_too_long():
    response = client.post("/api/extract", data={"text": "x" * (settings.max_text_length + 1)})

    assert response.status_code == 413
    assert "лимите" in response.json()["detail"].lower()
