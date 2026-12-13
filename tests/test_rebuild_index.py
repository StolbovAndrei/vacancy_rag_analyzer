"""Тесты скрипта переиндексации с embeddings (Ollama замокана)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

from app.config import settings
from app.embeddings import EmbeddingUnavailableError

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCRIPT = PROJECT_ROOT / "scripts" / "rebuild_index.py"

_spec = importlib.util.spec_from_file_location("rebuild_index_under_test", SCRIPT)
rebuild = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(rebuild)


def install_fake_embeddings(monkeypatch, dimension: int = 4):
    calls: list[list[str]] = []

    async def fake_generate(texts: list[str]) -> list[list[float]]:
        calls.append(texts)
        return [[0.1, -0.2, 0.3, 0.4][:dimension] for _ in texts]

    monkeypatch.setattr(rebuild, "generate_embeddings", fake_generate)
    return calls


def make_fastapi_doc(make_knowledge_doc):
    return make_knowledge_doc(
        relative_path="backend/fastapi.md",
        title="FastAPI",
        technology="FastAPI",
        category="backend",
        documentation_url="https://fastapi.tiangolo.com/",
        body="Асинхронный веб-фреймворк для Python.",
    )


def test_rebuild_builds_embedding_index(make_knowledge_doc, tmp_path, monkeypatch, capsys):
    make_knowledge_doc(body="Вакансия: разработка на Python.")
    make_fastapi_doc(make_knowledge_doc)
    calls = install_fake_embeddings(monkeypatch)
    output = tmp_path / "storage" / "index.json"

    code = rebuild.main(["--knowledge-dir", str(tmp_path), "--output", str(output)])

    captured = capsys.readouterr()
    assert code == 0
    assert "Найдено документов: 2" in captured.out
    assert "Пропущено документов: 0" in captured.out
    assert "Создано chunks: 2" in captured.out
    assert "Создано embeddings: 2" in captured.out
    assert "Размерность вектора: 4" in captured.out
    assert f"Модель: {settings.embedding_model}" in captured.out
    assert "Время выполнения:" in captured.out

    index = json.loads(output.read_text(encoding="utf-8"))
    assert index["schema_version"] == 2
    assert index["embedding_model"] == settings.embedding_model
    assert index["embedding_dimension"] == 4
    assert index["document_count"] == 2
    assert index["chunk_count"] == 2
    assert index["skipped"] == []
    assert len(index["chunks"]) == 2
    assert index["chunks"][0]["embedding"] == [0.1, -0.2, 0.3, 0.4]
    python_chunk = next(
        chunk for chunk in index["chunks"] if chunk["document_id"] == "programming/python"
    )
    assert "разработка на Python" in python_chunk["text"]
    assert len(calls) == 1


def test_rebuild_reports_skipped_documents(make_knowledge_doc, tmp_path, monkeypatch, capsys):
    make_knowledge_doc()
    make_knowledge_doc(relative_path="backend/empty.md", raw=b"")
    install_fake_embeddings(monkeypatch)
    output = tmp_path / "index.json"

    code = rebuild.main(["--knowledge-dir", str(tmp_path), "--output", str(output)])

    captured = capsys.readouterr()
    assert code == 1
    assert "Пропущено документов: 1" in captured.out
    assert "backend/empty.md" in captured.err
    assert "пуст" in captured.err.lower()

    index = json.loads(output.read_text(encoding="utf-8"))
    assert index["chunk_count"] == 1
    assert len(index["skipped"]) == 1


def test_rebuild_skips_duplicate_technology(make_knowledge_doc, tmp_path, monkeypatch, capsys):
    make_knowledge_doc(body="Первое описание.")
    make_knowledge_doc(
        relative_path="backend/python_copy.md",
        technology="python",
        category="backend",
        body="Второе описание.",
    )
    install_fake_embeddings(monkeypatch)
    output = tmp_path / "index.json"

    code = rebuild.main(["--knowledge-dir", str(tmp_path), "--output", str(output)])

    captured = capsys.readouterr()
    assert code == 1
    assert "дубликат" in captured.err.lower()

    index = json.loads(output.read_text(encoding="utf-8"))
    assert index["chunk_count"] == 1
    assert len(index["skipped"]) == 1


def test_embedding_error_keeps_previous_index(make_knowledge_doc, tmp_path, monkeypatch, capsys):
    make_knowledge_doc()
    output = tmp_path / "index.json"
    output.write_text("previous working index", encoding="utf-8")

    async def failing_generate(texts):
        raise EmbeddingUnavailableError("Ollama недоступна. Запустите приложение Ollama.")

    monkeypatch.setattr(rebuild, "generate_embeddings", failing_generate)

    code = rebuild.main(["--knowledge-dir", str(tmp_path), "--output", str(output)])

    captured = capsys.readouterr()
    assert code == 2
    assert "Предыдущий индекс не изменён" in captured.err
    assert output.read_text(encoding="utf-8") == "previous working index"


def test_corrupted_previous_index_is_replaced(make_knowledge_doc, tmp_path, monkeypatch):
    make_knowledge_doc()
    install_fake_embeddings(monkeypatch)
    output = tmp_path / "index.json"
    output.write_text("this is not json", encoding="utf-8")

    code = rebuild.main(["--knowledge-dir", str(tmp_path), "--output", str(output)])

    assert code == 0
    index = json.loads(output.read_text(encoding="utf-8"))
    assert index["schema_version"] == 2
    assert index["chunk_count"] == 1


def test_write_error_keeps_previous_index(make_knowledge_doc, tmp_path, monkeypatch, capsys):
    make_knowledge_doc()
    install_fake_embeddings(monkeypatch)
    output = tmp_path / "index.json"
    output.write_text("previous working index", encoding="utf-8")

    def failing_write(path, index):
        raise OSError("disk full")

    monkeypatch.setattr(rebuild, "write_index_atomic", failing_write)

    code = rebuild.main(["--knowledge-dir", str(tmp_path), "--output", str(output)])

    assert code == 2
    assert "Ошибка записи индекса" in capsys.readouterr().err
    assert output.read_text(encoding="utf-8") == "previous working index"


def test_missing_knowledge_dir_keeps_previous_index(tmp_path, capsys):
    output = tmp_path / "index.json"
    output.write_text("previous working index", encoding="utf-8")

    code = rebuild.main([
        "--knowledge-dir", str(tmp_path / "missing"),
        "--output", str(output),
    ])

    assert code == 2
    assert "не найден" in capsys.readouterr().err
    assert output.read_text(encoding="utf-8") == "previous working index"


def test_empty_knowledge_dir_keeps_previous_index(tmp_path, capsys):
    knowledge_dir = tmp_path / "empty"
    knowledge_dir.mkdir()
    output = tmp_path / "index.json"
    output.write_text("previous working index", encoding="utf-8")

    code = rebuild.main([
        "--knowledge-dir", str(knowledge_dir),
        "--output", str(output),
    ])

    assert code == 2
    assert "не найдено" in capsys.readouterr().err.lower()
    assert output.read_text(encoding="utf-8") == "previous working index"
