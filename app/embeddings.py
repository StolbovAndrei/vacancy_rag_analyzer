"""Генерация embeddings через локальную Ollama (/api/embed).

Используется HTTP API Ollama напрямую, без Python SDK. Тексты отправляются
пакетами и никогда не обрезаются на стороне приложения: для длинных входов
модель вернёт ошибку, которую мы показываем пользователю.
"""

from __future__ import annotations

import logging
import math

import httpx

from app.config import settings

logger = logging.getLogger(__name__)


class EmbeddingError(Exception):
    """Ошибка генерации embeddings."""

    def __init__(self, message: str, status_code: int = 502) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


class EmbeddingUnavailableError(EmbeddingError):
    def __init__(self, message: str) -> None:
        super().__init__(message, 503)


class EmbeddingModelMissingError(EmbeddingError):
    def __init__(self, message: str) -> None:
        super().__init__(message, 503)


class EmbeddingTimeoutError(EmbeddingError):
    def __init__(self, message: str) -> None:
        super().__init__(message, 504)


class EmbeddingResponseError(EmbeddingError):
    def __init__(self, message: str) -> None:
        super().__init__(message, 502)


class EmbeddingInputError(EmbeddingError):
    def __init__(self, message: str) -> None:
        super().__init__(message, 400)


def _create_client(timeout: float) -> httpx.AsyncClient:
    """Отдельная фабрика клиента — упрощает подмену в тестах."""
    return httpx.AsyncClient(timeout=httpx.Timeout(timeout, connect=min(timeout, 10.0)))


async def check_embedding_model() -> tuple[bool, str | None]:
    """Проверяет наличие embedding-модели через Ollama /api/tags.

    Не выполняет embedding-запросов.
    """
    try:
        async with _create_client(5.0) as client:
            response = await client.get(f"{settings.ollama_base_url}/api/tags")
    except httpx.ConnectError:
        return False, "Ollama недоступна. Запустите приложение Ollama."
    except httpx.TimeoutException:
        return False, "Ollama не отвечает. Проверьте, что сервер запущен."
    except httpx.HTTPError:
        return False, "Не удалось подключиться к Ollama."

    if response.status_code != 200:
        return False, f"Ollama вернула ошибку HTTP {response.status_code}."

    try:
        payload = response.json()
        models = payload.get("models", []) if isinstance(payload, dict) else []
    except ValueError:
        return False, "Ollama вернула некорректный ответ."

    target = (
        settings.embedding_model
        if ":" in settings.embedding_model
        else f"{settings.embedding_model}:latest"
    )
    names = {
        item.get("name")
        for item in models
        if isinstance(item, dict) and isinstance(item.get("name"), str)
    }

    if target not in names and settings.embedding_model not in names:
        return False, (
            f"Embedding-модель {settings.embedding_model} не установлена. "
            f"Выполните: ollama pull {settings.embedding_model}"
        )

    return True, None


async def release_embedding_model() -> None:
    """Просит Ollama выгрузить embedding-модель (best effort)."""
    payload: dict[str, object] = {
        "model": settings.embedding_model,
        "input": ["release"],
        "truncate": False,
        "keep_alive": 0,
    }

    try:
        await _request_embeddings(payload)
    except EmbeddingError as exc:
        logger.warning("Не удалось выгрузить embedding-модель: %s", exc.message)


def _validate_texts(texts: list[str]) -> None:
    if not isinstance(texts, list):
        raise EmbeddingInputError("Ожидается список текстовых фрагментов.")

    for index, text in enumerate(texts):
        if not isinstance(text, str) or not text.strip():
            raise EmbeddingInputError(
                f"Фрагмент #{index + 1} пуст или не является строкой."
            )


def _ollama_error_detail(response: httpx.Response) -> str:
    try:
        payload = response.json()
    except ValueError:
        return response.text[:300]

    if isinstance(payload, dict) and isinstance(payload.get("error"), str):
        return payload["error"]
    return response.text[:300]


async def _request_embeddings(payload: dict[str, object]) -> list[list[float]]:
    url = f"{settings.ollama_base_url}/api/embed"

    try:
        async with _create_client(float(settings.embedding_timeout)) as client:
            response = await client.post(url, json=payload)
    except httpx.ConnectError as exc:
        raise EmbeddingUnavailableError(
            "Ollama недоступна. Запустите приложение Ollama и повторите переиндексацию."
        ) from exc
    except httpx.TimeoutException as exc:
        raise EmbeddingTimeoutError(
            f"Embedding-модель не ответила за отведённое время "
            f"({settings.embedding_timeout} с)."
        ) from exc
    except httpx.HTTPError as exc:
        raise EmbeddingUnavailableError(
            "Не удалось подключиться к Ollama для генерации embeddings."
        ) from exc

    if response.status_code != 200:
        detail = _ollama_error_detail(response)
        lowered = detail.lower()

        if "model" in lowered and ("not found" in lowered or "pull" in lowered):
            raise EmbeddingModelMissingError(
                f"Embedding-модель {settings.embedding_model} не установлена. "
                f"Выполните: ollama pull {settings.embedding_model}"
            )

        if "context" in lowered and ("length" in lowered or "exceed" in lowered):
            raise EmbeddingInputError(
                "Текст фрагмента превышает контекст embedding-модели. "
                "Автоматическое усечение не выполняется — уменьшите CHUNK_SIZE."
            )

        logger.warning("Ollama /api/embed HTTP %s: %s", response.status_code, detail[:500])
        raise EmbeddingResponseError(
            f"Ollama вернула ошибку HTTP {response.status_code} при генерации embeddings."
        )

    try:
        data = response.json()
    except ValueError as exc:
        raise EmbeddingResponseError("Ollama вернула некорректный JSON для embeddings.") from exc

    embeddings = data.get("embeddings") if isinstance(data, dict) else None
    if not isinstance(embeddings, list):
        raise EmbeddingResponseError("В ответе Ollama отсутствует поле embeddings.")

    return embeddings


def _normalize_vector(vector: object, expected_dimension: int | None) -> tuple[list[float], int]:
    if not isinstance(vector, list) or not vector:
        raise EmbeddingResponseError("Ollama вернула пустой embedding-вектор.")

    dimension = len(vector)
    if expected_dimension is not None and dimension != expected_dimension:
        raise EmbeddingResponseError(
            f"Разная размерность embeddings: ожидалось {expected_dimension}, получено {dimension}."
        )

    normalized: list[float] = []
    for value in vector:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise EmbeddingResponseError(
                "Embedding содержит нечисловое значение."
            )

        number = float(value)
        if not math.isfinite(number):
            raise EmbeddingResponseError(
                "Embedding содержит NaN или бесконечное значение."
            )
        normalized.append(number)

    return normalized, dimension


async def generate_embeddings(
    texts: list[str],
    *,
    keep_alive: int | str | None = 0,
) -> list[list[float]]:
    """Возвращает embeddings для текстов, отправляя их пакетами в Ollama.

    keep_alive по умолчанию 0 — после переиндексации модель выгружается.
    Для поисковых запросов можно передать "5m", чтобы держать модель в памяти.
    """
    _validate_texts(texts)

    if not texts:
        return []

    batch_size = max(1, settings.embedding_batch_size)
    batches = [texts[index:index + batch_size] for index in range(0, len(texts), batch_size)]

    vectors: list[list[float]] = []
    dimension: int | None = None

    for batch_index, batch in enumerate(batches):
        is_last_batch = batch_index == len(batches) - 1

        payload: dict[str, object] = {
            "model": settings.embedding_model,
            "input": batch,
            "truncate": False,
        }

        if is_last_batch and keep_alive is not None:
            payload["keep_alive"] = keep_alive

        logger.info(
            "Embeddings: пакет %s/%s, фрагментов %s",
            batch_index + 1,
            len(batches),
            len(batch),
        )

        raw_vectors = await _request_embeddings(payload)

        if len(raw_vectors) != len(batch):
            raise EmbeddingResponseError(
                f"Количество векторов ({len(raw_vectors)}) не совпадает "
                f"с количеством фрагментов ({len(batch)})."
            )

        for vector in raw_vectors:
            normalized, dimension = _normalize_vector(vector, dimension)
            vectors.append(normalized)

    if not vectors:
        raise EmbeddingResponseError("Ollama не вернула ни одного embedding.")

    return vectors
