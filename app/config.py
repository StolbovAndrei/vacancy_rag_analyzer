"""Централизованная загрузка настроек приложения из .env."""

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = Path(__file__).resolve().parent / "static"

load_dotenv(BASE_DIR / ".env")


def _env_int(name: str, default: int) -> int:
    """Читает целочисленную переменную окружения с понятной ошибкой."""
    raw = os.getenv(name, str(default)).strip()
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"Переменная окружения {name} должна быть целым числом, получено: {raw!r}") from exc


def _env_str(name: str, default: str) -> str:
    return os.getenv(name, default).strip()


def _env_float(name: str, default: float) -> float:
    """Читает дробную переменную окружения с понятной ошибкой."""
    raw = os.getenv(name, str(default)).strip()
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(f"Переменная окружения {name} должна быть числом, получено: {raw!r}") from exc


@dataclass(frozen=True)
class Settings:
    """Настройки приложения, прочитанные из окружения один раз при старте."""

    app_host: str
    app_port: int
    ollama_base_url: str
    ollama_model: str
    ollama_timeout: int
    ollama_num_ctx: int
    ollama_temperature: float
    ollama_max_input_chars: int
    max_upload_size: int
    max_text_length: int


settings = Settings(
    app_host=_env_str("APP_HOST", "127.0.0.1"),
    app_port=_env_int("APP_PORT", 8000),
    ollama_base_url=_env_str("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/"),
    ollama_model=_env_str("OLLAMA_MODEL", "qwen3:4b"),
    ollama_timeout=_env_int("OLLAMA_TIMEOUT", 300),
    ollama_num_ctx=_env_int("OLLAMA_NUM_CTX", 8192),
    ollama_temperature=_env_float("OLLAMA_TEMPERATURE", 0.1),
    ollama_max_input_chars=_env_int("OLLAMA_MAX_INPUT_CHARS", 12_000),
    max_upload_size=_env_int("MAX_UPLOAD_SIZE", 10_485_760),
    max_text_length=_env_int("MAX_TEXT_LENGTH", 50_000),
)
