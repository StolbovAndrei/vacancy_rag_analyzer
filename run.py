"""Запуск Stolbov RAG System через Uvicorn (только loopback-адрес)."""

import sys

import uvicorn

from app.config import settings

LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}


def main() -> None:
    if settings.app_host not in LOOPBACK_HOSTS:
        print(
            f"APP_HOST={settings.app_host!r} указывает не на loopback-адрес. "
            "Приложение запускается только на 127.0.0.1.",
            file=sys.stderr,
        )
        raise SystemExit(1)

    uvicorn.run(
        "app.main:app",
        host=settings.app_host,
        port=settings.app_port,
        reload=True,
    )


if __name__ == "__main__":
    main()
