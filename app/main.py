"""Точка входа FastAPI-приложения Stolbov RAG System."""

import asyncio
import logging

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile as StarletteUploadFile
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.analyzer import AnalysisError, check_ollama
from app.config import STATIC_DIR, settings
from app.file_parser import ExtractedDocument, VacancyExtractionError, extract_from_file, extract_from_text
from app.markdown_export import analysis_to_markdown
from app.rag_pipeline import analyze_vacancy_with_rag
from app.retriever import check_rag_health
from app.schemas import ExtractResponse, HealthResponse, MarkdownResponse, VacancyAnalysis

logger = logging.getLogger("stolbov_rag")

APP_NAME = "Stolbov RAG System"
APP_VERSION = "1.0.0"

# Запас на multipart-заголовки, чтобы файл ровно 10 МБ не отбрасывался по Content-Length.
_MULTIPART_OVERHEAD = 1_048_576

# Один AI-анализ одновременно: приложение рассчитано на один worker и один локальный Ollama.
_ANALYSIS_BUSY = False
_ANALYSIS_BUSY_MESSAGE = (
    "Сейчас уже выполняется анализ вакансии. Дождитесь завершения текущего запроса и попробуйте снова."
)

app = FastAPI(
    title=APP_NAME,
    description="Локальный сервис интеллектуального анализа вакансий.",
    version=APP_VERSION,
    docs_url="/api/docs",
    redoc_url=None,
    openapi_url="/api/openapi.json",
)


def _error_response(status_code: int, message: str, headers: dict[str, str] | None = None) -> JSONResponse:
    return JSONResponse(status_code=status_code, content={"detail": message}, headers=headers)


@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(request: Request, exc: StarletteHTTPException) -> JSONResponse:
    """Единый формат HTTP-ошибок для API и страниц."""
    message = exc.detail if isinstance(exc.detail, str) else "HTTP error"
    return _error_response(exc.status_code, message, headers=exc.headers)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    """Возвращает 422 в едином формате вместо стандартного списка ошибок Pydantic."""
    return JSONResponse(status_code=422, content={"detail": "Некорректные данные запроса", "errors": exc.errors()})


@app.exception_handler(VacancyExtractionError)
async def extraction_exception_handler(request: Request, exc: VacancyExtractionError) -> JSONResponse:
    """Переводит ошибки извлечения текста в понятный HTTP-ответ."""
    return _error_response(exc.status_code, exc.message)


@app.exception_handler(AnalysisError)
async def analysis_exception_handler(request: Request, exc: AnalysisError) -> JSONResponse:
    """Переводит ошибки анализа (Ollama, формат, таймаут) в понятный HTTP-ответ."""
    return _error_response(exc.status_code, exc.message)


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Не раскрывает внутренние детали клиенту, но пишет их в лог сервера."""
    logger.exception("Необработанная ошибка при обработке %s %s", request.method, request.url.path)
    return _error_response(500, "Внутренняя ошибка сервера")


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/", include_in_schema=False)
async def index() -> FileResponse:
    """Главная (и единственная) страница приложения."""
    return FileResponse(STATIC_DIR / "index.html", media_type="text/html")


@app.get("/api/health", response_model=HealthResponse, tags=["system"])
async def health() -> HealthResponse:
    """Проверяет FastAPI, Ollama, модель Qwen3 и готовность RAG-индекса."""
    ollama_status, rag_status = await asyncio.gather(
        check_ollama(),
        check_rag_health(),
    )
    return HealthResponse(
        version=APP_VERSION,
        ollama=ollama_status,
        rag=rag_status,
    )


@app.get("/favicon.ico", include_in_schema=False)
async def favicon() -> FileResponse:
    """Отдаёт иконку из статики, чтобы браузер не получал 404."""
    return FileResponse(STATIC_DIR / "favicon.svg", media_type="image/svg+xml")


def _request_is_too_large(request: Request) -> bool:
    """Ранняя защита по Content-Length до разбора multipart-тела."""
    raw_length = request.headers.get("content-length")
    if not raw_length:
        return False
    try:
        content_length = int(raw_length)
    except ValueError:
        return False
    return content_length > settings.max_upload_size + _MULTIPART_OVERHEAD


def _too_large_message() -> str:
    max_mb = settings.max_upload_size / (1024 * 1024)
    return f"Файл слишком большой. Максимальный размер — {max_mb:g} МБ."


async def _read_vacancy_input(request: Request) -> ExtractedDocument:
    """Читает вход запроса и возвращает извлечённый текст вакансии.

    Поддерживаются multipart/form-data с файлом ``file`` или текстом ``text``,
    а также JSON ``{"text": "..."}``.
    """
    if _request_is_too_large(request):
        raise HTTPException(413, _too_large_message())

    content_type = request.headers.get("content-type", "").lower()
    upload: StarletteUploadFile | None = None
    text: str | None = None

    if content_type.startswith("application/json"):
        try:
            payload = await request.json()
        except Exception:  # noqa: BLE001 — тело может быть любым
            raise HTTPException(400, "Некорректный JSON в теле запроса.")

        if not isinstance(payload, dict):
            raise HTTPException(400, "Тело запроса должно быть JSON-объектом.")

        raw_text = payload.get("text")
        if raw_text is not None and not isinstance(raw_text, str):
            raise HTTPException(400, "Поле text должно быть строкой.")
        text = raw_text

    elif content_type.startswith(("multipart/form-data", "application/x-www-form-urlencoded")):
        try:
            form = await request.form()
        except Exception:  # noqa: BLE001 — битая multipart-форма
            raise HTTPException(400, "Не удалось разобрать данные формы.")

        candidate = form.get("file")
        if isinstance(candidate, StarletteUploadFile):
            upload = candidate

        raw_text = form.get("text")
        if isinstance(raw_text, str):
            text = raw_text

    else:
        raise HTTPException(
            415,
            "Ожидается multipart/form-data с файлом или текстом либо JSON с полем text.",
        )

    if upload is None and text is None:
        raise HTTPException(400, "Добавьте файл вакансии или вставьте её текст.")

    if upload is not None:
        filename = upload.filename
        upload_type = upload.content_type
        data = b""
        try:
            declared_size = getattr(upload, "size", None)
            if declared_size is not None and declared_size > settings.max_upload_size:
                raise HTTPException(413, _too_large_message())

            # Читаем максимум на 1 байт больше лимита, чтобы не буферизовать лишнее.
            data = await upload.read(settings.max_upload_size + 1)
        finally:
            await upload.close()

        if len(data) > settings.max_upload_size:
            raise HTTPException(413, _too_large_message())

        # pypdf/python-docx работают синхронно: уводим разбор в threadpool,
        # чтобы не блокировать event loop FastAPI.
        return await run_in_threadpool(extract_from_file, filename, upload_type, data)

    return await run_in_threadpool(extract_from_text, text)


@app.post(
    "/api/extract",
    response_model=ExtractResponse,
    response_model_exclude_none=True,
    tags=["extraction"],
    responses={
        400: {"description": "Не передан файл или текст вакансии"},
        413: {"description": "Превышен размер файла или лимит длины текста"},
        415: {"description": "Неподдерживаемый формат или неверный MIME-тип"},
        422: {"description": "Файл повреждён, пуст или не содержит текста"},
    },
)
async def extract_job(request: Request) -> ExtractResponse:
    """Извлекает текст вакансии из файла (multipart) или из ручного ввода.

    Поддерживаются multipart/form-data с полем ``file`` (TXT, PDF, DOCX)
    или полем ``text``, а также JSON ``{"text": "..."}``.
    """
    document = await _read_vacancy_input(request)

    return ExtractResponse(
        source_type=document.source_type,
        filename=document.filename,
        text=document.text,
        character_count=document.character_count,
    )


@app.post(
    "/api/analyze",
    response_model=VacancyAnalysis,
    tags=["analysis"],
    responses={
        400: {"description": "Не передан файл или текст вакансии"},
        413: {"description": "Превышен размер файла или лимит длины текста"},
        415: {"description": "Неподдерживаемый формат или неверный MIME-тип"},
        422: {"description": "Файл повреждён, пуст или не содержит текста"},
        429: {"description": "Уже выполняется другой анализ"},
        502: {"description": "Модель вернула некорректный структурированный ответ"},
        503: {"description": "Ollama недоступна или модель не установлена"},
        504: {"description": "Истекло время ожидания ответа модели"},
    },
)
async def analyze_job(request: Request) -> VacancyAnalysis:
    """Извлекает текст вакансии, анализирует его и дополняет справочник через RAG.

    Одновременно выполняется только один анализ: при повторном запросе
    возвращается 429 с понятным сообщением, чтобы не перегружать Ollama.
    """
    global _ANALYSIS_BUSY

    if _ANALYSIS_BUSY:
        raise HTTPException(
            429,
            _ANALYSIS_BUSY_MESSAGE,
            headers={"Retry-After": "5"},
        )

    # Проверка и установка флага выполняются без await, поэтому в одном
    # event loop это атомарно.
    _ANALYSIS_BUSY = True
    try:
        document = await _read_vacancy_input(request)
        return await analyze_vacancy_with_rag(document.text)
    finally:
        _ANALYSIS_BUSY = False


@app.post("/api/export/markdown", response_model=MarkdownResponse, tags=["export"])
async def export_markdown(analysis: VacancyAnalysis) -> MarkdownResponse:
    """Формирует Markdown-отчёт из готового результата анализа.

    Не обращается к Ollama: используется для копирования и скачивания.
    """
    return MarkdownResponse(markdown=analysis_to_markdown(analysis))
