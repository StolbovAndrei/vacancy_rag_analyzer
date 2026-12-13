# Stolbov RAG System

Локальный веб-сервис для интеллектуального анализа вакансий с помощью локальной языковой модели через Ollama. Приложение работает на вашем компьютере: вакансии и результаты анализа не отправляются во внешние сервисы.

**Текущий статус:** версия 1.0.0 — полноценный AI-анализ вакансий локальной моделью `qwen3:4b`. Поддерживаются TXT, PDF, DOCX и ручной ввод; результат — семь структурированных блоков, копирование и экспорт в Markdown.

## Возможности

- Загрузка TXT, PDF, DOCX или вставка текста вакансии.
- Извлечение текста в памяти (без сохранения файлов), UTF-8/BOM/UTF-16/Windows-1251 для TXT.
- Проверка доступности Ollama и наличия модели в шапке приложения.
- Структурированный анализ через `/api/chat` с JSON-схемой из Pydantic.
- Семь блоков результата: общая информация, обязанности, обязательные и желательные требования, стек, ключевые слова, справочник технологий.
- Безопасный рендеринг без `innerHTML`, копирование ключевых слов и всего анализа, экспорт в Markdown.
- Один AI-анализ одновременно: повторный запрос получает понятное сообщение `429`, Ollama не перегружается.
- Ссылки на официальную документацию — только из проверенного файла `app/technology_links.json`.

## Стек

- Python 3.10.11
- FastAPI, Uvicorn
- Pydantic 2
- HTTPX (запросы к Ollama), python-dotenv
- python-multipart, pypdf, python-docx
- Ollama + модель `qwen3:4b`
- HTML5, CSS3, Vanilla JavaScript

Ollama SDK, LangChain, LlamaIndex, облачные AI API и базы данных не используются.

## Ollama

Для macOS Apple Silicon установите Ollama одним из способов:

```bash
# вариант 1: приложение с сайта
# скачайте Ollama для macOS с https://ollama.com/download

# вариант 2: Homebrew
brew install ollama
```

Проверка установки:

```bash
ollama --version
```

Приложение не скачивает модели автоматически. Подготовьте Ollama один раз:

```bash
ollama --version
ollama serve            # обычно уже запущен вместе с приложением Ollama
ollama pull qwen3:4b    # если модели ещё нет
ollama list             # проверка: в списке должна быть qwen3:4b
```

Проверка HTTP API:

```bash
curl http://127.0.0.1:11434/api/tags
```

Приложение использует `POST http://127.0.0.1:11434/api/chat` с `stream: false`, `format` (JSON Schema), `temperature: 0.1` и `num_ctx: 8192`.

## Структура проекта

```
vacancy_rag_analyzer/
├── app/
│   ├── __init__.py
│   ├── main.py                # FastAPI: страницы, /api/health, /api/extract, /api/analyze
│   ├── config.py              # настройки из .env
│   ├── schemas.py             # Pydantic-модели анализа и API
│   ├── file_parser.py         # извлечение текста из TXT/PDF/DOCX
│   ├── analyzer.py            # Ollama, системный промпт, JSON Schema, валидация
│   ├── markdown_export.py     # Markdown-отчёт из результата анализа
│   ├── technology_links.json  # проверенные ссылки на официальную документацию
│   └── static/
│       ├── index.html
│       ├── favicon.svg
│       ├── css/style.css
│       └── js/app.js
├── tests/
│   ├── conftest.py
│   ├── test_file_parser.py
│   ├── test_api_extract.py
│   ├── test_analyzer.py
│   ├── test_api_analyze.py
│   └── test_markdown_export.py
├── .env
├── .env.example
├── .gitignore
├── requirements.txt
├── run.py
└── README.md
```

## Требования

- macOS на Apple Silicon (M1–M5; рекомендуется 16 GB объединённой памяти)
- Python 3.10.11
- Ollama с моделью `qwen3:4b`

Проверьте Python:

```bash
python3 --version
```

Должно быть `Python 3.10.11`. Если версия другая, установите Python 3.10.11 с [python.org](https://www.python.org/downloads/release/python-31011/) и проверьте `python3.10 --version`.

## Установка

```bash
cd путь/к/vacancy_rag_analyzer
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Настройка

```bash
cp .env.example .env
```

| Переменная | По умолчанию | Назначение |
|---|---|---|
| `APP_HOST` | `127.0.0.1` | Адрес сервера (только loopback) |
| `APP_PORT` | `8000` | Порт сервера |
| `OLLAMA_BASE_URL` | `http://127.0.0.1:11434` | Адрес Ollama |
| `OLLAMA_MODEL` | `qwen3:4b` | Модель |
| `OLLAMA_TIMEOUT` | `300` | Таймаут запроса к модели, секунды |
| `OLLAMA_NUM_CTX` | `8192` | Контекстное окно модели |
| `OLLAMA_TEMPERATURE` | `0.1` | Температура генерации |
| `OLLAMA_MAX_INPUT_CHARS` | `12000` | Безопасный лимит символов вакансии для анализа |
| `MAX_UPLOAD_SIZE` | `10485760` | Максимальный размер файла, байты (10 МБ) |
| `MAX_TEXT_LENGTH` | `50000` | Максимальная длина извлечённого текста, символов |

Эффективный лимит текста для анализа — `min(MAX_TEXT_LENGTH, OLLAMA_MAX_INPUT_CHARS)`. Значение 12 000 подобрано так, чтобы вакансия, системный промпт и JSON-ответ помещались в контекст 8192 токенов. Текст не обрезается незаметно: при превышении возвращается ошибка с понятным сообщением.

## Запуск

```bash
python run.py
```

Альтернатива:

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Откройте <http://127.0.0.1:8000/>.

## Использование

1. Убедитесь, что Ollama запущена, а индикатор в шапке показывает «Ollama подключена».
2. Выберите файл (TXT, PDF, DOCX) или вкладку «Вставить текст».
3. Нажмите «Анализировать вакансию». Кнопка блокируется, показывается состояние «Нейросеть анализирует вакансию…».
4. После ответа отображаются семь блоков, доступны «Скопировать анализ», «Скачать Markdown» и копирование ключевых слов.

Анализ на MacBook Air M5 (16 GB) занимает около 60–70 секунд на одну вакансию. Одновременно выполняется только один AI-анализ: второй запрос получает `429` с понятным сообщением. FastAPI при этом остаётся отзывчивым — health и статика отвечают во время анализа.

## API

### `GET /api/health`

Проверяет FastAPI, доступность Ollama и наличие модели.

```json
{
  "status": "ok",
  "name": "Stolbov RAG System",
  "version": "1.0.0",
  "ollama": {
    "status": "online",
    "model": "qwen3:4b",
    "base_url": "http://127.0.0.1:11434",
    "message": null
  }
}
```

`ollama.status`:

- `online` — сервер доступен, модель установлена;
- `offline` — Ollama не отвечает (в `message` — что сделать);
- `model_missing` — нужно выполнить `ollama pull qwen3:4b`.

### `POST /api/analyze`

Принимает:

- `multipart/form-data` с файлом в поле `file`;
- `multipart/form-data` с текстом в поле `text`;
- JSON `{"text": "..."}`.

Ответ — структура из семи блоков:

```json
{
  "general_info": {
    "position": "Python Backend Developer",
    "summary": "Краткое описание роли.",
    "salary_min": null,
    "salary_max": null,
    "salary_currency": null,
    "salary_period": null,
    "experience": "от 3 лет",
    "employment_type": "полная",
    "contract_type": "ТК РФ",
    "schedule": "5/2",
    "working_hours": null,
    "work_format": "удалённо",
    "seniority": null
  },
  "responsibilities": [{"title": "Разработка API", "description": "..."}],
  "required_requirements": ["Python 3.10+"],
  "preferred_requirements": ["Docker"],
  "technology_stack": [
    {
      "name": "Python",
      "category": "Programming Languages",
      "requirement_type": "required",
      "description": "Основной язык разработки."
    }
  ],
  "resume_keywords": {
    "technologies": [{"keyword": "Python", "requirement_type": "required"}],
    "professional_skills": [],
    "architecture": [],
    "tools_and_practices": [],
    "domain_knowledge": []
  },
  "technology_guide": [
    {
      "name": "Python",
      "short_definition": "Высокоуровневый язык программирования.",
      "what_to_learn": ["asyncio"],
      "interview_topics": ["GIL"],
      "documentation_url": "https://docs.python.org/3/"
    }
  ]
}
```

Если данных нет, используются `null` и пустые списки — зарплата и условия не выдумываются. `documentation_url` подставляется приложением из `technology_links.json`; для неизвестных технологий — `null`.

Примеры запросов:

```bash
curl -F "file=@/path/to/vacancy.pdf" http://127.0.0.1:8000/api/analyze
curl -F "text=Python Backend Developer, FastAPI" http://127.0.0.1:8000/api/analyze
curl -H "Content-Type: application/json" \
     -d '{"text": "Python Backend Developer"}' \
     http://127.0.0.1:8000/api/analyze
```

Коды ошибок (тело — `{"detail": "понятное сообщение"}`):

| Код | Причина |
|---|---|
| `400` | Не передан файл/текст, пустой текст, некорректное тело |
| `413` | Файл больше 10 МБ или текст длиннее лимита анализа |
| `415` | Неподдерживаемое расширение или MIME-тип |
| `422` | Повреждённый/пустой документ, скан без текстового слоя |
| `429` | Уже выполняется другой AI-анализ |
| `502` | Модель вернула некорректный JSON или ответ не прошёл валидацию |
| `503` | Ollama недоступна или модель не установлена |
| `504` | Истёк `OLLAMA_TIMEOUT` |

При невалидном ответе модели выполняется ровно одна повторная попытка с указанием ошибки формата. Трассировки пользователю не возвращаются.

### `POST /api/export/markdown`

Формирует Markdown по готовому результату анализа (без обращения к Ollama). Принимает JSON семи блоков, возвращает:

```json
{
  "markdown": "# Анализ вакансии\n\n## 1. Общая информация о вакансии...",
  "filename": "vacancy-analysis.md"
}
```

Используется кнопками «Скопировать анализ» и «Скачать Markdown».

### `POST /api/extract`

Извлекает текст без AI-анализа (используется для отладки и тестов). Форматы входа те же; ответ:

```json
{
  "success": true,
  "filename": "vacancy.pdf",
  "source_type": "pdf",
  "text": "Извлечённый текст...",
  "character_count": 12000
}
```

## Тесты

```bash
.venv/bin/python -m pytest -q
```

76 тестов: извлечение TXT/PDF/DOCX, ошибки файлов и кодировок, проверка Ollama, промпт и JSON Schema, повторная попытка, таймаут, отсутствие модели, параллельный анализ (`429`), ссылки на документацию, формирование Markdown, API-сценарии с замоканной Ollama. Реальная модель в тестах не вызывается.

## Ограничения

- Нет OCR: PDF-сканы не распознаются.
- Нет базы знаний, embeddings, RAG, истории вакансий, SQLite и авторизации.
- Анализируется одна вакансия за запрос; текст длиннее лимита отклоняется, а не обрезается.
- Одновременно выполняется один анализ; параллельный запрос получает `429`.
- Качество извлечения полей зависит от модели `qwen3:4b`: при неоднозначном тексте она может оставить поле пустым (`null`), а желательные технологии иногда остаются только в блоке 4, не попадая в стек. Это осознанно безопаснее, чем выдумывать данные.
- Ключевые слова — рекомендации по терминологии из требований, без обещаний прохождения ATS.

## Остановка сервера

`Ctrl+C`, затем при необходимости `deactivate`.

## Устранение неполадок

- **Индикатор «Ollama недоступна»** — запустите приложение Ollama или `ollama serve`; проверьте `curl http://127.0.0.1:11434/api/tags`.
- **Индикатор «Модель не установлена»** — выполните `ollama pull qwen3:4b`.
- **504 / модель долго не отвечает** — увеличьте `OLLAMA_TIMEOUT` или сократите текст вакансии.
- **413 «Текст слишком длинный для анализа»** — сократите вакансию. Менять `OLLAMA_MAX_INPUT_CHARS` можно только с учётом `OLLAMA_NUM_CTX`.
- **502 «некорректный структурированный ответ»** — повторите анализ; при повторении сократите текст.
- **«В PDF не найден текстовый слой»** — документ является сканом; OCR не поддерживается.
- **Порт 8000 занят** — измените `APP_PORT` или остановите процесс: `lsof -i :8000`.
