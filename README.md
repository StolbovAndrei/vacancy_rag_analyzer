# Stolbov RAG System

Локальный веб-сервис для интеллектуального анализа вакансий с помощью локальной языковой модели через Ollama. Приложение работает на вашем компьютере: вакансии и результаты анализа не отправляются во внешние сервисы.

**Текущий статус:** версия 1.0.0 — AI-анализ вакансий `qwen3:4b` с RAG-справочником по локальной базе знаний (`embeddinggemma:300m`). Блоки 1–6 формируются только из текста вакансии; RAG используется для блока 7.

## Возможности

- Загрузка TXT, PDF, DOCX или вставка текста вакансии.
- Извлечение текста в памяти (без сохранения файлов), UTF-8/BOM/UTF-16/Windows-1251 для TXT.
- Проверка доступности Ollama и наличия модели в шапке приложения.
- Структурированный анализ через `/api/chat` с JSON-схемой из Pydantic.
- Семь блоков результата: общая информация, обязанности, обязательные и желательные требования, стек, ключевые слова, справочник технологий.
- Безопасный рендеринг без `innerHTML`, копирование ключевых слов и всего анализа, экспорт в Markdown.
- Один AI-анализ одновременно: повторный запрос получает понятное сообщение `429`, Ollama не перегружается.
- Ссылки на официальную документацию — только из проверенного файла `app/technology_links.json`.
- Локальная база знаний из 16 Markdown-документов с YAML-метаданными и JSON-индексом embeddings.
- Chunking по разделам, embeddings через Ollama `/api/embed`, атомарная переиндексация.
- Семантический поиск `retrieve()` / `retrieve_multi()` с cosine similarity, порогом релевантности и кешем индекса.
- RAG в анализе вакансий: справочник блока 7 дополняется найденными материалами с реальными источниками и score.
- Индикатор готовности RAG в шапке и состояние индекса/embedding-модели в `/api/health`.

## Стек

- Python 3.10.11
- FastAPI, Uvicorn
- Pydantic 2
- HTTPX (запросы к Ollama), python-dotenv
- python-multipart, pypdf, python-docx
- PyYAML (метаданные базы знаний)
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
ollama pull embeddinggemma:300m  # для переиндексации базы знаний
ollama list             # проверка: модели должны быть в списке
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
│   ├── knowledge_manager.py   # чтение и валидация базы знаний
│   ├── chunker.py             # разбиение документов на чанки
│   ├── embeddings.py          # embeddings через Ollama /api/embed
│   ├── index_builder.py       # сборка и атомарная запись индекса
│   ├── retriever.py           # семантический поиск по индексу
│   ├── rag_pipeline.py        # RAG-оркестрация анализа и справочника
│   ├── technology_links.json  # проверенные ссылки на официальную документацию
│   └── static/
│       ├── index.html
│       ├── favicon.svg
│       ├── css/style.css
│       └── js/app.js
├── knowledge/
│   ├── programming/           # python.md
│   ├── backend/               # fastapi.md, rest_api.md
│   ├── databases/             # sql.md, postgresql.md, redis.md
│   ├── devops/                # docker.md, kubernetes.md, git.md, ci_cd.md
│   ├── infrastructure/        # http.md, apache_kafka.md
│   └── ai/                    # mcp.md, llm.md, rag.md, embeddings.md
├── storage/                   # сгенерированный индекс embeddings (index.json)
├── scripts/
│   └── rebuild_index.py       # пересборка индекса базы знаний
├── tests/
│   ├── conftest.py
│   ├── test_file_parser.py
│   ├── test_api_extract.py
│   ├── test_analyzer.py
│   ├── test_api_analyze.py
│   ├── test_markdown_export.py
│   ├── test_knowledge_manager.py
│   ├── test_chunker.py
│   ├── test_embeddings.py
│   ├── test_index_builder.py
│   ├── test_retriever.py
│   ├── test_rag_pipeline.py
│   ├── test_rag_health.py
│   ├── test_rebuild_index.py
│   └── test_knowledge_base_content.py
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
| `EMBEDDING_MODEL` | `embeddinggemma:300m` | Модель embeddings |
| `EMBEDDING_TIMEOUT` | `180` | Таймаут запроса embeddings, секунды |
| `EMBEDDING_BATCH_SIZE` | `16` | Количество фрагментов в одном запросе к Ollama |
| `CHUNK_SIZE` | `2500` | Целевой размер чанка, символов |
| `CHUNK_OVERLAP` | `300` | Перекрытие соседних чанков, символов |
| `KNOWLEDGE_DIR` | `knowledge` | Каталог Markdown-базы знаний |
| `VECTOR_INDEX_PATH` | `storage/index.json` | Путь к JSON-индексу embeddings |
| `RETRIEVAL_TOP_K` | `5` | Размер выдачи по умолчанию для интеграции retrieval (функции принимают `top_k`) |
| `RETRIEVAL_MIN_SCORE` | `0.25` | Минимальный порог cosine similarity; более низкие результаты отбрасываются |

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

## База знаний

### Назначение

`knowledge/` — локальная образовательная база знаний в обычных Markdown-файлах. Она подготовлена для будущего retrieval-компонента и RAG: документы читаются, проверяются, разбиваются на чанки и индексируются локально, без внешних баз данных. На этом этапе **embeddings и локальный индекс реализованы, retrieval к анализу вакансий ещё не подключён**.

В поставке **16 документов**: Python, FastAPI, REST API, HTTP, SQL, PostgreSQL, Docker, Kubernetes, Git, CI/CD, Redis, Apache Kafka, MCP, LLM, RAG, Embeddings.

### Chunking и embeddings

- Документ делится по Markdown-заголовкам; название раздела сохраняется в поле `section`.
- Длинные разделы делятся по предложениям и строкам; короткие не дробятся.
- Размер и перекрытие задаются через `CHUNK_SIZE` и `CHUNK_OVERLAP`.
- Embeddings генерируются локальной моделью `embeddinggemma:300m` через `POST /api/embed` пакетами по `EMBEDDING_BATCH_SIZE`.
- Запросы используют `truncate: false`: при слишком длинном фрагменте Ollama вернёт ошибку, а не молча обрежет текст.
- После последнего пакета передаётся `keep_alive: 0`, чтобы выгрузить embedding-модель из памяти.
- Размерность вектора определяется по ответу модели (для текущей — 768) и записывается в индекс.

Переиндексация защищена lock-файлом от параллельного запуска. Не запускайте её одновременно с AI-анализом вакансии: обе операции используют локальную Ollama и память.

### Структура категорий

| Категория | Документы |
|---|---|
| `programming` | Python |
| `backend` | FastAPI, REST API |
| `databases` | SQL, PostgreSQL, Redis |
| `devops` | Docker, Kubernetes, Git, CI/CD |
| `infrastructure` | HTTP, Apache Kafka |
| `ai` | MCP, LLM, RAG, Embeddings |

### Формат документа

Каждый файл начинается с YAML front matter и содержит восемь обязательных разделов:

```markdown
---
title: FastAPI
technology: FastAPI
category: backend
documentation_url: https://fastapi.tiangolo.com/
language: ru
---

# FastAPI

## Назначение
## Основные концепции
## Как работает
## Где применяется
## Что важно знать разработчику
## Вопросы на собеседовании
## Практические примеры
## Официальная документация
```

Требования к метаданным: непустые `title`, `technology`, `category`, `documentation_url`, `language`; категория — одна из шести; URL — `http(s)`; язык — код вида `ru`. Ссылка должна вести на официальную документацию проекта или разработчика технологии.

### Как добавить новую технологию

1. Выберите существующую категорию в `knowledge/` или добавьте новую папку только вместе с новой категорией в `app/knowledge_manager.py`.
2. Создайте отдельный файл, например `knowledge/backend/grpc.md`.
3. Заполните front matter и все восемь разделов.
4. Укажите официальную документацию; не придумывайте URL и не копируйте целые страницы.
5. Убедитесь, что embedding-модель установлена:

```bash
ollama pull embeddinggemma:300m
```

6. Запустите проверку и пересборку индекса:

```bash
.venv/bin/python scripts/rebuild_index.py
```

Скрипт проверяет кодировку UTF-8, front matter, обязательные поля, категории, URL, пустые документы и дубликаты. Затем он разбивает документы на чанки, получает embeddings пакетами, проверяет количество векторов, их числовые значения и одинаковую размерность. Индекс записывается атомарно: при фатальной ошибке (Ollama недоступна, модель отсутствует, таймаут, ошибка целостности) предыдущий `storage/index.json` не повреждается.

Отчёт содержит: найдено документов, пропущено документов, создано chunks, создано embeddings, размерность вектора, модель и время выполнения.

Коды завершения:

- `0` — все документы корректны, индекс обновлён;
- `1` — индекс собран, но часть документов пропущена (причины выводятся в stderr);
- `2` — фатальная ошибка, предыдущий индекс не изменён.

Пути можно переопределить:

```bash
.venv/bin/python scripts/rebuild_index.py \
  --knowledge-dir knowledge \
  --output storage/index.json
```

`storage/index.json` — генерируемый артефакт, он исключён из Git. Структура индекса:

```json
{
  "schema_version": 2,
  "generated_at": "2026-12-13T20:00:00+00:00",
  "embedding_model": "embeddinggemma:300m",
  "embedding_dimension": 768,
  "chunk_size": 2500,
  "chunk_overlap": 300,
  "knowledge_dir": "knowledge",
  "document_count": 16,
  "chunk_count": 128,
  "chunks": [
    {
      "id": "backend/fastapi#chunk-001",
      "document_id": "backend/fastapi",
      "title": "FastAPI",
      "category": "backend",
      "section": "Назначение",
      "documentation_url": "https://fastapi.tiangolo.com/",
      "text": "## Назначение\n\nFastAPI — ...",
      "embedding": [0.012, -0.034, 0.056]
    }
  ],
  "skipped": []
}
```

Проверка состава и формата поставляемой базы знаний:

```bash
.venv/bin/python -m pytest -q tests/test_knowledge_base_content.py
```

## Семантический поиск (retrieval)

`app/retriever.py` выполняет локальный поиск по `storage/index.json` без векторных баз данных. Функции доступны из Python, а RAG-конвейер использует их для блока 7 анализа вакансии.

```python
import asyncio
from app.retriever import retrieve, retrieve_multi

results = asyncio.run(retrieve("Что такое асинхронная обработка в Python?", top_k=3))
for item in results:
    print(round(item.similarity_score, 4), item.title, item.section)
```

Каждый результат содержит `title`, `document_id`, `category`, `section`, `text`, `documentation_url`, `similarity_score`. Score хранится без округления; округляйте только при выводе.

- Cosine similarity реализован на стандартном Python (`app/retriever.py`), без NumPy.
- Нулевые векторы дают score `0.0`; разная размерность и нечисловые значения отклоняются.
- Индекс проверяется на версию формата, `embedding_model`, размерность, наличие текстов и векторов. При несовместимости возвращается понятная ошибка с командой `python scripts/rebuild_index.py`.
- Индекс загружается в память один раз и перечитывается при изменении файла (mtime/размер). Отсутствие индекса не ломает главную страницу: health возвращает `rag.status=index_missing`, а анализ работает без RAG.
- `RETRIEVAL_MIN_SCORE` задаёт порог; результаты ниже порога не добавляются, `top_k` не заполняется искусственно.
- `category` ограничивает поиск одной категорией (`backend`, `databases` и т. д.).

Поиск по нескольким темам:

```python
results = asyncio.run(retrieve_multi(
    ["FastAPI", "PostgreSQL", "Docker"],
    top_k=6,
))
```

`retrieve_multi` объединяет выдачи по темам по кругу (round-robin), исключает дубликаты и по умолчанию оставляет не более двух фрагментов от одного документа — результаты не сводятся к одной технологии.

Проверка на текущем индексе (16 документов, 128 чанков): первый запрос занимает около 0,7 с с загрузкой embedding-модели, последующие — около 0,02 с; после поиска модель остаётся в памяти на 5 минут.

## RAG в анализе вакансий

Последовательность обработки в `app/rag_pipeline.py`:

1. Qwen3 выполняет базовый анализ вакансии: блоки 1–6 и черновой справочник. Блоки 1–6 не используют базу знаний.
2. Из блока 5 берутся уникальные технологии (версии вроде «Python 3.10+» и «Python» объединяются), дополнительно проверяются блоки 3–4 и обязанности по названиям документов индекса.
3. Для каждой технологии выполняется `retrieve(top_k=5)`. Оставляются фрагменты профильного документа, ссылочные разделы «Официальная документация» исключаются; общий контекст ограничен 16 чанками и 8000 символами.
4. Перед генерацией справочника вызывается выгрузка EmbeddingGemma (`keep_alive: 0`), затем Qwen3 формирует расширенный справочник по найденным фрагментам.
5. `sources` заполняются реальными `document_title`, `section` и `similarity_score`; `documentation_url` берётся из метаданных найденного документа или `technology_links.json`. Для технологии без материалов создаётся явная заглушка «В локальной базе знаний пока нет подходящих материалов».

Ограничения и поведение при сбоях:

- База знаний не влияет на факты блоков 1–6: зарплату, опыт, требования и условия определяет только текст вакансии.
- Если индекс отсутствует, несовместим, EmbeddingGemma недоступна, релевантных фрагментов нет или Qwen3 не смог сформировать справочник, возвращается базовый анализ. Frontend показывает предупреждение «справочник сформирован без материалов» или «частично».
- Модели работают последовательно: Qwen3 выгружается перед retrieval, EmbeddingGemma — перед генерацией справочника. Одновременно выполняется один AI-анализ (`429` для второго запроса).
- В шапке отображается состояние «RAG готов / Индекс отсутствует / Требуется переиндексация / Embedding-модель недоступна».
- На MacBook Air M5 (16 GB) реальный анализ с RAG занял около 95–142 секунд в зависимости от длины вакансии и прогрева модели. Точное время зависит от загрузки Qwen3 и объёма справочника.

## API

### `GET /api/health`

Проверяет FastAPI, Ollama, модель Qwen3, индекс базы знаний и embedding-модель.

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
  },
  "rag": {
    "status": "ready",
    "message": null,
    "index_path": "storage/index.json",
    "document_count": 16,
    "chunk_count": 128,
    "embedding_model": "embeddinggemma:300m"
  }
}
```

`ollama.status`:

- `online` — сервер доступен, модель установлена;
- `offline` — Ollama не отвечает (в `message` — что сделать);
- `model_missing` — нужно выполнить `ollama pull qwen3:4b`.

`rag.status`:

- `ready` — индекс совместим, embedding-модель установлена;
- `index_missing` — индекс не найден;
- `index_incompatible` — индекс повреждён/устарел, требуется переиндексация;
- `embedding_model_missing` — embedding-модель недоступна.

Проверка использует `/api/tags` и локальный индекс; embedding-запросы при открытии страницы не выполняются. Новое поле `rag` добавлено без изменения существующих полей API.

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
      "requirement_type": "required",
      "short_definition": "Высокоуровневый язык программирования.",
      "what_to_learn": ["asyncio"],
      "interview_topics": ["GIL"],
      "documentation_url": "https://docs.python.org/3/",
      "sources": [
        {
          "document_title": "Python",
          "section": "Назначение",
          "similarity_score": 0.9123
        }
      ]
    }
  ]
}
```

Блоки 1–6 формируются только из текста вакансии. Блок 7 дополняется материалами локальной базы знаний; `sources` содержит реальные фрагменты с cosine similarity, а `documentation_url` берётся из метаданных найденного документа или `technology_links.json`. Если материалов нет, поле `sources` пустое, а интерфейс показывает соответствующее сообщение.

Если данных нет, используются `null` и пустые списки — зарплата и условия не выдумываются.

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

200 тестов: извлечение TXT/PDF/DOCX, ошибки файлов и кодировок, проверка Ollama, промпт и JSON Schema, повторная попытка, таймаут, отсутствие модели, параллельный анализ (`429`), ссылки на документацию, формирование Markdown, API-сценарии, чтение и валидация базы знаний, chunking и перекрытие, генерация embeddings, сборка и атомарная запись индекса, переиндексация, cosine similarity, порог, top_k, кеш индекса, мультитемы, RAG-оркестрация, fallback без RAG, источники, health-состояния RAG и состав 16 документов. Реальная модель в unit-тестах не вызывается.

## Ограничения

- Нет OCR: PDF-сканы не распознаются.
- RAG подключён только к блоку 7; блоки 1–6 всегда формируются только по тексту вакансии. Векторной БД, reranker и чата нет.
- Качество справочника зависит от `qwen3:4b` и текущего состава базы знаний; при отсутствии материалов показывается явная заглушка, а не выдуманные сведения.
- Нет истории вакансий, SQLite и авторизации.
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
