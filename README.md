# RAG-ассистент по техническим руководствам · FastAPI

Сервис отвечает на вопросы о бытовой технике по PDF-инструкциям: находит релевантные страницы, формирует ответ с проверенными цитатами и ссылками на источники. Для поиска по умолчанию используется **BM25 R13**, для генерации — **Qwen2.5-0.5B Instruct Q4_K_M** через локальный llama.cpp. Корпус: [corpus-v2-e7.1](https://github.com/rag-year-project/ragproj/releases/tag/corpus-v2-e7.1).

Это программный проект; чекпойнт 4 расширяет существующий RAG HTTP-интерфейсом, историей и статистикой запросов. Обучение и оценка качества модели ведутся отдельно.

## Быстрый запуск

### Docker Compose (чекпойнт 4 PRO)

Понадобятся Git, Python 3.12, uv и Docker Engine/Desktop с Compose v2 (Linux-контейнеры). Выполняйте команды в корне клонированного репозитория:

```bash
uv run --locked python scripts/configure_env.py
docker compose up --build -d
docker compose ps
```

Первая команда создаёт локальный `.env` с секретами и хешами паролей `admin` и (по желанию) `viewer`. Она не перезаписывает существующий файл. Compose запускает **API, PostgreSQL 16 и llama.cpp**; миграции и проверка корпуса происходят перед запуском FastAPI. При первом запуске скачиваются корпус и веса (~0,5 ГБ); повторный запуск использует кэш. Дождитесь статуса healthy.

Откройте **<http://127.0.0.1:8000/docs>**. Проверьте `GET /health`, затем выполните запрос `POST /forward`:

```bash
curl -X POST http://127.0.0.1:8000/forward -H "Content-Type: application/json" -d '{"question":"Как заранее отключить автоподогрев?","brand":"REDMOND","category":"мультиварка","model":"RMC-M90"}'
```

В Swagger нажмите **Authorize**, введите `admin` и выбранный пароль. Проверьте `GET /history` и `GET /stats`. Пользователь `viewer` при наличии его учётных данных может читать историю, но не удалять её.

```bash
docker compose logs -f api
docker compose down
```

Обычная остановка сохраняет историю в томе PostgreSQL. **Не используйте `docker compose down -v`, если нужны сохранённые данные.** Сервис предназначен для локального запуска, а не для публичного развёртывания.

### Локальное демо без Docker

```bash
uv run --locked python scripts/run_api_demo.py --auth
```

Демо автоматически подготавливает корпус, CPU-сборку llama.cpp, веса модели и миграции, выводит ссылку на Swagger и по умолчанию использует SQLite. Введите пароль от восьми символов для `admin`. На CPU ответ может занимать более минуты. Для полного сценария PRO с PostgreSQL и ролью viewer используется Docker Compose.

[Подробные инструкции](docs/fastapi_service.md) включают ручной запуск, настройку JWT, CLI, проверку через Swagger и диагностику.

## Архитектура

```mermaid
flowchart TD
    Client["Клиент / Swagger"] --> API["FastAPI: маршруты, Pydantic, JWT"]
    API --> RAG["RAG-сервис"]
    API --> History["История и статистика"]
    RAG --> Search["BM25 R13: поиск по корпусу"]
    Search --> Context["Сборка контекста"]
    Context --> LLM["Qwen / llama.cpp"]
    LLM --> Validation["Валидация ответа и цитат"]
    Validation --> API
    History --> ORM["SQLAlchemy ORM"]
    ORM --> DB[("PostgreSQL / SQLite")]
```

- [`api/routers`](src/yearproj/api/routers/) — HTTP-маршруты и коды ответа.
- [`api/schemas.py`](src/yearproj/api/schemas.py) — типизированные запросы и ответы Pydantic v2.
- [`api/services`](src/yearproj/api/services/) — адаптер RAG, история, статистика, авторизация.
- [`api/db`](src/yearproj/api/db/) и [`alembic`](alembic/) — ORM, сессии и миграции.
- [`pipeline`](src/yearproj/pipeline/), [`retrieval`](src/yearproj/retrieval/), [`context`](src/yearproj/context/) и [`generation`](src/yearproj/generation/) — существующие компоненты RAG.

## API

| Метод | Маршрут | Назначение | Доступ |
| --- | --- | --- | --- |
| GET | `/info` | Назначение и конфигурация сервиса | Публичный |
| GET | `/health` | Готовность корпуса, модели и БД | Публичный |
| GET | `/models` | Информация о рабочей модели | Публичный |
| GET | `/models/{model_id}` | Конфигурация по ID | Публичный |
| POST | `/forward` | Ответ RAG, цитаты и время этапов | Публичный |
| POST | `/auth/token` | JWT на 30 минут (form-urlencoded) | Учётные данные |
| GET | `/auth/me` | Проверка токена | JWT |
| GET | `/history` | История, фильтры, пагинация | JWT |
| GET | `/stats` | HTTP-вызовы, задержки и статусы RAG | Публичный |
| DELETE | `/history` | Удаление всей истории | JWT администратора |

`/docs` документирует форматы запросов, ответов и JWT. HTTP 200 означает обработанный запрос, 400 — превышение бюджета, 401/403 — отсутствие доступа, 404 — неизвестный ID модели, 422 — ошибка входных данных. Ошибки модели и БД возвращают 502/503/504.

`/stats` считает сохранённые вызовы, успешные/неуспешные HTTP-ответы, среднее время, p50/p95/p99 и отдельно распределение RAG-статусов (`answered`, `partial`, `needs_clarification`, `insufficient_evidence`, `unclassified`). Это не метрика точности. В каждом обработанном HTTP-запросе есть корреляционный заголовок `X-Request-ID`; в служебных логах — статус, время и модель, без текста вопросов и секретов.

## Проверки и чекпойнт 4 PRO

```bash
uv sync --locked
uv run --no-sync ruff check .
uv run --no-sync mypy
uv run --no-sync pytest -q
```

| Требование | Реализация |
| --- | --- |
| REST API и Swagger | Типизированные схемы и маршруты, корректные HTTP-коды |
| База данных | SQLAlchemy ORM, PostgreSQL в Compose, SQLite в демо |
| Авторизация | JWT, Argon2-хеши, роли admin/viewer, секреты в окружении |
| Слоистая архитектура | Маршруты, схемы, бизнес-логика, БД; `Depends` для сессии и авторизации |
| Миграции и настройки | Alembic, [.env.example](.env.example) |
| Docker | [Dockerfile](Dockerfile), [compose.yaml](compose.yaml), [.dockerignore](.dockerignore), непривилегированный USER |
| Инженерные проверки | [pyproject.toml](pyproject.toml), Ruff, Mypy, pytest/TestClient |
| Сценарии PRO | `GET /stats`, защищённый `DELETE /history` |
| Воспроизводимость | [uv.lock](uv.lock), закреплённый выпуск корпуса, CI |

[GitHub Actions](.github/workflows/checks.yml) содержит проверки API с SQLite и настоящей PostgreSQL, а также полноценную Docker-проверку с реальным `POST /forward`, историей, статистикой и JWT.

## Предыдущие чекпойнты и исследования

Приложение находится в [main](https://github.com/rag-year-project/ragproj/tree/main), полные данные, разметка, ноутбуки и эксперименты — в [research](https://github.com/rag-year-project/ragproj/tree/research). Их не нужно копировать в runtime-ветку.

| Материал | Где посмотреть |
| --- | --- |
| EDA корпуса и вопросов (чекпойнт 2) | [Отчёт](https://github.com/rag-year-project/ragproj/blob/research/reports/eda/reportEDA.md) · [Ноутбук](https://github.com/rag-year-project/ragproj/blob/research/reports/eda/notebooks/eda_full.ipynb) · [Данные](https://github.com/rag-year-project/ragproj/tree/research/data/eda) |
| Подготовка корпуса и разметки | [Отчёт по корпусу](https://github.com/rag-year-project/ragproj/blob/research/reports/corpus_final.md) · [Инструкции](https://github.com/rag-year-project/ragproj/blob/research/docs/corpus_final.md) |
| Чекпойнт 3 | [Итоговый отчёт](https://github.com/rag-year-project/ragproj/blob/research/reports/checkpoint_3/README.md) · [Ноутбуки](https://github.com/rag-year-project/ragproj/tree/research/notebooks) · [Архив v0.3.0](https://github.com/rag-year-project/ragproj/tree/v0.3.0) |
| Дополнительная оценка качества RAG | [Промежуточный отчёт CP4](https://github.com/rag-year-project/ragproj/blob/codex/cp4-evaluation/reports/checkpoint_4/README.md) · [Офлайн-эксперименты](https://github.com/rag-year-project/ragproj/blob/experiments/cp4-offline-diagnostics/reports/checkpoint_4/offline_experiments/offline_experiments.md) |
| Выпуск данных | [GitHub Releases](https://github.com/rag-year-project/ragproj/releases/tag/corpus-v2-e7.1) |

Материалы оценки качества в исследовательских ветках описывают собственные экспериментальные конфигурации. Их результаты не заменяют проверки текущего HTTP-сервиса.

Для терминальной работы и изменения корпуса см. [руководство](docs/fastapi_service.md) и [README исследовательской ветки](https://github.com/rag-year-project/ragproj/blob/research/README.md).
