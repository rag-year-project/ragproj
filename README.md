# Помощник по техническим руководствам

Приложение находит страницы инструкций к бытовой технике и отвечает со ссылками на PDF. Для поиска по умолчанию используется BM25 R13. Доступны также TF-IDF и E5.

| Где работать | Содержание |
| --- | --- |
| [main](https://github.com/rag-year-project/ragproj/tree/main) | Приложение, терминальный интерфейс, тесты |
| [checkpoint-4-final](https://github.com/rag-year-project/ragproj/tree/checkpoint-4-final) | FastAPI-сервис: итоговая версия чекпойнта 4 (PRO + BASE) |
| [research](https://github.com/rag-year-project/ragproj/tree/research) | Подготовка корпуса, эксперименты, все ноутбуки, бенчмарки и отчёты |
| [GitHub Releases](https://github.com/rag-year-project/ragproj/releases/tag/corpus-v2-e7.1) | Подготовленный корпус v2, снимок E7, индекс E5 и контрольные суммы |

**Чекпойнт 4 — PRO + BASE.** Это общий результат команды по программному треку: мы добавили к существующему RAG веб-сервис на FastAPI. Теперь можно задать вопрос об устройстве через API, получить ответ со ссылками на инструкцию, посмотреть историю запросов и статистику работы сервиса. В одной реализации учтены требования обеих групп курса «Инструменты разработки» (PRO и BASE).

[Запуск через Docker Compose](#запуск-всего-сервиса-в-docker) · [Swagger и локальное демо](#попробовать-сервис-в-браузере) · [Общие требования](#общие-требования-и-программный-трек) · [BASE](#дополнительные-требования-base) · [PRO](#дополнительные-требования-pro) · [Материалы прошлых чекпойнтов](#материалы-предыдущих-чекпойнтов-и-дополнительные-исследования).

## Запуск

В корне проекта с Python 3.12 и `uv` выполните

```bash
uv sync --locked
uv run --no-sync yearproj --prepare
```

Команда загрузит около 17 МиБ в пользовательский кеш и проверит SHA-256 архива и каждого файла. Её можно пропустить, тогда корпус загрузится при первом вопросе. Для повторного запуска доступ к GitHub не нужен.

Для генерации ответов запустите [llama.cpp с локальной моделью GGUF](docs/run_text_rag_mvp.md). По умолчанию приложение обращается к `127.0.0.1:18081`. Веса модели в архив не входят.

```bash
uv run --no-sync yearproj --interactive
```

Пример одного запроса

```bash
uv run --no-sync yearproj --brand REDMOND --category мультиварка --model RMC-M90 --question "Как заранее отключить автоподогрев?"
```

## Запуск всего сервиса в Docker

Потребуются Docker Engine/Desktop с Docker Compose v2, Git, Python 3.12 и uv
(для первоначальной генерации паролей). Linux-контейнеры. После клонирования
репозитория и перехода в его корень выполните:

```bash
uv run --locked python scripts/configure_env.py
docker compose up --build -d
docker compose ps
```

Первая команда создаёт `.env` с случайными секретами и Argon2-хешами
введённых паролей. Она не перезаписывает существующий файл. Если у вас уже
есть `.env`, дополните его значениями из `.env.example`, включая
`POSTGRES_PASSWORD`; не публикуйте эти значения. Если нужен пользователь
без права удаления истории, задайте пароль viewer при настройке.

Compose запускает три контейнера: PostgreSQL 16, API и CPU llama.cpp с
Qwen2.5-0.5B Q4_K_M. Миграции и проверка корпуса выполняются перед запуском
FastAPI, Dockerfile запускает приложение от пользователя `rag` (UID 10001).
Корпус и веса (около 0,5 ГБ при первой загрузке) проверяются по SHA-256 и
кэшируются в томах. Клиент разрешает внутреннее имя `llama` только при явной настройке
`YEARPROJ_ALLOW_DOCKER_LLAMA=1`; произвольные внешние серверы не разрешены.
База доступна только внутри сети Compose, Swagger —
только через loopback хоста.

Дождитесь статуса healthy у сервисов. Откройте **<http://127.0.0.1:8000/docs>**
и выполните `GET /health`, затем `POST /forward` с примером ниже.
В Swagger **Authorize** используйте `admin` и пароль, заданный при настройке.
Для проверки 403 войдите как viewer (если настроен).

```bash
curl http://127.0.0.1:8000/info
curl http://127.0.0.1:8000/health
curl -X POST http://127.0.0.1:8000/forward -H "Content-Type: application/json" -d '{"question":"Как заранее отключить автоподогрев?","brand":"REDMOND","category":"мультиварка","model":"RMC-M90"}'
curl http://127.0.0.1:8000/stats
```

На Windows PowerShell используйте Swagger или `curl.exe` с правилами
кавычек PowerShell. Первый ответ CPU может занимать более минуты.

Диагностика: `docker compose logs -f api llama`, проверка Compose:
`docker compose config --quiet`. Остановка: `docker compose down`.
Тома сохраняют данные после остановки. Команда `docker compose down -v`
**необратимо удаляет локальную историю и кэш** — используйте её только
при осознанном сбросе.

Docker-конфигурация адаптирует наработки команды из [PR №26](https://github.com/rag-year-project/ragproj/pull/26)
для запуска HTTP API, отдельного генератора и PostgreSQL.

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

## HTTP API (чекпойнт 4)

### Попробовать сервис в браузере

В корне проекта с Python 3.12 и `uv` выполните:

```bash
uv run --locked python scripts/run_api_demo.py --auth
```

Демозапуск сам проверит и загрузит корпус, официальную CPU-сборку llama.cpp
b13098 и веса Qwen2.5-0.5B Q4_K_M с закреплёнными SHA-256 (около 0,5 ГБ
при первом запуске). Они сохраняются в пользовательском кеше, не в Git.
Поддерживаются Linux/WSL, Windows и macOS на x64/arm64; CPU-бинарнику могут
потребоваться системные библиотеки. На Linux/WSL может потребоваться `libgomp1`.
Откройте **<http://127.0.0.1:8000/docs>** после сообщения о запуске.
Остановить оба процесса можно Ctrl+C.

Флаг `--auth` запрашивает пароль для локального пользователя `admin`, создаёт
случайный JWT-секрет в памяти и хеширует пароль. Без флага публичные маршруты
работают как обычно; авторизация требует отдельной настройки среды.

1. В Swagger раскройте **GET /info**, нажмите **Try it out → Execute**.
2. Выполните **GET /health**: код 200 означает, что индекс, генератор и база данных готовы.
   При первом запросе индекс может строиться несколько секунд.
3. В **POST /forward** нажмите **Try it out**. Подставьте JSON и выполните:

   ```json
   {
     "question": "Как заранее отключить автоподогрев?",
     "brand": "REDMOND",
     "category": "мультиварка",
     "model": "RMC-M90"
   }
   ```

   Ответ формирует реальный RAG, поэтому текст и задержка зависят от модели.
   Возможные статусы: `answered`, `partial`, `needs_clarification`,
   `insufficient_evidence`. Цитаты содержат MAN-ID, физическую страницу и URL PDF.
   На CPU запрос может занять больше минуты.
4. Удалите поле `question` или передайте пустую строку — получите 422.
5. Без авторизации вызовите **GET /auth/me** — получите 401. Нажмите
   **Authorize**, укажите `admin` и пароль, заданный при запуске с `--auth`.
   Повторный вызов `/auth/me` вернёт имя пользователя.
6. Вызовите **GET /history**: увидите сохранённые запросы и ответы, в том числе
   цитаты и время. Параметры `limit`, `offset`, `brand`, `status_code` задают
   пагинацию и фильтры. **GET /stats** покажет число вызовов, p50/p95/p99 и распределение статусов RAG.
7. **DELETE /history** без токена даст 401, с токеном администратора удалит
   **всю** историю (и сбросит статистику). Не удаляйте нужные данные.

### Ручной запуск

Если llama.cpp уже установлен и запущен по [инструкции](docs/run_text_rag_mvp.md),
в отдельном терминале выполните:

```bash
uv sync --locked
uv run --no-sync yearproj --prepare
uv run --no-sync alembic upgrade head
uv run --no-sync uvicorn yearproj.api.main:app --host 127.0.0.1 --port 8000
```

Переменные `YEARPROJ_LLAMA_URL` и `YEARPROJ_GENERATOR_MODEL` задают адрес
локального генератора и его псевдоним. Для JWT создайте локальный `.env`
на основе [шаблона](.env.example). Сгенерируйте секрет и хеш пароля:

```bash
uv run --no-sync python -c "import secrets; print(secrets.token_urlsafe(48))"
uv run --no-sync python -c "from pwdlib import PasswordHash; from getpass import getpass; print(PasswordHash.recommended().hash(getpass('Password: ')))"
```

Запишите результаты в `YEARPROJ_API_JWT_SECRET` (не менее 32 байт) и
`YEARPROJ_API_PASSWORD_HASH` в `.env` (хеш лучше заключить в одинарные
кавычки). При использовании `.env` примените миграции с той же конфигурацией:
`uv run --env-file .env --no-sync alembic upgrade head`.
Запускайте `uv run --env-file .env --no-sync uvicorn
yearproj.api.main:app --host 127.0.0.1 --port 8000`. Не добавляйте `.env` в Git.
Локальный деморежим с одним пользователем не предназначен для публичного
интернет-развёртывания.

### Маршруты

| Метод | Путь | Результат | JWT |
| --- | --- | --- | --- |
| GET | `/info` | Описание, корпус и модель | Нет |
| GET | `/health` | Готовность корпуса, llama.cpp и БД (200/503) | Нет |
| GET | `/models` | Конфигурации модели | Нет |
| GET | `/models/{model_id}` | Конфигурация по ID (200/404) | Нет |
| POST | `/forward` | Ответ, утверждения, цитаты, замеры времени | Нет |
| POST | `/auth/token` | Выдача JWT на 30 минут (form-urlencoded) | Нет |
| GET | `/auth/me` | Идентификатор авторизованного пользователя | Да |
| GET | `/history` | История с фильтрами и пагинацией | Да |
| GET | `/stats` | Число HTTP-успехов/ошибок, p50/p95/p99, статусы RAG | Нет |
| DELETE | `/history` | Удаление всей истории (200/401/403) | Администратор |

HTTP 400 означает превышение бюджета контекста, 401 — недействительный
токен или учётные данные, 404 — неизвестный ID модели, 422 — ошибку входной
схемы. Технические ошибки генератора отделены от содержательных статусов:
403 — недостаточно прав, 502 — некорректный ответ, 503 — неготовые зависимости, 504 — тайм-аут.
Все схемы и способы авторизации доступны на `/docs`; OpenAPI JSON —
на `/openapi.json`.

```bash
curl http://127.0.0.1:8000/info
curl -X POST http://127.0.0.1:8000/forward -H "Content-Type: application/json" -d '{"question":"Как заранее отключить автоподогрев?","brand":"REDMOND","category":"мультиварка","model":"RMC-M90"}'
```

### База данных, миграции и права доступа

SQLAlchemy ORM сохраняет историю валидных запросов `/forward` (включая
обработанные технические ошибки). Ответы хранятся целиком, с цитатами.
Результаты 422 не попадают в историю: RAG при них не вызывается.
Время — длительность вызова RAG включая ожидание внутри сервиса, без записи в БД
и сетевой задержки HTTP. Статистика рассчитывается по истории, квантили — методом
nearest rank; у пустой истории значения задержек равны `null`.
Поле `answer_statuses` отдельно считает содержательные статусы успешных HTTP-вызовов:
`answered`, `partial`, `needs_clarification`, `insufficient_evidence`.
`unclassified` учитывает старые или неполные записи без известного статуса.
Сумма этих пяти счётчиков равна `successful_calls`; технические ошибки и
422 туда не входят. Статусы извлекаются из уже сохранённых JSON-ответов,
поэтому миграция и изменение старой истории не требуются.
Это статистика работы сервиса, а не точность модели.

Локальное демо по умолчанию использует SQLite в кеше
`~/.cache/yearproj/history.sqlite3` (с учётом `YEARPROJ_CACHE`).
Для PostgreSQL задайте `YEARPROJ_DATABASE_URL` в окружении, например
`postgresql+psycopg://user:password@localhost:5432/yearproj` с собственными
настройками. Пароль не хранится в Git. Таблицы создаёт только Alembic:
`uv run --no-sync alembic upgrade head`. Проверка схемы:
`uv run --no-sync alembic check`.

Основная учётная запись имеет права администратора. Для проверки 403 можно
задать отдельные `YEARPROJ_API_READER_USERNAME` и
`YEARPROJ_API_READER_PASSWORD_HASH` (генерировать хеш так же, как для admin).
Пользователь reader может читать историю, но не удалять её.
Токены и пароли в истории не сохраняются. Режим рассчитан на локальную
демонстрацию; публичный доступ требует отдельной политики безопасности.

Автотесты HTTP-контракта и миграций используют отдельные временные SQLite
файлы, не меняют вашу историю и не требуют скачивания весов:

```bash
uv run --no-sync pytest -q tests/test_api_info.py tests/test_api_routes.py tests/test_api_migrations.py
```

### Диагностика

На каждом обработанном запросе сервер назначает собственный идентификатор
`X-Request-ID`, который возвращается в заголовке ответа. По нему можно
связать HTTP-вызов с событиями `rag_result`, `rag_failure` и
`database_failure`. В служебных логах сохраняются статус, длительность,
модель и времена этапов, но не текст вопросов, ответы, JWT, пароли или
параметры SQL. Обычный access-log Uvicorn может быть виден отдельно;
не передавайте секреты в URL.

В Docker журнал смотрится командой `docker compose logs -f api`.
В локальном демо события отображаются в терминале запуска.
[Подробное руководство по FastAPI](docs/fastapi_service.md).

## Разработка

Проверки инженерного сервиса:

```bash
uv sync --locked
uv run --no-sync ruff check .
uv run --no-sync mypy
uv run --no-sync pytest -q
```

Ruff проверяет Python-файлы репозитория (E4/E7/E9/F/I). Mypy проверяет
весь каталог `src` (включая RAG, CLI, API и ORM), миграции и скрипты
согласно `[tool.mypy]` в `pyproject.toml`. Для внешних библиотек
без типовых описаний и опционального dense-энкодера заданы точечные
исключения ошибок импорта; собственный код проверяется полностью. API-тесты можно повторить с выделенным
PostgreSQL: задайте `YEARPROJ_TEST_POSTGRES_URL` (URL с драйвером psycopg)
и запустите `pytest -q tests/test_api_routes.py tests/test_api_info.py
tests/test_api_migrations.py`. Тесты создают собственные временные схемы.


[CLI](src/yearproj/cli.py) создаёт [RAGPipeline](src/yearproj/pipeline/rag_pipeline.py). Он связывает [поиск](src/yearproj/retrieval/), [сборку контекста](src/yearproj/context/) и [генерацию](src/yearproj/generation/). Настройки поиска хранятся в [lexical_v3.json](src/yearproj/lexical_v3.json).

```bash
uv run --no-sync python -m unittest discover -s tests
```

Без переменной окружения `YEARPROJ_TEST_CORPUS=1` тесты работают без сети и пропускают интеграционную проверку поиска. [CI](.github/workflows/checks.yml) загружает корпус и проверяет, что по контрольному вопросу BM25 ставит на первое место страницу 12 инструкции MAN-23.

## Соответствие требованиям чекпойнта 4 (PRO + BASE)

Ниже — что уже реализовано в сервисе и где это можно проверить. Общая часть
относится ко всей команде. Дополнительные требования BASE и PRO выполняются
в том же приложении, без отдельных версий сервиса.

### Общие требования и программный трек

| Требование | Как реализовано |
| --- | --- |
| API и документация | `GET /info`, `GET /health`, другие [маршруты](#маршруты); [схемы Pydantic v2](src/yearproj/api/schemas.py), Swagger UI по адресу `/docs`, HTTP-коды 200, 400, 401, 403, 404, 422 и коды технических ошибок |
| Доступ к модели | `POST /forward` принимает JSON, вызывает реальный RAG и возвращает ответ с цитатами; `GET /models` описывает используемую конфигурацию |
| База данных | [SQLAlchemy ORM](src/yearproj/api/db/models.py): сохраняются вопросы, результаты и время обработки; PostgreSQL в Compose, SQLite в локальном демо |
| Авторизация | `POST /auth/token` выдаёт JWT; токен проверяется на защищённых маршрутах. Роли admin и viewer разграничивают доступ к удалению истории, секреты задаются через окружение |
| Контейнеризация | [Dockerfile](Dockerfile), [compose.yaml](compose.yaml); сервис, БД и генератор запускаются вместе. В README есть команды запуска, адрес Swagger и примеры curl |

### Дополнительные требования BASE

| Требование | Как реализовано |
| --- | --- |
| Слоистая архитектура и зависимости | [Маршруты](src/yearproj/api/routers/), [схемы](src/yearproj/api/schemas.py), [сервисы](src/yearproj/api/services/), [слой БД](src/yearproj/api/db/). Сессия БД и проверка JWT внедряются через `Depends` |
| Миграции и конфигурация | [Alembic](alembic/) и шаблон [.env.example](.env.example); миграции можно воспроизвести на пустой БД |
| Гигиена Docker | [.dockerignore](.dockerignore) и непривилегированный пользователь `rag` в [Dockerfile](Dockerfile) |
| Тесты API | [Pytest и TestClient](tests/test_api_routes.py): проверка валидации 422, JWT 401/403 и основного сценария; отдельные [тесты /info](tests/test_api_info.py) |
| Фильтрация и пагинация | `GET /history` поддерживает `brand`, `status_code`, `limit`, `offset`; параметры применяются при запросе к БД |
| Защищённое изменение данных | `DELETE /history` удаляет записи из БД только с токеном администратора |

Например, после входа через **Authorize** в Swagger можно вызвать
`GET /history?brand=REDMOND&limit=5&offset=0`, чтобы посмотреть первые пять
записей по выбранному производителю. Если записей нет, сервис вернёт пустой
список.

### Дополнительные требования PRO

| Требование | Как реализовано |
| --- | --- |
| Архитектура, Depends, миграции и Docker | Выполнены общие с BASE требования из таблицы выше |
| Инженерная оснастка | [pyproject.toml](pyproject.toml), Ruff, Mypy, закреплённые зависимости в [uv.lock](uv.lock) |
| Тесты API | Pytest и TestClient: `GET /info`, валидация 422, отсутствие токена 401, недостаточные права 403, вызов RAG и сохранение результата; [тест миграций](tests/test_api_migrations.py) |
| Статистика | `GET /stats` возвращает число вызовов, успешных и неуспешных запросов, среднее время, квантили p50/p95/p99 и распределение статусов RAG |
| Защищённое удаление | `DELETE /history` проверяет JWT и права администратора; тесты проверяют коды 401/403 и удаление записей |

### Как проверяем результат

Команды Ruff, Mypy и Pytest приведены в разделе [«Разработка»](#разработка).
[GitHub Actions](.github/workflows/checks.yml) запускает эти проверки,
тестирует API с SQLite и настоящей PostgreSQL и отдельно поднимает Docker
Compose. В контейнерах проверяются реальный вызов `POST /forward`,
сохранение ответа, статистика, JWT и удаление истории. Так можно убедиться,
что работает не только отдельный модуль, но и весь сервис.

На сдачу обе группы используют один Pull Request с описанием фактического
вклада участников. Для PRO ссылка прикрепляется индивидуально в Akhcheck,
для BASE — в peer-reviewer.pro.

## Исследования и обновление данных

Для работы с экспериментами переключитесь на `research` и следуйте [инструкции исследовательской ветки](https://github.com/rag-year-project/ragproj/blob/research/README.md). Пакетные режимы `--case-set`, оценка, аудит корпуса и [отчёт чекпоинта 3](https://github.com/rag-year-project/ragproj/blob/research/reports/checkpoint_3/README.md) находятся там.

Ветку `research` не следует сливать целиком в `main`. Переносите нужные изменения кода отдельными коммитами. Для обновления данных соберите архив [скриптом из research](https://github.com/rag-year-project/ragproj/blob/research/scripts/build_runtime_bundle.py), опубликуйте новый релиз и обновите [манифест](src/yearproj/assets.json) и [версию данных](src/yearproj/config.py) в приложении.

### Материалы предыдущих чекпойнтов и дополнительные исследования

| Материал | Где посмотреть |
| --- | --- |
| EDA корпуса и вопросов (чекпойнт 2) | [Отчёт](https://github.com/rag-year-project/ragproj/blob/research/reports/eda/reportEDA.md) · [Ноутбук](https://github.com/rag-year-project/ragproj/blob/research/reports/eda/notebooks/eda_full.ipynb) · [Данные](https://github.com/rag-year-project/ragproj/tree/research/data/eda) |
| Подготовка корпуса и разметки | [Отчёт по корпусу](https://github.com/rag-year-project/ragproj/blob/research/reports/corpus_final.md) · [Инструкции](https://github.com/rag-year-project/ragproj/blob/research/docs/corpus_final.md) |
| Чекпойнт 3 | [Итоговый отчёт](https://github.com/rag-year-project/ragproj/blob/research/reports/checkpoint_3/README.md) · [Ноутбуки](https://github.com/rag-year-project/ragproj/tree/research/notebooks) · [Архив v0.3.0](https://github.com/rag-year-project/ragproj/tree/v0.3.0) |
| Дополнительная оценка качества RAG | [Промежуточный отчёт CP4](https://github.com/rag-year-project/ragproj/blob/codex/cp4-evaluation/reports/checkpoint_4/README.md) · [Офлайн-эксперименты](https://github.com/rag-year-project/ragproj/blob/experiments/cp4-offline-diagnostics/reports/checkpoint_4/offline_experiments/offline_experiments.md) |
| Выпуск данных | [GitHub Releases](https://github.com/rag-year-project/ragproj/releases/tag/corpus-v2-e7.1) |

Материалы оценки качества в исследовательских ветках описывают собственные экспериментальные конфигурации. Их результаты не заменяют проверки текущего HTTP-сервиса.

Для терминальной работы и изменения корпуса см. [руководство](docs/fastapi_service.md) и [README исследовательской ветки](https://github.com/rag-year-project/ragproj/blob/research/README.md).
