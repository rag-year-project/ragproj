# Помощник по техническим руководствам

Приложение находит страницы инструкций к бытовой технике и отвечает со ссылками на PDF. Для поиска по умолчанию используется BM25 R13. Доступны также TF-IDF и E5.

| Где работать | Содержание |
| --- | --- |
| [main](https://github.com/rag-year-project/ragproj/tree/main) | Приложение, терминальный интерфейс, тесты |
| [research](https://github.com/rag-year-project/ragproj/tree/research) | Подготовка корпуса, эксперименты, все ноутбуки, бенчмарки и отчёты |
| [GitHub Releases](https://github.com/rag-year-project/ragproj/releases/tag/corpus-v2-e7.1) | Подготовленный корпус v2, снимок E7, индекс E5 и контрольные суммы |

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
2. Выполните **GET /health**: код 200 означает, что индекс и генератор готовы.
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

### Ручной запуск

Если llama.cpp уже установлен и запущен по [инструкции](docs/run_text_rag_mvp.md),
в отдельном терминале выполните:

```bash
uv sync --locked
uv run --no-sync yearproj --prepare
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
кавычки). Запускайте `uv run --env-file .env --no-sync uvicorn
yearproj.api.main:app --host 127.0.0.1 --port 8000`. Не добавляйте `.env` в Git.
Локальный деморежим с одним пользователем не предназначен для публичного
интернет-развёртывания.

### Маршруты

| Метод | Путь | Результат | JWT |
| --- | --- | --- | --- |
| GET | `/info` | Описание, корпус и модель | Нет |
| GET | `/health` | Готовность корпуса и llama.cpp (200/503) | Нет |
| GET | `/models` | Конфигурации модели | Нет |
| GET | `/models/{model_id}` | Конфигурация по ID (200/404) | Нет |
| POST | `/forward` | Ответ, утверждения, цитаты, замеры времени | Нет |
| POST | `/auth/token` | Выдача JWT на 30 минут (form-urlencoded) | Нет |
| GET | `/auth/me` | Идентификатор авторизованного пользователя | Да |

HTTP 400 означает превышение бюджета контекста, 401 — недействительный
токен или учётные данные, 404 — неизвестный ID модели, 422 — ошибку входной
схемы. Технические ошибки генератора отделены от содержательных статусов:
502 — некорректный ответ, 503 — неготовые зависимости, 504 — тайм-аут.
Все схемы и способы авторизации доступны на `/docs`; OpenAPI JSON —
на `/openapi.json`.

```bash
curl http://127.0.0.1:8000/info
curl -X POST http://127.0.0.1:8000/forward -H "Content-Type: application/json" -d '{"question":"Как заранее отключить автоподогрев?","brand":"REDMOND","category":"мультиварка","model":"RMC-M90"}'
```

Автотесты HTTP-контракта без скачивания весов и без запущенного llama.cpp:

```bash
uv run --no-sync pytest -q tests/test_api_info.py tests/test_api_routes.py
```

На этом этапе история запросов ещё не сохраняется: PostgreSQL и маршруты
изменения данных будут подключены отдельно.

## Разработка

[CLI](src/yearproj/cli.py) создаёт [RAGPipeline](src/yearproj/pipeline/rag_pipeline.py). Он связывает [поиск](src/yearproj/retrieval/), [сборку контекста](src/yearproj/context/) и [генерацию](src/yearproj/generation/). Настройки поиска хранятся в [lexical_v3.json](src/yearproj/lexical_v3.json).

```bash
uv run --no-sync python -m unittest discover -s tests
```

Без переменной окружения `YEARPROJ_TEST_CORPUS=1` тесты работают без сети и пропускают интеграционную проверку поиска. [CI](.github/workflows/checks.yml) загружает корпус и проверяет, что по контрольному вопросу BM25 ставит на первое место страницу 12 инструкции MAN-23.

## Исследования и обновление данных

Для работы с экспериментами переключитесь на `research` и следуйте [инструкции исследовательской ветки](https://github.com/rag-year-project/ragproj/blob/research/README.md). Пакетные режимы `--case-set`, оценка, аудит корпуса и [отчёт чекпоинта 3](https://github.com/rag-year-project/ragproj/blob/research/reports/checkpoint_3/README.md) находятся там.

Ветку `research` не следует сливать целиком в `main`. Переносите нужные изменения кода отдельными коммитами. Для обновления данных соберите архив [скриптом из research](https://github.com/rag-year-project/ragproj/blob/research/scripts/build_runtime_bundle.py), опубликуйте новый релиз и обновите [манифест](src/yearproj/assets.json) и [версию данных](src/yearproj/config.py) в приложении.
