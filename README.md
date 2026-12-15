# Помощник по техническим руководствам

Приложение находит страницы инструкций к бытовой технике и отвечает со ссылками на PDF. Для поиска по умолчанию используется BM25 R13. Доступны также TF-IDF и E5.

| Где работать | Содержание |
| --- | --- |
| [main](https://github.com/rag-year-project/ragproj/tree/main) | Приложение, терминальный интерфейс, тесты |
| [research](https://github.com/rag-year-project/ragproj/tree/research) | Подготовка корпуса, эксперименты, все ноутбуки, бенчмарки и отчёты |
| [GitHub Releases](https://github.com/rag-year-project/ragproj/releases/tag/corpus-v2-e7.1) | Подготовленный корпус v2, снимок E7, индекс E5 и контрольные суммы |

## Docker Desktop и WSL2

Сейчас доступны CLI и прямой вызов RAG Service. Нужны Docker Desktop в режиме Linux-контейнеров с Compose, локальный `llama-server` и веса GGUF. Для первой сборки и загрузки корпуса нужен интернет. Python и uv уже есть в образе.

В первом терминале (WSL) укажите путь к Qwen2.5‑7B Instruct Q4_K_M. Для разделённой модели укажите первую часть и оставьте остальные рядом. Для CPU нужна OpenMP (`libgomp.so.1`).

```bash
GGUF=/path/to/qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf
llama-server -m "$GGUF" --alias qwen2.5-7b-instruct-q4_k_m \
  --host 127.0.0.1 --port 18081 --ctx-size 8192 --threads 8 \
  --parallel 1 --n-gpu-layers 0 --jinja
```

Во втором терминале (PowerShell в корне репозитория) выполните

```powershell
if (!(Test-Path .env)) { Copy-Item .env.example .env }
docker compose config --quiet
docker compose build rag
docker compose run --rm rag yearproj --prepare
docker compose run --rm rag yearproj --brand REDMOND --category мультиварка --model RMC-M90 --question "Как заранее отключить автоподогрев?"
```

Для интерактивного режима запустите `docker compose run --rm rag`. Для прямого вызова сервиса выполните

```powershell
docker compose run --rm rag python -c "from yearproj.service import build_service; from yearproj.retrieval.staged_retrieval import Query; print(build_service().ask(Query('Как заранее отключить автоподогрев?', brand='REDMOND', category='мультиварка', model='RMC-M90')))"
```

При повторном запуске достаточно команды с `run`. CLI и сервис сами готовят корпус и проверяют SHA-256. Файлы остаются в томе `corpus`, индекс BM25 строится один раз на процесс. Для выхода из CLI нажмите Ctrl+D, для остановки llama.cpp — Ctrl+C в первом терминале. `--rm` удаляет завершённый контейнер. `docker compose down` сохраняет том, если не добавлять `-v`.

**Настройки и диагностика**

- В `.env` задайте `LLAMA_MODEL` равным `--alias`, а `LLAMA_URL` — адресу хоста без `/v1`. В контейнере `localhost` указывает на сам контейнер. При ошибке соединения проверьте из PowerShell `curl.exe http://127.0.0.1:18081/health`, затем из контейнера командой ниже. Если работает только первая проверка, проверьте сеть Docker Desktop и значения `docker compose config`. Оставьте привязку llama.cpp к loopback.
- `RAG_TIMEOUT_SECONDS=180` ограничивает одно обращение к модели. Повторные попытки могут увеличить время ответа. Явные флаги CLI имеют приоритет над окружением.
- Для сохранения данных оставьте `YEARPROJ_CACHE=/var/lib/yearproj` или укажите подкаталог этого тома. При ошибке SHA-256 выберите новый подкаталог и повторите `--prepare`. Для подготовки без GitHub см. [вариант с локальным архивом](docs/run_text_rag_mvp.md).

```powershell
docker compose run --rm rag python -c "import os, urllib.request as u; print(u.urlopen(os.environ['LLAMA_URL']+'/health', timeout=5).read())"
```

**После интеграции API и Web UI** добавьте `--extra api` к обоим вызовам `uv sync` в Dockerfile и включите статические файлы в `.dockerignore` и `COPY`. В Compose задайте для `rag` команду `uv run --no-sync uvicorn yearproj.api:app --host 0.0.0.0 --port 8000` и порт `127.0.0.1:8080:8000`. Тогда `docker compose up --build` запустит приложение на http://localhost:8080. Режим `RAG_MODE=live|mock` выбирает будущий API. CLI и `build_service()` всегда используют реальную модель.

## Запуск без Docker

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

## Разработка

[CLI](src/yearproj/cli.py) и [RAG Service](src/yearproj/service.py) используют общую фабрику [RAGPipeline](src/yearproj/pipeline/rag_pipeline.py). Пайплайн связывает [поиск](src/yearproj/retrieval/), [сборку контекста](src/yearproj/context/) и [генерацию](src/yearproj/generation/). Настройки поиска хранятся в [lexical_v3.json](src/yearproj/lexical_v3.json).

```bash
uv run --no-sync python -m unittest discover -s tests
```

Без переменной окружения `YEARPROJ_TEST_CORPUS=1` тесты работают без сети и пропускают интеграционную проверку поиска. [CI](.github/workflows/checks.yml) загружает корпус и проверяет, что по контрольному вопросу BM25 ставит на первое место страницу 12 инструкции MAN-23.

## Исследования и обновление данных

Для работы с экспериментами переключитесь на `research` и следуйте [инструкции исследовательской ветки](https://github.com/rag-year-project/ragproj/blob/research/README.md). Пакетные режимы `--case-set`, оценка, аудит корпуса и [отчёт чекпоинта 3](https://github.com/rag-year-project/ragproj/blob/research/reports/checkpoint_3/README.md) находятся там.

Ветку `research` не следует сливать целиком в `main`. Переносите нужные изменения кода отдельными коммитами. Для обновления данных соберите архив [скриптом из research](https://github.com/rag-year-project/ragproj/blob/research/scripts/build_runtime_bundle.py), опубликуйте новый релиз и обновите [манифест](src/yearproj/assets.json) и [версию данных](src/yearproj/config.py) в приложении.
