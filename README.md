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

Первый этап веб-сервиса: `GET /info` возвращает описание проекта и штатную
конфигурацию RAG без загрузки корпуса и запуска llama.cpp.

```bash
uv sync --locked
uv run --no-sync uvicorn yearproj.api.main:app --host 127.0.0.1 --port 8000
```

Swagger UI: <http://127.0.0.1:8000/docs>. Пример запроса из другого терминала:

```bash
curl http://127.0.0.1:8000/info
```

Тесты API без внешних сервисов:

```bash
uv run --no-sync pytest -q tests/test_api_info.py
```

## Разработка

[CLI](src/yearproj/cli.py) создаёт [RAGPipeline](src/yearproj/pipeline/rag_pipeline.py). Он связывает [поиск](src/yearproj/retrieval/), [сборку контекста](src/yearproj/context/) и [генерацию](src/yearproj/generation/). Настройки поиска хранятся в [lexical_v3.json](src/yearproj/lexical_v3.json).

```bash
uv run --no-sync python -m unittest discover -s tests
```

Без переменной окружения `YEARPROJ_TEST_CORPUS=1` тесты работают без сети и пропускают интеграционную проверку поиска. [CI](.github/workflows/checks.yml) загружает корпус и проверяет, что по контрольному вопросу BM25 ставит на первое место страницу 12 инструкции MAN-23.

## Исследования и обновление данных

Для работы с экспериментами переключитесь на `research` и следуйте [инструкции исследовательской ветки](https://github.com/rag-year-project/ragproj/blob/research/README.md). Пакетные режимы `--case-set`, оценка, аудит корпуса и [отчёт чекпоинта 3](https://github.com/rag-year-project/ragproj/blob/research/reports/checkpoint_3/README.md) находятся там.

Ветку `research` не следует сливать целиком в `main`. Переносите нужные изменения кода отдельными коммитами. Для обновления данных соберите архив [скриптом из research](https://github.com/rag-year-project/ragproj/blob/research/scripts/build_runtime_bundle.py), опубликуйте новый релиз и обновите [манифест](src/yearproj/assets.json) и [версию данных](src/yearproj/config.py) в приложении.
