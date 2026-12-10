# Воспроизведение экспериментов Qwen на GPU

Откройте [блокнот Colab](https://colab.research.google.com/github/rag-year-project/ragproj/blob/baseline/rag-mvp/notebooks/rag_gpu_colab.ipynb) в интерфейсе Colab и выберите среду выполнения с NVIDIA GPU. Блокнот фиксирует полный SHA checkout, восстанавливает открытый корпус, экспорт чанков и сохранённые ранги, ставит зависимости из `uv.lock` и передаёт фазы существующему runner. Для возобновления укажите прежние имя эксперимента на личном Drive, ревизию, модель и параметры. Весовые файлы кешируются на диске вычислительной среды. В архив входят результаты, служебные манифесты и отчёт о прогрессе. Если Drive не подключён, скачайте архив перед завершением сессии.

В отдельном Linux/WSL checkout выполните команды ниже. Установите `uv` в окружение проекта. Backend состоит из архива llama.cpp и отдельного CUDA runtime. Bootstrap проверяет SHA-256 обоих архивов и ревизию исполняемого файла. Нужен драйвер NVIDIA, совместимый с CUDA 12.8. Если `ldd` сообщает об отсутствующей `libgomp.so.1`, используйте системную библиотеку OpenMP для вашего дистрибутива. В Debian/Ubuntu можно распаковать пакет `libgomp1` в локальный каталог через `apt-get download libgomp1` и `dpkg-deb -x`, затем добавить каталог с библиотекой в `LD_LIBRARY_PATH`.

```sh
uv sync --locked --extra eda --extra dense
WORK="$PWD/.tmp/rag-gpu"
CHUNKS="$WORK/chunks-pr11.jsonl"
mkdir -p "$WORK"
SERVER=$(bash scripts/bootstrap_rag_gpu.sh "$WORK/backend")
uv run --locked --extra eda --extra dense python -m yearproj.corpus_rag --output "$CHUNKS"

MODEL=qwen3-vl-8b
rag() { bash scripts/run_qwen_gpu.sh "$MODEL" "$1" "$WORK" "$CHUNKS" "$SERVER"; }
rag verify
rag tokens
rag oracle
rag working
```

При наличии заранее собранного CUDA backend можно передать путь к `llama-server` напрямую. Runner сверяет b13098 / `7b9a6d7ec`, вычисляет SHA-256 бинарника, проверяет шаблон диалога и наличие GPU-слоёв в логе. Сервер слушает loopback на одном слоте, с нативным chat template, в текстовом режиме. Модели закреплены в [манифесте](../reports/rag_stabilization/model_pins.json). Одна команда загружает веса ровно одной модели. При прерывании скачивания сохранённый файл `.part` используется для продолжения, и итоговые веса проверяются по SHA-256.

## Параметры

| Переменная | По умолчанию | Значения |
| --- | --- | --- |
| `RAG_CONTEXT_WINDOW` | `3072` | `3072`, `4096`, `8192` |
| `RAG_MAX_OUTPUT_TOKENS` | `384` | `384`, `768`, `1024`, `1536` |
| `RAG_STRATEGY` | `C3` | `C1`, `C3` |
| `RAG_PROMPT` | `citation-v2` | `grounded-v1`, `structured-v1`, `focused-v1`, `citation-v2`, `conditional-v3`, `concise-v1`, `fragments-copy-v1`, `fragments-id-v1`, `fragments-minimal-v2` |
| `RAG_DECODING` | `scoped` | `free`, `json`, `static`, `scoped`, `tagged` |
| `RAG_REPAIR` | `yes` | `yes`, `no` |
| `RAG_CITATION_FORMAT` | `compact` | `compact`, `expanded`. Для `fragments-*` профиль использует `fragments` |
| `RAG_GPU_LAYERS` | `99` | Целое число от 1 до 99 |
| `RAG_LLAMA_PORT` | `18090` | Свободный порт loopback |
| `RAG_RUN_TAG` | `default` | Идентификатор повтора, 1–40 букв латиницы, цифр, `_` или `-`, первый символ буквенно-цифровой |
| `RAG_WEIGHTS_DIR` | `$WORK/weights` | Локальный кеш весов |
| `RAG_PYTHON` | `.venv/bin/python` | Python окружения проекта |

Результаты сохраняются в `$WORK/$MODEL/<окно>-<выход>-<стратегия>-<промпт>-<декодирование>-<цитаты>-<repair>-gpu<слои>/<тег>`. Параметры и идентификаторы runtime включены в ключ возобновления. В фазе `tokens` стратегии C1 и C3 измеряются парно. Для профилей с фрагментами явно укажите тот же профиль при замере токенов.

## Сравнение контрактов и двух Oracle

Работайте из checkout с новой версией runner. Если изменений ещё нет на GitHub, используйте этот worktree на машине с GPU. Для Colab после согласованной публикации укажите в `REVISION` полный SHA версии с Evidence Oracle. Папка каждого эксперимента сохраняет конфигурацию, контексты, сырые попытки, причины остановки, счётчики токенов и итоговый ответ.

```bash
export RAG_CONTEXT_WINDOW=8192 RAG_MAX_OUTPUT_TOKENS=768 RAG_STRATEGY=C3
export RAG_RUN_TAG=finalization RAG_REPAIR=yes
export RAG_PROMPT=fragments-id-v1
RAG_DECODING=scoped rag evidence-oracle
RAG_DECODING=tagged rag evidence-oracle
RAG_PROMPT=fragments-minimal-v2 RAG_DECODING=tagged rag evidence-oracle

# Укажите контракт, прошедший проверку доказательности.
export RAG_PROMPT=fragments-id-v1 RAG_DECODING=tagged
rag tokens
rag oracle
rag working
```

- `evidence-oracle` сохраняет `evidence-oracle.jsonl` с точными интервалами и границами применимости. Для повторной проверки байтов PDF задайте `RAG_EVIDENCE_PDF_ROOT`. Каталог уже проверен по оригиналам и манифесту.
- `tokens` сохраняет `tokens/token_budget_study.json` с полным входным бюджетом. Резерв 1024 или 1536 меняет доступный вход при окне 8192. Сравнивайте наборы доказательств и исходный контроль 768.
- `oracle` сохраняет `oracle.jsonl` после отбора фрагментов из утверждённых страниц. `working` сохраняет диагностический префикс Development в `working.jsonl` на прежних рангах BM25.
- После прохождения содержательного ревью можно повторить выбранный контракт на Qwen2.5‑7B с тем же лимитом и фрагментами. Оценка Gemma 3 12B выполняется отдельной командой после остановки генератора.

Повтор той же команды пропускает завершённые записи. При несовместимом runtime скрипт сохраняет старый манифест и требует новый тег. Для первого запуска этой версии используйте новый рабочий каталог или тег, поскольку код и ключ возобновления изменились. Фаза `full` проверяет существующее ручное ревью Page Oracle и рабочего префикса.

## Допуск полного прогона

Содержательные критерии заданы в [протоколе](../reports/rag_stabilization/gpu_diagnostic_protocol.json). Проверьте отвечаемость, факты, полноту, применимость и цитаты на каждом выходе выбранной конфигурации. Учитывайте технические сбои и состояние доказательств. В Oracle №14 допустимы запрашиваемое уточнение и обоснованный отказ. Для вопросов Oracle с достаточными доказательствами отказ означает провал. Фазы `oracle` и `working` можно диагностировать независимо. Допуск `full` требует оба содержательных ревью только для выбранной конфигурации.

Подготовьте пустые формы и сохраните их рядом с соответствующими журналами. Команды для конфигурации по умолчанию печатают формы в терминал. Сохраните вывод первой команды как `oracle-review.json`, второй как `working-review.json`.

```sh
RUN="$WORK/$MODEL/3072-384-C3-citation-v2-scoped-compact-yes-gpu99/default"
PROTOCOL=reports/rag_stabilization/gpu_diagnostic_protocol.json
.venv/bin/python scripts/verify_rag_gpu_review.py oracle "$RUN" "$PROTOCOL" --template
.venv/bin/python scripts/verify_rag_gpu_review.py working "$RUN" "$PROTOCOL" --template
```

Впишите имя в `reviewer`, укажите фактологические основания в `notes` и заполните `approved` по каждому вопросу после просмотра ответа и источников. Runner проверяет хеш просмотренного префикса, состав и параметры запуска. Только после ручного подтверждения выполните `rag full`. Скрипт допишет оставшиеся случаи в `working.jsonl`. После прерывания повторите ту же команду с теми же входами. Для повторной генерации после технических ошибок создайте новый тег. При смене модели или режима требуется своё ревью.

- [CUDA-релиз llama.cpp b13098](https://github.com/ggml-org/llama.cpp/releases/tag/b13098)
- [Файловый ввод-вывод в Colab](https://colab.research.google.com/notebooks/io.ipynb)
