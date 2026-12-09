# Воспроизведение экспериментов Qwen на GPU

Запускайте в Linux с NVIDIA GPU в корне этого checkout. Для Colab укажите сохраняемый рабочий каталог, доступный только владельцу эксперимента. Скрипт использует локальный HTTP. При перезапуске окружения восстановите checkout той же ревизии и каталог результатов. Библиотеки проекта устанавливаются через `uv sync --locked --extra eda --extra dense`.

Соберите `llama-server` с CUDA из закреплённого коммита или возьмите бинарник CUDA 12.8 той же ревизии. При использовании архива проверьте его SHA-256 из [манифеста](../reports/rag_stabilization/model_pins.json). Для сборки потребуются установленный toolkit CUDA, CMake и компилятор.

```sh
git clone --branch b13098 --depth 1 https://github.com/ggml-org/llama.cpp.git /tmp/rag-llama
test "$(git -C /tmp/rag-llama rev-parse HEAD)" = 7b9a6d7ec0d29416186e768d3e8c3800f7f06821
cmake -S /tmp/rag-llama -B /tmp/rag-llama/build -DGGML_CUDA=ON
cmake --build /tmp/rag-llama/build --config Release -j 2 --target llama-server
SERVER=/tmp/rag-llama/build/bin/llama-server
WORK="$PWD/.tmp/rag-gpu"
CHUNKS="$WORK/chunks-pr11.jsonl"
mkdir -p "$WORK"
uv run --locked --extra eda --extra dense python -m yearproj.corpus_rag --output "$CHUNKS"
bash scripts/run_qwen_gpu.sh qwen3-vl-8b verify "$WORK" "$CHUNKS" "$SERVER"
bash scripts/run_qwen_gpu.sh qwen3-vl-8b oracle "$WORK" "$CHUNKS" "$SERVER"
bash scripts/run_qwen_gpu.sh qwen3-vl-8b tokens "$WORK" "$CHUNKS" "$SERVER"
```

Фаза verify проверяет корпус, экспорт, открытый банк и архив выдач. Runner загружает веса одной модели, возобновляет скачивание, проверяет SHA-256 каждого файла, запускает сервер с одним слотом, запрашивает активный шаблон и проверяет CUDA offload. Настройки backend, шаблон, GGUF, токены, причины завершения и ответы сохраняются рядом с запуском.

Порог диагностики — на малом фиксированном наборе все предусмотренные ответы и обоснованные уточнения должны пройти структурную проверку, все прошедшие цитаты должны точно восстанавливаться, а проверка фактов и применимости должна исключить систематическую ошибку. При дальнейшем расширении диагностического среза минимальный ориентир для структуры — 90% всех запущенных вопросов с включёнными техсбоями. Структурная проверка и содержательное ревью фиксируются отдельно. Для Oracle №14 корректное уточнение или обоснованный отказ учитывает визуальную зависимость. Oracle получает страницы доказательств. Строка эталонного ответа используется только при оценке завершённого вывода.

После положительной проверки Oracle сохраните квитанцию в рабочем каталоге, затем аналогично для парных рабочих конфигураций. Одно и то же изменение входных файлов или параметров требует нового журнала.

```sh
(cd "$WORK/qwen3-vl-8b" && sha256sum oracle.jsonl > oracle-approved.sha256)
bash scripts/run_qwen_gpu.sh qwen3-vl-8b working "$WORK" "$CHUNKS" "$SERVER"
(cd "$WORK/qwen3-vl-8b" && sha256sum working-C3.jsonl working-C1.jsonl > working-approved.sha256)
bash scripts/run_qwen_gpu.sh qwen3-vl-8b full "$WORK" "$CHUNKS" "$SERVER"
```

При прерывании повторите ту же команду. Запись синхронизируется после каждого вопроса. Совпавшие законченные записи, включая технические ошибки, переиспользуются. Для повторной оценки технических ошибок используйте новый журнал. SHA-256 журнала удостоверяет версию проверенного файла. Содержательное решение о прохождении порога принимает рецензент по самим записям. Выбор `qwen2.5-7b` включает тот же набор и параметры после фиксации эксперимента с 8B.

CUDA здесь не запускалась. Проверены shell-синтаксис и контрольные суммы экспериментальных входов. [Документация CUDA llama.cpp](https://github.com/ggml-org/llama.cpp/blob/b13098/docs/build.md#cuda)
