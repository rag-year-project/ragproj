# Воспроизведение CP5 и подключение моделей

[Отчёт](../reports/cp5/README.md) · [Аудит](../reports/cp5/audit.md) · [Метрики](cp5_metrics.md) · [Разметка](cp5_annotation.md)

## Данные и среда

Команды выполняются из корня исследовательской ветки. Нужны Python 3.12 и uv. Для восстановления E7 и полного тестового набора нужен extra eda. После подготовки входов лексическому поиску, пересчёту архива и тестам CP5 достаточно основной среды с dev. Полный набор тестов репозитория запускайте в Linux или WSL из-за зависимостей от fcntl и resource. Существующую рабочую среду можно оставить без изменений через `--no-sync`. При подготовке с нуля выполните первую строку. Имена выходных каталогов прогонов должны быть новыми. По умолчанию локальные результаты в `outputs/` исключены из Git.

```powershell
uv sync --locked --python 3.12 --extra eda
uv run --no-sync python -m yearproj.corpus_rag --output outputs/cp5-eval/chunks.jsonl
uv run --no-sync python -m yearproj.corpus_release_audit --variant v2_3 --output outputs/cp5-eval/e7
uv run --no-sync python -X utf8 -m yearproj.cp5.dataset --public-audit
uv run --no-sync python -m unittest discover -s tests -p "test_cp5*.py"
uv run --no-sync ruff check src/yearproj/cp5 tests/test_cp5*.py
```

Команда `dataset` по умолчанию проверяет обе части банка. Для аудита E5 и живого поиска E5 нужны пакеты extra dense и локальный снимок `intfloat/multilingual-e5-small` ревизии `614241f622f53c4eeff9890bdc4f31cfecc418b3` в кеше Hugging Face. Поиск сверяет хеш `data/processed/corpus_page_embeddings_v2.npz` и работает с локальными весами. При отсутствии снимка используйте replay. Визуальный выпуск нужен только для очереди, экспорта и импорта визуальных результатов. В отдельном checkout [Visual Corpus Pipeline 66af566](https://github.com/rag-year-project/ragproj/blob/66af566/docs/cp5_visual_corpus.md) выполните build и audit на тех же PDF v2, укажите в обеих командах абсолютный `--output` на `outputs/cp5` этого проекта. Не смешивайте файлы разных выпусков.

```powershell
uv run --no-sync python -m yearproj.cp5.review --pdf-root data/raw/drive_manuals --output outputs/review-cp5
uv run --offline --locked --isolated --extra dense python -X utf8 -m yearproj.cp5.dataset --public-audit --semantic-neighbors 2
```

## Стандартный прогон

`development` и `validation` означают только два открытых среза [AI review](../reports/benchmark_finalization/ai/README.md). `visual` выбирает новые открытые кандидаты. Для replay достаточно чанков, веса и E7 не нужны. Входом поиска служит только формулировка. В Oracle дополнительно задаётся целевой MAN. Команды для полного воспроизведения требуют времени на построение индексов. Их можно запускать по отдельности.

```powershell
$out = 'outputs/reproduce-cp5'
foreach ($bank in 'development','validation') {
    foreach ($method in 'bm25','tfidf','e5') {
        uv run --no-sync python -m yearproj.cp5 replay $bank $method "$out/$bank-$method"
    }
    uv run --no-sync python -m yearproj.cp5 compare "$out/$bank-bm25" "$out/$bank-e5" "$out/$bank-paired.json"
}
foreach ($mode in 'oracle','routed','end_to_end') {
    foreach ($method in 'bm25','tfidf') {
        uv run --no-sync python -m yearproj.cp5 run visual $method $mode "$out/visual-$method-$mode"
    }
    uv run --offline --locked --isolated --extra dense python -m yearproj.cp5 run visual e5 $mode "$out/visual-e5-$mode"
}
uv run --no-sync python -m yearproj.cp5 compare "$out/visual-bm25-end_to_end" "$out/visual-tfidf-end_to_end" "$out/visual-paired.json"
$runs = Get-ChildItem $out -Directory | Where-Object { Test-Path (Join-Path $_.FullName 'run.json') } | Select-Object -ExpandProperty FullName
uv run --no-sync python -m yearproj.cp5.tables --contrasts "$out/tables" $runs
```

Команда tables сохраняет в runs.jsonl условия каждого прогона, в scores.csv — срезы и суммы полных попаданий, в ranks.csv — порядок страниц. Флаг `--contrasts` создаёт paired.csv с разностями CER@10 относительно BM25. Используйте один прогон на метод, режим и набор. Сравнение routed TF-IDF с BM25 пропускается из-за разных маршрутов.

Для живой проверки архивных рангов повторите `run` на development и validation. Режим BM25 и E5 — routed, TF-IDF — end_to_end. Сравнивайте `id` и упорядоченные пары `doc_id/page_num` из ranks.csv. Время и служебные поля зависят от окружения.

- **Oracle** ограничивает область одним документом. Для BM25 и TF-IDF используется forced_scope, для E5 — diagnostic_oracle. Значение Doc Recall в таком режиме не измеряет выбор документа.
- **Routed** ограничивает область фактическими пятью первыми MAN. BM25 R13 и E5 используют один BM25-маршрутизатор. Диагностический TF-IDF с жёстким ограничением имеет собственный отбор. Пропущенный документ остаётся в знаменателе. Если сработало расширение области сверх пяти MAN, строгий импорт останавливается.
- **End-to-end** допускает все 84 PDF. BM25 и TF-IDF используют мягкий учёт документного ранга, E5 выполняет глобальный поиск и группирует страницы по максимальному cosine. Все режимы возвращают до 10 разных страниц без дополнения нерелевантными результатами.

В каталоге прогона `run.json` фиксирует условия, происхождение и SHA-256 входных данных и предсказаний. `predictions.jsonl` содержит выдачу, фактическую область и доступные замеры. `summary.json`, `per_question.csv`, `errors.json` и `metrics.svg` содержат агрегаты, срезы и ошибки. Метки ошибок могут пересекаться. `outside_index` означает, что ни один комплект целиком не представлен в индексе, `outside_scope` — что ни один комплект не покрыт множеством допущенных документов. Пустая выдача оформляется явно с `hits: []`. Отсутствие строки блокирует расчёт. Имена срезов в архиве сохранены. Для старых вопросов без явных оснований классификации используется unknown.

## Visual Retrieval Engine

Сначала экспортируйте запросы и индекс из базового прогона A. Передавайте движку только экспорт и разрешённые изображения. Оценочный банк, очередь и каталоги с отчётами оставляйте у оценщика. Для закрытых запусков изолируйте файловую систему процесса и заменяйте ID непрозрачными случайными токенами у владельца теста.

```powershell
$base = "$out/visual-bm25-routed"
uv run --no-sync python -m yearproj.cp5 export $base "$out/engine"
uv run --no-sync python -m yearproj.cp5 export $base "$out/engine-full" --pool rendered
```

1. Индексируйте только строки `index.jsonl`. Разрешайте `image_path` относительно `outputs/cp5` и сверяйте `image_sha256`. Вариант common включает 4 969 страниц, rendered — 5 020. Результаты разных пулов нельзя сравнивать командой compare.
2. Запрос `queries.jsonl` содержит `id, question, allowed_docs, top_k`. Значение null для allowed_docs означает весь разрешённый индекс. В Oracle передаётся один PDF, в routed — множество MAN без подсказки об их релевантности. Фильтруйте до ранжирования. Для hybrid можно использовать собственный текстовый поиск по тем же страницам v2. В параметрах фиксируйте версию обоих индексов, глубины и способ объединения.
3. Подготовьте JSON-конфигурацию, скопировав все поля `protocol.json` и добавив `configuration` D для визуального поиска или E для hybrid, точные `model`, `revision`, объект `parameters` и `seed` 42. Проверяются SHA-256 экспорта, режим и выпуск. Для каждого ID верните JSONL со списком `hits` в порядке ранга. Каждый hit содержит `doc_id`, целый `page_num` и при локализации список `regions` из нормализованных bbox. Укажите `grounding_evaluated: true` и при промахе локализатора. Для запуска с локализацией укажите этот признак на всех вопросах, включая пустую выдачу. При отсутствии локализации пропустите оба поля. Допускаются измеренные `retrieval_ms` и `peak_rss_bytes`. Учитывайте маршрутизацию при замере полной задержки. Хеши защищают от случайной подмены входов, соблюдение протокола внешней моделью проверяет оператор.
4. После получения реальных файлов движка выполните импорт и сравнение.

```powershell
uv run --no-sync python -m yearproj.cp5 retrieve $base config-d.json hits-d.jsonl "$out/d"
uv run --no-sync python -m yearproj.cp5 compare $base "$out/d" "$out/d-minus-a.json"
```

## Контекст и генерация

| Код | Исходный run | Что передаётся генератору |
|---|---|---|
| A | BM25 | Текст v2 |
| B | Тот же BM25 | Растры |
| C | Тот же BM25 | Текст и растры |
| D | Импорт ColPali или ColQwen | Растры |
| E | Импорт hybrid | Текст и растры |

```powershell
foreach ($c in 'A','B','C') {
    uv run --no-sync python -m yearproj.cp5 export $base "$out/$c.jsonl" --context $c
}
uv run --no-sync python -m yearproj.cp5 export "$out/d" "$out/D.jsonl" --context D
uv run --no-sync python -m yearproj.cp5 generate $base config-b.json answers-b.jsonl "$out/answers-b"
```

Экспорт сохраняет порядок страниц, возвращает `id, question, contexts` и проверяет хеш каждого используемого растра. Генератор получает только эти данные. Версии модели и токенизатора, шаблон промпта, масштаб изображения, правило усечения по рангу и учёт токенов изображений фиксируются до прогона. Экспорт предоставляет целые страницы. Реальный бюджет применяет и журналирует внешний генератор. Сохраните фактически переданные фрагменты для проверки faithfulness.

Конфигурация генерации требует `configuration, model, revision, seed=42, prompt_sha256, contexts_sha256` и `parameters` с `temperature, max_tokens, context_tokens`. В `contexts_sha256` укажите SHA-256 исходного экспортированного JSONL в нижнем регистре, для B его даёт `(Get-FileHash "$out/B.jsonl" -Algorithm SHA256).Hash.ToLowerInvariant()`. При импорте оценщик заново собирает контекст и отклоняет несовпадающий хеш. Это проверяет версию входа до усечения. Каждая строка ответов содержит `id, answer`. Допустимы `claims, citations, status, generation_ms, total_ms, peak_rss_bytes, assessment`. Подробная [схема суждений](cp5_metrics.md) использует отдельные оценки фактов, ссылок и утверждений. У human обязателен reviewer, у llm — model, revision, prompt_sha256, config_sha256. Сохраняйте отдельный прогон для каждого источника. Повторный импорт генерации всегда выполняется от исходного поиска. Для проверки одного фактора сравнивайте одну модель и промпт с одинаковыми параметрами. Программа отклонит несовпадающие конфигурации, режимы, области и версии вопросника. Времена из разных машин и исторических архивов не используйте для вывода об ускорении.

## Опциональный LLM-as-a-Judge

Отдельная офлайн-команда готовит пакет и анализирует полученные суждения. Сетевого клиента в ней нет. Владелец оценки готовит `cases.jsonl` после генерации с полями `id, doc_id, modality, question, reference_answer, required_facts, answer, contexts`. Последнее поле содержит только реально показанные источники. Для изображений внешнему судье нужен доступ к соответствующим растрам. Настройки содержат `model, revision, parameters, seed`.

```powershell
uv run --no-sync python -m yearproj.cp5.judge cases.jsonl judge.json "$out/batch.jsonl"
uv run --no-sync python -m yearproj.cp5.judge cases.jsonl judge.json "$out/agreement.json" --reviews llm.jsonl human.jsonl
```

Передайте судье только prompt, input и case_sha256 из пакета. Для каждого ID нужны case_sha256 и ratings по пяти осям `correctness, faithfulness, conditions, numbers, units`. Значения 0/1/2 означают ошибку или пропуск, частичное и полное выполнение. Последние три оси допускают null при неприменимости. Для судьи нужен rationale. Для независимого эксперта — `source=human`, reviewer и заранее назначенный split calibration или audit. Не используйте кандидатов без проверки как экспертные эталоны.

На calibration для каждой оси подбирается монотонное преобразование шкалы с минимальной абсолютной ошибкой. На отдельных PDF audit публикуются исходные и преобразованные матрицы ошибок (строки — эксперт), точное согласие, номинальная κ Коэна, среднее смещение судьи, число завышений, занижений и расхождений применимости, в том числе по модальности. Неопределённая κ остаётся null. Калибровка оценивает поведение судьи отдельно от метрик по утверждениям. Решения экспертов и статус разметки она не меняет.
