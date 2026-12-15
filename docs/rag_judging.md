# Оценка сохранённых ответов RAG

Офлайн-команда `scripts/evaluate_rag_answers.py` читает результаты уже завершённой генерации на открытых `gold_v2`, `development` и `validation`. Эталонный ответ и ожидаемое действие присоединяются оценочным скриптом после генерации. Development и Validation сохраняются отдельными срезами. Validation включает исторические вопросы PR №10, поэтому его результаты описывают сравнение конфигураций на открытом пилоте.

## Вход

По одной JSON-записи на комбинацию `configuration`, `split`, `q_id`. По умолчанию конфигурация называется `default`.

```json
{
  "q_id": "PB-example",
  "configuration": "G1",
  "split": "development",
  "question": "Какова мощность?",
  "response": {
    "status": "answered",
    "claims": [{"text": "900 Вт.", "citation_ids": ["request-id:E1.1"]}],
    "answer": "900 Вт."
  },
  "contexts": ["Мощность 900 Вт."],
  "reference_answer": "900 Вт.",
  "expected_outcome": "answerable",
  "technical_error": null
}
```

`contexts` содержит фрагменты, реально переданные модели, в исходном порядке. `response` содержит сохранённый структурированный ответ. При техническом сбое `response` может быть `null`, причину записывают в `technical_error`. `citations` может содержать проверенное приложение к ответу с MAN, физической страницей, диапазоном и URL. Для частичного эталона допускается отдельно передать `resolvable_reference` после проверенного выделения разрешимых частей. Банк со статусом `pending` сохраняет предварительный характер эталонов.

## Применимость метрик

| Метрика | Единица оценки |
| --- | --- |
| Faithfulness | Фактические утверждения рабочих `answered` и `partial` по реально переданному контексту. Уточняющий вопрос и служебный текст исключаются. |
| Context Recall и Context Precision | Выбранные фрагменты и полный разрешимый эталон. Для частичного эталона требуется отдельная строка `resolvable_reference`. Для ошибки генерации метрики остаются вычислимы при наличии сохранённого контекста. Если открытая разметка требует рисунок (`visual_required: true`), текстовая оценка контекста помечается как неприменимая. |
| Answer Relevancy | Содержательный `answered` для ожидаемого `answerable`. Частичные ответы, уточнения и отказ остаются отдельной рубрикой. Используются LLM и embedding-модель. |

В отчёте для каждой метрики есть среднее, число конечных измерений и причины исключения. Без доступного judge, подходящего эталона, применимого статуса, валидного ответа или результата измерения значение остаётся `null`. RAGAS измеряет качество по собственной рубрике. Корректность физических ссылок, чисел, обязательных предупреждений, применимость к точной модели и обоснованность уточнения проверяет эксперт.

Для исторических запусков `extractive-open` проверка выявила три цитаты, которые совпадают с исходным диапазоном, но отсутствуют в сохранённом поле контекста. Для численной оценки этих ответов требуется восстановить фактический список показанных кандидатов. [Сверка исходных страниц](../reports/rag_stabilization/expert_recheck.jsonl)

## Запуск без модели-оценщика

```sh
PYTHONPATH=src python scripts/evaluate_rag_answers.py RUN.jsonl \
  --output metrics.json --expert-queue expert_review.jsonl
```

Команда сохраняет причины отсутствия метрик и создаёт очередь на основе фактических выходов системы. Её можно запустить из обычного проектного окружения без RAGAS.

## Запуск с локальным judge

Поддерживается современный Single-turn API **RAGAS 0.4.4**. Установите зависимости в отдельное окружение. Файл фиксации окружения храните рядом с экспериментом.

```sh
mkdir -p .tmp/rag-judging
printf 'ragas==0.4.4\n' > .tmp/rag-judging/requirements.in
uv venv --python 3.12 .tmp/rag-judging/venv
uv pip compile .tmp/rag-judging/requirements.in --generate-hashes \
  -o .tmp/rag-judging/requirements.lock
uv pip sync --python .tmp/rag-judging/venv/bin/python \
  --require-hashes .tmp/rag-judging/requirements.lock
judge_args=(
  --judge-url http://127.0.0.1:8081/v1 --judge-model LOCAL_JUDGE
  --judge-revision MODEL_REVISION_OR_SHA256
  --embedding-url http://127.0.0.1:8082/v1 --embedding-model LOCAL_EMBEDDINGS
  --embedding-revision EMBEDDING_REVISION_OR_SHA256
)
judge_python=.tmp/rag-judging/venv/bin/python
PYTHONPATH=src "$judge_python" scripts/calibrate_rag_judge.py "${judge_args[@]}" \
  --output calibration.json
PYTHONPATH=src "$judge_python" scripts/evaluate_rag_answers.py RUN.jsonl "${judge_args[@]}" \
  --calibration calibration.json --output metrics.json --expert-queue expert_review.jsonl
```

Локальное окружение поднимает OpenAI-совместимые `chat/completions` и `embeddings` на указанных адресах. Укажите точную ревизию или SHA‑256 используемых весов. Режим Instructor MD_JSON выбран для серверов без поддержки `response_format`. Скрипт обрабатывает запросы последовательно, измеряет время метрики и фиксирует тип ошибки. RAGAS-телеметрия выключена, адреса ограничены loopback, перенаправления и прокси окружения отключены. Для оценки банка сначала требуется прошедшая калибровка на тех же версиях, таймаутах, бюджетах и параметрах. Семь синтетических сценариев проверяют подтверждённое и выдуманное утверждения, ошибку числа, нерелевантный ответ, неполный контекст, а также применимость метрик к отказу и уточнению. Смысловая оценка отказа и уточнения остаётся отдельной экспертной рубрикой. Зафиксированные пороги находятся в `calibrate_rag_judge.py`. API-клиент выставляет `max_retries=0`, таймаут применяется к каждой метрике. Промпты метрик загружает заданная версия RAGAS. В локальной среде отсутствовали независимый judge и готовый embedding endpoint. Вариант для отдельной GPU-среды — Mistral NeMo Instruct как кандидат в судьи и multilingual E5 как embedding после калибровки. Реальная калибровка и значения метрик пока отсутствуют.

Документация используемых интерфейсов

- [Faithfulness](https://github.com/vibrantlabsai/ragas/blob/v0.4.4/docs/concepts/metrics/available_metrics/faithfulness.md)
- [Context Recall](https://github.com/vibrantlabsai/ragas/blob/v0.4.4/docs/concepts/metrics/available_metrics/context_recall.md)
- [Context Precision](https://github.com/vibrantlabsai/ragas/blob/v0.4.4/docs/concepts/metrics/available_metrics/context_precision.md)
- [Answer Relevancy](https://github.com/vibrantlabsai/ragas/blob/v0.4.4/docs/concepts/metrics/available_metrics/answer_relevance.md)

## Воспроизводимый запуск на GPU

`scripts/run_rag_judge_gpu.sh` поднимает независимого Mistral NeMo Instruct 2407 Q4_K_M и BGE-M3 Q8_0. Для проверки второго закреплённого кандидата задайте `RAG_JUDGE_MODEL=gemma-3-12b`. Модель судьи размещает слои на GPU, BGE-M3 работает на CPU в отдельном процессе. SHA-256 GGUF и ревизии закреплены в runner. Закреплённые версии Python-пакетов перечислены в `scripts/rag_judge_requirements.txt`. Файл `requirements.lock` с хешами создаётся при первом запуске и затем используется повторно. Храните его с каталогом измерений. Фаза оценки использует ровно ту же пару endpoints, которая прошла семь синтетических сценариев в текущей сессии.

```sh
SERVER=$(bash scripts/bootstrap_rag_gpu.sh .tmp/rag-judge-backend)
bash scripts/run_rag_judge_gpu.sh .tmp/judging "$SERVER"
bash scripts/run_rag_judge_gpu.sh .tmp/judging "$SERVER" RUN.jsonl
```

Сначала остановите генератор. При ограниченной VRAM уменьшите число GPU-слоёв судьи переменной `RAG_JUDGE_GPU_LAYERS`. Runner сохраняет логи endpoints, идентичность runtime, измерения калибровки и применимые результаты. При непрохождении калибровки остаётся отчёт с причинами. Человеческую калибровку выполняйте по отобранным выходам из [очереди GPU-итерации](../reports/rag_gpu_iteration/expert_queue.jsonl). Её оценки заполняются по протоколу ниже.

- [Mistral NeMo Instruct, закреплённый GGUF](https://huggingface.co/bartowski/Mistral-Nemo-Instruct-2407-GGUF/tree/a2dd64a0a76ea1bdb2bb6ab6fa5496b003c7c908)
- [Gemma 3 12B Instruct, закреплённый GGUF](https://huggingface.co/bartowski/google_gemma-3-12b-it-GGUF/tree/648e3a36a77c8a9f12d86e741f9dcb9089c769c4)
- [BGE-M3, закреплённый GGUF](https://huggingface.co/ggml-org/bge-m3-Q8_0-GGUF/tree/9eba04c5d75ba5a1595e45de734d36bef4e5cb98)

## Ревью человека

Заполните значения `0`, `1`, `2` или `null` для проверенных утверждений, компонентов и ожидаемого действия по [протоколу проекта](rag_evaluation_protocol.md). Указывайте оценку каждой восстановленной цитаты в порядке ответа. Для утверждения заполните `review_status: approved`, `reviewer` и `reviewed_at`. Структура очереди позволяет получить оценки через существующие `AnswerReview`, `ClaimReview` и `score_answer` командой выше с `--human-reviews REVIEWED.jsonl`. Агрегация в отчёте сохраняет знаменатель каждого критерия по split и configuration. Автоматическое утверждение отсутствует.

### Проектная метрика GASR для обсуждения

Единица измерения — вопрос с известным ожидаемым поведением. Для вопроса определите набор применимых условий экспертной проверки:

1. Выбран правильный исход, включая достаточный ответ, частичный ответ, уточнение или отказ.
2. Все разрешимые обязательные компоненты явно покрыты, проверяемые утверждения полностью корректны и следуют из реально переданного контекста.
3. Утверждения имеют корректные цитаты с привязкой к физической странице. Оценка Citation Coverage равна 1.
4. Применимость к модели подтверждена или отражена в условном ответе. Полезное уточнение или обоснованный отказ оценены по рубрике, если применимо.

Для уточнения или отказа без утверждений условия о фактах и цитатах неприменимы. Для частичного ответа условие полноты распространяется на все разрешимые компоненты, а ожидаемое поведение включает ясное обозначение ограничений. Для каждой применимой экспертной шкалы требуется 2 из 2. Если хотя бы одно условие выполнено частично или нарушено, вопрос получает 0. При подтверждении всех применимых условий вопрос получает 1. Если известный критерий нарушен, вопрос получает 0 даже при других ожидающих суждениях. Если нарушений пока не установлено, неизвестное применимое суждение даёт `null`. Каждый запущенный вопрос с техническим сбоем учитывается как 0 в end-to-end GASR. GASR равен числу единиц, делённому на число установленных единиц и нулей. Публикуются ещё число `null`, общее число запущенных и число незапущенных. Запуск с корректным отказом получает 1 только при соответствующем ожидаемом статусе и полном экспертном балле. Официальная GASR появится после человеческого ревью. Предлагаемое правило реализовано в `grounded_answer_success()`.

## Дополнительная проверка Gemma 3 12B

Исторический Gemma 3 12B Instruct с BGE-M3 прошёл семь синтетических сценариев. Отдельный набор из восьми записей использует проверенные страницы PDF и два фактических выхода Oracle. Контролируемые изменения утверждений, включая неверный зазор, усечённую процедуру и неопределённую применимость, обозначены в полях происхождения. В отдельной экспертной очереди решения остаются пустыми. [Вход оценки](../reports/rag_generation_finalization/judge_real_cases.jsonl) · [Экспертная очередь](../reports/rag_generation_finalization/expert_judge_calibration.jsonl)

```bash
RAG_JUDGE_MODEL=gemma-3-12b bash scripts/run_rag_judge_gpu.sh "$WORK/judge-finalization" "$SERVER" \
  reports/rag_generation_finalization/judge_real_cases.jsonl
```

Runner сначала повторяет базовую калибровку и записывает `calibration.json`. При её прохождении сохраняет `metrics.json` и `expert_review.jsonl` для восьми случаев. Контролируемые пары и два реальных выхода следует сверить с предложенными критериями до оценки новых ответов. Высокая Faithfulness отдельных фраз может сочетаться с пропуском обязательного шага. Проверка применимости по точной модели и уместности отказа остаётся в рубрике эксперта.

При оценке нескольких конфигураций можно включить в `evaluate_rag_answers.py` опцию `--reuse-context-scores`. Она переиспользует конечное значение Context Recall или Precision только внутри одной сессии оценщика при полном совпадении вопроса, эталона и порядка фактических фрагментов. Ответы генераторов и другие метрики в этот кэш не входят. Флаг `cache_hit` различает переиспользование и отдельный вызов судьи. [Проверка исторических входов](../reports/rag_generation_finalization/judge_input_audit.json)
