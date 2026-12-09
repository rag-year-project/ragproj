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
| Context Recall и Context Precision | Выбранные фрагменты и полный разрешимый эталон. Для частичного эталона требуется отдельная строка `resolvable_reference`. Для ошибки генерации метрики остаются вычислимы при наличии сохранённого контекста. |
| Answer Relevancy | Содержательный `answered` для ожидаемого `answerable`. Частичные ответы, уточнения и отказ остаются отдельной рубрикой. Используются LLM и embedding-модель. |

В отчёте для каждой метрики есть среднее, число конечных измерений и причины исключения. Без доступного judge, подходящего эталона, применимого статуса, валидного ответа или результата измерения значение остаётся `null`. RAGAS измеряет качество по собственной рубрике. Корректность физических ссылок, чисел, обязательных предупреждений, применимость к точной модели и обоснованность уточнения проверяет эксперт.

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
PYTHONPATH=src .tmp/rag-judging/venv/bin/python scripts/evaluate_rag_answers.py RUN.jsonl \
  --judge-url http://127.0.0.1:8081/v1 --judge-model LOCAL_JUDGE \
  --judge-revision MODEL_REVISION_OR_SHA256 \
  --embedding-url http://127.0.0.1:8082/v1 --embedding-model LOCAL_EMBEDDINGS \
  --embedding-revision EMBEDDING_REVISION_OR_SHA256 \
  --output metrics.json --expert-queue expert_review.jsonl
```

Локальное окружение поднимает OpenAI-совместимые `chat/completions` и `embeddings` на указанных адресах. Укажите точную ревизию или SHA‑256 используемых весов. Режим Instructor MD_JSON выбран для серверов без поддержки `response_format`. Скрипт обрабатывает запросы последовательно, измеряет время метрики и фиксирует тип ошибки. RAGAS-телеметрия выключена, адреса ограничены loopback, перенаправления и прокси окружения отключены. При отсутствии embedding-сервера можно убрать обе опции embedding. Три метрики доступны через judge, Answer Relevancy останется `null`. Для первого реального прогона можно ограничить одну метрику через `--metrics faithfulness` и явно выбрать `--limit`.

Документация используемых интерфейсов

- [Faithfulness](https://github.com/vibrantlabsai/ragas/blob/v0.4.4/docs/concepts/metrics/available_metrics/faithfulness.md)
- [Context Recall](https://github.com/vibrantlabsai/ragas/blob/v0.4.4/docs/concepts/metrics/available_metrics/context_recall.md)
- [Context Precision](https://github.com/vibrantlabsai/ragas/blob/v0.4.4/docs/concepts/metrics/available_metrics/context_precision.md)
- [Answer Relevancy](https://github.com/vibrantlabsai/ragas/blob/v0.4.4/docs/concepts/metrics/available_metrics/answer_relevance.md)

## Ревью человека

Заполните значения `0`, `1`, `2` или `null` для проверенных утверждений, компонентов и ожидаемого действия по [протоколу проекта](rag_evaluation_protocol.md). Указывайте оценку каждой восстановленной цитаты в порядке ответа. Для утверждения заполните `review_status: approved`, `reviewer` и `reviewed_at`. Структура очереди позволяет получить оценки через существующие `AnswerReview`, `ClaimReview` и `score_answer` командой выше с `--human-reviews REVIEWED.jsonl`. Агрегация в отчёте сохраняет знаменатель каждого критерия по split и configuration. Автоматическое утверждение отсутствует.

### Проектная метрика GASR для обсуждения

Единица измерения — вопрос с известным ожидаемым поведением. Для вопроса определите набор применимых условий экспертной проверки:

1. Выбран правильный исход, включая достаточный ответ, частичный ответ, уточнение или отказ.
2. Все разрешимые обязательные компоненты явно покрыты, проверяемые утверждения полностью корректны и следуют из реально переданного контекста.
3. Утверждения имеют корректные цитаты с привязкой к физической странице. Оценка Citation Coverage равна 1.
4. Применимость к модели подтверждена или отражена в условном ответе. Полезное уточнение или обоснованный отказ оценены по рубрике, если применимо.

Для уточнения или отказа без утверждений условия о фактах и цитатах неприменимы. Для частичного ответа условие полноты распространяется на все разрешимые компоненты, а ожидаемое поведение включает ясное обозначение ограничений. Для каждой применимой экспертной шкалы требуется 2 из 2. Если хотя бы одно условие выполнено частично или нарушено, вопрос получает 0. При подтверждении всех применимых условий вопрос получает 1. При любом неизвестном применимом суждении результат остаётся `null`. GASR равен доле единиц среди оценённых вопросов с публикацией знаменателя и раздельных срезов. Технические сбои показываются отдельным показателем доступности. GASR предлагается как дополнительная метрика и требует утверждения протокола.
