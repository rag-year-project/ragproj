# Корпус инструкций v2.3

Для штатного лексического поиска рекомендован [corpus v2](../v2/README.md). Здесь хранятся дополнения экспериментального снимка E7 со всеми тремя механизмами. Чтобы восстановить его страницы и манифест с опубликованными SHA-256, выполните `uv run --locked --extra eda python -m yearproj.corpus_release_audit --variant v2_3 --output .tmp/variants/v2_3`. [Подключение основного выпуска](../../../docs/corpus_final.md). Параметры сборки сохранены в [release.json](release.json), результаты сравнения с v2 — в [отчёте](https://github.com/rag-year-project/ragproj/blob/v0.3.0/reports/retrieval_expansion/summary.md).

## Что входит в выпуск

| Файл | Содержание |
|---|---|
| [technical_lexicon.json](technical_lexicon.json) | Технические понятия, русские и английские формы, область применения, цитаты и статус проверки. |
| [section_mapping.jsonl](section_mapping.jsonl), [section_reconciliation.json](section_reconciliation.json) | Физические страницы, интервалы разделов, источники и сверка печатных номеров. |
| [page_expansions.jsonl](page_expansions.jsonl) | Фрагменты, добавленные в опубликованный снимок, и их происхождение. |
| [expansion_diagnostics.jsonl](expansion_diagnostics.jsonl), [quality_summary.json](quality_summary.json) | Отклонённые совпадения, покрытие, изменение длины, частот токенов и частот по страницам. |
| [device_feature_matrix.jsonl](device_feature_matrix.jsonl), [document_relations.jsonl](document_relations.jsonl), [feature_applicability.jsonl](feature_applicability.jsonl), [matrix_diagnostics.jsonl](matrix_diagnostics.jsonl) | Различительные признаки и связи инструкций, область применимости и источники наблюдений. |
| [retrieval_comparison.json](retrieval_comparison.json), [matrix_evaluation.json](matrix_evaluation.json) | Ранжирование, парные метрики, замеры производительности и оценка пилота различения устройств. |
| [SHA256SUMS](SHA256SUMS) | Хеши детерминированных артефактов сборки. Итоги с замерами времени хешируются отдельно в [evaluation.SHA256SUMS](evaluation.SHA256SUMS). |

## Исходный текст и цитаты

Для страницы с дополнениями возьмите первые `original_text_end` символов поля `text` по одноимённому `page_id` из `page_expansions.jsonl`. Поле `original_sha256` проверяет SHA‑256 этого префикса в UTF‑8. Для остальных страниц всё поле `text` соответствует v2. Поле `char_count` хранит исходное значение v2, длину поискового поля можно получить через `len(text)`.

Для терминов `source_span` указывает диапазон символов совпадения в оригинале. Для разделов `evidence` хранит страницу назначения закладки либо строку оглавления с печатным номером и подтверждённым сдвигом. Для признаков хранится наблюдение с физической страницей и областью применимости. Используйте исходную страницу или PDF как основание для ответа.

## Сборка и оценка

Из корня репозитория в PowerShell. Сборка сверяет хеши исторических артефактов и читает уже восстановленный текст v2. Все временные конфигурации помещаются в `.tmp`.

```powershell
uv sync --locked --extra eda
.venv/Scripts/python -m yearproj.corpus.corpus_expansion --output .tmp/v23/variants --full --reviews .tmp/v23/reviews
```

В отдельном worktree нужен чистый checkout `8828a9335b459976b0bc105b70f3d920fb895dd5` с окружением из его `uv.lock`. Основной и расширенный наборы читаются из этой ревизии. Сначала оцените E0–E7 на историческом holdout, затем соберите E9 по конфигурации из `selection.json`.

```powershell
$lexical = 'C:/path/to/lexical-worktree'
$retrievalPython = "$lexical/.venv/Scripts/python.exe"
$freeze = '.tmp/v23/variants/E8/release.json'
& $retrievalPython -I -B src/yearproj/corpus/corpus_expansion_eval.py --root . --lexical $lexical --variants .tmp/v23/variants --output .tmp/v23/dev --stage development --freeze $freeze
$base = (Get-Content -Raw .tmp/v23/dev/selection.json | ConvertFrom-Json).selected_for_e9
.venv/Scripts/python -m yearproj.corpus.corpus_expansion --variant E9 --base-for-e9 $base --output .tmp/v23/variants/E9 --full
& $retrievalPython -I -B src/yearproj/corpus/corpus_expansion_eval.py --root . --lexical $lexical --variants .tmp/v23/variants --output .tmp/v23/eval --stage final --freeze $freeze --selection .tmp/v23/dev/selection.json
```

Для повторной сборки опубликованного снимка передайте его `configuration` из `release.json` в `--variant`, а для E9 дополнительно передайте `base_for_e9`. Используйте `--full` и новый выходной каталог. Сравните `SHA256SUMS`. Доступен более строгий режим `--conservative`. Опубликованные параметры записаны в `release.json`.

## Границы проверки

Каждое лексическое дополнение привязано к исходному совпадению в допустимой категории. Часть эквивалентов предложена для поискового употребления и ожидает независимой человеческой проверки. Срабатывания в контексте отрицаний, предупреждений и ограничений отбрасываются эвристиками. Для структуры используются подтверждённые начала разделов и ограниченные интервалы в пределах одного языкового блока. Извлечение различительных признаков подтверждает цитату. Оно сохраняет неизвестную применимость и не устанавливает совместимость похожих моделей. Очереди проверки находятся в [каталоге отчётов](https://github.com/rag-year-project/ragproj/tree/v0.3.0/reports/retrieval_expansion).

Графики, примеры и сравнение выборок доступны в [ноутбуке](https://github.com/rag-year-project/ragproj/blob/v0.3.0/notebooks/corpus_expansion.ipynb).
