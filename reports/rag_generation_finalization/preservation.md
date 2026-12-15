# Сохранность истории и воспроизводимость

## Состояние репозитория

На момент сверки открытый Draft PR №17 был единственным PR с номером 17 или новее. Его исходная ветка `baseline/rag-mvp` на сервере указывала на подтверждённый `4ece91c74c5e90a222ca978065d6f27c78124134`. Целевая ветка `baseline/dense-mvp` сохраняла `2e10ad6cebd180f62cde8ff78c7af2dbb71960b9`. Локальный исходный worktree `/workspace/work/rag-part4/repo` был чистым и оставался на `e3e74bfec084284484accf256ca10473e7f126a4`. Новая работа выполняется в отдельном worktree на `experiments/rag-generation-finalization`, начатой от `4ece91c74c5e90a222ca978065d6f27c78124134`. Сверка веток и артефактов не меняла ссылки Git. [PR №17](https://github.com/rag-year-project/ragproj/pull/17)

| PR или ветка | Удалённый HEAD |
| --- | --- |
| №10 | `d1cbb98f45743ee8cbe2c95b0def0923ef8a202a` |
| №11 | `e2bc9c6b65eaa3d6493ac302ca42a87534610551` |
| №12 | `c45400bd4bb4db7d11d35aa7844c087bd9ffd9ad` |
| №13 | `fefd2face3555521a09ebc4771056c1dc0910962` |
| №14 и `baseline/dense-mvp` | `2e10ad6cebd180f62cde8ff78c7af2dbb71960b9` |
| №15 | `9c217cf2793208baaa98b074b0385ab06c279f21` |
| №16 | `bd14f9508001a579ee66bb8c45b22ee78fac77a3` |
| №17 и `baseline/rag-mvp` | `4ece91c74c5e90a222ca978065d6f27c78124134` |
| `integration/checkpoint-3-audit` | `adc06a20cf7e48a5919180b0a86c2e74dc2f1a5d` |
| `main` | `df32b71f2a5d5fbadae2e6d512abb88c7a1b2479` |

Интервал от `e3e74bf` до `4ece91c` содержит 81 изменённый файл, 31 087 добавленных и 148 удалённых строк. Три коммита идут последовательно.

| SHA | Изменение |
| --- | --- |
| `586fef688302e4c3e2ce756b4f2183faf9acc214` | Протокол GPU-диагностики, подготовка runner и проверок экспертного допуска |
| `90f1ab2ac8aa3d8569c48713e6165841ef14a82d` | Журналы CUDA, замеры токенов, очередь экспертов и изменения программной диагностики |
| `4ece91c74c5e90a222ca978065d6f27c78124134` | Калибровка Gemma 3 12B и зафиксированные метрики RAGAS |

Проверка diff этого интервала прошла. `reports/rag_mvp`, канонические `data/jsons`, Gold v2, исходный открытый банк, `pyproject.toml` и `uv.lock` в интервале совпали побайтно. Исторический протокол и отчёты остаются источниками данных для сопоставления с новой итерацией.

## Исходный коммит аудита benchmark найден

| Свойство | Проверенное значение |
| --- | --- |
| Коммит | `83518b4756c7fd0e6dad0c729d99bc37c4013093` |
| Сообщение | `chore(evaluation): audit benchmark pilot v1 and prepare expert review` |
| Родитель | `9c217cf2793208baaa98b074b0385ab06c279f21` |
| Дерево | `d510f4189cb0483d4eb59683b33f9d4c988a15e6` |
| Существующая локальная ссылка | `refs/heads/evaluation/benchmark-pilot-review` |
| Рабочее дерево аудита | `/workspace/work/benchmark-pilot-review/repo`, чистое |
| Исходный патч | `/workspace/work/rag-part4/benchmark-audit.patch` |
| SHA-256 патча | `e8b36be1f08f20db3085e153b0eb13324013e1b12172ce56771fd39424a6723d` |

В коммите 14 путей, из них один диагностический скрипт и 13 артефактов прежнего аудита. Патч применён к точному родителю в отдельном индексе и дал тот же tree SHA. `git diff --cached --check` прошёл. Локальная ветка уже сохраняет оригинальный объект; создание новой ссылки не требовалось. Совпадение деревьев подтверждено по исходным данным, удалённой публикации аудита не было.

## Архив GPU-проверки

Все **56 файлов** из `reports/rag_gpu_iteration/SHA256SUMS` прошли локальную сверку. Контрольные суммы для закрепления источников:

| Артефакт | SHA-256 |
| --- | --- |
| `SHA256SUMS` | `8bb3794e4fa3d069abcf3e0e422af999c0e9966ab065d0a0df02e3984c08382b` |
| `summary.json` | `29d49430ac699f09d87dc1020f9a5a2c647199801c6dea9aeae0af157427b76a` |
| `judge_metrics.json` | `79567d8805331e5368904689c83627d3aef4593df90cf73dfe913e558a6d2a02` |
| `judge_gemma_calibration.json` | `110ac9e4ac3b880cfe06a92bce7c729d22311405077faf591226d92c871430cc` |
| `expert_queue.jsonl` | `a950883f6ac94b3d7f2092ecec17b4cfc9751f68a246b8a8548529dc201ae792` |

Независимое чтение JSONL подтвердило **78 записей**, включая 74 технических сбоя, 3 частичных ответа и один `insufficient_evidence`. В архиве технические исходы распределились как 59 `InvalidResponse`, 12 `truncated`, 3 `PromptBudgetError`. Это категории, записанные пайплайном, доля содержательно правильных ответов требует отдельного ревью. Рабочие GPU-прогоны охватывают 8 уникальных открытых вопросов, а не 24 уникальных вопроса из трёх журналов по восемь; 176 ещё не запускались в опубликованном рабочем GPU-режиме. [Сохранённая сводка GPU](../rag_gpu_iteration/summary.json)

На сохранённых данных Mistral NeMo прошёл 6 из 7 калибровочных сценариев, Gemma 3 12B — 7 из 7. RAGAS 0.4.4 с Gemma и BGE‑M3 дал 24 рассчитанных значения, по шесть значений Context Recall и Context Precision для каждой генеративной модели. Средние Recall равны 1,000. Средние Precision равны 0,75506 для Qwen3-VL-8B и 0,72206 для Qwen2.5-7B. Faithfulness и Answer Relevancy не имеют измеренных ответов; человеческих суждений в архиве нет. Эти числа подтверждены в сохранённых JSON, GPU-инференс в аудите не повторялся. [Калибровка Gemma](https://github.com/rag-year-project/ragproj/blob/v0.3.0/reports/rag_gpu_iteration/judge_gemma_calibration.json) · [Метрики RAGAS](../rag_gpu_iteration/judge_metrics.json)

## Runner и возобновление

`bash -n` прошёл для `bootstrap_rag_gpu.sh`, `run_qwen_gpu.sh` и `run_rag_judge_gpu.sh` на момент проверки исходного PR. В текущей среде наблюдались квота на два CPU, лимит 8 GiB памяти и отсутствие устройства NVIDIA и `nvidia-smi`. Внешний воспроизводимый запуск использует имеющийся runner. [Руководство](../../docs/rag_gpu_runner.md) · [Ноутбук GPU](../../notebooks/rag_gpu_colab.ipynb)

Журнал сверяет `run_key` и полную конфигурацию, включая хеши входов и исходных файлов, закреплённый runtime, веса и шаблон чата. Он сохраняет каждую завершённую запись и удаляет только незавершённую последнюю строку. Повтор старой конфигурации использует тот же набор входов и идентификатор запуска. Для изменённой схемы, промпта, исходного кода или модели нужен новый каталог или `RAG_RUN_TAG`. Runner пишет служебные файлы runtime в каталог выбранной конфигурации, поэтому старые архивные каталоги следует использовать только как входы для чтения. Режим `full` требует экспертного допуска выбранной конфигурации по Oracle и рабочим результатам. [Проверка допуска](../../scripts/verify_rag_gpu_review.py) · [Журнал](../../scripts/rag_run_journal.py)

Проверку хеша архива можно повторить из корня worktree:

```sh
(cd reports/rag_gpu_iteration && sha256sum --quiet -c SHA256SUMS)
git diff --check e3e74bfec084284484accf256ca10473e7f126a4..4ece91c74c5e90a222ca978065d6f27c78124134
bash -n scripts/bootstrap_rag_gpu.sh
bash -n scripts/run_qwen_gpu.sh
bash -n scripts/run_rag_judge_gpu.sh
```
