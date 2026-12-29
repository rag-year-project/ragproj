# Воспроизведение CP5 на Windows и WSL

### Автономный запуск на подготовленном ноутбуке

В Проводнике откройте `scripts` и дважды нажмите **run_cp5_full.cmd**. Для запуска из PowerShell из корня проекта используйте следующую команду.

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\run_cp5_full.ps1
```

Для короткой проверки добавьте `-Smoke`. Она использует отдельный каталог `outputs/cp5-smoke`, проверяет корпус, восстанавливает текстовые выдачи, запускает каждую визуальную модель на 6 страницах и 3 вопросах, затем генерирует B для V084. Пилотные ранги не включаются в общую таблицу поиска.

Запускатель использует `.tmp/visual-gpu/Scripts/python.exe`, локальный кеш HF, CUDA с BF16, WSL Ubuntu и закреплённые веса llama.cpp. Установка и синхронизация среды не нужны. Перед запуском подключите питание и оставьте ноутбук без перехода в сон. Освободите GPU и порт 18085. Проверки требуют минимум 4 ГиБ свободного диска и 6 ГиБ свободной видеопамяти. При конкуренции за память возможен сбой даже после проверки. Скрипт не закрывает другие приложения.

**Что выполняется**. На 74 вопросах development воспроизводятся 9 архивных текстовых выдач с проверкой хешей. Времена текстового поиска взяты из архива. ColPali и ColQwen2 последовательно индексируют 4969 общих страниц и добавляют 51 страницу без текста. Для каждого пула выполняются Oracle, Routed и End-to-End. На общем пуле каждая визуальная модель объединяется с BM25 и E5 через RRF с глубиной 10, k = 60 и равными весами. Для 444 ответов End-to-End зафиксированы A/B/C на BM25, D1 на ColPali, D2 на ColQwen2 и E на E5 + ColQwen2. Лимит составляет две страницы и 384 выходных токена. Сервер запускается только для генерации и останавливается после неё. Общая оценка времени приблизительна, ETA внутри индексации, поиска и генерации рассчитывается по фактической скорости.

**Как продолжить**. Для остановки нажмите Ctrl+C и дождитесь завершения. Повторите тот же запуск. Сохранённые этапы проверяются по SHA-256. Индекс продолжается с последнего записанного шарда, при прерывании может повториться обработка до 24 страниц. Поиск и генерация сохраняют каждый завершённый вопрос. Сбой соединения останавливает запуск до повтора. Невалидный ответ, усечение и превышение бюджета фиксируются как отдельные исходы. При изменении конфигурации незавершённый запуск блокируется. Чтобы начать заново, сохраните старый каталог под другим именем. Для повторного просмотра готового результата модели не загружаются.

**Результат**. Весь полный прогон хранится в `outputs/cp5-full`. Для следующего анализа откройте `SUMMARY.md` и `summary.json`, затем `tables/scores.csv`, `tables/ranks.csv` и парные сравнения в `comparisons`. Исходные данные эксперимента находятся в `baseline`, `indexes`, `search`, `runs`, `contexts`, `generation` и `answers`. Смотрите также `config.json`, `progress.json`, `logs/run.log`, `logs/server.log` и при техническом сбое `generation/<вариант>/errors.jsonl`. Статусы и проверка формата не заменяют экспертную оценку содержания. Она остаётся отдельным этапом.

Работайте из корня проекта в отдельных каталогах. Входы описаны в [протоколе](cp5_evaluation.md) и [сборке корпуса](cp5_visual_corpus.md). Ветки уже объединены. Нужны PDF v2, chunks, E7 для живого поиска и проверенный выпуск в `outputs/cp5`. Контрольные суммы доступны в [fingerprints.json](../reports/cp5/final/measurements/fingerprints.json). Исторические результаты используют собственный lock. Replay сверяет их с опубликованными хешами, сохраняя исходный lock в метаданных. Для пересчёта берётся текущий lock. Сравнение двух каталогов по-прежнему требует совпадения controls.

### Подготовка Windows

```powershell
$env:UV_PROJECT_ENVIRONMENT='.tmp/visual-gpu'
uv sync --locked --extra dense --extra eda
$py='.tmp/visual-gpu/Scripts/python.exe'
uv pip install --python $py --no-deps 'https://download-r2.pytorch.org/whl/cu126/torch-2.8.0%2Bcu126-cp312-cp312-win_amd64.whl#sha256=f6c79eac0018f9d131479ee1b7a68edb030619a316bfbc69275043aa4f338e4c'
$env:OMP_NUM_THREADS='3'
$env:OPENBLAS_NUM_THREADS='1'
$r='outputs/reproduce-visual'
& $py -m yearproj.cp5.baselines $r
$paths=(Get-ChildItem "$r/visual-*").FullName
& $py -m yearproj.cp5.tables --contrasts "$r/tables" $paths
```

Это отдельное окружение CPython 3.12 x64. Единственная замена после sync — официальное колесо torch 2.8.0+cu126 с проверкой SHA-256. Повторный sync восстановит CPU-сборку. Для CPU используйте отдельное окружение с теми же extras без замены torch. При повторном запуске на Windows сохраняйте исходные окончания строк файлов, входящих в controls. Для чистого checkout с другим хешем lock воспроизводите baseline и импорты в одном checkout.

### Короткий пилот

Команды предполагают уже скачанные [ColPali](cp5_colpali.md) и [ColQwen2](cp5_colqwen.md). Первое получение весов требует сети и явного флага `--download` при вызове engine. Для повторного запуска используйте локальный кеш. Корень индекса может существовать, каталоги результатов должны быть новыми. При остановке между батчами движок проверяет уже записанные шарды и продолжает с отсутствующих ID. На один индекс допускается один писатель.

```powershell
foreach ($m in 'colqwen','colpali') {
  & $py -m yearproj.cp5.engine $m "$r/end_to_end-common" "$r/index-$m" "$r/$m" --device cuda --pilot reports/cp5/final/pilot.json
  if ($LASTEXITCODE) { throw $m }
  & $py -m yearproj.cp5.engine $m "$r/end_to_end-rendered" "$r/index-$m" "$r/$m-plus" --device cuda --pilot reports/cp5/final/pilot-plus.json
  if ($LASTEXITCODE) { throw $m }
}
& $py -m yearproj.cp5.pilot $r "$r/pilot"
& $py -m yearproj.cp5.score_pilot $r "$r/score-pilot"
& $py -m yearproj.cp5.regions prepare "$r/regions" --pages MAN-54:4 MAN-70:3 --per-page 2
& $py -m yearproj.cp5.regions visual "$r/regions" "$r/regions-colqwen" --encoder colqwen --device cuda --batch-size 1
& $py -m yearproj.cp5.regions evaluate "$r/regions" "$r/regions-colqwen"
foreach ($c in 'A','B','C') {
  & $py -m yearproj.cp5 export "$r/visual-bm25-end_to_end" "$r/$c.jsonl" --context $c
}
```

`pilot` пересекает архивный top-10 с шестью страницами. `score_pilot` отдельно получает реальные баллы из поиска до глубины корпуса, фильтрует выдачи по тем же страницам и проверяет RRF и min-max. Нужны E7, закреплённые E5 NPZ и снимок E5. См. также [стресс-тест](cp5_robustness.md), [поиск по областям](cp5_regions.md) и [гибридный поиск](cp5_fusion.md).

### Генерация

После завершения процессов ретриверов запустите в WSL `bash scripts/cp5_vlm.sh`. Версия CPU запускается с аргументом `cpu`. Скрипт проверяет SHA-256 GGUF и Q8_0 проектора, версию llama.cpp и слушает только loopback. Укажите CP5_LLAMA_ROOT, если сборка находится вне `~/rag-gpu-local`. Вес из [официального снимка Qwen3-VL-8B](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct-GGUF/tree/f982a07559d4a2f6c8744d840bf6fccab30eea96) находится в `weights`, проектор `mmproj-Qwen3VL-8B-Instruct-Q8_0.gguf` — в `outputs/cp5-models`. Команды клиента рассчитаны на Windows с перенаправлением localhost в WSL, для Linux используйте Python окружения uv с extra eda.

```powershell
foreach ($c in 'B','C','A','D1','D2','E') {
  $f=if ($c -in 'A','B','C') { "$r/$c.jsonl" } else { "$r/pilot/$c.jsonl" }
  & $py -m yearproj.cp5.multimodal $f $c.Substring(0,1) "$r/v3-$c" --max-pages 1 --max-tokens 384 --ids V075 V084 V001
}
& $py -X utf8 -m yearproj.pipeline.multimodal 'Как по инструкции Ballu UHB-1500 ориентируют водяной резервуар перед заполнением и в каком направлении открывают показанную крышку?' --text bm25 --global-text --kind image --max-pages 1
```

Ненулевой код при наличии ошибок валидации сохраняет журнал и ответы. Техническую ошибку нельзя считать содержательным отказом. Параметр `--schema-version 1` воспроизводит исходную схему, 2 ограничивает цитаты для изображений, 3 дополнительно согласует поля со статусом. Для локализованного контекста добавьте `--include-regions` на этапе export. Штатный pipeline CP4 не изменён. Без `--global-text` экспериментальный CLI применяет маршрутизацию CP4, принимает `--brand`, `--category`, `--model`. Живой визуальный CLI с `--visual colqwen --cache ... --export ...` требует полный индекс. На 12 ГиБ не совмещайте GPU-ретривер с GPU-сервером. Используйте раздельные фазы экспорта и генерации либо CPU-сервер. [Контракт API](cp5_http_contract.md).

### Полный эксперимент

Этот блок рассчитан на отдельный длительный запуск. Сначала соберите базовые экспорты командой baselines выше. Не запускайте сервер генерации до завершения индексации. Воспроизведение на новых выдачах вместо архивных описано [здесь](cp5_evaluation.md).

```powershell
foreach ($pool in 'common','rendered') {
  foreach ($m in 'colpali','colqwen') {
    foreach ($mode in 'oracle','routed','end_to_end') {
      $base="$r/visual-bm25-$mode"
      $out="$r/$pool-$m-$mode"
      & $py -m yearproj.cp5.engine $m "$r/$mode-$pool" "$r/full-index-$m" "$out-raw" --device cuda
      if ($LASTEXITCODE) { throw $out }
      & $py -m yearproj.cp5 retrieve $base "$out-raw/config.json" "$out-raw/hits.jsonl" $out
      if ($LASTEXITCODE) { throw $out }
      if ($pool -eq 'common') {
        foreach ($t in 'bm25','e5') {
          & $py -m yearproj.cp5.fusion attach $base "$r/visual-$t-$mode" $out "$out-$t" --weight 0.5 --depth 10
          & $py -m yearproj.cp5 compare "$r/visual-e5-$mode" "$out-$t" "$out-$t-vs-e5.json"
        }
      }
    }
  }
}
```

Для min-max нужны живые текстовые выдачи со score, архивные ранги для этого непригодны. При необходимости подставьте в E выбранную по development комбинацию. Для итоговых ответов после запуска сервера используйте следующий блок. Для A/B/C он сохраняет одинаковый порядок страниц. E здесь задан как кандидат.

```powershell
$source=@{A="$r/visual-bm25-end_to_end";B="$r/visual-bm25-end_to_end";C="$r/visual-bm25-end_to_end";D1="$r/common-colpali-end_to_end";D2="$r/common-colqwen-end_to_end";E="$r/common-colqwen-end_to_end-e5"}
foreach ($c in 'A','B','C','D1','D2','E') {
  $letter=$c.Substring(0,1)
  $out="$r/full-$c"
  & $py -m yearproj.cp5 export $source[$c] "$out.jsonl" --context $letter
  & $py -m yearproj.cp5.multimodal "$out.jsonl" $letter "$out-raw" --max-pages 2 --max-tokens 384
  & $py -m yearproj.cp5 generate $source[$c] "$out-raw/config.json" "$out-raw/answers.jsonl" $out
}
& $py -m yearproj.cp5 compare "$r/full-A" "$r/full-B" "$r/B-minus-A.json"
```

Оценки утверждений вводятся после проверки по [инструкции оценивания](cp5_evaluation.md). Без assessment метрики качества ответа остаются пустыми. Перед переходом к закрытому тесту разделите доступ оценщика и процесса поиска. Не передавайте closed labels, gold bbox или обязательные факты в запрос.
