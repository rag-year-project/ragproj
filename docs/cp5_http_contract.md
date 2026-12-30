# Проекция мультимодального ответа на HTTP-контракт CP4

`yearproj.cp5.http_contract.project` принимает результат `yearproj.cp5.multimodal.live` и возвращает два JSON-совместимых объекта. Первый соответствует `ForwardResponse` из ветки `checkpoint-4-final`. Второй содержит данные визуальных доказательств для отдельной передачи. Контракт существующего маршрута `/forward` и его настройки по умолчанию остаются прежними.

```python
from yearproj.cp5.http_contract import project
from yearproj.cp5.multimodal import live

trace = live(retriever, query, generator, kind="mixed")
forward_payload, visual_payload = project(
    trace,
    retriever="bm25",
    generator_model=generator.model_id,
    corpus_version="v2",
    query=query,
    models_by_doc=published_models,
)
```

Для HTTP-ответа сервис передаёт `forward_payload` в `ForwardResponse.model_validate`. Визуальный объект содержит `schema_version`, ID документов и страниц, SHA-256 исходных PDF и растров, нормализованные координаты вырезок и соответствие визуальных ID утверждениям. При наличии визуальной ссылки или визуального запроса устанавливается `visual_check_required`. Координаты предсказанной области имеют `bbox_verified: false`, а `semantic_verified: false` отражает отсутствие оценки смысловой корректности. Локальные пути, встроенные JPEG и сырые трассы исключены из выходной схемы.

`pdf_url`, `source_span` и `page_span` остаются `null`, поскольку трасса CP5 не предоставляет опубликованный URL или проверенные интервалы текста. Модели источников берутся из явно переданных метаданных по процитированным документам. Утверждения получают `conditional: true`, если подтверждённая маршрутом модель и переданные метаданные не позволяют установить соответствие всех источников запрошенной модели. Токены берутся из фактической генерации, а при отсутствии вызова модели остаются `null`. При раннем уточнении от маршрутизатора этапы контекста, генерации и валидации пропущены и в HTTP-схеме получают нулевую длительность. В остальных случаях адаптер требует замер каждого этапа. Технический сбой трассы передаётся через `GeneratorError` для обработки по правилам CP4.

Форма проверена строгой Pydantic-валидацией класса `ForwardResponse` непосредственно из `origin/checkpoint-4-final`. Проверки в текущей ветке запускаются командой ниже.

```powershell
uv run --no-sync python -m unittest discover -s tests -p test_cp5_http_contract.py
```
