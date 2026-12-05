# Лексический поиск по страницам PDF

Лексическое ядро принимает проверенные страницы, строит два индекса и
возвращает ранжированные страницы. Загрузку, поиск и метрики можно
использовать независимо. Для первого прогона нужны
`corpus_manifest.json` и `corpus_pages.jsonl` из одной версии корпуса.
Проверенный снимок опубликован в [PR №2, коммит `dfbb7cb`](https://github.com/rag-year-project/ragproj/tree/dfbb7cbde06b3d43cf35233b0660d0ce8f858c7f/data/jsons).
Получайте оба файла по этому коммиту и храните их отдельно от рабочей
копии. SHA-256 проверенного JSONL:

```text
4b8a81a6bad0a93d8df4f19a2f798bca24b35739f57f8f670183f8bd2c9812d1
```

## Окружение

Проект использует Python 3.12 и `uv` с закреплённым `rank-bm25==0.2.2`.
Для TF-IDF нужен `scikit-learn`. Полный набор тестов проверен на
Python 3.12 со `scikit-learn==1.8.0`, `scipy==1.17.0` и
`numpy==2.3.5`. В текущем Draft PR lock-файл устанавливает зависимости
BM25, а `scikit-learn` в нём отсутствует. До слияния нужно согласовать
его добавление, обновить lock-файл и повторить проверку в чистой среде.

Локальный прогон использовал уже установленный `scikit-learn` системного
Python и модуль `rank_bm25.py` из проектной `.venv`. Если интерпретатор
с `scikit-learn` доступен как `python`, из корня репозитория:

```sh
uv sync --locked --no-install-project
rank_overlay=$(mktemp -d)
rank_module=$(.venv/bin/python -B -c 'import rank_bm25; print(rank_bm25.__file__)')
ln -s "$rank_module" "$rank_overlay/rank_bm25.py"
export PYTHONPATH="$PWD/src:$rank_overlay"
python -B -m unittest discover -s tests
```

Если обе библиотеки уже доступны одному интерпретатору, достаточно
`PYTHONPATH=src python -B -m unittest discover -s tests`.

## Загрузка и поиск

Задайте переменные `CORPUS_MANIFEST` и `CORPUS_PAGES` с путями к
проверенным файлам. Пример ниже строит индексы один раз и использует
их для глобального и фильтрованного поиска.

```python
from os import environ

from yearproj.corpus_loader import load_corpus
from yearproj.lexical_retrieval import BM25Retriever
from yearproj.tfidf_retrieval import TfidfRetriever

corpus = load_corpus(environ["CORPUS_MANIFEST"], environ["CORPUS_PAGES"])
bm25 = BM25Retriever(corpus.pages, k1=1.5, b=0.75, epsilon=0.25)
tfidf = TfidfRetriever(corpus.pages)

for retriever in (bm25, tfidf):
    global_hits = retriever.search("water filter", top_k=3)
    document_hits = retriever.search("water filter", top_k=3, doc_id="MAN-16")
    for hit in (*global_hits, *document_hits):
        print(hit.rank, hit.doc_id, hit.page_num, hit.page_id, hit.score)
```

- `load_corpus()` возвращает `Corpus` с документами, страницами и
  отчётом валидации. Проверяются формат, канонические ID, физические
  номера страниц с 1, дубли и покрытие манифеста. При критической
  ошибке строгий режим поднимает `CorpusValidationError`. Отдельный
  режим `diagnostic=True` возвращает допустимые страницы и отчёт.
- Единица индексации — `Page` с ключом `(doc_id, page_num)`.
  Оба ретривера исключают страницы без токенов из индекса,
  сохраняя их в загруженном корпусе. Число исключений доступно
  в `excluded_page_count`.
- `SearchResult` содержит `doc_id`, `page_num`, `page_id`, исходный
  `text`, числовой `score` и `rank` с 1. Фильтр выбирает кандидатов
  по точному ID и сохраняет глобальный индекс и оценки. Он уместен,
  когда нужный документ известен на входе.
- Оба метода используют `re.findall(r"\\w+", text.lower())` для
  страниц и запросов. BM25 применяет `BM25Okapi` с насыщением TF,
  нормализацией длины, глобальной IDF и указанными выше параметрами.
  TF-IDF использует униграммы, линейную TF, сглаженную
  `IDF = ln((1 + N) / (1 + df)) + 1` и L2-нормировку. Косинус
  равен скалярному произведению нормированных разреженных векторов.
- При равных оценках порядок задают числовой MAN ID и номер страницы.
  Запрос без общих токенов с кандидатами даёт пустой список. Если
  пересечение есть, среди кандидатов могут остаться страницы с
  нулевым score, а у BM25 и с отрицательным. Неизвестный `doc_id`
  и недопустимый `top_k` вызывают `ValueError`. Оценки двух моделей
  принадлежат разным шкалам.

## Метрики качества

Передавайте подтверждённые эталонные ключи. Одну страницу задаёт
пара `(doc_id, page_num)`, несколько релевантных страниц — коллекция
таких пар. Для отсутствующей разметки передайте `None`.

```python
from collections.abc import Iterable

from yearproj.lexical_retrieval import SearchResult
from yearproj.retrieval_metrics import (
    PageKey,
    QuestionMetrics,
    RetrievalSummary,
    aggregate_metrics,
    evaluate_question,
)


def measure(
    hits: Iterable[SearchResult],
    relevant_pages: Iterable[PageKey] | None,
) -> QuestionMetrics | None:
    """Оценить один вопрос по подтверждённым ключам страниц."""
    ranked = ((hit.doc_id, hit.page_num) for hit in hits)
    return evaluate_question(ranked, relevant_pages)


def summarize(
    cases: Iterable[
        tuple[Iterable[SearchResult], Iterable[PageKey] | None]
    ],
) -> RetrievalSummary:
    """Усреднить метрики и посчитать вопросы с пропущенным эталоном."""
    return aggregate_metrics(
        measure(hits, relevant_pages) for hits, relevant_pages in cases
    )
```

`Recall@k` делит число уникальных релевантных ключей в первых
`k` результатах на число всех уникальных эталонных ключей.
`RR@10` равен обратному рангу первого совпадения в top-10 или
нулю при промахе. `MRR@10` — среднее RR@10 по размеченным вопросам.
Промахи входят в средние, а вопросы без разметки считаются отдельно.
При отсутствии оценённых вопросов средние равны `None`. Дубли
в выдаче отклоняются, чтобы сохранить исходные ранги.

## Ограничения проверенного снимка

Строгая загрузка и функциональный поиск проверены на 85 PDF и 5 022
страницах. Оба индекса включили 4 971 страницу. Эти проверки
подтверждают работоспособность конвейера. Оценка релевантности
потребует подтверждённой пилотной разметки. Качество лексического
поиска зависит от совпадения токенов и качества извлечённого текста.
Табличная и пространственная структура схем частично теряется,
языковое несовпадение и остаточные ошибки OCR ограничивают покрытие.
