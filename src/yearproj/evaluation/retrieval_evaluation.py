"""Парный прогон BM25 и TF-IDF на одинаковом бенчмарке.

Запуск связывает проверенный корпус, ретриверы и независимые метрики.
В глобальный поиск передаётся только вопрос. Эталон участвует
исключительно в оценке, после получения выдачи.
"""

import argparse
import json
import platform
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from statistics import median
from time import perf_counter_ns

from yearproj.corpus.corpus_loader import Corpus, load_corpus
from yearproj.retrieval.lexical_retrieval import BM25Retriever, LexicalRetriever
from yearproj.retrieval.tfidf_retrieval import TfidfRetriever

from .retrieval_benchmark import Benchmark, load_benchmark
from .retrieval_metrics import QuestionMetrics, aggregate_metrics, evaluate_question

_BM25_PARAMETERS = {"k1": 1.5, "b": 0.75, "epsilon": 0.25}


def _versions() -> dict[str, str | None]:
    """Зафиксировать Python и версии установленных библиотек поиска."""
    versions: dict[str, str | None] = {"python": platform.python_version()}
    for package in ("rank-bm25", "numpy", "scipy", "scikit-learn"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            # Импорт отдельного модуля возможен без метаданных пакета.
            versions[package] = None
    return versions


def _run_model(
    retriever: LexicalRetriever,
    benchmark: Benchmark,
    top_k: int,
    score_confirmed: bool,
    primary_ids: frozenset[str],
) -> dict[str, object]:
    """Собрать выдачи, времена запросов и отчёт одной модели.

    Args:
        retriever: Готовый индекс с общим контрактом search.
        benchmark: Вопросы, проверенные на том же корпусе.
        top_k: Общая глубина выдачи.
        score_confirmed: Вычислять метрики по подтверждённым строкам.
        primary_ids: Вопросы основного набора в составе расширенного.

    Returns:
        Индивидуальные выдачи, макроагрегация и медиана задержек в нс.
    """
    rows: list[dict[str, object]] = []
    metrics: list[QuestionMetrics | None] = []
    timings: list[int] = []
    primary_metrics: list[QuestionMetrics | None] = []
    primary_timings: list[int] = []
    for question in benchmark.questions:
        # Не передаём doc_id из эталона, чтобы поиск оставался глобальным.
        start = perf_counter_ns()
        hits = retriever.search(question.question, top_k=top_k)
        elapsed = perf_counter_ns() - start
        timings.append(elapsed)

        gold = question.relevant_pages if score_confirmed else None
        score = None
        if gold is not None:
            ranking = ((hit.doc_id, hit.page_num) for hit in hits)
            score = evaluate_question(ranking, gold)
        metrics.append(score)
        if question.q_id in primary_ids:
            primary_metrics.append(score)
            primary_timings.append(elapsed)
        rows.append({
            "q_id": question.q_id,
            "question": question.question,
            "annotation_status": question.annotation_status,
            "query_ns": elapsed,
            "relevant_pages": gold,
            "metrics": asdict(score) if score is not None else None,
            "hits": [
                {
                    "doc_id": hit.doc_id, "page_num": hit.page_num,
                    "page_id": hit.page_id, "rank": hit.rank, "score": hit.score,
                }
                for hit in hits
            ],
        })

    # Технический режим сохраняет выдачи и времена без метрик качества.
    report: dict[str, object] = {
        "summary": asdict(aggregate_metrics(metrics)) if score_confirmed else None,
        "median_query_ns": median(timings),
        "queries": rows,
    }
    if primary_ids:
        report["primary"] = {
            "summary": asdict(aggregate_metrics(primary_metrics)) if score_confirmed else None,
            "median_query_ns": median(primary_timings),
        }
    return report


def run_evaluation(
    corpus: Corpus,
    benchmark_path: str | Path,
    *,
    top_k: int = 10,
    score_confirmed: bool = False,
    corpus_revision: str | None = None,
    code_revision: str | None = None,
    expected_sha256: Mapping[str, str] | None = None,
    primary_benchmark_path: str | Path | None = None,
) -> dict[str, object]:
    """Построить оба индекса и выполнить сопоставимый глобальный прогон.

    Args:
        corpus: Корпус после успешного строгого load_corpus.
        benchmark_path: CSV с вопросами и эталонами для этого корпуса.
        top_k: Глубина поиска от 10 для расчёта согласованных метрик.
        score_confirmed: Явно разрешить оценку только подтверждённых строк.
        corpus_revision: Идентификатор версии корпуса для отчёта.
        code_revision: Идентификатор версии кода для отчёта.
        expected_sha256: Ожидаемые хеши входов по ключам manifest, pages,
            benchmark и primary. Сверяются перед индексацией.
        primary_benchmark_path: CSV основного набора, строки которого
            полностью совпадают с соответствующими строками расширенного.

    Returns:
        Машиночитаемый отчёт с параметрами, хешами и выдачами моделей.

    Raises:
        ValueError: Некорректный корпус, бенчмарк, глубина или несовпадение хешей.
    """
    if type(top_k) is not int or top_k < 10:
        raise ValueError("top_k должен быть целым числом не меньше 10")
    if not corpus.report.ready_for_experiment:
        raise ValueError("Требуется корпус, прошедший строгую валидацию")
    # Привязка к фактическому манифесту исключает оценку чужих страниц.
    benchmark = load_benchmark(benchmark_path, corpus.documents)
    if not benchmark.questions:
        raise ValueError("Бенчмарк не содержит вопросов")
    hashes = {**corpus.report.sha256, "benchmark": benchmark.sha256}
    primary_q_ids: list[str] = []
    if primary_benchmark_path is not None:
        primary = load_benchmark(primary_benchmark_path, corpus.documents)
        if not primary.questions:
            raise ValueError("Основной бенчмарк не содержит вопросов")
        expanded = {row.q_id: row for row in benchmark.questions}
        for row in primary.questions:
            if expanded.get(row.q_id) != row:
                raise ValueError(f"Строка {row.q_id!r} основного набора отличается от расширенного")
            primary_q_ids.append(row.q_id)
        hashes["primary"] = primary.sha256
    primary_ids = frozenset(primary_q_ids)
    if expected_sha256 is not None:
        for name, expected in expected_sha256.items():
            if hashes.get(name) != expected:
                raise ValueError(f"SHA-256 {name} не совпадает с ожидаемым")

    started_at = datetime.now(UTC).isoformat(timespec="seconds")
    start = perf_counter_ns()
    bm25 = BM25Retriever(corpus.pages, **_BM25_PARAMETERS)
    bm25_build_ns = perf_counter_ns() - start
    start = perf_counter_ns()
    tfidf = TfidfRetriever(corpus.pages)
    tfidf_build_ns = perf_counter_ns() - start

    report: dict[str, object] = {
        "format_version": 1,
        "started_at_utc": started_at,
        "mode": "global",
        "score_confirmed": score_confirmed,
        "top_k": top_k,
        "corpus_revision": corpus_revision,
        "code_revision": code_revision,
        "hashes": hashes,
        "versions": _versions(),
        "documents": len(corpus.documents),
        "pages": len(corpus.pages),
        "benchmark_size": len(benchmark.questions),
        "confirmed_questions": sum(
            row.annotation_status == "confirmed" for row in benchmark.questions
        ),
        "models": {
            "bm25": {
                "parameters": dict(_BM25_PARAMETERS),
                "index_build_ns": bm25_build_ns,
                "indexed_pages": len(corpus.pages) - bm25.excluded_page_count,
                **_run_model(bm25, benchmark, top_k, score_confirmed, primary_ids),
            },
            "tfidf": {
                "parameters": {
                    "ngram_range": [1, 1], "min_df": 1, "smooth_idf": True,
                    "sublinear_tf": False, "norm": "l2",
                },
                "index_build_ns": tfidf_build_ns,
                "indexed_pages": len(corpus.pages) - tfidf.excluded_page_count,
                **_run_model(tfidf, benchmark, top_k, score_confirmed, primary_ids),
            },
        },
    }
    if primary_ids:
        report["primary_q_ids"] = primary_q_ids
    return report


def save_evaluation(result: Mapping[str, object], path: str | Path) -> None:
    """Записать JSON-отчёт в новый файл.

    Args:
        result: Отчёт парного запуска.
        path: Путь к новому файлу.

    Raises:
        FileExistsError: По указанному пути уже есть файл.
        ValueError: В отчёте есть нечисловые оценки NaN или бесконечности.
    """
    # Сериализация перед открытием файла исключает частичный вывод при NaN.
    payload = json.dumps(dict(result), ensure_ascii=False, indent=2, allow_nan=False)
    with Path(path).open("x", encoding="utf-8") as output:
        output.write(payload + "\n")


def main(argv: Sequence[str] | None = None) -> None:
    """Выполнить прогон из CLI и сохранить JSON без перезаписи отчёта.

    Args:
        argv: Аргументы CLI или None для чтения командной строки.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--pages", type=Path, required=True)
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--primary-benchmark", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--corpus-revision")
    parser.add_argument("--code-revision")
    inputs = ("manifest", "pages", "benchmark", "primary")
    for name in inputs:
        parser.add_argument(f"--{name}-sha256", help="Ожидаемый SHA-256 входа")
    parser.add_argument(
        "--score-confirmed", action="store_true",
        help="Посчитать метрики только по подтверждённым вопросам",
    )
    args = parser.parse_args(argv)

    try:
        corpus = load_corpus(args.manifest, args.pages)
        expected = {
            name: digest for name in inputs
            if (digest := getattr(args, f"{name}_sha256")) is not None
        }
        result = run_evaluation(
            corpus, args.benchmark, top_k=args.top_k,
            score_confirmed=args.score_confirmed,
            corpus_revision=args.corpus_revision, code_revision=args.code_revision,
            expected_sha256=expected,
            primary_benchmark_path=args.primary_benchmark,
        )
        save_evaluation(result, args.output)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
