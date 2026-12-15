"""Проверить архив Q3, статистику аудита и повторить ключевые ранжирования."""

import argparse
import gzip
import json
from collections import defaultdict
from dataclasses import fields, replace
from math import isclose
from pathlib import Path
from statistics import mean

from evaluate_lexical_v3 import ROOT, _metrics, pilot_cases, read_csv

from yearproj.config import LEXICAL_CONFIG
from yearproj.retrieval.lexical_preprocessing import TextFeatures
from yearproj.retrieval.retrieval_v3_data import load_release
from yearproj.retrieval.staged_retrieval import SearchPlan, StagedRetriever

REPORT = ROOT / "reports/lexical_v3"


def _check(ok: bool, message: str) -> None:
    """Остановить проверку с точной причиной несоответствия."""
    if not ok:
        raise ValueError(message)


def _plan(config: dict) -> SearchPlan:
    """Восстановить план из опубликованной конфигурации."""
    return SearchPlan(**{field.name: config[field.name] for field in fields(SearchPlan)})


def verify(inputs: Path) -> None:
    """Пересчитать метрики Q3 и повторить финал, Oracle и диагностическую глубину 2."""
    release = load_release(inputs / "data/jsons")
    cases = pilot_cases(inputs, release, "Q3")
    config = json.loads((LEXICAL_CONFIG).read_bytes())
    table = read_csv(REPORT / "all_metrics.csv")
    experiment_keys = {(row["family"], row["scenario"], row["run"]) for row in table}
    _check(len(table) == 564 and len(experiment_keys) == 118, "Размер таблицы аудита")
    archive = {}
    with gzip.open(REPORT / "query_results.jsonl.gz", "rt", encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            if row["scenario"] == "Q3" and row["run"] in {"Final", "R17.oracle"}:
                archive[row["family"], row["run"], row["q_id"]] = row
    decomposition = read_csv(REPORT / "error_decomposition.csv")

    for family, selected in config["selected"].items():
        _check(selected["analyzer"] == "chars", f"Предобработка {family}")
        engine = StagedRetriever(release, family=family, analyzer=TextFeatures(ngrams="chars"),
                                 **selected["parameters"])
        plan = _plan(selected["plan"])
        final_metrics, oracle_recalls = [], []
        losses = defaultdict(float)
        expected_losses = {(row["q_id"], row["gold_doc"], int(row["gold_page"])): row["cause"]
                           for row in decomposition if row["family"] == family}
        for case in cases:
            archived = archive[family, "Final", case.q_id]
            result = engine.search(case.query, plan)
            pages = [(hit.doc_id, hit.page_num) for hit in result.pages]
            manuals = [hit.doc_id for hit in result.manuals]
            tag = f"{family}/{case.q_id}"
            _check(pages == [(hit["doc_id"], hit["page_num"]) for hit in archived["pages"]],
                   f"Постраничные ранги {tag}")
            _check(manuals == [hit["doc_id"] for hit in archived["manuals"]], f"Ранги MAN {tag}")
            _check(all(isclose(hit.score, saved["raw_score"], abs_tol=1e-12)
                       for hit, saved in zip(result.pages, archived["pages"], strict=True)),
                   f"Score страниц {tag}")
            _check(all(isclose(hit.score, saved["score"], abs_tol=1e-12)
                       for hit, saved in zip(result.manuals, archived["manuals"], strict=True)),
                   f"Score MAN {tag}")
            measured = _metrics(pages, manuals, case, result.scope, result.shortlisted, release)
            _check(measured == archived["metrics"], f"Индивидуальные метрики {tag}")
            if not case.gold:
                continue
            final_metrics.append(measured)

            # Сохраняем обычные веса запроса и статистики индекса, сужаем только область.
            weights = engine._expansion(case.query, result.scope) if plan.expand else {}
            forced = frozenset(doc for doc, _ in case.gold)
            oracle = engine._page_rank(case.query, forced, plan, weights)
            oracle_pages = {(hit.doc_id, hit.page_num) for hit in oracle[:10]}
            recall = len(oracle_pages & case.gold) / len(case.gold)
            reference = archive[family, "R17.oracle", case.q_id]["metrics"]["page_recall_10"]
            _check(isclose(recall, reference), f"Oracle {tag}")
            oracle_recalls.append(recall)

            for doc, page in case.gold:
                key = (doc, page)
                if key in pages[:10]:
                    reason = "found"
                elif key not in oracle_pages:
                    reason = "within_target"
                elif doc not in result.shortlisted:
                    reason = "excluded_target"
                else:
                    reason = "between_documents"
                _check(reason == expected_losses[case.q_id, doc, page], f"Тип потери {tag}/{key}")
                losses[reason] += 1 / len(case.gold)
        totals = next(row for row in table if (row["family"], row["scenario"], row["run"], row["slice"])
                      == (family, "Q3", "Final", "all"))
        aggregate = {
            name: mean(row[name] for row in final_metrics)
            for name in ("doc_hit_5", "page_recall_10", "page_rr_10")
        }
        aggregate["conditional_recall_doc_available_10"] = mean(
            row["page_recall_10"] for row in final_metrics if not row["stage1_miss"]
        )
        aggregate["full_miss_count_10"] = sum(row["full_miss"] for row in final_metrics)
        aggregate["full_gold_count_10"] = sum(row["page_recall_10"] == 1 for row in final_metrics)
        for name, value in aggregate.items():
            _check(isclose(value, float(totals[name])), f"Таблица {family}/{name}")
        oracle_totals = next(row for row in table
                             if (row["family"], row["scenario"], row["run"], row["slice"])
                             == (family, "Q3", "R17.oracle", "all"))
        _check(isclose(mean(oracle_recalls), float(oracle_totals["page_recall_10"])),
               f"Агрегат Oracle {family}")
        _check(isclose(sum(losses.values()), len(final_metrics)), f"Декомпозиция {family}")
        del engine

        regular = StagedRetriever(release, family=family)
        depth2 = replace(_plan(config["configs"][f"{family}/Q3/R09.1"]), depth=2)
        measures = []
        for case in cases:
            if case.gold:
                hit = regular.search(case.query, depth2)
                pages = [(page.doc_id, page.page_num) for page in hit.pages]
                metrics = _metrics(pages, [m.doc_id for m in hit.manuals], case,
                                   hit.scope, hit.shortlisted, release)
                metrics["doc_hit_at_k"] = any(doc in hit.shortlisted for doc, _ in case.gold)
                measures.append(metrics)
        expected = next(row for row in read_csv(REPORT / "document_depth.csv")
                        if (row["family"], row["manual_k"]) == (family, "2"))
        for name in ("doc_hit_at_k", "page_recall_10", "page_rr_10"):
            _check(isclose(mean(m[name] for m in measures), float(expected[name])), f"Top-2 {family}/{name}")
        del regular
        print(f"{family}: 15 ранжирований, 14 эталонов, метрики, Oracle и top-2 воспроизведены.")


def main() -> None:
    """Принять каталог отдельно подготовленных исследовательских входов."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    verify(parser.parse_args().inputs.resolve())


if __name__ == "__main__":
    main()
