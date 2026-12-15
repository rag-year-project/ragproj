"""Воспроизводимая оценка открытого банка после получения выдач."""

import argparse
import csv
import gzip
import json
from collections import Counter, defaultdict
from dataclasses import asdict
from datetime import date
from hashlib import sha256
from pathlib import Path
from statistics import mean

from yearproj.evaluation.evaluation_pipeline import (
    EvidenceGroup,
    GoldQuestion,
    PageJudgment,
    RankedRun,
    score,
)
from yearproj.evaluation.pilot_evaluation import load_gold_v2_overlay
from yearproj.retrieval.retrieval_contract import RankedHit, unique_pages
from yearproj.retrieval.staged_retrieval import Query

META = Path("data/meta")
BANK = META / "benchmark_pilot_v1/development_validation.jsonl"
REVIEW = META / "benchmark_pilot_v1_review"
DATA = META / "benchmark_finalization"
REPORT = Path("reports/benchmark_finalization")
METHODS = ("bm25", "tfidf", "e5")
METRICS = ("page_recall_10", "page_rr_10", "complete_evidence_10", "doc_hit_5")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def dump(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def write_csv(path, rows, *, fields=None):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=fields or list(rows[0]), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)


def check_splits(bank):
    owners = {}
    for row in bank.values():
        for key in (
            row["coverage_doc_id"],
            " ".join(row["question"].casefold().split()),
        ):
            if owners.setdefault(key, row["split"]) != row["split"]:
                raise ValueError(f"Пересечение частей: {key}")


def candidates():
    source = read(REVIEW / "proposals.json")
    if sha256(BANK.read_bytes()).hexdigest() != source["source"]["bank_sha256"]:
        raise ValueError("Изменилась версия банка")
    rows = list(map(json.loads, BANK.read_text(encoding="utf-8").splitlines()))
    bank = {r["id"]: r for r in rows}
    if len(bank) != len(rows):
        raise ValueError("Повтор ID")
    check_splits(bank)
    approved = load_gold_v2_overlay(REVIEW / "gold_v2_overlay.json")
    edits = read(DATA / "pdf_review.json")
    if set(edits["cases"]) != {r["id"] for r in source["cases"]}:
        raise ValueError("Неполная сверка аудита")
    priorities = {r["id"]: r["priority"] for r in source["cases"]}
    queue = []
    pdf = {r["doc_id"]: r for r in read(Path("data/jsons/v2/corpus_manifest.json"))}
    with Path("data/jsons/v2/corpus_pages.jsonl").open(encoding="utf-8") as file:
        pages = {(r["doc_id"], r["page_num"]) for r in map(json.loads, file)}
    for q, r in bank.items():
        if q in approved:
            continue
        doc = r["coverage_doc_id"]
        edit = edits["cases"].get(q, {})
        if any(e["doc_id"] != doc for g in r["evidence_sets"] for e in g):
            raise ValueError(q)
        sets = edit.get(
            "sets", [[e["page_num"] for e in g] for g in r["evidence_sets"]]
        )
        if not sets or any(
            not g or any((doc, p) not in pages for p in g) for g in sets
        ):
            raise ValueError(q)
        row = {
            "id": q,
            "split": r["split"],
            "stage": "hold"
            if edit.get("hold")
            else "duplicate"
            if edit.get("duplicate_of")
            else "pdf"
            if edit
            else "draft",
            "priority": priorities.get(q, "обычный"),
            "doc": doc,
            "question": r["question"],
            "answer": edit.get("answer", r["reference_answer"]),
            "page_sets": dump(sets),
            "modality": r["modality"],
            "visual_required": r["visual_required"],
            "catalog": edits["catalog"].get(doc, ""),
            "note": edit.get("note", ""),
            "duplicate_of": edit.get("duplicate_of", ""),
            "source": pdf[doc]["drive_url"],
            "pdf_sha256": pdf[doc]["sha256"],
        }
        row.update(
            fingerprint=sha256(dump(row).encode()).hexdigest(),
            decision="",
            reviewer="",
            date="",
            comment="",
        )
        queue.append(row)
    queue.sort(
        key=lambda r: (r["priority"] != "критический", r["stage"] == "draft", r["id"])
    )
    return bank, approved, queue


AI_STAGES = {"ai_approved", "ai_corrected"}
EXCLUDED = {"hold", "duplicate", "rejected", "needs_human_review", "ai_rejected"}


def ai_reviews():
    """Два непересекающихся диапазона MAN, решения относятся к шаблону e9189b3."""
    reviews = {}
    for filename in ("ai_a.json", "ai_b.json"):
        batch = read(DATA / filename)
        if reviews.keys() & batch.keys():
            raise ValueError("Повтор ID между рецензиями")
        reviews.update(batch)
    return reviews


def apply_ai_review(bank, queue, reviews):
    """Сохранить исходные вопросы, происхождение правок и отдельный статус человека."""
    if set(reviews) != {r["id"] for r in queue}:
        raise ValueError("Набор AI-рецензий не совпадает с очередью")
    result = []
    with Path("data/jsons/v2/corpus_pages.jsonl").open(encoding="utf-8") as file:
        pages = {(r["doc_id"], r["page_num"]) for r in map(json.loads, file)}
    sources = {
        q: (doc, source)
        for doc, source in read(DATA / "manufacturer_sources.json").items()
        for q in source["questions"]
    }
    for base in queue:
        q = base["id"]
        original = bank[q]
        review = reviews[q]
        status = review["status"]
        if (
            status not in {"approved", "corrected", "needs_human_review", "rejected"}
            or not review["reason"].strip()
        ):
            raise ValueError(f"Нет обоснованного решения {q}")
        if set(review) - {"status", "reason", "answer", "sets"}:
            raise ValueError(f"Неизвестное поле {q}")
        if q in sources:
            doc, source = sources[q]
            if doc != base["doc"] or source["corpus_sha256"] != base["pdf_sha256"]:
                raise ValueError(f"Другая редакция руководства {q}")
        resolved = q in sources and "matched_pdf" in sources[q][1]
        if (
            base["stage"] in EXCLUDED
            and status in {"approved", "corrected"}
            and not (base["stage"] == "hold" and resolved)
        ):
            raise ValueError(f"Не разрешён конфликт {q}")
        sets = review.get("sets", json.loads(base["page_sets"]))
        if (
            not isinstance(sets, list)
            or not sets
            or any(
                not isinstance(g, list)
                or not g
                or any(type(p) is not int or (base["doc"], p) not in pages for p in g)
                or len(set(g)) != len(g)
                for g in sets
            )
        ):
            raise ValueError(f"Неверные страницы {q}")
        answer = review.get("answer", base["answer"])
        before = [[e["page_num"] for e in group] for group in original["evidence_sets"]]
        changed = sets != before or answer != original["reference_answer"]
        if not answer.strip() or (status == "corrected" and not changed):
            raise ValueError(f"Некорректная правка {q}")
        if status == "approved" and changed:
            status = "corrected"
        row = {
            k: v
            for k, v in base.items()
            if k not in {"decision", "date", "reviewer", "comment", "fingerprint"}
        }
        if q in sources:
            row["note"] = (
                "Проверка производителя 13.12.2026 — " + sources[q][1]["product_url"]
            )
        row.update(
            stage="ai_" + status if status != "needs_human_review" else status,
            original_answer=original["reference_answer"],
            original_sets=dump(before),
            answer=answer,
            page_sets=dump(sets),
            ai_reason=review["reason"],
            review_source="ai",
        )
        row.update(
            fingerprint=sha256(dump(row).encode()).hexdigest(),
            decision="",
            reviewer="",
            date="",
            comment="",
        )
        result.append(row)
    return sorted(
        result,
        key=lambda r: (
            r["stage"] != "needs_human_review",
            r["priority"] != "критический",
            r["id"],
        ),
    )


def export_ai(queue, bank, output):
    """Только кандидаты. Поле human_review не повышается до approved."""
    urls = {
        q: source["product_url"]
        for source in read(DATA / "manufacturer_sources.json").values()
        for q in source["questions"]
    }
    with (output / "ai_reviewed.jsonl").open(
        "w", encoding="utf-8", newline="\n"
    ) as file:
        for row in queue:
            if row["stage"] not in AI_STAGES:
                continue
            r = bank[row["id"]]
            record = {
                k: r[k]
                for k in (
                    "id",
                    "split",
                    "question",
                    "modality",
                    "coverage_doc_id",
                    "outcome",
                    "visual_required",
                    "human_review",
                )
            }
            record.update(
                reference_answer=row["answer"],
                evidence_status="draft_sufficient_sets",
                evidence_sets=[
                    [{"doc_id": row["doc"], "page_num": p} for p in group]
                    for group in json.loads(row["page_sets"])
                ],
                pdf_sha256=row["pdf_sha256"],
                pdf_url=row["source"],
                model_context=r.get("model_context"),
                response_guidance="Ответ применим только к указанному руководству. Если модель неизвестна, уточните её или явно ограничьте ответ моделью из источника.",
                fingerprint=row["fingerprint"],
                ai_review={
                    "source": "ai",
                    "status": row["stage"].removeprefix("ai_"),
                    "reason": row["ai_reason"],
                },
            )
            if row["id"] in urls:
                record["manufacturer_url"] = urls[row["id"]]
            file.write(dump(record) + "\n")


def decisions(path, queue):
    output = {}
    if path:
        lookup = {r["id"]: r for r in queue}
        with path.open(encoding="utf-8-sig", newline="") as file:
            for row in csv.DictReader(file):
                if not row["decision"].strip():
                    continue
                q = row["id"]
                expected = lookup[q]
                if q in output or any(
                    row[k] != str(v if v is not None else "")
                    for k, v in expected.items()
                    if k not in {"decision", "reviewer", "date", "comment"}
                ):
                    raise ValueError(f"Повтор или изменение кандидата {q}")
                if (
                    row["decision"] not in {"approved", "rejected"}
                    or not row["reviewer"].strip()
                    or not row["comment"].strip()
                ):
                    raise ValueError(f"Неполное решение {q}")
                date.fromisoformat(row["date"])
                if row["decision"] == "approved" and expected["stage"] in EXCLUDED:
                    raise ValueError(f"Сначала разрешите конфликт {q}")
                output[q] = row
    return output


def reference(row, confirmed=False):
    options = tuple(
        frozenset((row["doc"], p) for p in group)
        for group in json.loads(row["page_sets"])
    )
    # Альтернативные полные комплекты не задают исчерпывающую релевантность страниц.
    judgments = (
        tuple(
            PageJudgment(k, 1, "confirmed" if confirmed else "proposed")
            for k in sorted(options[0])
        )
        if len(options) == 1
        else ()
    )
    return GoldQuestion(
        row["id"],
        judgments,
        (EvidenceGroup("answer", options, True),),
        frozenset([row["doc"]]),
        row["modality"],
    )


def validate_runs(rows, bank):
    expected = {(m, q) for m in METHODS for q in bank}
    for r in rows:
        key = r["method"], r["id"]
        if key not in expected:
            raise ValueError(f"Неожиданная или повторная выдача {key}")
        expected.remove(key)
        source = bank[r["id"]]
        if r["query"] != asdict(Query(source["question"])) or any(
            r[k] != source[k] for k in ("split", "modality")
        ):
            raise ValueError(f"Несовместимый запрос {key}")
    if expected:
        raise ValueError(f"Нет выдач: {len(expected)}")


def diagnose(gold, run, values, index):
    pages = set(unique_pages(run.hits)[:10])
    groups = [g for g in gold.groups or () if g.required and g.answerable]
    if values["complete_evidence_10"] is None:
        return "unknown"
    if values["complete_evidence_10"]:
        return "complete"

    def possible(pool):
        return all(any(opt <= pool for opt in g.alternatives) for g in groups)

    if not possible(index):
        return "index"
    scope = {k for k in index if k[0] in run.effective_scope}
    if not possible(scope):
        return "routing"
    if any(opt & pages for g in groups for opt in g.alternatives):
        return "partial"
    return "page"


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        stage = row["stage"]
        if stage in EXCLUDED:
            continue
        for label in [stage, "all_eligible"] + (
            ["ai_only"] if stage in AI_STAGES else []
        ):
            groups[row["split"], label, row["method"]].append(row)
    for (split, label, method), items in sorted(groups.items()):
        result = {"split": split, "stage": label, "method": method, "n": len(items)}
        for metric in METRICS:
            valid = [r[metric] for r in items if r[metric] is not None]
            result[metric] = round(mean(valid), 6) if valid else None
            result["n_" + metric] = len(valid)
        counts = Counter(r["result"] for r in items)
        for key in ("complete", "partial", "routing", "page", "index", "unknown"):
            result[key] = counts[key]
        yield result


def score_rows(rows, bank, queue, approved, votes, index):
    lookup = {r["id"]: r for r in queue}
    details = []
    for row in rows:
        q = row["id"]
        stage = "gold_v2"
        if q in approved:
            gold = approved[q]
        else:
            candidate = lookup[q]
            stage = votes.get(q, {}).get("decision", candidate["stage"])
            gold = reference(candidate, stage == "approved")
        run = RankedRun(
            q,
            tuple(RankedHit(**hit) for hit in row["hits"]),
            tuple(row["manual_ids"]),
            frozenset(row["effective_scope"]),
        )
        excluded = stage in EXCLUDED
        values = (
            {}
            if excluded
            else score(run, gold, allow_proposed=stage in {"draft", "pdf"} | AI_STAGES)
        )
        details.append(
            dict(
                id=q,
                split=bank[q]["split"],
                modality=bank[q]["modality"],
                stage=stage,
                method=row["method"],
                result="excluded" if excluded else diagnose(gold, run, values, index),
                **{k: values.get(k) for k in METRICS},
                target_doc=bank[q]["coverage_doc_id"],
                top10=" ".join(f"{d}/{p}" for d, p in unique_pages(run.hits)[:10]),
            )
        )
    return details


def score_replacements(bank, queue, manifest, index):
    """Отдельный прогон изменённых вопросов, без повторного использования исходных рангов."""
    path = DATA / "replacements.jsonl"
    extra = REPORT / "ai/replacements"
    meta = read(extra / "open_rankings_manifest.json")
    if meta["bank_sha256"] != sha256(path.read_bytes()).hexdigest() or any(
        meta[k] != manifest[k]
        for k in (
            "top_k",
            "query_scenario",
            "corpus_pages_sha256",
            "chunks_sha256",
            "e5_index_sha256",
        )
    ):
        raise ValueError("Несовместимый прогон замен")
    rejected = {
        r["id"] for r in queue if r["stage"] == "ai_rejected" and not r["duplicate_of"]
    }
    new = {}
    candidates = []
    for line in path.read_text(encoding="utf-8").splitlines():
        item = json.loads(line)
        old = item["replaces"]
        q = item["id"]
        if (
            old not in rejected
            or q in bank
            or q in new
            or item["question"] == bank[old]["question"]
            or any(
                item[k] != bank[old][k]
                for k in ("split", "coverage_doc_id", "modality")
            )
        ):
            raise ValueError(f"Неверная замена {q}")
        rejected.remove(old)
        new[q] = item
        doc = item["coverage_doc_id"]
        groups = [[e["page_num"] for e in g] for g in item["evidence_sets"]]
        if (
            not groups
            or any(not g for g in groups)
            or any(
                e["doc_id"] != doc or (doc, e["page_num"]) not in index
                for g in item["evidence_sets"]
                for e in g
            )
        ):
            raise ValueError(f"Страницы замены {q}")
        candidates.append(
            {
                "id": q,
                "doc": doc,
                "page_sets": dump(groups),
                "modality": item["modality"],
                "stage": "ai_corrected",
            }
        )
    if rejected:
        raise ValueError("Нет замены для отклонённого вопроса")
    check_splits({**bank, **new})
    with gzip.open(extra / "open_rankings.jsonl.gz", "rt", encoding="utf-8") as file:
        rows = list(map(json.loads, file))
    validate_runs(rows, new)
    return score_rows(rows, new, candidates, {}, {}, index)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rankings", type=Path, default=REPORT / "open_rankings.jsonl.gz"
    )
    parser.add_argument("--chunks", type=Path, default=Path(".tmp/chunks.jsonl"))
    parser.add_argument("--output", type=Path, default=REPORT)
    parser.add_argument("--decisions", type=Path)
    parser.add_argument(
        "--ai-review",
        action="store_true",
        help="Применить AI-рецензии отдельно от решений экспертов",
    )
    args = parser.parse_args()
    bank, approved, queue = candidates()
    if args.ai_review:
        queue = apply_ai_review(bank, queue, ai_reviews())
    votes = decisions(args.decisions, queue)
    output = args.output
    if args.ai_review and output.resolve() == REPORT.resolve():
        output = REPORT / "ai"
    if not args.ai_review and output.resolve() == (REPORT / "ai").resolve():
        parser.error("Этот каталог предназначен для AI-рецензий")
    if args.decisions and output.resolve() in {
        REPORT.resolve(),
        (REPORT / "ai").resolve(),
    }:
        parser.error("Для экспертного прогона укажите отдельный --output")
    output.mkdir(exist_ok=True, parents=True)
    if (
        args.decisions
        and args.decisions.resolve() == (output / "review_template.csv").resolve()
    ):
        raise ValueError("Сохраните решения отдельно от шаблона")
    manifest = read(args.rankings.with_name("open_rankings_manifest.json"))
    if manifest["query_scenario"] != "public_question_only" or manifest["top_k"] != 10:
        raise ValueError("Ожидались top-10 по тексту вопроса")
    for name, file in [
        ("bank", BANK),
        ("e5_index", Path("data/processed/corpus_page_embeddings_v2.npz")),
        ("chunks", args.chunks),
        ("corpus_pages", Path("data/jsons/v2/corpus_pages.jsonl")),
    ]:
        if manifest[name + "_sha256"] != sha256(file.read_bytes()).hexdigest():
            raise ValueError(f"Другой снимок {name}")
    with args.chunks.open(encoding="utf-8") as file:
        index = {(r["doc_id"], r["page_num"]) for r in map(json.loads, file)}
    with gzip.open(args.rankings, "rt", encoding="utf-8") as file:
        rows = list(map(json.loads, file))
    validate_runs(rows, bank)
    details = score_rows(rows, bank, queue, approved, votes, index)
    if args.ai_review and args.decisions is None:
        write_csv(
            output / "replacement_results.csv",
            score_replacements(bank, queue, manifest, index),
        )
        export_ai(queue, bank, output)
        write_csv(
            output / "needs_human_review.csv",
            [r for r in queue if r["stage"] == "needs_human_review"],
            fields=list(queue[0]),
        )
    write_csv(output / "review_template.csv", queue)
    write_csv(output / "per_question.csv", details)
    write_csv(output / "metrics.csv", list(summarize(details)))
    print(Counter(r["stage"] for r in details if r["method"] == "bm25"))
    if args.decisions is None:
        return
    with (output / "approved_extension.jsonl").open(
        "w", encoding="utf-8", newline="\n"
    ) as file:
        for q, vote in sorted(votes.items()):
            if vote["decision"] == "approved":
                item = bank[q]
                pages = json.loads(vote["page_sets"])
                doc = vote["doc"]
                record = {
                    "id": q,
                    "question": item["question"],
                    "split": item["split"],
                    "reference_answer": vote["answer"],
                    "modality": item["modality"],
                    "coverage_doc_id": doc,
                    "outcome": "answerable",
                    "human_review": {
                        "status": "approved",
                        "reviewer": vote["reviewer"],
                        "date": vote["date"],
                        "notes": vote["comment"],
                    },
                    "evidence_status": "sufficient_sets",
                    "fingerprint": vote["fingerprint"],
                    "pdf_sha256": vote["pdf_sha256"],
                    "evidence_sets": [
                        [{"doc_id": doc, "page_num": p} for p in group]
                        for group in pages
                    ],
                    "page_judgments": [
                        {
                            "doc_id": doc,
                            "page_num": p,
                            "status": "confirmed",
                            "grade": 1,
                        }
                        for p in pages[0]
                    ]
                    if len(pages) == 1
                    else [],
                }
                file.write(dump(record) + "\n")


if __name__ == "__main__":
    main()
