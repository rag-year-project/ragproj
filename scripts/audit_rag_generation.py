"""Сверить исторические выходы, причины сбоев и открытую экспертную очередь RAG."""

import argparse
import json
import unicodedata
from collections import Counter
from pathlib import Path

from evaluate_rag_answers import case_id, read_jsonl

from yearproj.evaluation.answer_evaluation import (
    AnswerReview,
    ClaimReview,
    score_answer,
)

FINDINGS = {
    ("G4-gold", "8"): (
        "irrelevant_generation",
        "Дословная инструкция о накипи не отвечает на вопрос о снятии заварочного блока.",
    ),
    ("extractive-open", "PB-N65-3"): (
        "missing_answer_components",
        "Выбран общий фрагмент о температуре и объёме воды без двух интервалов из таблицы.",
    ),
    ("extractive-open", "PB-L028"): (
        "wrong_model_and_action",
        "MAN-24 описывает прерывание подогрева другой модели. Для RMC-M90 спрашивали предварительное отключение.",
    ),
    ("extractive-open", "PB-N15-1"): (
        "wrong_device_and_modality",
        "Цитируется группа избранных напитков DeLonghi вместо зон группы 2 на схеме Bosch.",
    ),
}


def _normalized(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def terminal_reason(row: dict) -> str:
    """Назвать наблюдаемую причину и отделить её от гипотезы о размере модели."""
    error = row.get("technical_error")
    if not error:
        if "ungrounded_output" in row:
            return "no_context_control"
        if (row.get("response") or {}).get("status") == "insufficient_evidence":
            return "insufficient_evidence"
        return "structurally_accepted"
    kind, message = error["type"], error["message"]
    if kind == "InvalidResponse":
        if "Цитата" in message:
            return "citation_outside_span"
        if "Уточнение" in message:
            return "clarification_schema"
        return "inconsistent_status"
    return {
        "truncated": "completion_token_limit",
        "PromptBudgetError": "repair_prompt_exceeds_budget",
        "timeout": "backend_timeout",
        "invalid_selection": "invalid_extractive_pick",
    }.get(kind, kind)


def audit_queue(rows: list[dict], pdfs: Path | None) -> list[dict]:
    """Заполнить отдельные предложения к решению, сохранив пустые поля человека."""
    results = []
    for row in rows:
        config, _, q_id = case_id(row)
        response = row.get("response") or {}
        approved_context = [_normalized(text) for text in row["contexts"]]
        links = []
        internal_ratings = []
        for claim in response.get("claims", []):
            claim_links = []
            for cite in claim["citations"]:
                quote = _normalized(cite["quote"])
                source = cite["source"]
                doc, page = source["hit"]["doc_id"], source["hit"]["page_num"]
                in_pdf = None
                if pdfs is not None:
                    import pymupdf

                    (pdf,) = pdfs.glob(f"{doc}_*.pdf")
                    with pymupdf.open(pdf) as original:
                        in_pdf = quote in _normalized(original[page - 1].get_text())
                in_context = any(quote in text for text in approved_context)
                in_span = quote in _normalized(source["source_text"])
                claim_links.append(
                    {
                        "doc_id": doc,
                        "physical_page": page,
                        "quote": cite["quote"],
                        "in_saved_context": in_context,
                        "in_source_span": in_span,
                        "literal_match_pdf_text": in_pdf,
                        "pdf_sha256": source.get("pdf_sha256"),
                    }
                )
            links.append(claim_links)
            # Дословность прослеживается автоматически, а смысловая поддержка остаётся рубрикой ревью.
            internal_ratings.append(ClaimReview(None, None, bool(claim_links)))
        proposal = FINDINGS.get((config, q_id))
        results.append(
            {
                **row,
                "review": {**row["review"], "applicability": None},
                "source_checks": links,
                "proposal": {
                    "provenance": "maintainer_diagnostic_unapproved",
                    "issue": proposal[0] if proposal else "technical_failure",
                    "rationale": proposal[1]
                    if proposal
                    else (row.get("technical_error") or {}).get("message"),
                    "proposed_answer_correctness": 0 if proposal else None,
                    "automatic_structural_scores": score_answer(
                        AnswerReview(tuple(internal_ratings))
                    ),
                },
            }
        )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("reports/rag_mvp"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pdfs", type=Path)
    args = parser.parse_args()
    traces = []
    for run in sorted((args.archive / "generation").glob("*.jsonl")):
        for line, row in enumerate(read_jsonl(run), 1):
            raw = row.get("rejections") or row.get("attempts") or []
            json_errors = sum(not valid_json(item) for item in raw)
            secondary = ["unparseable_raw_attempt"] if json_errors else []
            note = FINDINGS.get((row.get("config"), str(row.get("q_id"))))
            if note:
                secondary.append(note[0])
            traces.append(
                {
                    "file": run.name,
                    "line": line,
                    "configuration": row.get("config"),
                    "q_id": row.get("q_id"),
                    "model": row.get("model"),
                    "terminating_observation": terminal_reason(row),
                    "secondary_observations": secondary,
                    "response_status": (row.get("response") or {}).get("status"),
                    "technical_error": row.get("technical_error"),
                    "observed_input_tokens": row.get("prompt_tokens"),
                    "observed_output_tokens": row.get("completion_tokens"),
                    "raw_attempt_count": len(raw),
                }
            )
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "historical_diagnostics.json").open(
        "w", encoding="utf-8"
    ) as stream:
        json.dump(
            {
                "rows": len(traces),
                "counts": dict(
                    Counter(row["terminating_observation"] for row in traces)
                ),
                "traces": traces,
            },
            stream,
            ensure_ascii=False,
            indent=2,
        )
        stream.write("\n")
    expert = audit_queue(read_jsonl(args.archive / "answer_review.jsonl"), args.pdfs)
    with (args.out / "expert_recheck.jsonl").open("w", encoding="utf-8") as stream:
        for row in expert:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def valid_json(value: str) -> bool:
    try:
        json.loads(value)
    except (json.JSONDecodeError, TypeError):
        return False
    return True


if __name__ == "__main__":
    main()
