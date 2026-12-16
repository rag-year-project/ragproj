"""Small deterministic contract checks on released appliance evidence; no LLM."""
import argparse
import json
import re
from pathlib import Path

from yearproj.context.context_builder import ContextBuilder
from yearproj.pipeline.rag_pipeline import InvalidResponse, REASONS, validate_response
from yearproj.retrieval.retrieval_contract import RankedHit
from yearproj.retrieval.staged_retrieval import Query
from yearproj.service import _public_response

FIXTURES = {
    # scenario: question ID, physical page, identifying text in a displayed fragment
    "button": ("Q01", "MAN-23", 12, "и удерживая кнопку «Меню», пока не погаснет"),
    "dry": ("Q02", "MAN-77", 76, "как минимум 24"),
    "detergent": ("Q05", "MAN-74", 69, "Не применяйте моющие средства"),
    "delay": ("Q06", "MAN-28", 15, "1 час до максимального значения в 20"),
    "later": ("Q07", "MAN-25", 11, "после запуска программы или отсрочки старта"),
}
TESTS = [
    ("button", "supported_button", "Удерживайте кнопку «Меню» до выключения индикатора.", True),
    ("button", "wrong_button", "Удерживайте кнопку «Старт» до выключения индикатора.", False),
    ("button", "unsupported_identifier", "Удерживайте кнопку «Меню» до выключения индикатора.", False),
    ("dry", "supported_dry_filter", "Фильтр сушат не менее 24 часов.", True),
    ("dry", "wrong_number", "Фильтр сушат не менее 72 часов.", False),
    ("dry", "wrong_unit", "Фильтр сушат не менее 24 минут.", False),
    ("detergent", "supported_no_detergent", "Не применяйте моющие средства для фильтра.", True),
    ("detergent", "negation_reversal", "Применяйте моющие средства для фильтра.", False),
    ("delay", "supported_limit", "Максимальное значение составляет 20 часов.", True),
    ("delay", "swap_step_and_limit", "Шаг настройки составляет 20 часов.", False),
    ("later", "correct_but_rejected", "После запуска отсрочки нажмите «Старт».", True),
]


def norm(text):
    return " ".join(text.lower().split())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", required=True, type=Path)
    parser.add_argument("--questions", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    builder = ContextBuilder.from_export(args.corpus / "chunks.jsonl", data=args.corpus.resolve())
    questions = {q["id"]: Query(**q["query"]) for q in json.loads(args.questions.read_bytes())["questions"]}
    contexts = {}
    for key, (qid, doc, page, phrase) in FIXTURES.items():
        ctx = builder.build(questions[qid], [RankedHit(doc, page, 1)], token_budget=100_000,
                            tokenizer=len, citation_format="fragments", strategy="C3", reference_scope="audit")
        fragments = {i: f for i, f in ctx.fragment_citations().items() if norm(phrase) in norm(f.text)}
        if not fragments:
            raise ValueError(f"{key}: no fragment matches {phrase!r}")
        identifier, fragment = next(iter(fragments.items()))
        contexts[key] = (ctx, identifier, fragment)
    rows = []
    for key, name, text, expected in TESTS:
        ctx, identifier, fragment = contexts[key]
        payload = {
            "status": "answered", "claims": [{"text": text, "citations": ["audit:missing" if name == "unsupported_identifier" else identifier]}],
            "reason": None,
        }
        try:
            validate_response(json.dumps(payload, ensure_ascii=False), ctx, prompt_version="fragments-minimal-v2")
            accepted, error = True, None
        except InvalidResponse as exc:
            accepted, error = False, str(exc)
        rows.append({"test": name, "expected_semantic_acceptance": expected, "validator_accepted": accepted,
                     "error": error, "page": list(fragment.source.hit.key), "span": fragment.page_span,
                     "quote": fragment.text, "statement": text})
    ctx = builder.build(questions["Q10"], [], citation_format="fragments")
    refuses = {}
    for reason in sorted(REASONS):
        raw = json.dumps({"status": "insufficient_evidence", "claims": [], "reason": reason})
        resp = validate_response(raw, ctx, prompt_version="fragments-minimal-v2")
        refuses[reason] = _public_response(resp)["answer"]
    data = {"rows": rows, "refusal_by_reason": refuses}
    args.out.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(data, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
