"""Measure necessary text spans in CP4 context, without generating answers."""
import argparse
import hashlib
import json
import re
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch

from jinja2 import Environment, StrictUndefined
from tokenizers import Tokenizer
from yearproj.context import context_builder
from yearproj.context.context_builder import ContextBuilder
from yearproj.generation.rag_prompt import FRAGMENT_PROMPTS, messages
from yearproj.retrieval.rag_retrieval import RetrievalBackend
from yearproj.retrieval.staged_retrieval import Query

WINDOWS = (2048, 3072, 4096, 6144)
STRATEGIES = ("C1", "C2", "C3", "C4")
RESERVE = 512
BASE_PROMPT = "fragments-minimal-v2"
# Each tuple defines required normalized anchors; alternative clauses can support the same component.
# No anchors are passed to retrieval, prompts or context selection.
ANCHORS = {
    "Q01": [
        ("time", "MAN-23", 12, ("во время старта или работы программы",)),
        ("duration", "MAN-23", 12, ("удерживайте несколько секунд кнопку «Меню»",)),
        ("button_indicator", "MAN-23", 12, (
            "пока индикатор кнопки «Подогрев/Отмена» не погаснет",
            "и удерживая кнопку «Меню», пока не погаснет индикатор кнопки «Подогрев/Отмена»",
        )),
    ],
    "Q02": [("dry_filter", "MAN-77", 76, ("Просушите фильтр в течение как минимум 24 часов",))],
    "Q05": [
        ("wake", "MAN-74", 67, ("Для вывода робота-пылесоса из режима сна необходимо нажать любую кнопку на нем",)),
        ("clean_water_no_detergent", "MAN-74", 69, ("Для очистки фильтра следует использовать только чистую воду. Не применяйте моющие средства",)),
    ],
    "Q06": [("step_limit", "MAN-28", 15, ("1 час до максимального значения в 20 часов",))],
    "Q07": [("after_start", "MAN-25", 11, ("после запуска программы или отсрочки старта нажмите кнопку «Старт»",))],
    "Q08": [("interval", "MAN-77", 76, ("Рекомендуется очищать фильтр каждые 4–6 месяцев",))],
}


def find_span(source, phrase):
    pattern = r"\s+".join(re.escape(word) for word in phrase.split())
    matches = list(re.finditer(pattern, source, flags=re.IGNORECASE))
    if len(matches) != 1:
        raise ValueError(f"{phrase!r}: expected a unique source span, got {len(matches)}")
    return matches[0].span()


def visible(source, span, intervals):
    return all(source[i].isspace() or any(l <= i < r for l, r in intervals) for i in range(*span))


def prioritize_second_of_first_page(order, candidates, strategy):
    """Move one extra chunk of the highest context-ranked page forward."""
    ranked = context_order(order, candidates, strategy)
    if strategy != "C3" or not ranked:
        return ranked
    first = candidates[ranked[0]][1].key
    second = next((i for i in ranked[1:] if candidates[i][1].key == first), None)
    if second is None:
        return ranked
    return [ranked[0], second, *(i for i in ranked[1:] if i != second)]


context_order = context_builder._strategy_order


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", required=True, type=Path)
    parser.add_argument("--questions", required=True, type=Path)
    parser.add_argument("--tokenizer-dir", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--pilot-only", type=Path, help="Compare only archived Q01 with C3/4096")
    parser.add_argument("--rescue-only", action="store_true", help="Test a second early chunk from the first page")
    args = parser.parse_args()
    if args.rescue_only and args.pilot_only:
        parser.error("Choose one diagnostic mode")
    tok = Tokenizer.from_file(str(args.tokenizer_dir / "tokenizer.json"))
    cfg = json.loads((args.tokenizer_dir / "tokenizer_config.json").read_bytes())
    template = Environment(undefined=StrictUndefined, trim_blocks=True, lstrip_blocks=True).from_string(cfg["chat_template"])
    backend = RetrievalBackend.load("bm25", args.corpus, chunks=args.corpus / "chunks.jsonl")
    builder = ContextBuilder.from_export(args.corpus / "chunks.jsonl", data=args.corpus.resolve())
    questions = json.loads(args.questions.read_bytes())["questions"]
    windows = (3072, 4096) if args.rescue_only else WINDOWS
    strategies = ("C3", "C3+1", "C3+1-confirmed") if args.rescue_only else STRATEGIES
    rows = []
    pilot = json.loads(args.pilot_only.read_bytes())["rows"][0] if args.pilot_only else None
    comparison = None
    for row in questions:
        if row["id"] not in ANCHORS or (pilot is not None and row["id"] != "Q01"):
            continue
        query = Query(**row["query"])
        search = backend.search(query, top_k=10)
        anchors = {}
        for label, doc, page, alternatives in ANCHORS[row["id"]]:
            source = builder.source.evidence_text(doc, page)
            anchors[label] = ((doc, page), source, [find_span(source, text) for text in alternatives])
        for window in windows:
            for strategy in strategies:
                if pilot is not None and (window, strategy) != (4096, "C3"):
                    continue
                scope = hashlib.sha256(repr((
                    query, search.hits, backend.method, "C3" if args.rescue_only else strategy, window, RESERVE, True,
                )).encode()).hexdigest()[:8]

                @lru_cache(maxsize=256)
                def count(system, user):
                    text = template.render(
                        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                        add_generation_prompt=True, tools=None,
                    )
                    return len(tok.encode(text, add_special_tokens=False).ids)

                def prompt(evidence, version=BASE_PROMPT, repair=False):
                    return messages(
                        query, evidence, version, routing_clarification=search.clarification, repair=repair,
                    )

                def budget(evidence):
                    return max(count(*prompt(evidence, version, repair))
                               for version in FRAGMENT_PROMPTS for repair in (False, True))

                limit = window - RESERVE
                effective_strategy = "C3" if strategy.startswith("C3+1") else strategy
                changed = strategy == "C3+1" or (strategy == "C3+1-confirmed" and search.model_status == "confirmed")
                with patch.object(context_builder, "_strategy_order", prioritize_second_of_first_page if changed else context_order):
                    context = builder.build(
                        query, search.hits, token_budget=limit, tokenizer=budget, method=backend.method,
                        clarification=search.clarification or None, citation_format="fragments",
                        strategy=effective_strategy, reference_scope=scope,
                    )
                assert context.token_count <= limit and budget(context.text) == context.token_count
                ranges = defaultdict(list)
                fragments = context.fragment_citations()
                for fragment in fragments.values():
                    if fragment.page_span is not None:
                        ranges[fragment.source.hit.key].append(fragment.page_span)
                markers = {}
                for name, (key, source, spans) in anchors.items():
                    picked = ranges[key]
                    markers[name] = {
                        "page": bool(picked),
                        "union": any(visible(source, span, picked) for span in spans),
                        "single_fragment": any(visible(source, span, [interval]) for span in spans for interval in picked),
                        "spans": spans,
                    }
                if pilot is not None:
                    ordered_pages = [list(key) for key in ranges]
                    comparison = {
                        "prompt_tokens_replay": count(*prompt(context.text)),
                        "prompt_tokens_archived": pilot["prompt_tokens"],
                        "same_context_page_order": ordered_pages == pilot["context_pages"],
                        "same_context_page_set": sorted(ordered_pages) == sorted(pilot["context_pages"]),
                        "all_pilot_quotes_present_exactly": all(
                            any(fragment.text == src["quote"] and list(fragment.source.hit.key) == [src["doc_id"], src["page"]]
                                for fragment in fragments.values())
                            for src in pilot["response"]["sources"]
                        ),
                        "replay_pages": ordered_pages,
                        "source_spans_from_replay": [[*frag.source.hit.key, *frag.page_span]
                                                     for frag in fragments.values() if frag.page_span is not None],
                    }
                rows.append({
                    "id": row["id"], "window": window, "strategy": strategy,
                    "scored_prompt_tokens": count(*prompt(context.text)), "reserved_max_input_tokens": context.token_count,
                    "tokenize_calls": count.cache_info().misses, "pages": sorted(ranges), "markers": markers,
                })
    assert len(rows) == (1 if pilot is not None else 6 * len(windows) * len(strategies))
    summary = {}
    for window in windows:
        for strategy in strategies:
            group = [r for r in rows if r["window"] == window and r["strategy"] == strategy]
            if not group:
                continue
            summary[f"{strategy}_{window}"] = {
                "page_complete": sum(all(m["page"] for m in r["markers"].values()) for r in group),
                "anchor_complete": sum(all(m["union"] for m in r["markers"].values()) for r in group),
                "one_fragment_per_anchor": sum(all(m["single_fragment"] for m in r["markers"].values()) for r in group),
                "all_anchors": [r["id"] for r in group if all(m["union"] for m in r["markers"].values())],
            }
    out = {
        "tokenizer": {f: hashlib.sha256((args.tokenizer_dir / f).read_bytes()).hexdigest()
                      for f in ("tokenizer.json", "tokenizer_config.json")},
        "unit": "Qwen HF tokenizer with rendered chat template; not measured in llama.cpp",
        "summary": summary, "rows": rows, "pilot_comparison": comparison,
    }
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
