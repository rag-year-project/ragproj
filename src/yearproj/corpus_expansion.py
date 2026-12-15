"""Build the deterministic v2.3 experiment corpora from v2/v2.2 evidence."""

import argparse
import hashlib
import json
import math
import shutil
from collections import Counter, defaultdict
from dataclasses import asdict, replace
from itertools import zip_longest
from pathlib import Path
from statistics import mean, median

from .device_differentiation import build_device_matrix
from .section_mapping import build_section_mapping
from .semantic_expansion import (
    WORD,
    Limits,
    PageVocabulary,
    limit_fragments,
    token_count,
)
from .technical_lexicon import build_lexicon, build_review_queue

ROOT = Path(__file__).resolve().parents[2]
VARIANTS = {
    "E0": (),
    "E1": ("semantic",),
    "E2": ("bilingual",),
    "E3": ("section",),
    "E4": ("semantic", "bilingual"),
    "E5": ("section", "semantic"),
    "E6": ("section", "bilingual"),
    "E7": ("section", "semantic", "bilingual"),
    "E8": ("feature",),
}
SOURCES = {
    "v2": (
        "corpus_pages.jsonl",
        "corpus_manifest.json",
        "page_diagnostics.jsonl",
        "document_metadata.json",
    ),
    "v2_2": (
        "manual_profiles.jsonl",
        "device_features.jsonl",
        "manual_sections.jsonl",
        "model_index.json",
    ),
    "v2_2/delonghi_pilot": ("feature_matrix.jsonl", "document_relations.jsonl"),
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def write_json(path, value):
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def text_sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def structured_sha(value):
    return text_sha(
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    )


def fingerprints(data):
    inputs = {}
    for version, names in SOURCES.items():
        folder = data / version
        known = {
            name.strip(): digest
            for digest, name in (
                line.split(maxsplit=1)
                for line in (folder / "SHA256SUMS").read_text().splitlines()
            )
        }
        for name in names:
            digest = sha(folder / name)
            if known[name] != digest:
                raise ValueError(f"Release checksum mismatch: {folder / name}")
            inputs[f"{version}/{name}"] = digest
    return inputs


def identifiers(page):
    return {key: page[key] for key in ("doc_id", "page_id", "page_num")}


def build_inputs(data, limits):
    inputs = fingerprints(data)
    v2, v22 = data / "v2", data / "v2_2"
    pages = read_jsonl(v2 / "corpus_pages.jsonl")
    metadata = read_json(v2 / "document_metadata.json")
    profiles = read_jsonl(v22 / "manual_profiles.jsonl")
    features = read_jsonl(v22 / "device_features.jsonl")
    diagnostics = {
        row["page_id"]: row for row in read_jsonl(v2 / "page_diagnostics.jsonl")
    }
    section_rows = read_jsonl(v22 / "manual_sections.jsonl")
    categories = {
        row["doc_id"]: row["category"] for row in profiles if row["eligible_for_index"]
    }
    if len(pages) != 5022 or len({row["doc_id"] for row in pages}) != 85:
        raise ValueError("Physical corpus differs from v2")
    if (
        len(diagnostics) != len(pages)
        or sum(not x["indexable_after"] for x in diagnostics.values()) != 51
    ):
        raise ValueError("Unexpected v2 page diagnostics")
    if len({p["page_id"] for p in pages}) != len(pages) or len(
        {(p["doc_id"], p["page_num"]) for p in pages}
    ) != len(pages):
        raise ValueError("Duplicate physical page key")
    doc_ids = {page["doc_id"] for page in pages}
    if doc_ids != {row["doc_id"] for row in metadata} or doc_ids != {
        row["doc_id"] for row in profiles
    }:
        raise ValueError("v2 documentation and v2.2 profiles differ")
    lexicon = build_lexicon(
        [page for page in pages if diagnostics[page["page_id"]]["indexable_after"]],
        categories,
        features=features,
        profiles=profiles,
    )
    sections, reconciliation = build_section_mapping(
        pages,
        section_rows,
        diagnostics,
        max_following=limits.section_following_pages,
    )
    pilot = v22 / "delonghi_pilot"
    matrix, relations, applicability, matrix_diagnostics, feature_candidates = (
        build_device_matrix(
            pages,
            profiles,
            features,
            lexicon,
            read_json(v22 / "model_index.json"),
            read_jsonl(pilot / "feature_matrix.jsonl"),
            read_jsonl(pilot / "document_relations.jsonl"),
        )
    )
    by_page = defaultdict(lambda: defaultdict(list))
    for entry in sections:
        if entry["confidence"] != "high":
            continue
        for title in reversed(entry["section_path"]):
            by_page[entry["page_id"]]["section"].append(
                {
                    "kind": "section",
                    "text": title,
                    "source": entry["source"],
                    "confidence": entry["confidence"],
                    "language": entry["language"],
                    "matched_text": None,
                    "source_span": None,
                    "concept_id": None,
                    "section_start_page": entry["section_start_page"],
                    "section_end_page": entry["section_end_page"],
                    "evidence": entry["evidence"],
                }
            )
    vocab = PageVocabulary(lexicon, limits)
    rejections = {}
    for page in pages:
        key, doc = page["page_id"], page["doc_id"]
        diagnostic = diagnostics[key]
        if identifiers(page) != identifiers(diagnostic):
            raise ValueError(f"Diagnostic page key differs: {key}")
        if doc not in categories or not diagnostic["indexable_after"]:
            continue
        candidates, rejected = vocab.candidates(
            page, categories[doc], diagnostic["language"]
        )
        for candidate in candidates:
            by_page[key][candidate["kind"]].append(candidate)
        if rejected:
            rejections[key] = rejected
        by_page[key]["feature"].extend(feature_candidates.get(key, ()))
    return {
        "pages": pages,
        "inputs": inputs,
        "diagnostics": diagnostics,
        "categories": categories,
        "lexicon": lexicon,
        "sections": sections,
        "section_reconciliation": reconciliation,
        "matrix": matrix,
        "relations": relations,
        "applicability": applicability,
        "matrix_diagnostics": matrix_diagnostics,
        "candidates": by_page,
        "rejected": rejections,
    }


def expanded_rows(evidence, mechanisms, limits):
    for page in evidence["pages"]:
        key = page["page_id"]
        diagnostic = evidence["diagnostics"][key]
        candidates = evidence["candidates"].get(key, {})
        eligible = (
            page["doc_id"] in evidence["categories"] and diagnostic["indexable_after"]
        )
        original = page["text"]
        candidates_by_kind = [
            candidates.get(kind, ()) for kind in mechanisms if kind != "section"
        ]
        ranked = [
            item
            for group in zip_longest(*candidates_by_kind)
            for item in group
            if item is not None
        ]
        if "section" in mechanisms:
            ranked = [*candidates.get("section", ()), *ranked]
        selected = limit_fragments(original, ranked, limits) if eligible else []
        if not selected:
            yield page, None
            continue
        suffix = "\n\n" + "\n".join(item["text"] for item in selected)
        trace = {
            **identifiers(page),
            "original_sha256": text_sha(original),
            "original_text_end": len(original),
            "original_token_count": token_count(original),
            "added_char_count": len(suffix),
            "added_token_count": sum(item["tokens"] for item in selected),
            "page_language": diagnostic["language"],
            "fragments": selected,
            "rejections": evidence["rejected"].get(key, [])
            if {"semantic", "bilingual"}.intersection(mechanisms)
            else [],
        }
        yield {**page, "text": original + suffix}, trace


def _distribution(values):
    if not values:
        return dict.fromkeys(("mean", "median", "p95", "max"), 0)
    return {
        "mean": mean(values),
        "median": median(values),
        "p95": sorted(values)[math.ceil(0.95 * len(values)) - 1],
        "max": max(values),
    }


def _summarize(rows, traces, evidence, limits):
    diagnostics, categories = evidence["diagnostics"], evidence["categories"]
    changed = {t["page_id"]: t for t in traces}
    token_frequency, document_frequency = Counter(), Counter()
    lang, category, coverage = Counter(), Counter(), Counter()
    total_lang, total_category = Counter(), Counter()
    before_lengths, after_lengths = [], []
    for original, expanded in zip(evidence["pages"], rows, strict=True):
        page_id = original["page_id"]
        language = diagnostics[page_id]["language"]
        scope = categories.get(original["doc_id"], "excluded")
        total_lang[language] += 1
        total_category[scope] += 1
        before = set(WORD.findall(original["text"].lower()))
        before_lengths.append(token_count(original["text"]))
        after_lengths.append(token_count(expanded["text"]))
        if page_id not in changed:
            continue
        trace = changed[page_id]
        lang[language] += 1
        category[scope] += 1
        coverage.update({item["kind"] for item in trace["fragments"]})
        tokens = WORD.findall(expanded["text"][trace["original_text_end"] :].lower())
        token_frequency.update(tokens)
        document_frequency.update(set(tokens) - before)
    return {
        "documents": len({row["doc_id"] for row in rows}),
        "physical_pages": len(rows),
        "changed_pages": len(traces),
        "pages_by_language": dict(sorted(total_lang.items())),
        "pages_by_category": dict(sorted(total_category.items())),
        "changed_by_language": dict(sorted(lang.items())),
        "changed_by_category": dict(sorted(category.items())),
        "changed_by_mechanism": dict(sorted(coverage.items())),
        "added_tokens_on_changed_pages": _distribution(
            [t["added_token_count"] for t in traces]
        ),
        "page_tokens_before": _distribution(before_lengths),
        "page_tokens_after": _distribution(after_lengths),
        "suspicious_pages": sum(
            t["added_token_count"]
            > min(limits.max_tokens, int(t["original_token_count"] * limits.max_ratio))
            for t in traces
        ),
        "token_frequency_delta": dict(sorted(token_frequency.items())),
        "document_frequency_delta": dict(sorted(document_frequency.items())),
    }


def validate_rows(original, expanded, traces, diagnostics):
    by_key = {trace["page_id"]: trace for trace in traces}
    for base, row in zip(original, expanded, strict=True):
        if base.keys() != row.keys() or any(
            row[k] != v for k, v in base.items() if k != "text"
        ):
            raise ValueError(f"Incompatible row: {row['page_id']}")
        trace = by_key.get(row["page_id"])
        if trace is None:
            if row != base:
                raise ValueError(f"Untraced row: {row['page_id']}")
            continue
        if (
            row["doc_id"] == "MAN-19"
            or not diagnostics[row["page_id"]]["indexable_after"]
        ):
            raise ValueError(f"Protected page enriched: {row['page_id']}")
        prefix = row["text"][: trace["original_text_end"]]
        suffix = "\n\n" + "\n".join(fragment["text"] for fragment in trace["fragments"])
        if (
            prefix != base["text"]
            or row["text"] != prefix + suffix
            or text_sha(prefix) != trace["original_sha256"]
        ):
            raise ValueError(f"Source text integrity failure: {row['page_id']}")
        for item in trace["fragments"]:
            span = item.get("source_span")
            if span and prefix[slice(*span)] != item["matched_text"]:
                raise ValueError(f"Unverifiable source span: {row['page_id']}")


def checksums(output, paths):
    (output / "SHA256SUMS").write_text(
        "".join(f"{sha(output / name)}  {name}\n" for name in sorted(paths)),
        encoding="utf-8",
        newline="\n",
    )


def build_variant(
    data, evidence, output, variant, mechanisms, limits, *, full=False, base=None
):
    output.mkdir(parents=True, exist_ok=True)
    pairs = list(expanded_rows(evidence, mechanisms, limits))
    rows = [row for row, _ in pairs]
    traces = [trace for _, trace in pairs if trace]
    validate_rows(evidence["pages"], rows, traces, evidence["diagnostics"])
    if not mechanisms:
        shutil.copyfile(data / "v2/corpus_pages.jsonl", output / "corpus_pages.jsonl")
    else:
        write_jsonl(output / "corpus_pages.jsonl", rows)
    shutil.copyfile(data / "v2/corpus_manifest.json", output / "corpus_manifest.json")
    write_jsonl(output / "page_expansions.jsonl", traces)
    active_lexical = bool({"semantic", "bilingual"}.intersection(mechanisms))
    rejected = evidence["rejected"] if active_lexical else {}
    write_jsonl(
        output / "expansion_diagnostics.jsonl",
        (
            {**identifiers(page), "rejected": rejected.get(page["page_id"], [])}
            for page in evidence["pages"]
            if page["page_id"] in rejected
        ),
    )
    summary = _summarize(rows, traces, evidence, limits)
    summary["rejected_matches"] = sum(len(x) for x in rejected.values())
    write_json(output / "quality_summary.json", summary)
    write_json(
        output / "release.json",
        {
            "version": "2.3.0",
            "configuration": variant,
            "base_for_e9": base,
            "mechanisms": mechanisms,
            "parameters": asdict(limits),
            "input_sha256": evidence["inputs"],
            "corpus_sha256": sha(output / "corpus_pages.jsonl"),
            "manifest_sha256": sha(output / "corpus_manifest.json"),
            "lockfile_sha256": text_sha((ROOT / "uv.lock").read_text(encoding="utf-8")),
            "evidence_sha256": {
                key: structured_sha(evidence[key])
                for key in (
                    "lexicon",
                    "sections",
                    "matrix",
                    "applicability",
                    "relations",
                )
            },
            "implementation_sha256": {
                name: sha(Path(__file__).with_name(name))
                for name in (
                    "corpus_expansion.py",
                    "technical_lexicon.py",
                    "semantic_expansion.py",
                    "section_mapping.py",
                    "device_differentiation.py",
                )
            },
            "original_text_boundary": "Python Unicode index in page_expansions.jsonl original_text_end",
            "evidence_policy": "The appended suffix is searchable metadata; cite the original PDF.",
        },
    )
    names = {
        "corpus_pages.jsonl",
        "corpus_manifest.json",
        "page_expansions.jsonl",
        "expansion_diagnostics.jsonl",
        "quality_summary.json",
        "release.json",
    }
    if full:
        write_json(output / "technical_lexicon.json", evidence["lexicon"])
        write_json(
            output / "section_reconciliation.json", evidence["section_reconciliation"]
        )
        for name, key in (
            ("section_mapping", "sections"),
            ("device_feature_matrix", "matrix"),
            ("document_relations", "relations"),
            ("feature_applicability", "applicability"),
            ("matrix_diagnostics", "matrix_diagnostics"),
        ):
            write_jsonl(output / f"{name}.jsonl", evidence[key])
        names.update(
            {
                "technical_lexicon.json",
                "section_reconciliation.json",
                "section_mapping.jsonl",
                "device_feature_matrix.jsonl",
                "document_relations.jsonl",
                "feature_applicability.jsonl",
                "matrix_diagnostics.jsonl",
            }
        )
    checksums(output, names)
    return summary


def review_queues(evidence, folder):
    import csv

    folder.mkdir(parents=True, exist_ok=True)
    for name, rows in (
        ("lexicon_review.csv", build_review_queue(evidence["lexicon"])),
        ("section_review.csv", evidence["sections"]),
    ):
        if not rows:
            continue
        columns = list(dict.fromkeys(key for row in rows for key in row))
        with (folder / name).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
            writer.writeheader()
            for row in rows:
                writer.writerow(
                    {
                        k: json.dumps(v, ensure_ascii=False)
                        if isinstance(v, (dict, list))
                        else v
                        for k, v in row.items()
                    }
                )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--variant", choices=(*VARIANTS, "E9", "all"), default="all")
    parser.add_argument("--base-for-e9", choices=tuple(VARIANTS)[:8])
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--reviews", type=Path)
    parser.add_argument("--max-concepts", type=int, default=Limits.max_concepts)
    parser.add_argument("--max-synonyms", type=int, default=Limits.max_synonyms)
    parser.add_argument("--max-ratio", type=float, default=Limits.max_ratio)
    parser.add_argument("--max-tokens", type=int, default=Limits.max_tokens)
    parser.add_argument(
        "--minimum-confidence",
        choices=("high", "medium"),
        default=Limits.minimum_confidence,
    )
    parser.add_argument("--conservative", action="store_true")
    args = parser.parse_args(argv)
    limits = Limits(
        max_concepts=args.max_concepts,
        max_synonyms=args.max_synonyms,
        max_ratio=args.max_ratio,
        max_tokens=args.max_tokens,
        minimum_confidence=args.minimum_confidence,
    )
    if (
        not 0 <= limits.max_ratio <= 1
        or min(limits.max_concepts, limits.max_synonyms, limits.max_tokens) < 1
    ):
        parser.error("Require ratio in [0, 1] and positive count limits")
    if args.conservative:
        limits = replace(
            limits,
            max_concepts=min(2, limits.max_concepts),
            max_synonyms=1,
            max_ratio=min(0.04, limits.max_ratio),
            max_tokens=min(10, limits.max_tokens),
            minimum_confidence="high",
            max_section_titles=1,
            section_following_pages=2,
        )
    if args.variant == "E9" and args.base_for_e9 is None:
        parser.error("E9 requires --base-for-e9 from a frozen development comparison")
    data = ROOT / "data" / "jsons"
    evidence = build_inputs(data, limits)
    variants = dict(VARIANTS)
    if args.base_for_e9:
        variants["E9"] = (*VARIANTS[args.base_for_e9], "feature")
    for variant in variants if args.variant == "all" else (args.variant,):
        destination = args.output / variant if args.variant == "all" else args.output
        result = build_variant(
            data,
            evidence,
            destination,
            variant,
            variants[variant],
            limits,
            full=args.full,
            base=args.base_for_e9 if variant == "E9" else None,
        )
        print(f"{variant}: {result['changed_pages']} enhanced physical pages")
    if args.reviews:
        review_queues(evidence, args.reviews)


if __name__ == "__main__":
    main()
