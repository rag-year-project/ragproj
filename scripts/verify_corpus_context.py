"""Verify stage-one retrieval artifacts and report visually checked OCR cells."""

import json
import re
import unicodedata
from pathlib import Path
from tempfile import TemporaryDirectory

from yearproj.corpus_context import BASE_SHA256, context_text
from yearproj.corpus_release_audit import materialize
from yearproj.corpus_v2 import TOKEN, load_jsonl, sha, write_json

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/jsons/v2_1"


def normalized(text):
    text = re.sub(r"(?<=[^\W\d_])-\s*\n\s*(?=[^\W\d_])", "", text)
    text = unicodedata.normalize("NFC", text)
    return " ".join(text.translate(str.maketrans("–—", "--")).split())


def edit_distance(reference, prediction):
    previous = list(range(len(prediction) + 1))
    for i, expected in enumerate(reference, start=1):
        current = [i]
        for j, actual in enumerate(prediction, start=1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[j] + 1,
                    previous[j - 1] + (expected != actual),
                )
            )
        previous = current
    return previous[-1]


def resolve_cell(grid, row, column):
    cell = grid[row][column]
    if cell is None:
        return ""
    if "span_origin" in cell:
        row, column = cell["span_origin"]
        cell = grid[row][column]
    return cell.get("text") or ""


def main():
    input_path = ROOT / "data/jsons/v2/corpus_pages.jsonl"
    assert sha(input_path) == BASE_SHA256
    with TemporaryDirectory() as temp:
        materialize(OUT.parent, "v2_1", Path(temp))
        variant_path = Path(temp) / "corpus_pages_contextual.jsonl"
        variant_hash = sha(variant_path)
        new_pages = load_jsonl(variant_path)
    old_pages = load_jsonl(input_path)
    contexts = {
        r["doc_id"]: context_text(r)
        for r in json.loads(
            (OUT / "retrieval_metadata.json").read_text(encoding="utf-8")
        )
    }
    assert len(old_pages) == len(new_pages) == 5022
    assert len(contexts) == 85
    for old, new in zip(old_pages, new_pages, strict=True):
        assert set(old) == set(new)
        assert all(old[k] == new[k] for k in old.keys() - {"text", "char_count"})
        original = old["text"]
        prefix = contexts[old["doc_id"]]
        expected = (
            prefix + "\n\n" + original
            if prefix and TOKEN.search(original)
            else original
        )
        assert new["text"] == expected
        assert new["char_count"] == len(expected)
        assert bool(TOKEN.search(original)) == bool(TOKEN.search(expected))
    tables = {
        (r["page_id"], r["table_num"]): r
        for r in load_jsonl(OUT / "table_evidence.jsonl")
    }
    for table in tables.values():
        for i, row in enumerate(table["rows"]):
            for j, cell in enumerate(row):
                if not cell:
                    continue
                if "bbox" in cell:
                    x0, y0, x1, y1 = cell["bbox"]
                    assert -0.001 <= x0 < x1 <= 1.001 and -0.001 <= y0 < y1 <= 1.001, (
                        table["page_id"],
                        cell["bbox"],
                    )
                elif "span_origin" in cell:
                    assert table["source"] == "tesseract_words_on_native_grid"
                    ir, jr = cell["span_origin"]
                    assert (
                        ir <= i
                        and (ir, jr) != (i, j)
                        and "bbox" in table["rows"][ir][jr]
                    )
    records = []
    total_chars, total_char_edits, total_words, total_word_edits = 0, 0, 0, 0
    exact = 0
    for ref in load_jsonl(OUT / "verified_table_rows.jsonl"):
        t = tables[ref["page_id"], ref["table_num"]]
        assert t["column_labels"] == ref["column_labels"]
        row_num = ref["table_row"]
        for span in ref["spans"]:
            assert t["rows"][row_num][span["column"]]["span_origin"] == span["origin"]
        values = [resolve_cell(t["rows"], row_num, c) for c in range(len(ref["text"]))]
        cells = []
        for expected, actual in zip(ref["text"], values, strict=True):
            reference = normalized(expected)
            prediction = normalized(actual)
            char_edits = edit_distance(reference, prediction)
            word_edits = edit_distance(reference.split(), prediction.split())
            total_char_edits += char_edits
            total_word_edits += word_edits
            total_chars += len(reference)
            total_words += len(reference.split())
            exact += reference == prediction
            cells.append(
                {
                    "ocr_text": actual,
                    "reference": expected,
                    "char_edits": char_edits,
                    "word_edits": word_edits,
                }
            )
        records.append({"page_id": ref["page_id"], "row": row_num, "cells": cells})
    report = {
        "base_sha256": BASE_SHA256,
        "contextual_sha256": variant_hash,
        "page_keys_and_indexability_unchanged": True,
        "table_candidates": len(tables),
        "verified_rows": len(records),
        "exact_cells": exact,
        "checked_cells": sum(len(r["cells"]) for r in records),
        "ocr_cer": total_char_edits / total_chars,
        "ocr_wer": total_word_edits / total_words,
        "rows": records,
    }
    write_json(OUT / "validation.json", report)
    print({k: v for k, v in report.items() if k != "rows"})


if __name__ == "__main__":
    main()
