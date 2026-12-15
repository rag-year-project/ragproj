"""Сверить дополнительные артефакты OCR, таблиц, профилей и структуры."""

import argparse
import json
from collections import Counter
from pathlib import Path

from yearproj.retrieval.lexical_retrieval import tokenize
from yearproj.retrieval.retrieval_v3_data import (
    _references,
    load_release,
    read_jsonl,
    verify_checksums,
)


def audit(root: Path) -> dict:
    """Проверить покрытие, уникальность и физические ссылки диагностических входов."""
    release = load_release(root)
    v2, v21, v22, v23 = (root / name for name in ("v2", "v2_1", "v2_2", "v2_3"))
    verify_checksums(v21 / "SHA256SUMS")
    pages = {(p.doc_id, p.page_num): p.page_id for p in release.original.pages}
    documents = set(release.original.documents)

    def unique(rows: list[dict], *fields: str) -> set:
        """Проверить уникальность идентичности артефакта по составному ключу."""
        keys = {tuple(row[field] for field in fields) for row in rows}
        if len(keys) != len(rows):
            raise ValueError(f"Повторный ключ {'/'.join(fields)}")
        return keys

    diagnostics = read_jsonl(v2 / "page_diagnostics.jsonl")
    if unique(diagnostics, "doc_id", "page_num") != pages.keys():
        raise ValueError("Диагностика текста не покрывает v2")
    metadata = json.loads((v21 / "retrieval_metadata.json").read_bytes())
    table_rows = read_jsonl(v21 / "verified_table_rows.jsonl")
    tables = read_jsonl(v21 / "table_evidence.jsonl")
    features = read_jsonl(v22 / "device_features.jsonl")
    outlines = read_jsonl(v22 / "manual_sections.jsonl")
    pilot_matrix = read_jsonl(v22 / "delonghi_pilot/feature_matrix.jsonl")
    pilot_relations = read_jsonl(v22 / "delonghi_pilot/document_relations.jsonl")
    reconciliation = json.loads((v23 / "section_reconciliation.json").read_bytes())
    groups = read_jsonl(v23 / "matrix_diagnostics.jsonl")
    mapped = read_jsonl(v23 / "section_mapping.jsonl")

    for rows in (metadata, features, outlines):
        if unique(rows, "doc_id") != {(doc,) for doc in documents}:
            raise ValueError("Пропущен документ в артефактах v2.1/v2.2")
    unique(tables, "doc_id", "page_num", "table_num")
    unique(table_rows, "doc_id", "page_num", "table_num", "table_row")
    for keys, page_id in _references([diagnostics, tables, table_rows, features, outlines,
                                      pilot_matrix, pilot_relations]):
        if pages.get(keys) != page_id:
            raise ValueError(f"Несогласованная физическая ссылка {keys}: {page_id}")
    for row in metadata:
        doc = row["doc_id"]
        if row["physical_page_count"] != release.original.documents[doc].pages_count:
            raise ValueError(f"Неверное количество страниц для {doc}")
    for row in mapped:
        doc, page_num = row["doc_id"], row["page_num"]
        if not 1 <= row["section_start_page"] <= page_num <= row["section_end_page"] <= (
                release.original.documents[doc].pages_count):
            raise ValueError(f"Недопустимый диапазон физической привязки {doc}:{page_num}")
    comparisons = [group for group in groups if "brand" in group]
    totals = [group for group in groups if "comparison_groups" in group]
    if len(totals) != 1 or totals[0]["comparison_groups"] != len(comparisons):
        raise ValueError("Несогласованное число групп в сводке матрицы")
    for group in comparisons:
        if not set(group["documents_with_evidence"]) <= set(group["compared_documents"]) <= documents:
            raise ValueError("Несогласованный список MAN в матрице")

    relation_keys = {(row["kind"], tuple(sorted(row["doc_ids"]))) for row in release.relations}
    if len(relation_keys) != len(release.relations):
        raise ValueError("Повторная связь инструкций")
    unique([row for row in release.relations if "relation_id" in row], "relation_id")

    return {
        "physical_documents": len(documents),
        "physical_pages": len(pages),
        "v2_tokenizable_pages": sum(bool(tokenize(p.text)) for p in release.original.pages),
        "v2_diagnostics_by_status": dict(Counter(row["status"] for row in diagnostics)),
        "v2_diagnostics_marked_indexable": sum(row["indexable_after"] for row in diagnostics),
        "v2_1_metadata_documents": len(metadata),
        "table_evidence_candidates": len(tables),
        "visually_transcribed_table_rows": len(table_rows),
        "v2_2_features_documents": sum(bool(row["features"]) for row in features),
        "v2_2_outline_documents": sum(bool(row["sections"]) for row in outlines),
        "v2_2_pilot_matrix_manuals": len(pilot_matrix),
        "v2_2_pilot_relations": len(pilot_relations),
        "v2_3_section_rows": len(mapped),
        "v2_3_high_confidence_page_keys": len(release.sections),
        "v2_3_reconciled_manuals": len(unique(reconciliation, "doc_id")),
        "v2_3_matrix_diagnostics_groups": len(comparisons),
        "v2_3_matrix_documents": len(unique(list(release.matrix), "doc_id")),
        "v2_3_applicability_status": dict(Counter(row["presence"] for row in release.applicability)),
        "v2_3_relations": len(relation_keys),
    }


def main() -> None:
    """Провести аудит публикаций и вывести машинно читаемый протокол."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshots", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(audit(args.snapshots), ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")


if __name__ == "__main__":
    main()
