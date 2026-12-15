"""Объяснить пропуски семи якорей открытого GPU-диагностического среза."""

import argparse
import gzip
import json
import unicodedata
from collections.abc import Iterable
from dataclasses import asdict
from hashlib import file_digest
from pathlib import Path

from yearproj.config import LEXICAL_CONFIG
from yearproj.retrieval.lexical_retrieval import tokenize
from yearproj.retrieval.rag_retrieval import RetrievalBackend, RetrievalRun
from yearproj.retrieval.retrieval_context import model_key
from yearproj.retrieval.staged_retrieval import Query, extract_query

ROOT = Path(__file__).resolve().parents[1]
GPU_STUDY = (
    ROOT / "reports/rag_gpu_iteration/runs/qwen3-vl-8b/"
    "8192-768-C3-citation-v2-scoped-compact-yes-gpu99/default/tokens/"
    "token_budget_study.json"
)
BANK = ROOT / "data/meta/benchmark_pilot_v1/development_validation.jsonl"
RANKINGS = ROOT / "reports/rag_mvp/offline/open_rankings.jsonl.gz"

# Диагностические переформулировки составлены после обнаружения пропуска только
# из пользовательского вопроса. В рабочую систему они не подключаются.
SHORT_QUERIES = {
    "PB-N09-2": "Vitocal 150-A/151-A: компрессор и вентилятор в малошумном режиме.",
    "PB-N12-2": "Remeha Avanta Plus: периодичность осмотра и ток ионизации для обслуживания.",
    "PB-N13-2": "Bosch SHSM63/SHS863: Extra Dry вместе с Rinse и улучшение сушки.",
    "PB-N15-1": "Bosch PIE…B…: зоны группы 2 на схеме PowerBoost.",
    "PB-N48-2": "Bosch TDA23…GB: регулятор пара, две точки и три точки до max.",
    "PB-N64-1": "De’Longhi Eletta Ultra: номер и назначение красного выступа на решётке.",
    "PB-N65-2": "De’Longhi PrimaDonna Aromatic: деталь на конце носика и вариант LatteCrema.",
}


def rows(path: Path) -> Iterable[dict]:
    """Читать открытые строки банка или сохранённый gzip-архив."""
    opener = gzip.open if path.suffix == ".gz" else Path.open
    with opener(path, "rt", encoding="utf-8-sig") as source:
        for line in source:
            if line.strip():
                yield json.loads(line)


def digest(path: Path) -> str:
    """Зафиксировать контрольную сумму фактического входа."""
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def page_key(item: dict) -> tuple[str, int]:
    """Использовать doc_id и физический номер страницы."""
    return item["doc_id"], item["page_num"]


def norm(text: str) -> str:
    """Воспроизвести нормализацию буквального якоря GPU-замера."""
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def case_sources(path: Path, bank: Path) -> dict[str, tuple[dict, list[dict]]]:
    """Восстановить семь заданных вопросов без выбора по результату новых прогонов."""
    study = json.loads(path.read_bytes())
    selection = {
        row["id"]: row["expected_anchors"]
        for row in study["results"]
        if row["dataset"] == "public_development_validation"
        and row["format"] == "compact"
        and row["strategy"] == "C3"
        and row["expected_anchors"]
    }
    result = {}
    for row in rows(bank):
        if row["id"] not in selection:
            continue
        annotated = {
            (*page_key(item), norm(item["anchor"])): item
            for group in row["evidence_sets"]
            for item in group
            if item.get("anchor") and norm(item["anchor"])
        }
        if len(annotated) != selection[row["id"]]:
            raise ValueError(f"Изменена разметка якорей: {row['id']}")
        result[row["id"]] = row, list(annotated.values())
    if (
        result.keys() != SHORT_QUERIES.keys()
        or sum(len(item[1]) for item in result.values()) != 7
    ):
        raise ValueError(
            "Архив GPU и разметка больше не задают фиксированный срез из семи якорей"
        )
    return result


def archived_view(record: dict, key: tuple[str, int]) -> dict:
    """Сохранить наблюдаемое состояние архива top-10."""
    man = key[0]
    return {
        "target_in_effective_scope": man in record["effective_scope"],
        "target_in_top5_man": man in record["manual_ids"][:5],
        "top5_man": record["manual_ids"][:5],
        "man_rank": next(
            (i for i, doc in enumerate(record["manual_ids"], 1) if doc == man), None
        ),
        "page_rank_at_10": next(
            (i for i, hit in enumerate(record["hits"], 1) if page_key(hit) == key), None
        ),
        "effective_man_count": len(record["effective_scope"]),
        "model_status": record["model_status"],
    }


def deep_view(run: RetrievalRun, query: Query, key: tuple[str, int]) -> dict:
    """Записать ранг и явно различить позднюю страницу и отсутствие кандидата."""
    rank = next((i for i, hit in enumerate(run.hits, 1) if hit.key == key), None)
    return {
        "query": asdict(query),
        "target_in_effective_scope": key[0] in run.effective_scope,
        "top5_man": list(run.manual_ids[:5]),
        "man_rank": next(
            (i for i, doc in enumerate(run.manual_ids, 1) if doc == key[0]), None
        ),
        "page_rank": rank,
        "top10_hit": rank is not None and rank <= 10,
        "returned_pages": len(run.hits),
        "effective_man_count": len(run.effective_scope),
        "model_status": run.model_status,
        "failure_stage": (
            None
            if rank is not None and rank <= 10
            else "document_routing"
            if key[0] not in run.effective_scope
            else "page_ranking_below_cutoff"
            if rank is not None
            else "no_ranked_page_match"
        ),
    }


def local_evidence(item: dict, page: dict, diagnostics: dict) -> dict:
    """Проверить якорь в каноническом тексте и отделить слипшиеся пробелы."""
    source = norm(page["text"])
    anchor = norm(item["anchor"])
    start = source.find(anchor)
    packed_source, packed_anchor = source.replace(" ", ""), anchor.replace(" ", "")
    packed_start = packed_source.find(packed_anchor)
    return {
        "page_id": page["page_id"],
        "anchor": item["anchor"],
        "verbatim_normalized_match": start >= 0,
        "match_after_whitespace_removal": packed_start >= 0,
        "canonical_excerpt": (
            source[max(0, start - 55) : start + len(anchor) + 90]
            if start >= 0
            else None
        ),
        "whitespace_free_excerpt": (
            packed_source[
                max(0, packed_start - 35) : packed_start + len(packed_anchor) + 50
            ]
            if start < 0 and packed_start >= 0
            else None
        ),
        "text_source": diagnostics["text_source"],
        "text_language": diagnostics.get("language"),
        "physical_doc_page": [item["doc_id"], item["page_num"]],
    }


def execute(args) -> dict:
    """Измерить все заданные случаи, не подавая эталонные поля в поиск."""
    study = json.loads(args.token_study.read_bytes())
    if (digest(args.rankings), digest(args.chunks)) != (
        study["rankings_sha256"],
        study["chunks_sha256"],
    ):
        raise ValueError("Ранги или экспорт чанков отличаются от архивного GPU-прогона")
    cases = case_sources(args.token_study, args.bank)
    saved = {(r["method"], r["id"]): r for r in rows(args.rankings) if r["id"] in cases}
    keys = {page_key(item) for _, items in cases.values() for item in items}
    canon = args.data_root / "v2"
    profiles = {
        r["doc_id"]: r for r in rows(args.data_root / "v2_2/manual_profiles.jsonl")
    }
    manifest = {
        r["doc_id"]: r
        for r in json.loads((canon / "corpus_manifest.json").read_bytes())
    }
    pages = {
        page_key(r): r
        for r in rows(canon / "corpus_pages.jsonl")
        if page_key(r) in keys
    }
    diagnostics = {
        page_key(r): r
        for r in rows(canon / "page_diagnostics.jsonl")
        if page_key(r) in keys
    }
    model_index = json.loads((args.data_root / "v2_2/model_index.json").read_bytes())[
        "keys"
    ]

    output = {}
    for qid, (row, sources) in sorted(cases.items()):
        item = sources[0]
        assert len(sources) == 1
        key = page_key(item)
        man = key[0]
        profile, doc = profiles[man], manifest[man]
        output[qid] = {
            "split": row["split"],
            "modality": row["modality"],
            "query": asdict(Query(row["question"])),
            "evidence": local_evidence(item, pages[key], diagnostics[key]),
            "catalogue": {
                field: doc[field] for field in ("brand", "model", "category")
            },
            "routing_profile": {
                field: profile[field]
                for field in ("brand", "category", "metadata_status")
            },
            "literal_aliases_in_question": [
                {"alias": alias, **entry}
                for alias, entries in model_index.items()
                if alias in model_key(row["question"])
                for entry in entries
                if entry["doc_id"] == man
            ],
            "shared_page_words": sorted(
                set(tokenize(row["question"])) & set(tokenize(pages[key]["text"]))
            ),
            "methods": {},
        }

    for method in ("bm25", "tfidf", "e5"):
        backend = RetrievalBackend.load(
            method,
            args.data_root,
            expanded_snapshot=args.expanded_snapshot,
            chunks=args.chunks,
            e5_index=args.e5_index,
            e5_model_dir=args.e5_model_dir,
            plans=args.plans,
        )
        for qid, case in output.items():
            archived = saved[method, qid]
            query = Query(**case["query"])
            key = tuple(case["evidence"]["physical_doc_page"])
            if archived["query"] != asdict(query):
                raise ValueError(f"Рабочий ввод отличается от архива: {qid}/{method}")
            run = backend.search(query, top_k=4969)
            current = [hit.key for hit in run.hits[:10]]
            past = [page_key(hit) for hit in archived["hits"]]
            if current != past or sorted(run.effective_scope) != sorted(
                archived["effective_scope"]
            ):
                raise ValueError(
                    f"Текущий top-10 или область не воспроизводит архив: {qid}/{method}"
                )
            archived_result = archived_view(archived, key)
            if method == "bm25" and archived_result["page_rank_at_10"] is not None:
                raise ValueError(
                    f"Отобранная страница BM25 больше не является пропуском: {qid}"
                )

            case["methods"][method] = {
                "archived": archived_result,
                "same_configuration_deep": deep_view(run, query, key),
            }
            if method == "bm25":
                extracted = extract_query(query.text, backend.lexical.release)
                short = Query(SHORT_QUERIES[qid])
                case["bm25_diagnostics"] = {
                    "user_text_metadata": deep_view(
                        backend.search(extracted, top_k=4969), extracted, key
                    ),
                    "wording_only": deep_view(
                        backend.search(short, top_k=4969), short, key
                    ),
                }
        del backend

    return {
        "cases": output,
        "input_sha256": {
            "gpu_study": digest(args.token_study),
            "open_rankings": digest(args.rankings),
            "question_bank": digest(args.bank),
            "chunks": digest(args.chunks),
            "pages": digest(canon / "corpus_pages.jsonl"),
        },
        "methodology": (
            "Семь открытых якорей из BM25 C3 GPU-среза. Полное ранжирование в прежней эффективной "
            "области, сначала сверены top-10 и области. Два отдельных диагностических варианта "
            "BM25 использовали только видимый вопрос, без документных эталонов. Это post-hoc срез."
        ),
    }


def main() -> None:
    """Сохранить повопросный список доказательств и причин в JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--token-study", type=Path, default=GPU_STUDY)
    parser.add_argument("--bank", type=Path, default=BANK)
    parser.add_argument("--rankings", type=Path, default=RANKINGS)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data/jsons")
    parser.add_argument("--chunks", type=Path, required=True)
    parser.add_argument("--expanded-snapshot", type=Path, required=True)
    parser.add_argument(
        "--e5-index",
        type=Path,
        default=ROOT / "data/processed/corpus_page_embeddings_v2.npz",
    )
    parser.add_argument("--e5-model-dir", type=Path, required=True)
    parser.add_argument(
        "--plans", type=Path, default=LEXICAL_CONFIG
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = execute(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
