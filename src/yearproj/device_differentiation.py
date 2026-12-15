"""Build page-evidenced comparison matrices from the v2.2 pilot and v2 text."""

import re
from collections import Counter, defaultdict
from itertools import combinations

from .technical_lexicon import normalize, normalize_with_spans

KINDS = {"component", "control_panel", "function", "program_or_mode"}
DESIGNATION_KINDS = {"exact_model", "series", "compatible_model"}
GUIDE = re.compile(
    r"(?im)^\s*(?:quick start guide|краткое руководство(?: пользователя)?)\s*$"
)
RESTRICTED = re.compile(
    r"\b(?:only|optional|depending on|some models|if available|if equipped|"
    r"только|опциональн\w*|в зависимости от|при наличии)\b"
)
# These short descriptions were derived from the full local source passages.
# Each one requires the exact textual evidence before it is eligible to index.
OBSERVATIONS = (
    (
        "MAN-17",
        9,
        "selectable_cooling_compartment",
        "component",
        "Cool Select Room\n▶  You can store various foods by selecting a mode",
        "отсек с выбором режима охлаждения",
    ),
    (
        "MAN-22",
        9,
        "masterchef_lite",
        "function",
        "используя функцию «МАСТЕРШЕФ ЛАЙТ», вы \nсможете изменять настройки прямо в процессе приготовления",
        "изменение настроек во время готовки",
    ),
    (
        "MAN-23",
        9,
        "десерты",
        "program_or_mode",
        "16.\t ДЕСЕРТЫ\n17.\t ЭКСПРЕСС",
        "программа приготовления десертов",
    ),
    (
        "MAN-25",
        12,
        "вакуум",
        "program_or_mode",
        "ВАКУУМ\nПриготовление различных продуктов в вакуумной упаковке",
        "программа готовки в вакууме",
    ),
    (
        "MAN-26",
        7,
        "светодиодный дисплей",
        "control_panel",
        "7.\t\nСветодиодный дисплей",
        "панель со светодиодным экраном",
    ),
    (
        "MAN-51",
        16,
        "dehydrate",
        "program_or_mode",
        "Dehydrate\nSlowly and evenly dries food",
        "режим сушки продуктов",
    ),
    (
        "MAN-52",
        21,
        "odor_filter",
        "component",
        "OdorErase filter will automatically begin removing odors and \noil residue",
        "фильтр для удаления запахов",
    ),
    (
        "MAN-53",
        9,
        "cooking_window",
        "component",
        "Air Frying Basket with \nClearCook Window",
        "смотровое окно корзины",
    ),
    (
        "MAN-60",
        6,
        "ring_heater_hot_air",
        "program_or_mode",
        "The fan distributes the heat from the ring-shaped heating element",
        "конвекция с кольцевым нагревателем",
    ),
    (
        "MAN-61",
        7,
        "ecoclean",
        "function",
        "Установка режима очистки, который восстанавливает самоочищающиеся поверхности",
        "восстановление самоочищающихся поверхностей",
    ),
    (
        "MAN-63",
        6,
        "my_drink_button",
        "control_panel",
        "Кнопка «My»: для индивидуальной настройки напитков",
        "кнопка персонализации напитков",
    ),
    (
        "MAN-64",
        22,
        "carafe_colour_indicator",
        "control_panel",
        'Индикатор "LatteCrema" (B3)\nЭто световой индикатор, который меняет цвет',
        "цветовой индикатор молочного графина",
    ),
)

# Translate only the scope expressed in the historical pilot. Every other row
# stays unknown at the revision/model level.
PILOT_SERIES = {"D69-P", "D70-X"}
PILOT_OPTIONAL = {"D62-D", "D69-M", "D71-M"}
SCOPED_OBSERVATIONS = (
    (
        "MAN-16",
        36,
        "ice_maker",
        "component",
        "The following options is limited to a model with the Ice Maker",
        "optional_configuration",
        None,
        "Ice Maker",
    ),
    (
        "MAN-17",
        56,
        "sparkling_water",
        "function",
        "CO2 Cylinder Installation and Sparkling Water Functions (only for RF33H9960S4)",
        "modification",
        "RF33H9960S4",
        "Sparkling Water",
    ),
)


def citation(page, quote, source, status, *, source_span=None):
    return {
        "doc_id": page["doc_id"],
        "page_id": page["page_id"],
        "page_num": page["page_num"],
        "quote": quote,
        "source": source,
        "status": status,
        "source_span": source_span,
    }


def _span(text, term):
    normalized, spans = normalize_with_spans(text)
    match = re.search(rf"(?<!\w){re.escape(normalize(term))}(?!\w)", normalized)
    if match:
        start, end = spans[match.start()][0], spans[match.end() - 1][1]
        return [start, end]
    return None


def _feature_concepts(lexicon):
    concepts = defaultdict(set)
    for record in lexicon:
        for forms in record["forms"].values():
            for form in forms:
                if not form["ambiguous"]:
                    for category in form["attested_categories"]:
                        concepts[category, normalize(form["term"])].add(
                            record["concept_id"]
                        )
    return {
        key: next(iter(values)) for key, values in concepts.items() if len(values) == 1
    }


def _group_profiles(profiles):
    groups = defaultdict(list)
    for row in profiles:
        if row["eligible_for_index"] and row["doc_id"] != "MAN-19":
            groups[row["brand"], row["category"]].append(row["doc_id"])
    return {group: docs for group, docs in groups.items() if len(docs) >= 2}


def _automatic_rows(rows, pages, group_by_doc, concepts):
    by_doc = defaultdict(list)
    invalid = Counter()
    for document in rows:
        doc_id = document["doc_id"]
        if doc_id not in group_by_doc:
            continue
        category = group_by_doc[doc_id][1]
        for kind, entries in document["features"].items():
            if kind not in KINDS:
                continue
            for entry in entries:
                page = pages.get((doc_id, entry["page_num"]))
                quote = entry["quote"]
                if (
                    page is None
                    or page["page_id"] != entry["page_id"]
                    or quote not in page["text"]
                ):
                    invalid[doc_id] += 1
                    continue
                key = entry["key"]
                start = page["text"].index(quote)
                by_doc[doc_id].append(
                    {
                        "feature_key": key,
                        "kind": kind,
                        "label": entry["matched_text"],
                        "concept_id": concepts.get(
                            (category, normalize(entry["matched_text"]))
                        ),
                        "scope": "unknown",
                        "presence": "unknown",
                        "reason": "literal_mention_requires_context_and_model_scope_review",
                        "evidence": citation(
                            page,
                            quote,
                            "v2_2/device_features.jsonl",
                            "text_attested_automatically",
                            source_span=[start, start + len(quote)],
                        ),
                    }
                )
    return by_doc, invalid


def _pilot_rows(pilot_matrix, pages):
    by_doc = defaultdict(list)
    applicability = []
    for raw in pilot_matrix:
        doc_id = raw["doc_id"]
        evidence_by_id = {}
        for kind, entries in raw["dimensions"].items():
            for x in entries:
                page = pages[doc_id, x["page_num"]]
                if page["page_id"] != x["page_id"]:
                    raise ValueError(
                        f"Pilot evidence changed physical page: {x['evidence_id']}"
                    )
                key = x["evidence_id"]
                evidence = citation(
                    page,
                    x["pdf_transcription"],
                    "v2_2/delonghi_pilot/feature_matrix.jsonl",
                    x["status"],
                )
                evidence["pdf_sha256"] = raw["pdf_sha256"]
                evidence_by_id[key] = evidence
                scope = "unknown"
                if key in PILOT_OPTIONAL:
                    scope = "optional_configuration"
                elif key in PILOT_SERIES:
                    scope = "series"
                by_doc[doc_id].append(
                    {
                        "feature_key": key,
                        "kind": kind,
                        "label": x["observation"],
                        "concept_id": None,
                        "scope": scope,
                        "presence": "present",
                        "scope_excerpt": x["applicability"],
                        "documented_designation": raw["documented_designation"],
                        "evidence": evidence,
                    }
                )
        for row in raw.get("variant_applicability", ()):
            applicability.append(
                {
                    "doc_id": doc_id,
                    "feature_key": row["feature_key"],
                    "label": row["label"],
                    "scope": "modification",
                    "designation": row["documented_variant"],
                    "presence": "present"
                    if row["status"] == "explicitly_available"
                    else "absent",
                    "source_status": row["status"],
                    "selection": row.get("selection"),
                    "evidence": evidence_by_id[row["evidence_id"]],
                }
            )
    return by_doc, applicability


def _curated_rows(pages, group_by_doc, concepts, by_doc):
    additions = defaultdict(list)
    diagnostics = []
    for doc_id, page_num, key, kind, literal, phrase in OBSERVATIONS:
        if doc_id not in group_by_doc:
            continue
        page = pages.get((doc_id, page_num))
        span = _span(page["text"], literal) if page else None
        if not span:
            diagnostics.append(
                {
                    "doc_id": doc_id,
                    "page_num": page_num,
                    "feature_key": key,
                    "reason": "literal_evidence_not_found",
                }
            )
            continue
        start, end = span
        quote = page["text"][start:end]
        category = group_by_doc[doc_id][1]
        concept = concepts.get((category, normalize(phrase)))
        automatic = next(
            (entry for entry in by_doc[doc_id] if entry["feature_key"] == key), None
        )
        if automatic and concept is None:
            concept = automatic["concept_id"]
        evidence = citation(
            page, quote, "corpus_v2_page_text", "reviewed_corpus_text", source_span=span
        )
        by_doc[doc_id].append(
            {
                "feature_key": key,
                "kind": kind,
                "label": phrase,
                "concept_id": concept,
                "scope": "unknown",
                "presence": "present",
                "evidence": evidence,
                "reason": "present_in_documented_configuration_model_scope_unresolved",
            }
        )
        if RESTRICTED.search(normalize(quote)):
            diagnostics.append(
                {
                    "doc_id": doc_id,
                    "page_num": page_num,
                    "feature_key": key,
                    "reason": "conditional_evidence_excluded_from_search",
                }
            )
            continue
        additions[page["page_id"]].append(
            {
                "kind": "feature",
                "text": phrase,
                "concept_id": concept,
                "feature_key": key,
                "matched_text": quote,
                "source_span": span,
                "language": "ru",
                "confidence": "high",
                "source": "device_feature_matrix",
                "evidence": evidence,
            }
        )
    return additions, diagnostics


def _supported_designations(model_index, pages):
    designations = defaultdict(dict)
    for record in model_index["documents"]:
        doc = record["doc_id"]
        for item in record["designations"]:
            if (
                item["kind"] not in DESIGNATION_KINDS
                or item["status"] == "catalogue_only"
            ):
                continue
            # Short generic numbers are weak evidence when compared across manuals.
            key = item["key"]
            if len(key) < 5 or key.isdigit():
                continue
            for entry in item["evidence"]:
                page = pages.get((doc, entry.get("page_num")))
                quote = entry.get("excerpt", "")
                if (
                    page
                    and page["page_id"] == entry["page_id"]
                    and quote
                    and quote in page["text"]
                ):
                    designations[doc][key] = {
                        "kind": item["kind"],
                        "value": item["value"],
                        "evidence": citation(
                            page,
                            quote,
                            "v2_2/model_index.json",
                            "text_attested_automatically",
                        ),
                    }
                    break
    return designations


def _scoped_rows(pages, group_by_doc, concepts, by_doc):
    for (
        doc,
        number,
        key,
        kind,
        literal,
        scope,
        designation,
        label,
    ) in SCOPED_OBSERVATIONS:
        if doc not in group_by_doc:
            continue
        page = pages.get((doc, number))
        span = _span(page["text"], literal) if page else None
        if span is None:
            continue
        start, end = span
        quote = page["text"][start:end]
        category = group_by_doc[doc][1]
        by_doc[doc].append(
            {
                "feature_key": key,
                "kind": kind,
                "label": label,
                "concept_id": concepts.get((category, normalize(label))),
                "scope": scope,
                "presence": "present",
                "documented_designation": designation,
                "evidence": citation(
                    page,
                    quote,
                    "corpus_v2_page_text",
                    "reviewed_corpus_text",
                    source_span=span,
                ),
            }
        )


def _relation_rows(groups, designations, pages, pilot_relations):
    relations = [
        {**row, "source": "v2_2/delonghi_pilot/document_relations.jsonl"}
        for row in pilot_relations
    ]
    for (brand, category), docs in groups.items():
        for doc in docs:
            cover = pages.get((doc, 1))
            match = GUIDE.search(cover["text"]) if cover else None
            if match:
                relations.append(
                    {
                        "doc_ids": [doc],
                        "kind": "quick_guide",
                        "status": "text_attested_automatically",
                        "evidence": [
                            citation(
                                cover,
                                match[0].strip(),
                                "corpus_v2_page_text",
                                "text_attested_automatically",
                            )
                        ],
                    }
                )
        for one, two in combinations(docs, 2):
            shared = designations[one].keys() & designations[two].keys()
            if shared:
                pairs = [
                    [designations[one][key], designations[two][key]]
                    for key in sorted(shared)
                ]
                relations.append(
                    {
                        "doc_ids": [one, two],
                        "brand": brand,
                        "category": category,
                        "kind": "documented_designation_overlap",
                        "status": "text_attested_automatically",
                        "limitation": "Общие обозначения требуют сверки применимости и редакций.",
                        "designations": pairs,
                        "evidence": [
                            item["evidence"] for pair in pairs for item in pair
                        ],
                    }
                )
    return relations


def _matrix_rows(groups, profiles, models, by_doc, pilot_matrix):
    pilot = {row["doc_id"]: row for row in pilot_matrix}
    matrix = []
    applicability = []
    diagnostics = []
    for (brand, category), docs in groups.items():
        features = sorted({x["feature_key"] for doc in docs for x in by_doc[doc]})
        for doc in docs:
            profile = profiles[doc]
            raw = pilot.get(doc, {})
            observed = sorted({row["feature_key"] for row in by_doc[doc]})
            matrix.append(
                {
                    "doc_id": doc,
                    "brand": brand,
                    "category": category,
                    "comparison_group": docs,
                    "pdf_filename": profile["pdf_filename"],
                    "pdf_sha256": profile["pdf_sha256"],
                    "catalogue_model": models.get(doc, {}).get("catalog_model"),
                    "documented_designation": raw.get("documented_designation"),
                    "dimensions": raw.get("dimensions", {}),
                    "observations": by_doc[doc],
                    "unobserved_group_feature_keys": sorted(
                        set(features) - set(observed)
                    ),
                }
            )
            best = {}
            for row in by_doc[doc]:
                key = row["feature_key"]
                if key not in best or best[key]["presence"] == "unknown":
                    best[key] = row
            for key in features:
                entry = best.get(key, {})
                applicability.append(
                    {
                        "doc_id": doc,
                        "feature_key": key,
                        "concept_id": entry.get("concept_id"),
                        "scope": entry.get("scope", "unknown"),
                        "presence": entry.get("presence", "unknown"),
                        "designation": entry.get("documented_designation"),
                        "evidence": entry.get("evidence"),
                        "reason": entry.get(
                            "reason",
                            "documented_evidence" if entry else "no_extracted_evidence",
                        ),
                    }
                )
        diagnostics.append(
            {
                "brand": brand,
                "category": category,
                "compared_documents": docs,
                "documents_with_evidence": [doc for doc in docs if by_doc[doc]],
                "observations": sum(len(by_doc[doc]) for doc in docs),
                "distinct_feature_keys": len(features),
            }
        )
    return matrix, applicability, diagnostics


def build_device_matrix(
    pages, profiles, features, lexicon, model_index, pilot_matrix, pilot_relations
):
    """Return matrices, relations, applicability, diagnostics, and page supplements."""
    pages = {(page["doc_id"], page["page_num"]): page for page in pages}
    groups = _group_profiles(profiles)
    group_by_doc = {doc: group for group, docs in groups.items() for doc in docs}
    concepts = _feature_concepts(lexicon)
    by_doc, invalid = _automatic_rows(features, pages, group_by_doc, concepts)
    historic, historic_applicability = _pilot_rows(pilot_matrix, pages)
    for doc, observations in historic.items():
        by_doc[doc].extend(observations)
    candidates, rejected = _curated_rows(pages, group_by_doc, concepts, by_doc)
    _scoped_rows(pages, group_by_doc, concepts, by_doc)
    designations = _supported_designations(model_index, pages)
    relations = _relation_rows(groups, designations, pages, pilot_relations)
    matrix, applicability, diagnostics = _matrix_rows(
        groups,
        {r["doc_id"]: r for r in profiles},
        {r["doc_id"]: r for r in model_index["documents"]},
        by_doc,
        pilot_matrix,
    )
    diagnostics.extend(rejected)
    diagnostics.append(
        {
            "comparison_groups": len(groups),
            "compared_documents": len(group_by_doc),
            "pages_with_search_candidates": len(candidates),
            "search_candidate_count": sum(map(len, candidates.values())),
            "rejected_automatic_citations_by_document": dict(invalid),
            "relation_types": dict(Counter(row["kind"] for row in relations)),
        }
    )
    return (
        matrix,
        relations,
        [*historic_applicability, *applicability],
        diagnostics,
        dict(candidates),
    )
