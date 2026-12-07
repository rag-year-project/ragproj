"""Separate document scope from catalogue designations and search normalization."""

import re
import unicodedata
from collections import defaultdict

# Entries transcribed from explicit model lists, family or series labels in v2.
# Each group includes the physical page and a context marker as well as its values.
DOCUMENT_SCOPE = {
    "MAN-1": (1, "Baxi Combi", "compatible_model", ("825", "830", "836")),
    "MAN-2": (2, "Natural Gas", "compatible_model", ("Combi 80e", "Combi 105e")),
    "MAN-7": (1, "ecoTEC exclusive", "compatible_model", ("832", "838")),
    "MAN-9": (1, "Vitocal 150-A Compact", "series", ("Vitocal 150-A Compact",)),
    "MAN-10": (
        1,
        "GREENSTAR 12Ri, 15Ri",
        "compatible_model",
        ("12Ri", "15Ri", "18Ri", "24Ri"),
    ),
    "MAN-11": (1, "Independent + Combi", "compatible_model", ("C24", "C30", "C35")),
    "MAN-13": (
        1,
        "Dishwasher",
        "series",
        ("SHSM63****", "SHS863****", "SHS843****", "SHVM63****", "SHV863****"),
    ),
    "MAN-16": (
        1,
        "Model:",
        "compatible_model",
        ("RS2544", "RS2622", "RS2644", "RS2666", "RS2777"),
    ),
    "MAN-20": (
        1,
        "USER MANUAL FOR 3D PRINTERS",
        "compatible_model",
        ("ORIGINAL PRUSA i3 MK3S+ KIT", "ORIGINAL PRUSA i3 MK3S+"),
    ),
    "MAN-22": (
        1,
        "Мультиварка",
        "compatible_model",
        ("RMC-M25", "RMC-M252", "RMC-M253"),
    ),
    "MAN-33": (
        1,
        "Płyta gazowa",
        "series",
        (
            "BG3xA",
            "BG6xA",
            "BG6xB",
            "BG6xD",
            "BG6xE",
            "BG7xA",
            "BG7xB",
            "BG7xC",
            "BG7xD",
            "BG9xA",
            "BG9xB",
            "BG9xD",
            "BG9xE",
        ),
    ),
    "MAN-37": (
        1,
        "Model No.",
        "compatible_model",
        ("NN-SN67KS", "NN-SN66KB", "NN-SN65KW", "NN-SN65KB"),
    ),
    "MAN-38": (
        1,
        "Models no.",
        "compatible_model",
        ("NN-SN651B", "NN-SN651W", "NN-SN661S", "NN-SN671S"),
    ),
    "MAN-40": (1, "Model No.", "compatible_model", ("NN-SN97HS", "NN-SN77HS")),
    "MAN-41": (
        1,
        "Microwave Oven",
        "compatible_model",
        ("BFL524MB0B", "BFL524MS0B", "BFL523MS0B", "BFL523MW0B", "BFL523MB0B"),
    ),
    "MAN-44": (1, "Hand blender", "series", ("MSM6B...", "MSMP...")),
    "MAN-47": (1, "Operating instructions", "series", ("TDS12..",)),
    "MAN-48": (1, "003 TDA23..GB", "series", ("TDA23..GB",)),
    "MAN-51": (
        1,
        "get started",
        "commercial_name",
        ("VORTEX ® MINI", "VORTEX ® MINI PLUS"),
    ),
    "MAN-55": (1, "Model No.1.0 L", "compatible_model", ("SR-DL105", "SR-DL185")),
    "MAN-56": (1, "DesignLine", "series", ("TAT3P42...",)),
    "MAN-57": (1, "Warming drawer", "compatible_model", ("BIC510N.0", "BID510N.0")),
    "MAN-58": (1, "Warming drawer", "series", ("BI.7101...", "BI.9101...")),
    "MAN-59": (1, "Встраиваемый духовой шкаф", "series", ("HBA53....",)),
    "MAN-62": (1, "КОФЕМАШИНА", "series", ("ECAM38X.7Y", "ECAM38X.8Y", "ECAM38X.9Y")),
    "MAN-63": (1, "Инструкции по применению", "series", ("ECAM31X.6Y", "31X.8Y")),
    "MAN-64": (1, "Инструкции по применению", "series", ("ECAM47X.XY",)),
    "MAN-65": (
        1,
        "Инструкции по применению",
        "series",
        ("ECAM630.35", "ECAM630.55", "ECAM630.75"),
    ),
    "MAN-67": (1, "Quick guide", "series", ("EXAM42X.5Y", "FEB42XY")),
    "MAN-68": (1, "Инструкции по применению", "series", ("EXAM42X.5Y", "FEB42XY")),
    "MAN-69": (1, "KOFFIEMACHINE", "series", ("ECAM45X.6Y", "45X.8Y")),
    "MAN-70": (1, "КОФЕМАШИНА", "series", ("ECAM22X.6Y", "22X.8Y")),
    "MAN-78": (
        1,
        "МОДЕЛИ",
        "compatible_model",
        (
            "HSU-07HSL103/R3-W(IN)",
            "HSU-07HSL103/R3(OUT)",
            "HSU-09HSL103/R3-W(IN)",
            "HSU-09HSL103/R3(OUT)",
            "HSU-12HSL103/R3-W(IN)",
            "HSU-12HSL103/R3(OUT)",
            "HSU-18HSL103/R3-W(IN)",
            "HSU-18HSL103/R3(OUT)",
            "HSU-24HSL103/R3-W(IN)",
            "HSU-24HSL103/R3(OUT)",
            "HSU-07HPL303/R3(IN)",
            "HSU-07HPL103/R3(OUT)",
            "HSU-09HPL303/R3(IN)",
            "HSU-09HPL103/R3(OUT)",
            "HSU-12HPL303/R3(IN)",
            "HSU-12HPL103/R3(OUT)",
            "HSU-18HPL303/R3(IN)",
            "HSU-18HPL103/R3(OUT)",
            "HSU-24HPL303/R3(IN)",
            "HSU-24HPL103/R3(OUT)",
            "AS20PS1HRA-M",
            "AS25PS1HRA-M",
            "AS35PS1HRA-M",
            "AS50PS1HRA-M",
            "AS70PS1HRA-M",
        ),
    ),
}

DOCUMENT_NAMES = {
    "MAN-6": (1, "series", "ecoTEC plus"),
    "MAN-7": (1, "series", "ecoTEC exclusive"),
    "MAN-10": (1, "series", "Greenstar"),
    "MAN-15": (1, "series", "PIE...B..."),
    "MAN-25": (1, "commercial_name", "SkyCooker"),
    "MAN-45": (1, "series", "ErgoMaster Serie 6"),
    "MAN-56": (1, "series", "DesignLine"),
    "MAN-64": (2, "commercial_name", "Eletta Ultra"),
    "MAN-70": (1, "commercial_name", "Magnifica Start"),
    "MAN-74": (1, "commercial_name", "Robot Vacuum S10+"),
}

CATALOG_SUFFIXES = {
    "MAN-25": ("SkyCooker", "RMC-M42S"),
    "MAN-36": ("HV3", "ME306832"),
    "MAN-72": (None, "L40 Ultra"),
    "MAN-74": (None, "S10+"),
    "MAN-75": (None, "H6"),
    "MAN-78": ("Coral On-Off", "HSU-09HPL303/R3"),
    "MAN-79": ("Odyssey Pro DC", "BSOI-10HN8/ERP"),
    "MAN-80": ("Aura", "BPAC-09 CP/N1_24Y"),
    "MAN-82": ("Evolution Digital Inverter", "BEC/EVI4-1500"),
    "MAN-85": (None, "PUH 6060 Wi-Fi IQ Home"),
}

DELONGHI_SUFFIX = re.compile(r"(.+?)\s+((?:ECAM|EXAM)\d{3}\.\d{2}\.[A-Z]+(?: EX:\d+)?)")
SINGLE_CODE = re.compile(r"(?=.*\d)[A-Z0-9]+(?:[.\-][A-Z0-9]+)*\+?")
# This catalogue model has .55 in its code while the PDF cover names .6Y/.8Y.
COVER_CONFLICTS = {"MAN-69": "ECAM45X.6Y - 45X.8Y"}


def normalized_model_key(value: str) -> str:
    """Normalize spelling and separators, preserving a meaningful plus sign."""
    return "".join(
        char
        for char in unicodedata.normalize("NFKC", value).casefold()
        if char.isalnum() or char == "+"
    )


def _match(page: dict, value: str):
    phrase = r"\s*".join(re.escape(part) for part in value.split())
    return re.search(r"(?<![\w+])" + phrase + r"(?![\w+])", page["text"], re.IGNORECASE)


def _page_evidence(page: dict, value: str, marker: str | None = None) -> dict | None:
    match = _match(page, value)
    context = _match(page, marker) if marker else match
    if match is None or context is None:
        return None
    start = min(match.start(), context.start())
    end = max(match.end(), context.end())
    if end - start > 240:
        start, end = match.span()
    return {
        "source": "corpus_v2_pdf_text",
        "page_id": page["page_id"],
        "page_num": page["page_num"],
        "excerpt": page["text"][start:end],
    }


def _designation(kind: str, value: str, status: str, evidence: list[dict]) -> dict:
    return {
        "kind": kind,
        "value": value,
        "key": normalized_model_key(value),
        "status": status,
        "evidence": evidence,
    }


def _catalogue_fields(row: dict):
    model = row["model"]
    match = DELONGHI_SUFFIX.fullmatch(model)
    if match and row["brand"] == "De'Longhi":
        yield "commercial_name", match[1]
        yield "exact_model", match[2]
    elif row["doc_id"] in CATALOG_SUFFIXES:
        name, code = CATALOG_SUFFIXES[row["doc_id"]]
        if name:
            yield "commercial_name", name
        yield "exact_model", code
    elif SINGLE_CODE.fullmatch(model) or model in {
        "Boston 2 RS",
        "Vitodens 111-W",
        "AVS 75 Interface Module",
        "Original Prusa i3 MK3S+",
        "Original Prusa MINI+",
        "S6 MaxV",
        "PVCSDC 8001",
    }:
        yield "exact_model", model
    else:
        yield "catalog_label", model


def _document_designations(row: dict, pages: dict[int, dict]) -> list[dict]:
    doc_id = row["doc_id"]
    model = row["model"]
    records = {}

    scope = DOCUMENT_SCOPE.get(doc_id)
    if scope:
        page_num, marker, kind, values = scope
        for value in values:
            if evidence := _page_evidence(pages[page_num], value, marker):
                claim = _designation(kind, value, "documented_scope", [evidence])
                records[kind, claim["key"]] = claim

    name = DOCUMENT_NAMES.get(doc_id)
    if name:
        page_num, kind, value = name
        if evidence := _page_evidence(pages[page_num], value):
            claim = _designation(kind, value, "documented_scope", [evidence])
            records[kind, claim["key"]] = claim

    documented_values = {claim["key"] for claim in records.values()}
    for alias in row["verified_aliases"]:
        key = normalized_model_key(alias)
        if key not in documented_values and (
            evidence := _page_evidence(pages[1], alias)
        ):
            claim = _designation(
                "verified_alias", alias, "verified_cover_v2", [evidence]
            )
            records[claim["kind"], key] = claim

    source = {
        "source": "v2_1_retrieval_metadata",
        "page_id": None,
        "page_num": None,
        "excerpt": model,
    }
    for kind, value in _catalogue_fields(row):
        key = normalized_model_key(value)
        if (kind, key) in records:
            continue
        if kind == "catalog_label" and key in documented_values:
            continue
        evidence = [source]
        status = "catalogue_only"
        if (
            doc_id == "MAN-64"
            and kind == "commercial_name"
            and (alternate := _page_evidence(pages[2], "Eletta Ultra"))
        ):
            status = "conflicts_with_document_name"
            evidence.append(alternate)
        elif kind == "exact_model":
            if doc_id in COVER_CONFLICTS:
                if conflict := _page_evidence(pages[1], COVER_CONFLICTS[doc_id]):
                    status = "conflicts_with_cover_scope"
                    evidence.append(conflict)
            else:
                pdf_match = next(
                    (
                        match
                        for number in range(1, min(len(pages), 5) + 1)
                        if (match := _page_evidence(pages[number], value))
                    ),
                    None,
                )
                if pdf_match:
                    evidence.append(pdf_match)
                    status = "matched_pdf_text"
        records[kind, key] = _designation(kind, value, status, evidence)
    return list(records.values())


def build_model_index(
    metadata: list[dict], pages_by_doc: dict[str, list[dict]]
) -> dict:
    """Keep catalog matches searchable while exposing their evidence and scope."""
    documents = []
    index = defaultdict(list)
    for row in metadata:
        doc_id = row["doc_id"]
        pages = {page["page_num"]: page for page in pages_by_doc[doc_id]}
        eligible = row["usable_as_filter"]
        claims = _document_designations(row, pages) if eligible else []
        documents.append(
            {
                "doc_id": doc_id,
                "brand": row["brand"],
                "category": row["category"],
                "eligible_for_lookup": eligible,
                "catalog_model": row["model"],
                "source_status": row["source_status"],
                "designations": claims,
            }
        )
        for claim in claims:
            if claim["status"] not in {
                "conflicts_with_cover_scope",
                "conflicts_with_document_name",
            }:
                index[claim["key"]].append(
                    {"doc_id": doc_id, "kind": claim["kind"], "status": claim["status"]}
                )
    return {"documents": documents, "keys": dict(sorted(index.items()))}
