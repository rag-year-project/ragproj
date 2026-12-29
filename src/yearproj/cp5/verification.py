"""Verify citation provenance, textual quotes, and literal quantities."""

import base64
import re
import unicodedata
from decimal import Decimal
from hashlib import sha256

from .inputs import encode
from .metrics import Record, box_iou

_STATUSES = ("answered", "partial", "needs_clarification", "insufficient_evidence")
_EVIDENCE_ID = re.compile(r"E[1-9][0-9]*")
_HASH = re.compile(r"[0-9a-f]{64}")
_JPEG = "data:image/jpeg;base64,"
_UNIT_NAMES = {
    "°C": ("°C", "° C", "°С", "° С"),
    "°F": ("°F", "° F"),
    "V AC": ("V AC", "VAC", "В AC"),
    "V DC": ("V DC", "VDC", "В DC"),
    "V": ("V", "В"),
    "mV": ("mV", "мВ"),
    "A": ("A", "А"),
    "mA": ("mA", "мА"),
    "W": ("W", "Вт"),
    "kW": ("kW", "кВт"),
    "kWh": ("kWh", "кВт·ч", "кВт*ч", "кВт ч"),
    "Wh": ("Wh", "Вт·ч", "Вт*ч", "Вт ч"),
    "BTU": ("BTU", "БТЕ"),
    "BTU/h": ("BTU/h", "БТЕ/ч"),
    "Hz": ("Hz", "Гц"),
    "kHz": ("kHz", "кГц"),
    "Pa": ("Pa", "Па"),
    "kPa": ("kPa", "кПа"),
    "MPa": ("MPa", "МПа"),
    "bar": ("bar", "бар"),
    "psi": ("psi",),
    "Ω": ("Ω", "Ом"),
    "kΩ": ("kΩ", "кОм"),
    "L": ("l", "L", "л"),
    "mL": ("ml", "mL", "мл"),
    "L/min": ("l/min", "L/min", "л/мин"),
    "L/h": ("l/h", "L/h", "л/ч"),
    "m³/h": ("m3/h", "м3/ч"),
    "mm": ("mm", "мм"),
    "mm²": ("mm2", "мм2"),
    "cm": ("cm", "см"),
    "m": ("m", "м"),
    "in": ("inch", "inches", "дюйм", "дюйма", "дюймов"),
    "m²": ("m2", "м2"),
    "m/s": ("m/s", "м/с"),
    "mg": ("mg", "мг"),
    "μg": ("μg", "мкг"),
    "g": ("g", "г"),
    "kg": ("kg", "кг"),
    "min": ("min", "minute", "minutes", "мин", "минут", "минуты"),
    "s": ("s", "sec", "second", "seconds", "сек", "секунд", "секунды"),
    "h": ("h", "hour", "hours", "ч", "час", "часа", "часов"),
    "N·m": ("N·m", "N*m", "Н·м", "Н*м", "Нм"),
    "rpm": ("rpm", "об/мин"),
    "% RH": ("% RH", "%RH"),
    "%": ("%",),
    "dB": ("dB", "дБ"),
}
_UNITS = {alias: name for name, aliases in _UNIT_NAMES.items() for alias in aliases}
_UNIT_PATTERN = "|".join(
    re.escape(alias) for alias in sorted(_UNITS, key=len, reverse=True)
)
_QUANTITY = re.compile(
    r"(?<![\w.,])(?P<number>(?:(?<!\d)[+\-])?"
    r"(?:\d{1,3}(?: \d{3})+(?:[.,]\d+)?|\d+(?:[.,]\d+)?|[.,]\d+))(?!\d)"
    rf"(?: *(?P<unit>{_UNIT_PATTERN})(?![\w/]))?"
)


def _literal(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).split())


def _contains(phrase: str, text: str) -> bool:
    """Find a contiguous excerpt without cutting an identifier or decimal."""
    lead = r"(?<!\w)" if re.match(r"\w", phrase) else ""
    tail = r"(?!\w)" if re.search(r"\w$", phrase) else ""
    if phrase[0].isdigit():
        lead += r"(?<!\d[.,])(?<![+−-])(?<![+−] )"
        if re.match(r"\d{3}(?!\d)", phrase):
            lead += r"(?<!\d )"
    if phrase[-1].isdigit():
        tail += r"(?![.,]\d| \d{3}(?!\d))"
    return re.search(lead + re.escape(phrase) + tail, text) is not None


def _quantities(text: str) -> list[tuple[Decimal, str | None]]:
    normalized = _literal(unicodedata.normalize("NFKC", text))
    normalized = re.sub(r"([+−]) (?=\d)", r"\1", normalized).replace("−", "-")
    return list(
        dict.fromkeys(
            (
                Decimal(match["number"].replace(" ", "").replace(",", ".")),
                _UNITS.get(match["unit"]),
            )
            for match in _QUANTITY.finditer(normalized)
        )
    )


def _jpeg(url: object) -> bool:
    if not isinstance(url, str) or not url.startswith(_JPEG):
        return False
    try:
        image = base64.b64decode(url[len(_JPEG) :], validate=True)
    except ValueError:
        return False
    return image.startswith(b"\xff\xd8") and image.endswith(b"\xff\xd9")


def _crop_id(item: Record) -> bool:
    page_id, region_id, bounds = (
        item["page_id"],
        item.get("region_id"),
        item.get("bbox"),
    )
    if not isinstance(region_id, str) or region_id != item.get("visual_id"):
        return False
    try:
        box_iou(bounds, bounds)
    except (TypeError, ValueError):
        return False
    prefix = f"{page_id}:predicted:"
    if region_id.startswith(prefix):
        checksum = sha256(encode(bounds).encode()).hexdigest()[:20]
        return region_id == prefix + checksum
    return re.fullmatch(re.escape(page_id) + r"_r[0-9a-f]{20}", region_id) is not None


def _source_error(item: Record) -> str | None:
    doc, page, page_id, pdf_hash = (
        item.get(k) for k in ("doc_id", "page_num", "page_id", "pdf_sha256")
    )
    if (
        not isinstance(doc, str)
        or not doc
        or doc != doc.strip()
        or not isinstance(page_id, str)
        or not page_id
        or page_id != page_id.strip()
        or type(page) is not int
        or page < 1
        or not isinstance(pdf_hash, str)
        or not _HASH.fullmatch(pdf_hash)
    ):
        return "invalid_page_provenance"
    kind, text = item.get("kind"), item.get("text")
    if kind == "text":
        if (
            not isinstance(text, str)
            or not text.strip()
            or any(
                item.get(k) is not None
                for k in ("bbox", "image_url", "image_sha256", "region_id", "visual_id")
            )
        ):
            return "invalid_text_evidence"
        return None
    if kind not in ("page", "crop") or text != "":
        return "invalid_visual_kind"
    image_hash = item.get("image_sha256")
    if (
        not isinstance(image_hash, str)
        or not _HASH.fullmatch(image_hash)
        or not _jpeg(item.get("image_url"))
    ):
        return "invalid_visual_payload"
    if kind == "page" and (
        item.get("visual_id") != page_id
        or item.get("region_id") is not None
        or item.get("bbox") is not None
    ):
        return "invalid_visual_page_reference"
    if kind == "crop" and not _crop_id(item):
        return "invalid_visual_region_reference"
    return None


def _source_index(evidence: list[Record], errors: list[str]) -> dict[str, Record]:
    sources: dict[str, Record] = {}
    seen: set[str] = set()
    physical_pages: dict[tuple[str, int], tuple[str, str]] = {}
    page_ids: dict[str, tuple[str, int, str]] = {}
    pdfs: dict[str, str] = {}
    crops: dict[str, tuple[float, ...]] = {}
    images: dict[str, str] = {}
    if not isinstance(evidence, list):
        errors.append("evidence:expected_list")
        return sources
    for i, item in enumerate(evidence, start=1):
        identifier = item.get("id") if isinstance(item, dict) else None
        prefix = f"evidence[{i}]"
        if not isinstance(identifier, str) or not _EVIDENCE_ID.fullmatch(identifier):
            errors.append(f"{prefix}:invalid_evidence_id")
            continue
        if identifier in seen:
            errors.append(f"{prefix}:duplicate_evidence_id")
            sources.pop(identifier, None)
            continue
        seen.add(identifier)
        if error := _source_error(item):
            errors.append(f"{prefix}:{error}")
            continue
        doc, page, page_id, pdf_hash = (
            item[k] for k in ("doc_id", "page_num", "page_id", "pdf_sha256")
        )
        if (
            pdfs.setdefault(doc, pdf_hash) != pdf_hash
            or physical_pages.setdefault((doc, page), (page_id, pdf_hash))
            != (page_id, pdf_hash)
            or page_ids.setdefault(page_id, (doc, page, pdf_hash))
            != (doc, page, pdf_hash)
        ):
            errors.append(f"{prefix}:conflicting_page_provenance")
            continue
        if item["kind"] in ("page", "crop"):
            image_hash = item["image_sha256"]
            if images.setdefault(page_id, image_hash) != image_hash:
                errors.append(f"{prefix}:conflicting_image_hash")
                continue
        if item["kind"] == "crop":
            box, region = tuple(item["bbox"]), item["region_id"]
            if crops.setdefault(region, box) != box:
                errors.append(f"{prefix}:conflicting_region_bbox")
                continue
        sources[identifier] = item
    return sources


def _shape(response: Record, errors: list[str]) -> list[Record]:
    if not isinstance(response, dict) or set(response) != {
        "status",
        "claims",
        "clarification",
        "reason",
    }:
        errors.append("response:invalid_fields")
        return []
    status, clarification, reason = (
        response[k] for k in ("status", "clarification", "reason")
    )
    claims = response["claims"]
    if (
        status not in _STATUSES
        or not isinstance(clarification, str)
        or not isinstance(reason, str)
        or not isinstance(claims, list)
    ):
        errors.append("response:invalid_field_type_or_status")
        return []
    if bool(claims) != (status in ("answered", "partial")):
        errors.append("response:claims_incompatible_with_status")
    if status == "answered" and (reason.strip() or clarification.strip()):
        errors.append("response:unexpected_reason_or_clarification")
    if status == "needs_clarification" and not clarification.strip():
        errors.append("response:missing_clarification")
    if status in ("partial", "insufficient_evidence") and not reason.strip():
        errors.append("response:missing_reason")
    if status == "insufficient_evidence" and clarification.strip():
        errors.append("response:unexpected_clarification")
    return claims


def _check_claim(
    claim: Record,
    i: int,
    sources: dict[str, Record],
    errors: list[str],
    warnings: list[str],
) -> Record:
    path = f"claims[{i}]"
    result: Record = {
        "claim": i,
        "text_citations": [],
        "visual_citations": [],
        "quantities": [],
    }
    if (
        not isinstance(claim, dict)
        or set(claim) != {"text", "citations"}
        or not isinstance(claim["text"], str)
        or not claim["text"].strip()
        or not isinstance(claim["citations"], list)
        or not claim["citations"]
    ):
        errors.append(f"{path}:invalid_claim")
        return result
    quotes: list[str] = []
    seen = set()
    for j, citation in enumerate(claim["citations"], start=1):
        location = f"{path}.citations[{j}]"
        if (
            not isinstance(citation, dict)
            or set(citation) != {"id", "quote"}
            or not isinstance(citation["id"], str)
            or not isinstance(citation["quote"], str)
        ):
            errors.append(f"{location}:invalid_citation")
            continue
        identifier, quote = citation["id"], _literal(citation["quote"])
        if (identifier, quote) in seen:
            errors.append(f"{location}:duplicate_citation")
            continue
        seen.add((identifier, quote))
        source = sources.get(identifier)
        if source is None:
            errors.append(f"{location}:unknown_or_invalid_evidence")
        elif source["kind"] == "text":
            if not quote or not _contains(quote, _literal(source["text"])):
                errors.append(f"{location}:quote_not_found")
            else:
                quotes.append(quote)
                result["text_citations"].append(identifier)
        elif quote:
            errors.append(f"{location}:visual_quote_must_be_empty")
        else:
            result["visual_citations"].append(identifier)
    values = {value for quote in quotes for value in _quantities(quote)}
    for number, unit in _quantities(claim["text"]):
        if (number, unit) in values or (
            unit is None and any(number == v for v, _ in values)
        ):
            disposition = "found_in_cited_text"
        elif result["visual_citations"]:
            disposition = "requires_visual_review"
        else:
            disposition = "missing_in_cited_text"
            errors.append(f"{path}:number_or_unit_not_in_quote")
        result["quantities"].append(
            {"number": str(number), "unit": unit, "status": disposition}
        )
    if result["visual_citations"]:
        warnings.append(f"{path}:visual_review_required")
    return result


def _facts(required: list[str] | None, claims: list[Record]) -> Record | None:
    if required is None:
        return None
    if not isinstance(required, list) or not all(
        isinstance(s, str) and s.strip() for s in required
    ):
        raise ValueError("required_facts must be a list of non-empty strings")
    texts = [
        _literal(claim["text"]).casefold()
        for claim in claims
        if isinstance(claim, dict) and isinstance(claim.get("text"), str)
    ]
    results = [
        {
            "fact": fact,
            "literal_present": any(
                _contains(_literal(fact).casefold(), text) for text in texts
            ),
        }
        for fact in required
    ]
    return {
        "n": len(results),
        "literal_present": sum(result["literal_present"] for result in results),
        "items": results,
    }


def verify(
    response: Record, evidence: list[Record], *, required_facts: list[str] | None = None
) -> Record:
    """Check admissibility from the supplied context without rating entailment."""
    structural_errors: list[str] = []
    citation_errors: list[str] = []
    warnings: list[str] = []
    sources = _source_index(evidence, structural_errors)
    claims = _shape(response, structural_errors)
    checked = [
        _check_claim(claim, i, sources, citation_errors, warnings)
        for i, claim in enumerate(claims, start=1)
    ]
    if claims:
        warnings.append("semantic_review_required")
    return {
        "valid": not (structural_errors or citation_errors),
        "errors": structural_errors + citation_errors,
        "warnings": warnings,
        "structural_errors": structural_errors,
        "citation_errors": citation_errors,
        "claims": checked,
        "semantic_verified": False,
        "required_facts": _facts(required_facts, claims),
    }
