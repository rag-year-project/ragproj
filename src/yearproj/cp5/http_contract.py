"""Project a verified CP5 live trace onto the CP4 HTTP response."""

import re
from collections.abc import Mapping
from math import isfinite
from typing import Any

from yearproj.context.context_builder import _VISUAL_REQUEST
from yearproj.generation.rag_generation import GeneratorError
from yearproj.retrieval.rag_retrieval import source_matches_model
from yearproj.retrieval.staged_retrieval import Query

_STATUSES = ("answered", "partial", "needs_clarification", "insufficient_evidence")
_MODEL_STATUSES = (
    "confirmed",
    "unspecified",
    "unresolved",
    "multiple",
    "catalogue_or_conflict",
)
_EVIDENCE_ID = re.compile(r"E[1-9][0-9]*")
_DOC_ID = re.compile(r"MAN-[1-9][0-9]*")
_HASH = re.compile(r"[0-9a-f]{64}")
type Record = dict[str, Any]


def _match(value: Any, pattern: re.Pattern) -> bool:
    return isinstance(value, str) and pattern.fullmatch(value) is not None


def _timings(trace: Mapping[str, Any], early: bool) -> dict[str, float]:
    result = {}
    for phase in ("retrieval", "context", "generation", "validation", "total"):
        key = f"{phase}_ms"
        value = trace.get(key)
        if value is None and early and phase in {"context", "generation", "validation"}:
            # The routing clarification gate runs before these phases.
            value = 0.0
        if type(value) not in (int, float) or not isfinite(value) or value < 0:
            raise ValueError(f"Trace lacks a valid timing for phase {phase}")
        result[phase] = float(value)
    if result["total"] < max(
        result[phase] for phase in ("retrieval", "context", "generation", "validation")
    ):
        raise ValueError("A trace phase exceeds its total timing")
    return result


def _tokens(usage: Mapping[str, Any], field: str) -> int | None:
    value = usage.get(field)
    if value is not None and (type(value) is not int or value < 0):
        raise ValueError(f"Invalid usage field {field}")
    return value


def _citation(source: Mapping[str, Any], quote: str) -> Record:
    if (
        not _match(source.get("id"), _EVIDENCE_ID)
        or not _match(source.get("doc_id"), _DOC_ID)
        or type(source.get("page_num")) is not int
        or source["page_num"] < 1
        or not _match(source.get("pdf_sha256"), _HASH)
        or not isinstance(quote, str)
    ):
        raise ValueError("Invalid cited PDF provenance")
    return {
        "id": source["id"],
        "document_id": source["doc_id"],
        "page_num": source["page_num"],
        "pdf_url": None,
        "quote": quote,
        "pdf_sha256": source["pdf_sha256"],
        "source_span": None,
        "page_span": None,
    }


def _visual(source: Mapping[str, Any]) -> Record:
    origin = _citation(source, "")
    page_id, visual_id, region_id, bounds = (
        source.get(name) for name in ("page_id", "visual_id", "region_id", "bbox")
    )
    page_prefix = f"{origin['document_id']}_"
    if (
        not isinstance(page_id, str)
        or not page_id.startswith(page_prefix)
        or any(
            value is not None
            and (not isinstance(value, str) or any(c in value for c in "/\\\0\n\r"))
            for value in (page_id, visual_id, region_id)
        )
        or not _match(source.get("image_sha256"), _HASH)
    ):
        raise ValueError("Invalid visual origin")
    if source["kind"] == "crop":
        if (
            not isinstance(region_id, str)
            or not region_id.startswith(page_id)
            or visual_id != region_id
            or not isinstance(bounds, (list, tuple))
            or len(bounds) != 4
            or any(type(v) not in (int, float) or not 0 <= v <= 1 for v in bounds)
            or not (bounds[0] < bounds[2] and bounds[1] < bounds[3])
        ):
            raise ValueError("Invalid visual crop")
    elif visual_id != page_id or region_id is not None or bounds is not None:
        raise ValueError("Invalid full-page visual origin")
    return {
        "id": origin["id"],
        "kind": source["kind"],
        "document_id": origin["document_id"],
        "page_num": origin["page_num"],
        "page_id": page_id,
        "pdf_sha256": origin["pdf_sha256"],
        "image_sha256": source["image_sha256"],
        "visual_id": visual_id,
        "region_id": region_id,
        "bbox": list(bounds) if bounds is not None else None,
        "bbox_verified": False if bounds is not None else None,
    }


def project(
    trace: Mapping[str, Any],
    *,
    retriever: str,
    generator_model: str,
    corpus_version: str,
    query: Query | None = None,
    models_by_doc: Mapping[str, str] | None = None,
) -> tuple[Record, Record]:
    """Return a ForwardResponse payload and a separate visual evidence sidecar."""
    status = trace.get("status")
    if status not in _STATUSES:
        kind = (
            status
            if status in ("timeout", "transport", "truncated")
            else "invalid_response"
        )
        raise GeneratorError("Трасса CP5 завершилась технической ошибкой", kind=kind)
    model_status = trace.get("model_status")
    if model_status not in _MODEL_STATUSES:
        raise ValueError("Trace lacks a valid retrieval model_status")
    if not all(
        isinstance(value, str) and value.strip()
        for value in (retriever, generator_model, corpus_version)
    ):
        raise ValueError(
            "Response metadata requires nonempty retriever, generator and corpus identifiers"
        )
    answer = trace.get("answer")
    if not isinstance(answer, str) or not answer.strip():
        raise ValueError("Trace lacks an answer string")
    early = status == "needs_clarification" and "response" not in trace
    response = (
        trace.get("response") if not early else {"clarification": answer, "reason": ""}
    )
    validation = trace.get("validation")
    if not isinstance(response, Mapping) or (
        not early
        and (
            not isinstance(validation, Mapping)
            or validation.get("valid") is not True
            or response.get("status") != status
            or response.get("claims") != trace.get("claims")
        )
    ):
        raise GeneratorError("Трасса CP5 не прошла проверку", kind="invalid_response")
    clarification, reason = response.get("clarification"), response.get("reason")
    if not isinstance(clarification, str) or not isinstance(reason, str):
        raise TypeError("Trace lacks clarification or reason fields")
    times = _timings(trace, early)
    usage = trace.get("usage", {})
    if not isinstance(usage, Mapping):
        raise TypeError("Trace contains invalid usage")

    evidence = trace.get("evidence", [])
    sources = {item["id"]: item for item in evidence}
    if len(sources) != len(evidence):
        raise ValueError("Trace contains repeated evidence identifiers")
    visual = [_visual(item) for item in evidence if item["kind"] in ("page", "crop")]
    claims, visual_claims, models = [], [], []
    model_matches = True
    claims_input = trace.get("claims")
    if not isinstance(claims_input, list) or bool(claims_input) != (
        status in ("answered", "partial")
    ):
        raise ValueError("Trace claims disagree with response status")
    for index, claim in enumerate(claims_input, start=1):
        citations, visual_ids = [], []
        for ref in claim["citations"]:
            source = sources.get(ref["id"])
            if source is None or source["kind"] not in ("text", "page", "crop"):
                raise ValueError("A claim cites an unavailable source")
            model = (models_by_doc or {}).get(source["doc_id"])
            if model and model not in models:
                models.append(model)
            if query is None or not source_matches_model(query.model, model):
                model_matches = False
            if source["kind"] != "text":
                if ref["quote"] != "":
                    raise ValueError("A visual citation cannot have a text quote")
                visual_ids.append(ref["id"])
            citations.append(_citation(source, ref["quote"]))
        if visual_ids:
            visual_claims.append({"claim_index": index, "evidence_ids": visual_ids})
        claims.append({"text": claim["text"], "citations": citations})
    visual_needed = bool(
        visual_claims or (query is not None and _VISUAL_REQUEST.search(query.text))
    )
    forward = {
        "answer": answer,
        "status": status,
        "claims": claims,
        "conditional": bool(claims)
        and (model_status != "confirmed" or not model_matches),
        "models_in_evidence": models,
        "clarification": clarification or None,
        "reason": reason or None,
        "visual_check_required": visual_needed,
        "retriever": retriever,
        "generator_model": generator_model,
        "corpus_version": corpus_version,
        "answer_mode": "generative",
        "timings_ms": times,
        "prompt_tokens": _tokens(usage, "prompt_tokens"),
        "completion_tokens": _tokens(usage, "completion_tokens"),
    }
    return forward, {
        "schema_version": 1,
        "model_status": model_status,
        "visual_check_required": visual_needed,
        "semantic_verified": False,
        "visual_evidence": visual,
        "visual_citations": visual_claims,
    }
