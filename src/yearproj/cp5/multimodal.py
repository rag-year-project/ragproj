"""Generate and validate Qwen3-VL answers from CP5 blind context exports."""

import argparse
import json
from http.client import HTTPConnection
from pathlib import Path
from time import perf_counter
from urllib.parse import urlsplit

from .inputs import PAGES, ROOT, digest, encode, fingerprint, index, read, write
from .protocol import VISUAL, visual_pages


def backend_info(endpoint, pin):
    address = urlsplit(endpoint)
    if address.scheme != "http" or address.hostname not in (
        "127.0.0.1",
        "localhost",
        "::1",
    ):
        raise ValueError("Expected a loopback llama.cpp endpoint")
    conn = HTTPConnection(address.hostname, address.port, timeout=10)
    try:
        conn.request("GET", "/props")
        props = json.loads(conn.getresponse().read())
    finally:
        conn.close()
    filename = Path(props["model_path"]).name
    if filename not in pin["weights"] or not props["modalities"].get("vision"):
        raise ValueError(
            "Expected the pinned Qwen3-VL filename and an active projector"
        )
    return {
        "filename": filename,
        "build": props["build_info"],
        "vision": True,
        "template": fingerprint(props["chat_template"]),
        "weight_check": "server filename only; verify SHA-256 at launch",
    }


def record_from_hits(question, hits, pages, texts, kind, query_id="live"):
    contexts = []
    for hit in hits:
        key = hit["doc_id"], hit["page_num"]
        item = {"doc_id": key[0], "page_num": key[1]}
        if kind in ("text", "mixed") and key in texts:
            item["text"] = texts[key]
        if kind in ("image", "mixed"):
            page = pages[key]
            item.update(
                image_path=page["image_path"], image_sha256=page["image_sha256"]
            )
            if hit.get("regions"):
                item["regions"] = hit["regions"]
        contexts.append(item)
    return {"id": query_id, "question": question, "contexts": contexts}


def answer(record, pages, generator, *, root=VISUAL, budget=None):
    """No answer keys, gold boxes, automatic quality judgements or hidden retries."""
    from .mm_context import build
    from .verification import verify

    start = perf_counter()
    evidence = (
        build(record, pages, root, **(budget or {})) if record["contexts"] else []
    )
    prepared = perf_counter()
    if evidence:
        response = generator.generate(record["question"], evidence)
    else:
        response = {
            "status": "insufficient_evidence",
            "claims": [],
            "reason": "Нет источников",
            "clarification": "",
        }
    generated = perf_counter()
    validation = verify(response, evidence)
    validation_ms = (perf_counter() - generated) * 1000
    public = [{k: v for k, v in e.items() if k != "image_url"} for e in evidence]
    trace = {
        "id": record["id"],
        "evidence": public,
        "validation": validation,
        "usage": generator.last_usage if evidence else {},
        "response": response,
        "context_ms": (prepared - start) * 1000,
        "generation_ms": (generated - prepared) * 1000,
        "validation_ms": validation_ms,
    }
    if not validation["valid"]:
        trace["status"] = "invalid_response"
        trace["answer"] = ""
        trace["claims"] = []
        trace["citations"] = []
    else:
        trace["status"] = response["status"]
        trace["claims"] = response["claims"]
        trace["answer"] = (
            " ".join(c["text"] for c in response["claims"])
            or response["clarification"]
            or response["reason"]
        )
        sources = {s["id"]: s for s in public}
        trace["citations"] = [
            {**sources[c["id"]], "quote": c["quote"]}
            for claim in response["claims"]
            for c in claim["citations"]
        ]
    trace["pipeline_ms"] = 1000 * (perf_counter() - start)
    return trace


def live(retriever, query, generator, *, kind="mixed", top_k=10, budget=None):
    """Use the CP4 Retriever protocol; preserve its scope and clarification gate."""
    if kind not in {"text", "image", "mixed"}:
        raise ValueError(kind)
    start = perf_counter()
    run = retriever.search(query, top_k=top_k)
    ms = 1000 * (perf_counter() - start)
    if run.clarification:
        return {
            "status": "needs_clarification",
            "answer": run.clarification,
            "claims": [],
            "citations": [],
            "retrieval_ms": ms,
            "model_status": run.model_status,
            "total_ms": ms,
        }
    pages = visual_pages()
    texts = (
        {(p["doc_id"], p["page_num"]): p["text"] for p in read(PAGES)}
        if kind != "image"
        else {}
    )
    hits = [{"doc_id": h.doc_id, "page_num": h.page_num} for h in run.hits]
    trace = answer(
        record_from_hits(query.text, hits, pages, texts, kind),
        pages,
        generator,
        budget=budget,
    )
    return dict(
        trace,
        retrieval_ms=ms,
        total_ms=1000 * (perf_counter() - start),
        hits=hits,
        model_status=run.model_status,
    )


def generate(records, pages, generator, budget, out):
    predictions = []
    for record in records:
        started = perf_counter()
        generator.last_usage = {}
        try:
            trace = answer(record, pages, generator, budget=budget)
        except (RuntimeError, ValueError, OSError, KeyError, TypeError) as error:
            trace = {
                "id": record["id"],
                "status": "timeout"
                if isinstance(error, TimeoutError)
                else getattr(error, "kind", "error"),
                "usage": generator.last_usage,
                "error": f"{type(error).__name__}: {error}",
                "answer": "",
                "claims": [],
                "citations": [],
                "pipeline_ms": 1000 * (perf_counter() - started),
            }
        print(encode(trace), file=out, flush=True)
        predictions.append(
            {
                k: trace[k]
                for k in (
                    "id",
                    "answer",
                    "claims",
                    "citations",
                    "generation_ms",
                    "status",
                )
                if k in trace
            }
        )
    return predictions


def main():
    from .vlm import Generator

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("contexts", type=Path)
    parser.add_argument("configuration", choices=list("ABCDE"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--ids", nargs="+")
    parser.add_argument("--endpoint", default="http://127.0.0.1:18085")
    parser.add_argument("--max-pages", type=int, default=2)
    parser.add_argument("--max-chars", type=int, default=2400)
    parser.add_argument("--max-pixels", type=int, default=800000)
    parser.add_argument("--max-images", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--context-tokens", type=int, default=4096)
    parser.add_argument("--timeout", type=float, default=180)
    parser.add_argument("--schema-version", type=int, choices=(1, 2, 3), default=3)
    args = parser.parse_args()
    records = index(read(args.contexts))
    include_regions = any(
        "regions" in item for r in records.values() for item in r["contexts"]
    )
    selected = (
        [records[key] for key in args.ids] if args.ids else list(records.values())
    )
    index(selected)
    pages = visual_pages()
    generator = Generator(
        endpoint=args.endpoint,
        context_tokens=args.context_tokens,
        max_tokens=args.max_tokens,
        timeout=args.timeout,
        schema_version=args.schema_version,
    )
    budget = {
        k: vars(args)[k] for k in ("max_pages", "max_chars", "max_pixels", "max_images")
    }
    pin = json.loads((ROOT / "reports/rag_stabilization/model_pins.json").read_bytes())[
        "models"
    ]["qwen3-vl-8b"]
    config = {
        "configuration": args.configuration if not args.ids else "pilot",
        "seed": 42,
        "model": pin["repository"],
        "revision": pin["model_revision"],
        "prompt_sha256": generator.prompt_sha256,
        "contexts_sha256": digest(args.contexts),
        "parameters": dict(
            generator.parameters,
            budget=budget,
            include_regions=include_regions,
            backend=backend_info(args.endpoint, pin),
            expected_weights=pin["weights"],
            expected_projector_sha256="c6ba85508d82f42590e6eb77d5340369ab6fecf107a7561d809523d8aa5f3bfd",
        ),
    }
    if args.ids:
        config.update(
            ids=args.ids,
            variant=args.configuration,
            selected_sha256=fingerprint(selected),
        )
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "config.json").write_text(encode(config) + "\n", encoding="utf-8")
    with (args.output / "trace.jsonl").open("x", encoding="utf-8") as out:
        predictions = generate(selected, pages, generator, budget, out)
    write(args.output / "answers.jsonl", predictions)
    if any(
        p["status"]
        not in {"answered", "partial", "needs_clarification", "insufficient_evidence"}
        for p in predictions
    ):
        raise SystemExit("Some answers failed. See trace.jsonl.")


if __name__ == "__main__":
    main()
