"""Generate and validate Qwen3-VL answers from CP5 blind context exports."""

import argparse
import json
import os
import sys
from http.client import HTTPConnection
from pathlib import Path
from time import perf_counter
from urllib.parse import urlsplit

from .inputs import PAGES, ROOT, digest, encode, fingerprint, index, read, write
from .protocol import VISUAL, visual_pages

_VALID_STATUSES = {
    "answered",
    "partial",
    "needs_clarification",
    "insufficient_evidence",
}
_COMPLETE_STATUSES = _VALID_STATUSES | {
    "invalid_response",
    "truncated",
    "context_overflow",
}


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


def _attempt(record, pages, generator, budget):
    started = perf_counter()
    generator.last_usage = {}
    try:
        return answer(record, pages, generator, budget=budget)
    except (RuntimeError, ValueError, OSError, KeyError, TypeError) as error:
        return {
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


def _prediction(trace):
    return {
        k: trace[k]
        for k in ("id", "answer", "claims", "citations", "generation_ms", "status")
        if k in trace
    }


def generate(records, pages, generator, budget, out):
    predictions = []
    for record in records:
        trace = _attempt(record, pages, generator, budget)
        print(encode(trace), file=out, flush=True)
        predictions.append(_prediction(trace))
    return predictions


def _write_rows(stream, rows):
    for row in rows:
        stream.write((encode(row) + "\n").encode())
    stream.flush()
    os.fsync(stream.fileno())


def _publish(path, rows):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        _write_rows(stream, rows)
    temporary.replace(path)


def _recover(stream, ids=None):
    """Keep the durable prefix and trim a torn final write."""
    traces = []
    stream.seek(0)
    while True:
        offset = stream.tell()
        line = stream.readline()
        if not line:
            break
        if not line.endswith(b"\n"):
            stream.truncate(offset)
            stream.flush()
            os.fsync(stream.fileno())
            break
        trace = json.loads(line)
        traces.append(trace)
    if ids is not None and (
        len(traces) > len(ids)
        or any(
            trace["id"] != expected or trace["status"] not in _COMPLETE_STATUSES
            for trace, expected in zip(traces, ids)
        )
    ):
        raise ValueError("Generation trace disagrees with selected IDs or statuses")
    return traces


def generate_resumable(records, pages, generator, budget, output, config):
    """Return 2 after a failed attempt that should be retried on the next launch."""
    from filelock import FileLock

    output.mkdir(parents=True, exist_ok=True)
    lock_path = output / ".generation.lock"
    with FileLock(lock_path, timeout=0):
        config_path = output / "config.json"
        trace_path = output / "trace.jsonl"
        answers_path = output / "answers.jsonl"
        if config_path.exists():
            if json.loads(config_path.read_bytes()) != config:
                raise ValueError(
                    "Generation config changed. Use a new output directory."
                )
        elif any(
            p.name not in {lock_path.name, "config.json.tmp"} for p in output.iterdir()
        ):
            raise ValueError("Cannot resume generation without config.json")
        else:
            _publish(config_path, (config,))
        ids = [r["id"] for r in records]
        with trace_path.open("a+b") as journal:
            traces = _recover(journal, ids)
            predictions = [_prediction(trace) for trace in traces]
            completed = len(predictions)
            print(f"CP5 generation {completed}/{len(ids)} saved", flush=True)
            if answers_path.exists():
                if completed != len(ids) or read(answers_path) != predictions:
                    raise ValueError(
                        "answers.jsonl disagrees with the generation trace"
                    )
                return 0
            start = perf_counter()
            for done, record in enumerate(records[completed:], completed + 1):
                trace = _attempt(record, pages, generator, budget)
                status = trace["status"]
                if status not in _COMPLETE_STATUSES:
                    with (output / "errors.jsonl").open("a+b") as errors:
                        _recover(errors)
                        _write_rows(errors, (trace,))
                    print(
                        f"CP5 generation stopped at {record['id']} ({status}). "
                        f"Run again with --resume. See {output / 'errors.jsonl'}.",
                        file=sys.stderr,
                        flush=True,
                    )
                    return 2
                _write_rows(journal, (trace,))
                predictions.append(_prediction(trace))
                eta = (perf_counter() - start) * (len(ids) - done) / (done - completed)
                print(
                    f"CP5 generation {done}/{len(ids)} {record['id']} ({status}) "
                    f"ETA {eta:.0f}s",
                    flush=True,
                )
        _publish(answers_path, predictions)
    return 0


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
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Save each query, retry interrupted requests and reuse completed answers",
    )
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
    if args.resume:
        config["parameters"].update(endpoint=args.endpoint, timeout=args.timeout)
        return generate_resumable(
            selected, pages, generator, budget, args.output, config
        )
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "config.json").write_text(encode(config) + "\n", encoding="utf-8")
    with (args.output / "trace.jsonl").open("x", encoding="utf-8") as out:
        predictions = generate(selected, pages, generator, budget, out)
    write(args.output / "answers.jsonl", predictions)
    if any(p["status"] not in _VALID_STATUSES for p in predictions):
        raise SystemExit("Some answers failed. See trace.jsonl.")


if __name__ == "__main__":
    raise SystemExit(main())
