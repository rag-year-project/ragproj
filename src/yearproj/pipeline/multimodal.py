"""Opt-in CP5 pipeline using the existing CP4 Retriever and Query contracts."""

import argparse
import json
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path

from yearproj.cp5.adapters import backend
from yearproj.cp5.adapters import search as text_search
from yearproj.cp5.engine import inputs, search
from yearproj.cp5.fusion import fuse
from yearproj.cp5.inputs import encode, fingerprint
from yearproj.cp5.multimodal import live
from yearproj.cp5.multivector import Index
from yearproj.cp5.vlm import Generator
from yearproj.pipeline.rag_pipeline import RAGPipeline, Retriever
from yearproj.retrieval.rag_retrieval import RetrievalRun
from yearproj.retrieval.retrieval_contract import RankedHit
from yearproj.retrieval.staged_retrieval import Query


@dataclass
class MultimodalPipeline:
    retriever: Retriever
    generator: Generator
    kind: str = "mixed"
    top_k: int = 10
    budget: dict | None = None

    @classmethod
    def from_text(
        cls, pipeline: RAGPipeline, generator: Generator, kind: str = "mixed"
    ):
        return cls(pipeline.retriever, generator, kind, pipeline.top_k)

    def answer(self, query: Query) -> dict:
        return live(
            self.retriever,
            query,
            self.generator,
            kind=self.kind,
            top_k=self.top_k,
            budget=self.budget,
        )


@dataclass
class GlobalTextRetriever:
    """Same question-only search as the CP5 End-to-End benchmark."""

    engine: Retriever

    @property
    def method(self):
        return self.engine.method

    def search(self, query: Query, top_k: int = 10) -> RetrievalRun:
        if query.brand or query.category or query.model or not 1 <= top_k <= 10:
            raise ValueError(
                "Global CP5 search accepts the question alone and top_k=1..10"
            )
        result = text_search(self.engine, query.text, "end_to_end")
        return RetrievalRun(
            tuple(RankedHit(**h) for h in result["hits"][:top_k]),
            tuple(result["document_hits"]),
            frozenset(result["scope"]),
            "",
            "unspecified",
        )


class VisualRetriever:
    """Load a verified full index. When fusing, inherit the text retriever's scope."""

    def __init__(
        self,
        export: Path,
        cache: Path,
        encoder,
        device: str,
        text: Retriever | None = None,
    ):
        protocol, self.pages, _ = inputs(export)
        self.encoder = encoder
        self.device = device
        self.text = text
        self.method = "hybrid" if text else "visual"
        identity = json.loads((cache / "index.json").read_bytes())["identity"]
        if any(
            identity[name] != version(name)
            for name in ("torch", "transformers", "pillow")
        ):
            raise ValueError("Encoder package versions differ from the index")
        if (
            identity["model"],
            identity["revision"],
            identity["visual_manifest"],
            identity["parameters"],
        ) != (
            encoder.model,
            encoder.revision,
            protocol["visual_manifest"],
            encoder.parameters,
        ):
            raise ValueError("Encoder or visual release mismatch")
        self.store = Index(cache, identity)
        self.store.verify()
        hashes = json.loads((cache / "catalog.json").read_bytes())
        if not self.pages.keys() <= self.store.ids or any(
            hashes.get(k) != fingerprint(v) for k, v in self.pages.items()
        ):
            raise ValueError("Incomplete or stale index")

    def search(self, query: Query, top_k: int = 10) -> RetrievalRun:
        text = self.text.search(query, top_k=top_k) if self.text else None
        if text and text.clarification:
            return text
        scope = (
            text.effective_scope
            if text
            else frozenset(p["doc_id"] for p in self.pages.values())
        )
        request = {
            "id": "live",
            "question": query.text,
            "allowed_docs": scope,
            "top_k": top_k,
        }
        hits = search(self.store, self.pages, self.encoder, request, self.device, 2048)[
            "hits"
        ]
        if text:
            left = [
                {"doc_id": h.doc_id, "page_num": h.page_num, "score": h.score}
                for h in text.hits
            ]
            hits = fuse(left, hits, depth=top_k)[:top_k]
        ranked = tuple(RankedHit(**h) for h in hits)
        docs = tuple(dict.fromkeys(h.doc_id for h in ranked))
        return RetrievalRun(
            ranked, docs, scope, "", text.model_status if text else "unspecified"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question")
    parser.add_argument("--brand", default="")
    parser.add_argument("--category", default="")
    parser.add_argument("--model", default="")
    parser.add_argument("--max-tokens", type=int, default=384)
    parser.add_argument("--kind", choices=["text", "image", "mixed"], default="mixed")
    parser.add_argument("--text", choices=["bm25", "e5", "tfidf"])
    parser.add_argument("--visual", choices=["colpali", "colqwen"])
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--export", type=Path)
    parser.add_argument("--endpoint", default="http://127.0.0.1:18085")
    parser.add_argument("--max-pages", type=int, default=2)
    parser.add_argument(
        "--global-text", action="store_true", help="CP5 question-only End-to-End"
    )
    if not (args := parser.parse_args()).question.strip() or args.max_pages < 1:
        parser.error("Provide a non-empty question and a positive page count")
    engine = backend(args.text) if args.text else None
    if args.global_text:
        if engine is None or args.model or args.brand or args.category:
            parser.error("--global-text requires --text and no metadata hints")
        engine = GlobalTextRetriever(engine)
    if args.visual:
        if not args.cache or not args.export:
            parser.error("Visual search requires --cache and --export")
        if args.visual == "colpali":
            from yearproj.cp5.colpali import Encoder
        else:
            from yearproj.cp5.colqwen import Encoder
        params = json.loads((args.cache / "index.json").read_bytes())["identity"][
            "parameters"
        ]
        extra = (
            {"max_visual_tokens": params["max_visual_tokens"]}
            if args.visual == "colqwen"
            else {}
        )
        encoder = Encoder(params["device"], params["dtype"], **extra)
        engine = VisualRetriever(
            args.export, args.cache, encoder, params["device"], engine
        )
    pipeline = MultimodalPipeline(
        engine or backend("bm25"),
        Generator(args.endpoint, max_tokens=args.max_tokens),
        args.kind,
        budget={"max_pages": args.max_pages},
    )
    query = Query(
        args.question, brand=args.brand, category=args.category, model=args.model
    )
    print(encode(pipeline.answer(query)))


if __name__ == "__main__":
    main()
