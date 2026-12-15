"""Эмпирически сверить архив E5 и закреплённый энкодер на стратифицированной выборке."""

import argparse
import json
from pathlib import Path

import numpy as np

from yearproj.retrieval.dense_encoder import E5, SentenceEncoder
from yearproj.retrieval.dense_pipeline import load_dense_corpus
from yearproj.retrieval.dense_retrieval import (
    EmbeddingIndex,
    normalize_rows,
    sha256_file,
)


def main() -> None:
    """Проверить 24 различных MAN без обращения к эталонным вопросам."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("corpus-root", "chunks", "index", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path)
    args = parser.parse_args()
    corpus, eligible, digest = load_dense_corpus(args.corpus_root, args.chunks)
    pages = {(p.doc_id, p.page_num): p for p in corpus.pages}
    keys = frozenset((p.doc_id, p.page_num) for p in eligible)
    index = EmbeddingIndex.load(args.index, E5, pages, eligible=keys, corpus_sha256=digest)
    if not index.historical_revision:
        parser.error("для сверки требуется исторический архив PR №9")
    encoder = SentenceEncoder(E5, model_dir=args.model_dir)
    tokenizer = encoder.model.tokenizer
    sizes = []
    for offset in range(0, len(eligible), 128):
        batch = [E5.prepare(p.text, query=False) for p in eligible[offset:offset + 128]]
        ids = tokenizer(batch, add_special_tokens=True, truncation=False, verbose=False)["input_ids"]
        sizes.extend(map(len, ids))
    strata = ((0, 128), (128, 512), (512, 1024), (1024, max(sizes)))
    selected = []
    documents = set()
    for lo, hi in strata:
        ordered = sorted((i for i, n in enumerate(sizes) if lo < n <= hi), key=lambda i: (sizes[i], i))
        for part in np.array_split(ordered, 6):
            center = len(part) // 2
            variants = sorted(range(len(part)), key=lambda j: abs(j - center))
            ix = next((int(part[j]) for j in variants if eligible[part[j]].doc_id not in documents), None)
            if ix is None:
                raise ValueError("В выборке длины недостаточно уникальных MAN")
            documents.add(eligible[ix].doc_id)
            selected.append(ix)
    positions = {(p.doc_id, p.page_num): i for i, p in enumerate(index.corpus.pages)}
    fresh = normalize_rows(encoder.encode_passages([eligible[i].text for i in selected], batch_size=2),
                           dimension=E5.dimension)
    results = []
    for ix, vector in zip(selected, fresh, strict=True):
        p = eligible[ix]
        saved = index.vectors[positions[p.doc_id, p.page_num]]
        cosine = float(np.clip(saved.astype(np.float64) @ vector.astype(np.float64), -1, 1))
        results.append({"doc_id": p.doc_id, "page_num": p.page_num, "tokens": sizes[ix], "cosine": cosine})
    values = np.array([row["cosine"] for row in results])
    report = {"model": E5.model_id, "encoder_revision": E5.revision, "historical_revision": None,
              "corpus_sha256": digest, "archive_sha256": sha256_file(args.index), "sample_n": len(results),
              "strata": strata, "corpus_pages": len(eligible), "tokens_over_limit": sum(n > 512 for n in sizes),
              "criterion_min_cosine": 0.99, "passes": bool(values.min() >= 0.99),
              "minimum": float(values.min()), "mean": float(values.mean()), "maximum": float(values.max()),
              "p05": float(np.quantile(values, 0.05)), "median": float(np.median(values)),
              "below_0_99": int((values < 0.99).sum()), "sample": results}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "sample"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
