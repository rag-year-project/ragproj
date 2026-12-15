"""Пакетно построить постраничный BGE-M3 dense-индекс с возобновлением."""

import argparse
import json
import platform
from pathlib import Path
from time import perf_counter

import numpy as np

from yearproj.retrieval.dense_encoder import BGE_M3, SentenceEncoder
from yearproj.retrieval.dense_pipeline import load_dense_corpus
from yearproj.retrieval.dense_retrieval import normalize_rows, sha256_file


def write_state(path: Path, state: dict) -> None:
    """Атомарно обновить прогресс после записи соответствующей пачки."""
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def main() -> None:
    """Открыть зафиксированные входы и сохранить NPZ только после полной индексации."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("corpus-root", "chunks", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.batch_size < 1 or args.output.suffix != ".npz" or args.output.exists():
        parser.error("нужны положительный batch size и новый файл с расширением .npz")

    spec = BGE_M3
    _, pages, corpus_hash = load_dense_corpus(args.corpus_root, args.chunks)
    meta = {"model_id": spec.model_id, "revision": spec.revision, "corpus_sha256": corpus_hash,
            "max_tokens": spec.max_tokens, "passage_prefix": spec.passage_prefix}
    signature = {**meta, "chunks_sha256": sha256_file(args.chunks), "pages": len(pages)}
    shape = (len(pages), spec.dimension)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    matrix_file = args.output.with_suffix(".partial.npy")
    state_file = args.output.with_suffix(".partial.json")

    # Временный lock не допускает двух писателей одного контрольного снимка.
    from filelock import FileLock

    lock = FileLock(str(args.output) + ".lock")
    with lock.acquire(timeout=0):
        if args.output.exists():
            raise FileExistsError(args.output)
        if state_file.exists():
            state = json.loads(state_file.read_bytes())
            if state["input"] != signature or not 0 <= state["done"] <= len(pages):
                raise ValueError("Промежуточный результат относится к другому входу")
            vectors = np.lib.format.open_memmap(matrix_file, mode="r+")
            if vectors.shape != shape or vectors.dtype != np.float32:
                raise ValueError("Некорректная промежуточная матрица")
        else:
            vectors = np.lib.format.open_memmap(matrix_file, mode="w+", dtype=np.float32, shape=shape)
            state = {"input": signature, "done": 0, "truncated": 0, "seconds": 0.0,
                     "runs": []}
        if state["done"] < len(pages):
            state["runs"].append({"device": args.device, "platform": platform.platform(),
                                  "batch_size": args.batch_size, "started_at_row": state["done"]})
        write_state(state_file, state)

        encoder = SentenceEncoder(spec, device=args.device, model_dir=args.model_dir, offline=args.offline)
        for start in range(state["done"], len(pages), args.batch_size):
            begin = perf_counter()
            texts = [page.text for page in pages[start:start + args.batch_size]]
            batch = normalize_rows(encoder.encode_passages(texts, batch_size=args.batch_size),
                                   dimension=spec.dimension)
            if len(batch) != len(texts):
                raise ValueError("Энкодер вернул неверное число страниц")
            stop = start + len(texts)
            vectors[start:stop] = batch
            vectors.flush()
            # Считаются исходные токены до обрезания, включая специальные символы.
            token_ids = encoder.model.tokenizer([spec.prepare(text, query=False) for text in texts],
                                                truncation=False, add_special_tokens=True,
                                                verbose=False)["input_ids"]
            state["truncated"] += sum(len(ids) > spec.max_tokens for ids in token_ids)
            state["seconds"] += perf_counter() - begin
            state["done"] = stop
            write_state(state_file, state)
            if stop % 100 == 0 or stop == len(pages):
                print(f"{stop}/{len(pages)} страниц", flush=True)

        temp = args.output.with_suffix(".tmp")
        with temp.open("wb") as stream:
            np.savez(stream, embeddings=vectors, doc_ids=np.array([p.doc_id for p in pages]),
                     page_nums=np.array([p.page_num for p in pages]), **meta)
        del vectors
        temp.replace(args.output)
        report = {**state, "dimension": spec.dimension, "dtype": "float32",
                  "key_order": "canonical v2 JSONL", "size_bytes": args.output.stat().st_size,
                  "archive_sha256": sha256_file(args.output)}
        write_state(args.output.with_suffix(".json"), report)
        matrix_file.unlink()
        state_file.unlink()
        print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
