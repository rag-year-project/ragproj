"""Run a local English-to-Russian translation pilot for selected corpus pages."""

import argparse
import hashlib
import json
import re
from importlib.metadata import version
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import onnxruntime as ort
import sentencepiece as spm

ROOT = Path(__file__).resolve().parents[2]
MODEL_ID = "Helsinki-NLP/opus-mt-en-ru"
MODEL_REVISION = "a2da0d804e8f7ef5c72ddbb844d23e42cc7a1586"
ONNX_REPO = "Xenova/opus-mt-en-ru"
ONNX_REVISION = "e050376e960175e8ddc5cff85025dc8436cddd68"
MODEL_FILES = (
    "config.json",
    "source.spm",
    "target.spm",
    "vocab.json",
    "onnx/encoder_model_quantized.onnx",
    "onnx/decoder_model_merged_quantized.onnx",
)
MODEL_HASHES = {
    "config.json": "db16bf0ea7bac239273214c3b9ab44577884227371a9a25e0191b7baf8d6f167",
    "source.spm": "16bebef1389a0b8ab452772c4e35b9e605e5713f8ac7baa71ca701394eaa086d",
    "target.spm": "745998e51ba5b058e38b7ac7765c25c43ed5c1c39cc92b27163b9b2e323c9d7c",
    "vocab.json": "5cf0d95d930d8d3e783c9e2f46a72f08b43a18060dab4ddefbcb66a733efedcb",
    "onnx/encoder_model_quantized.onnx": "97f28d8295d231b7da721ded06fa8c034787df2122cd8f85b904abdc4d15bd53",
    "onnx/decoder_model_merged_quantized.onnx": "7efefcd793a5663bc204224a92a123524f3dfe2ffad59e5f73d6734d1b11ad04",
}

MAX_SOURCE_TOKENS = 192
MAX_NEW_TOKENS = 384
THREADS = 2
PAGES = {
    ("MAN-2", 1): "model_cover",
    ("MAN-2", 5): "diagram_labels",
    ("MAN-2", 9): "dimensions_table",
    ("MAN-13", 6): "safety_warnings",
    ("MAN-13", 11): "negations",
    ("MAN-14", 5): "model_table",
    ("MAN-16", 35): "signed_values",
    ("MAN-17", 18): "fractional_units",
}


class MarianPilot:
    """Load pinned ONNX files, with no network calls during translation."""

    def __init__(self, directory: Path) -> None:
        self.hashes = {}
        for file in MODEL_FILES:
            with (directory / file).open("rb") as stream:
                self.hashes[file] = hashlib.file_digest(stream, "sha256").hexdigest()
            if self.hashes[file] != MODEL_HASHES[file]:
                raise ValueError(f"Unexpected SHA-256 for pinned model file: {file}")
        self.source = spm.SentencePieceProcessor(
            model_file=str(directory / "source.spm")
        )
        self.target = spm.SentencePieceProcessor(
            model_file=str(directory / "target.spm")
        )
        self.vocab = json.loads((directory / "vocab.json").read_text(encoding="utf-8"))
        self.pieces = {index: token for token, index in self.vocab.items()}
        config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        self.eos_id = config["eos_token_id"]
        self.pad_id = config["pad_token_id"]
        self.start_id = config["decoder_start_token_id"]
        self.unknown_id = self.vocab["<unk>"]
        options = ort.SessionOptions()
        options.intra_op_num_threads = THREADS
        options.inter_op_num_threads = 1
        self.encoder = ort.InferenceSession(
            str(directory / MODEL_FILES[-2]),
            options,
            providers=["CPUExecutionProvider"],
        )
        self.decoder = ort.InferenceSession(
            str(directory / MODEL_FILES[-1]),
            options,
            providers=["CPUExecutionProvider"],
        )
        self.cache_names = [
            entry.name
            for entry in self.decoder.get_inputs()
            if entry.name.startswith("past_key_values.")
        ]
        heads = config["decoder_attention_heads"]
        self.empty_cache = np.empty(
            (1, heads, 0, config["d_model"] // heads), np.float32
        )

    def encode(self, text: str) -> list[int]:
        return [
            self.vocab.get(piece, self.unknown_id)
            for piece in self.source.encode(text, out_type=str)
        ] + [self.eos_id]

    def translate_chunk(self, text: str) -> tuple[str, bool]:
        if not re.search(r"[A-Za-z]", text):
            return text, True
        source_ids = np.array([self.encode(text)], dtype=np.int64)
        if source_ids.shape[1] > MAX_SOURCE_TOKENS:
            raise ValueError(f"Source chunk exceeds {MAX_SOURCE_TOKENS} tokens")
        mask = np.ones_like(source_ids)
        (hidden,) = self.encoder.run(
            None, {"input_ids": source_ids, "attention_mask": mask}
        )
        feed = {
            "encoder_attention_mask": mask,
            "encoder_hidden_states": hidden,
            **dict.fromkeys(self.cache_names, self.empty_cache),
        }
        token = self.start_id
        output = []
        completed = False
        for step in range(MAX_NEW_TOKENS):
            feed["input_ids"] = np.array([[token]], dtype=np.int64)
            feed["use_cache_branch"] = np.array([step > 0], dtype=np.bool_)
            logits, *cache = self.decoder.run(None, feed)
            logits[0, -1, self.pad_id] = -np.inf
            token = int(logits[0, -1].argmax())
            if token == self.eos_id:
                completed = True
                break
            output.append(self.pieces[token])
            for name, value in zip(self.cache_names, cache, strict=True):
                if value.size:
                    feed[name] = value
        return self.target.decode(output), completed

    def chunks(self, source: str, prose: bool) -> list[str]:
        if not prose:
            return [line.strip() for line in source.splitlines() if line.strip()]
        joined = " ".join(source.split())
        sentences = re.split(r"(?<=[.!?:])\s+(?=[A-Z(])", joined)
        chunks = []
        for sentence in sentences:
            if len(self.encode(sentence)) <= MAX_SOURCE_TOKENS:
                chunks.append(sentence)
                continue
            words = sentence.split()
            chunk = ""
            for word in words:
                candidate = f"{chunk} {word}".strip()
                if len(self.encode(candidate)) > MAX_SOURCE_TOKENS:
                    chunks.append(chunk)
                    candidate = word
                chunk = candidate
            chunks.append(chunk)
        return chunks

    def translate(self, text: str, prose: bool) -> tuple[str, str, int]:
        chunks = self.chunks(text, prose)
        results = [self.translate_chunk(chunk) for chunk in chunks]
        translated = "\n".join(line for line, _ in results)
        status = (
            "translated" if all(complete for _, complete in results) else "truncated"
        )
        return translated, status, len(chunks)


def run(input_path: Path, manifest_path: Path, models: Path, output: Path) -> None:
    if output.resolve() in {input_path.resolve(), manifest_path.resolve()}:
        raise ValueError(
            "Translation output must be separate from the source corpus and manifest"
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    by_doc = {row["doc_id"]: row for row in manifest}
    with input_path.open(encoding="utf-8") as source:
        corpus = [json.loads(line) for line in source]
    selected_pages = [
        page for page in corpus if (page["doc_id"], page["page_num"]) in PAGES
    ]
    selected = {(page["doc_id"], page["page_num"]): page for page in selected_pages}
    if len(selected_pages) != len(PAGES) or selected.keys() != PAGES.keys():
        raise ValueError("Each selected pilot page must appear exactly once")
    translator = MarianPilot(models)
    settings = {
        "model_id": MODEL_ID,
        "base_revision": MODEL_REVISION,
        "onnx_repo": ONNX_REPO,
        "onnx_revision": ONNX_REVISION,
        "model_file_sha256": translator.hashes,
        "provider": "CPUExecutionProvider",
        "weights": "quantized",
        "decoding": "greedy",
        "max_source_tokens": MAX_SOURCE_TOKENS,
        "max_new_tokens": MAX_NEW_TOKENS,
        "intra_op_threads": THREADS,
        "inter_op_threads": 1,
        "onnxruntime": version("onnxruntime"),
        "sentencepiece": version("sentencepiece"),
        "numpy": version("numpy"),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="\n", dir=output.parent, delete=False
    ) as stream:
        temporary = Path(stream.name)
        try:
            for key, stratum in PAGES.items():
                page = selected[key]
                text = page["text"]
                if by_doc[key[0]]["lang"] != "EN" or not text:
                    raise ValueError(f"Need an English original: {key}")
                prose = stratum in {"safety_warnings", "negations"}
                translation, status, chunks = translator.translate(text, prose)
                row = {
                    "page_id": page["page_id"],
                    "doc_id": key[0],
                    "page_num": key[1],
                    "stratum": stratum,
                    "source_lang": "en",
                    "target_lang": "ru",
                    "text_original": text,
                    "text_ru": translation,
                    "source_text_sha256": hashlib.sha256(
                        text.encode("utf-8")
                    ).hexdigest(),
                    "translation_status": status,
                    "review_status": "requires_review",
                    "chunking": "sentences" if prose else "source_lines",
                    "chunk_count": chunks,
                    "translation_settings": settings,
                }
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                print(page["page_id"], status, flush=True)
            stream.close()
            temporary.replace(output)
        finally:
            stream.close()
            temporary.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path, default=ROOT / "data/jsons/v2/corpus_pages.jsonl"
    )
    parser.add_argument(
        "--manifest", type=Path, default=ROOT / "data/jsons/v2/corpus_manifest.json"
    )
    parser.add_argument("--models", type=Path, default=ROOT / ".tmp/translation/model")
    parser.add_argument(
        "--output", type=Path, default=ROOT / "data/jsons/v2/translation_pilot.jsonl"
    )
    args = parser.parse_args()
    run(args.input, args.manifest, args.models, args.output)


if __name__ == "__main__":
    main()
