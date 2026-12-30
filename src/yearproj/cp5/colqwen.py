"""ColQwen2 page and query encoding with native Transformers."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from PIL.Image import Image

MODEL_ID = "vidore/colqwen2-v1.0-hf"
REVISION = "ddc07d2317c80f75fc742b7362ee9ad1912908f9"
EMBEDDING_DIM = 128
TOKEN_AREA_PIXELS = 28**2
DEFAULT_MAX_VISUAL_TOKENS = 768
_DTYPES = ("bfloat16", "float16", "float32")


def _unpad(embeddings: np.ndarray, attention_mask: np.ndarray) -> list[np.ndarray]:
    if (
        embeddings.ndim != 3
        or embeddings.shape[:2] != attention_mask.shape
        or embeddings.shape[2] != EMBEDDING_DIM
    ):
        raise RuntimeError("Unexpected ColQwen2 embeddings or attention mask shape")
    valid_tokens = attention_mask.astype(bool, copy=False)
    if not valid_tokens.any(axis=1).all():
        raise RuntimeError("ColQwen2 returned an input with no valid tokens")

    rows = [
        np.ascontiguousarray(vectors[mask], dtype=np.float32)
        for vectors, mask in zip(embeddings, valid_tokens, strict=True)
    ]
    if any(not np.isfinite(vectors).all() for vectors in rows):
        raise RuntimeError("ColQwen2 returned non-finite embeddings for valid tokens")
    return rows


class Encoder:
    """Encode batches into one unpadded float32 matrix per page or query."""

    model = MODEL_ID
    revision = REVISION

    def __init__(
        self,
        device: str = "cuda",
        dtype: str = "bfloat16",
        cache_only: bool = True,
        *,
        max_visual_tokens: int = DEFAULT_MAX_VISUAL_TOKENS,
    ) -> None:
        if dtype not in _DTYPES:
            raise ValueError(f"ColQwen2 dtype must be one of {_DTYPES}")
        if type(max_visual_tokens) is not int or max_visual_tokens < 4:
            raise ValueError("max_visual_tokens must be an integer of at least four")

        try:
            import torch
            from transformers import (
                ColQwen2ForRetrieval,
                ColQwen2Processor,
                Qwen2TokenizerFast,
                Qwen2VLImageProcessor,
            )
        except ImportError as exc:
            raise RuntimeError(
                "ColQwen2 requires PyTorch, Transformers with native ColQwen2 support and Pillow"
            ) from exc

        target = torch.device(device)
        if target.type not in {"cpu", "cuda"}:
            raise ValueError("ColQwen2 supports cpu and cuda devices")
        if target.type == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA is unavailable in this PyTorch environment")
            with torch.cuda.device(target):
                if dtype == "bfloat16" and not torch.cuda.is_bf16_supported(
                    including_emulation=False
                ):
                    raise RuntimeError(
                        "This CUDA device does not support native bfloat16"
                    )
                target = torch.device("cuda", torch.cuda.current_device())

        self._torch = torch
        self._device = target
        load_options = {"revision": self.revision, "local_files_only": cache_only}
        max_pixels = max_visual_tokens * TOKEN_AREA_PIXELS
        # The release ships tokenizer.json but no standalone merges.txt.
        self._processor = ColQwen2Processor(
            image_processor=Qwen2VLImageProcessor.from_pretrained(
                self.model, **load_options
            ),
            tokenizer=Qwen2TokenizerFast.from_pretrained(self.model, **load_options),
        )
        image_processor = self._processor.image_processor
        image_processor.size = {**image_processor.size, "longest_edge": max_pixels}
        image_processor.max_pixels = max_pixels

        model, loading = ColQwen2ForRetrieval.from_pretrained(
            self.model,
            dtype=getattr(torch, dtype),
            attn_implementation="sdpa",
            use_safetensors=True,
            output_loading_info=True,
            **load_options,
        )
        load_errors = {
            key: loading[key]
            for key in (
                "missing_keys",
                "unexpected_keys",
                "mismatched_keys",
                "error_msgs",
            )
            if loading.get(key)
        }
        if load_errors:
            raise RuntimeError(
                f"ColQwen2 checkpoint did not load cleanly: {load_errors}"
            )
        self._model = model.to(device=target, dtype=getattr(torch, dtype)).eval()
        self.parameters = {
            "device": str(target),
            "dtype": dtype,
            "attention": "sdpa",
            "processor": "transformers_colqwen2_pil",
            "max_visual_tokens": max_visual_tokens,
            "max_pixels": max_pixels,
            "embedding_dim": EMBEDDING_DIM,
            "token_selection": "attention_mask",
            "query_prefix": self._processor.query_prefix,
            "query_augmentation_tokens": 10,
        }

    def images(self, images: list[Image]) -> list[np.ndarray]:
        if not images:
            return []
        batch = self._processor.process_images(images=images, return_tensors="pt")
        return self._encode(batch)

    def queries(self, texts: list[str]) -> list[np.ndarray]:
        if not texts:
            return []
        if any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ValueError("ColQwen2 queries must be nonempty strings")
        batch = self._processor.process_queries(text=texts, return_tensors="pt")
        return self._encode(batch)

    def _encode(self, batch: Any) -> list[np.ndarray]:
        # Preserve integer token IDs and image grid coordinates when transferring the batch.
        mask = batch["attention_mask"].numpy()
        inputs = batch.to(self._device)
        with self._torch.inference_mode():
            output = self._model(**inputs, use_cache=False, return_dict=True)
            embeddings = output.embeddings.to(
                device="cpu", dtype=self._torch.float32
            ).numpy()
        return _unpad(embeddings, mask)
