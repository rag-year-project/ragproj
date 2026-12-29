"""ColPali v1.3 page and query encoder backed by Transformers."""

from __future__ import annotations

from importlib.metadata import version
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from PIL import Image
    from transformers.feature_extraction_utils import BatchFeature
    from transformers.tokenization_utils_base import BatchEncoding


MODEL = "vidore/colpali-v1.3-hf"
REVISION = "133a9eb02947310513f52f8f0d39d622e0eab8dc"
QUERY_PREFIX = "Query: "
MAX_QUERY_TOKENS = 256
EMBEDDING_DIM = 128


def _unpad(
    embeddings: NDArray[np.float32], attention_mask: NDArray[np.bool_]
) -> list[NDArray[np.float32]]:
    if (
        embeddings.ndim != 3
        or embeddings.shape[-1] != EMBEDDING_DIM
        or embeddings.shape[:2] != attention_mask.shape
    ):
        raise ValueError("ColPali embedding and attention mask shapes are inconsistent")
    vectors = [row[mask] for row, mask in zip(embeddings, attention_mask, strict=True)]
    if any(not len(row) or not np.isfinite(row).all() for row in vectors):
        raise ValueError(
            "ColPali returned an empty or non-finite sequence of valid embeddings"
        )
    return vectors


class Encoder:
    """Encode batches to one contiguous CPU array per page or query."""

    model = MODEL
    revision = REVISION

    def __init__(
        self, device: str = "cuda", dtype: str = "bfloat16", cache_only: bool = True
    ) -> None:
        if dtype not in {"bfloat16", "float16", "float32"}:
            raise ValueError(f"Unsupported ColPali dtype: {dtype}")

        try:
            import torch
            from transformers import (
                ColPaliForRetrieval,
                ColPaliProcessor,
                GemmaTokenizerFast,
                SiglipImageProcessor,
            )
        except ImportError as exc:
            raise RuntimeError(
                "ColPali needs PyTorch, Transformers with ColPali support, and Pillow"
            ) from exc

        torch_device = torch.device(device)
        if torch_device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable in this PyTorch environment")
        self._torch = torch
        self._device = torch_device

        load_options = {"revision": self.revision, "local_files_only": cache_only}
        # Select the Pillow image processor and Rust tokenizer independently.
        self._processor = ColPaliProcessor(
            image_processor=SiglipImageProcessor.from_pretrained(
                self.model, **load_options
            ),
            tokenizer=GemmaTokenizerFast.from_pretrained(self.model, **load_options),
            query_prefix=QUERY_PREFIX,
        )
        self._model = (
            ColPaliForRetrieval.from_pretrained(
                self.model,
                dtype=getattr(torch, dtype),
                use_safetensors=True,
                attn_implementation="sdpa",
                **load_options,
            )
            # Nested Gemma config declares FP32 even in the BF16 release.
            .to(dtype=getattr(torch, dtype))
            .to(torch_device)
            .eval()
        )
        # PaliGemma 4.57 caches the mask dtype before Module.to casts the weights.
        self._model.vlm.model.text_config_dtype = getattr(torch, dtype)
        self.parameters = {
            "backend": "transformers",
            "cast_nested_weights": True,
            "transformers": version("transformers"),
            "torch": version("torch"),
            "pillow": version("pillow"),
            "image_processor": "SiglipImageProcessor",
            "tokenizer": "GemmaTokenizerFast",
            "tokenizers_version": version("tokenizers"),
            "device": str(torch_device),
            "dtype": dtype,
            "attention": "sdpa",
            "query_prefix": QUERY_PREFIX,
            "max_query_tokens": MAX_QUERY_TOKENS,
            "embedding_dim": EMBEDDING_DIM,
        }

    def images(self, images: list[Image.Image]) -> list[NDArray[np.float32]]:
        if not images:
            return []
        return self._encode(self._processor.process_images(images))

    def queries(self, texts: list[str]) -> list[NDArray[np.float32]]:
        if not texts:
            return []
        if any(not text.strip() for text in texts):
            raise ValueError("ColPali queries must not be blank")
        batch = self._processor.process_queries(
            texts, truncation=False, max_length=MAX_QUERY_TOKENS
        )
        if batch["input_ids"].shape[1] > MAX_QUERY_TOKENS:
            raise ValueError(
                f"ColPali query exceeds {MAX_QUERY_TOKENS} tokens after adding special tokens"
            )
        return self._encode(batch)

    def _encode(self, batch: BatchFeature | BatchEncoding) -> list[NDArray[np.float32]]:
        # The augmentation tokens can share the pad ID and are still valid when mask=1.
        attention_mask = (
            batch["attention_mask"].cpu().numpy().astype(np.bool_, copy=False)
        )
        batch = batch.to(self._device)
        with self._torch.inference_mode():
            output = self._model(**batch, use_cache=False, return_dict=True)
            embeddings = output.embeddings.to(
                device="cpu", dtype=self._torch.float32
            ).numpy()
        return _unpad(embeddings, attention_mask)
