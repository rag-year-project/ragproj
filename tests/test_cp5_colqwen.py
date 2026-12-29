import sys
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from yearproj.cp5.colqwen import EMBEDDING_DIM, MODEL_ID, REVISION, Encoder, _unpad


class _ArrayTensor:
    def __init__(self, value):
        self.value = np.asarray(value)

    def to(self, *, device, dtype):
        assert device == "cpu"
        return _ArrayTensor(self.value.astype(dtype))

    def numpy(self):
        return self.value


class _Batch(dict):
    def to(self, device):
        assert device.type == "cpu"
        return self


class ColQwenTests(unittest.TestCase):
    def test_padding_is_removed_by_mask_instead_of_value(self):
        vectors = np.zeros((2, 4, EMBEDDING_DIM), dtype=np.float64)
        vectors[0, :2] = np.nan
        vectors[0, 3] = 3
        vectors[1, 0] = 99
        vectors[1, 1] = -1
        vectors[1, 2] = -2
        vectors[1, 3] = -3
        mask = np.array([[0, 0, 1, 1], [0, 1, 1, 1]])

        shorter, longer = _unpad(vectors, mask)
        self.assertEqual(shorter.dtype, np.dtype("float32"))
        self.assertTrue(shorter.flags.c_contiguous)
        np.testing.assert_array_equal(shorter[:, 0], [0, 3])
        np.testing.assert_array_equal(longer[:, 0], [-1, -2, -3])

    def test_bad_output_raises(self):
        vectors = np.zeros((1, 1, EMBEDDING_DIM), dtype=np.float32)
        with self.assertRaisesRegex(RuntimeError, "shape"):
            _unpad(vectors, np.array([[1, 1]]))
        with self.assertRaisesRegex(RuntimeError, "no valid tokens"):
            _unpad(vectors, np.array([[0]]))
        with self.assertRaisesRegex(RuntimeError, "non-finite"):
            _unpad(vectors + np.inf, np.array([[1]]))

    def _backend(self):
        device = SimpleNamespace(type="cpu")
        torch = SimpleNamespace(
            device=Mock(return_value=device),
            float32=np.float32,
            inference_mode=nullcontext,
        )
        processor = Mock(
            query_prefix="Query: ",
            image_processor=SimpleNamespace(size={"longest_edge": 602112}),
        )
        batch = _Batch(attention_mask=_ArrayTensor([[0, 1], [1, 1]]))
        processor.process_images.return_value = batch
        processor.process_queries.return_value = batch
        tensor = _ArrayTensor(np.ones((2, 2, EMBEDDING_DIM), dtype=np.float32))
        model = Mock(return_value=SimpleNamespace(embeddings=tensor))
        model.to.return_value.eval.return_value = model
        transformers = SimpleNamespace(
            ColQwen2ForRetrieval=SimpleNamespace(
                from_pretrained=Mock(return_value=(model, {}))
            ),
            ColQwen2Processor=Mock(return_value=processor),
            Qwen2VLImageProcessor=Mock(),
            Qwen2TokenizerFast=Mock(),
        )
        return torch, transformers, model, processor, batch, device

    def test_native_model_contract_and_pinned_local_loading(self):
        torch, transformers, model, processor, batch, device = self._backend()
        with patch.dict(sys.modules, torch=torch, transformers=transformers):
            encoder = Encoder(device="cpu", dtype="float32", max_visual_tokens=256)
            images = [object(), object()]
            self.assertEqual([x.shape[0] for x in encoder.images(images)], [1, 2])
            self.assertEqual(
                [x.shape[0] for x in encoder.queries(["На какой ток?", "Мощность?"])],
                [1, 2],
            )
            self.assertEqual(encoder.images([]), [])
            self.assertEqual(encoder.queries([]), [])
            with self.assertRaisesRegex(ValueError, "nonempty"):
                encoder.queries([" "])

        transformers.ColQwen2ForRetrieval.from_pretrained.assert_called_once_with(
            MODEL_ID,
            revision=REVISION,
            local_files_only=True,
            dtype=np.float32,
            attn_implementation="sdpa",
            use_safetensors=True,
            output_loading_info=True,
        )
        transformers.Qwen2TokenizerFast.from_pretrained.assert_called_once_with(
            MODEL_ID,
            revision=REVISION,
            local_files_only=True,
        )
        processor.process_images.assert_called_once_with(
            images=images, return_tensors="pt"
        )
        processor.process_queries.assert_called_once_with(
            text=["На какой ток?", "Мощность?"],
            return_tensors="pt",
        )
        model.to.assert_called_once_with(device=device, dtype=np.float32)
        model.assert_called_with(**batch, use_cache=False, return_dict=True)
        self.assertEqual(model.call_count, 2)
        self.assertEqual(processor.image_processor.size["longest_edge"], 200704)
        self.assertEqual(processor.image_processor.max_pixels, 200704)

    def test_rejects_partially_loaded_checkpoint(self):
        torch, transformers, model, _, _, _ = self._backend()
        transformers.ColQwen2ForRetrieval.from_pretrained.return_value = (
            model,
            {"missing_keys": ["embedding_proj_layer.weight"]},
        )
        with (
            patch.dict(sys.modules, torch=torch, transformers=transformers),
            self.assertRaisesRegex(RuntimeError, "embedding_proj_layer.weight"),
        ):
            Encoder(device="cpu", dtype="float32", max_visual_tokens=256)
        model.to.assert_not_called()


if __name__ == "__main__":
    unittest.main()
