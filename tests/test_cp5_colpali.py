import json
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from yearproj.cp5.colpali import EMBEDDING_DIM, MODEL, REVISION, Encoder, _unpad


class FakeTensor:
    def __init__(self, value):
        self.value = np.asarray(value)
        self.shape = self.value.shape

    def cpu(self):
        return self

    def to(self, *, device, dtype):
        assert device == "cpu"
        return FakeTensor(self.value.astype(dtype))

    def numpy(self):
        return self.value


class FakeBatch(dict):
    def to(self, device):
        assert device == "cuda:0"
        return self


class ColPaliTests(unittest.TestCase):
    def setUp(self):
        self.vectors = np.arange(6 * EMBEDDING_DIM, dtype=np.float32).reshape(
            2, 3, EMBEDDING_DIM
        )
        self.mask = np.array([[True, True, False], [False, True, True]])

    def test_padding_is_removed_on_both_sides(self):
        self.vectors[~self.mask] = np.nan
        first, second = _unpad(self.vectors, self.mask)
        np.testing.assert_array_equal(first, self.vectors[0, :2])
        np.testing.assert_array_equal(second, self.vectors[1, 1:])
        self.assertEqual(first.dtype, np.float32)
        self.assertTrue(first.flags.c_contiguous)

    def test_rejects_bad_shapes_empty_sequences_and_nonfinite_valid_rows(self):
        with self.assertRaisesRegex(ValueError, "shapes"):
            _unpad(self.vectors[:, :, :-1], self.mask)
        with self.assertRaisesRegex(ValueError, "shapes"):
            _unpad(self.vectors, self.mask[:, :-1])
        with self.assertRaisesRegex(ValueError, "empty"):
            _unpad(self.vectors, np.zeros_like(self.mask))
        self.vectors[0, 0, 0] = np.inf
        with self.assertRaisesRegex(ValueError, "non-finite"):
            _unpad(self.vectors, self.mask)

    def test_offline_loader_and_batch_inference(self):
        model = Mock(return_value=SimpleNamespace(embeddings=FakeTensor(self.vectors)))
        model.to.return_value = model
        model.eval.return_value = model
        # A query augmentation token and a masked token can have the same ID.
        batch = FakeBatch(
            attention_mask=FakeTensor(self.mask),
            input_ids=FakeTensor([[2, 0, 0], [0, 2, 0]]),
        )
        processor = Mock()
        processor.process_images.return_value = batch
        processor.process_queries.return_value = batch
        model_class = SimpleNamespace(from_pretrained=Mock(return_value=model))
        processor_class = Mock(return_value=processor)
        image_processor_class = SimpleNamespace(from_pretrained=Mock())
        tokenizer_class = SimpleNamespace(from_pretrained=Mock())
        transformers = SimpleNamespace(
            ColPaliForRetrieval=model_class,
            ColPaliProcessor=processor_class,
            GemmaTokenizerFast=tokenizer_class,
            SiglipImageProcessor=image_processor_class,
        )
        torch_device = type("FakeDevice", (str,), {"type": "cuda"})
        torch = SimpleNamespace(
            device=torch_device,
            cuda=SimpleNamespace(is_available=lambda: True),
            bfloat16="torch.bfloat16",
            float32=np.float32,
            inference_mode=nullcontext,
        )

        with (
            patch.dict("sys.modules", {"torch": torch, "transformers": transformers}),
            patch("yearproj.cp5.colpali.version", return_value="test"),
        ):
            encoder = Encoder(device="cuda:0")
            model_load = model_class.from_pretrained.call_args
            self.assertEqual(model_load.args, (MODEL,))
            self.assertEqual(model_load.kwargs["revision"], REVISION)
            self.assertEqual(model_load.kwargs["dtype"], "torch.bfloat16")
            self.assertTrue(model_load.kwargs["local_files_only"])
            self.assertTrue(model_load.kwargs["use_safetensors"])
            for component in (image_processor_class, tokenizer_class):
                component.from_pretrained.assert_called_once_with(
                    MODEL, revision=REVISION, local_files_only=True
                )
            processor_class.assert_called_once_with(
                image_processor=image_processor_class.from_pretrained.return_value,
                tokenizer=tokenizer_class.from_pretrained.return_value,
                query_prefix="Query: ",
            )
            model.eval.assert_called_once_with()
            self.assertIn("bfloat16", json.dumps(encoder.parameters))
            self.assertEqual(encoder.images([]), [])
            self.assertEqual(encoder.queries([]), [])
            with self.assertRaisesRegex(ValueError, "blank"):
                encoder.queries([" "])

            images = [object(), object()]
            first_image, second_image = encoder.images(images)
            first_query, second_query = encoder.queries(["схема", "панель"])
            processor.process_images.assert_called_once_with(images)
            np.testing.assert_array_equal(first_image, self.vectors[0, :2])
            np.testing.assert_array_equal(second_image, self.vectors[1, 1:])
            np.testing.assert_array_equal(first_query, first_image)
            np.testing.assert_array_equal(second_query, second_image)
            self.assertFalse(model.call_args.kwargs["use_cache"])
            processor.process_queries.return_value = FakeBatch(
                input_ids=FakeTensor(np.zeros((1, 257)))
            )
            with self.assertRaisesRegex(ValueError, "exceeds 256"):
                encoder.queries(["long"])


if __name__ == "__main__":
    unittest.main()
