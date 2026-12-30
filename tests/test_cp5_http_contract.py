import json
import unittest
from types import SimpleNamespace

from yearproj.cp5.http_contract import project
from yearproj.cp5.multimodal import live
from yearproj.generation.rag_generation import GeneratorError
from yearproj.retrieval.staged_retrieval import Query

_METADATA = {"retriever": "bm25", "generator_model": "qwen3-vl", "corpus_version": "v2"}


def _trace():
    page_id = "MAN-4_Brand_Model_p010"
    region = f"{page_id}:predicted:{'a' * 20}"
    origin = {
        "doc_id": "MAN-4",
        "page_num": 10,
        "page_id": page_id,
        "pdf_sha256": "b" * 64,
        "pdf_path": "/private/source.pdf",
        "pdf_url": "file:///private/source.pdf",
    }
    evidence = [
        {**origin, "id": "E1", "kind": "text", "text": "24 В"},
        {
            **origin,
            "id": "E2",
            "kind": "crop",
            "region_id": region,
            "visual_id": region,
            "image_sha256": "c" * 64,
            "bbox": [0.1, 0.2, 0.6, 0.7],
            "image_path": "/private/crop.jpg",
            "image_url": "data:image/jpeg;base64,private",
        },
    ]
    claims = [
        {
            "text": "24 В",
            "citations": [{"id": "E1", "quote": "24 В"}, {"id": "E2", "quote": ""}],
        }
    ]
    return {
        "status": "answered",
        "answer": "24 В",
        "evidence": evidence,
        "claims": claims,
        "response": {
            "status": "answered",
            "claims": claims,
            "clarification": "",
            "reason": "",
        },
        "validation": {"valid": True, "semantic_verified": False},
        "model_status": "confirmed",
        "usage": {
            "prompt_tokens": 400,
            "completion_tokens": 24,
            "input_tokens_preflight": 401,
        },
        "retrieval_ms": 1.0,
        "context_ms": 2.0,
        "generation_ms": 3.0,
        "validation_ms": 4.0,
        "total_ms": 11.0,
    }


class HttpContractTests(unittest.TestCase):
    def test_verified_answer_shape_and_visual_sidecar(self):
        body, visual = project(
            _trace(),
            **_METADATA,
            query=Query("Какое напряжение?", model="A12-X"),
            models_by_doc={"MAN-4": "A12-X"},
        )
        self.assertEqual(body["timings_ms"]["validation"], 4.0)
        self.assertEqual(body["timings_ms"]["total"], 11.0)
        self.assertEqual(body["prompt_tokens"], 400)
        self.assertFalse(body["conditional"])
        self.assertEqual(body["models_in_evidence"], ["A12-X"])
        self.assertTrue(body["visual_check_required"])
        citation = body["claims"][0]["citations"][1]
        self.assertEqual(citation["document_id"], "MAN-4")
        self.assertEqual(citation["page_num"], 10)
        self.assertEqual(citation["quote"], "")
        self.assertIsNone(citation["pdf_url"])
        self.assertIsNone(citation["source_span"])
        self.assertEqual(
            visual["visual_citations"], [{"claim_index": 1, "evidence_ids": ["E2"]}]
        )
        self.assertFalse(visual["semantic_verified"])
        self.assertFalse(visual["visual_evidence"][0]["bbox_verified"])
        self.assertEqual(visual["visual_evidence"][0]["bbox"], [0.1, 0.2, 0.6, 0.7])
        dumped = json.dumps([body, visual])
        for secret in (
            "/private",
            "image_path",
            "pdf_path",
            "data:image",
            "input_tokens_preflight",
        ):
            self.assertNotIn(secret, dumped)

    def test_question_can_require_visual_review_for_text_only_claims(self):
        trace = _trace()
        trace["claims"][0]["citations"].pop()
        trace["evidence"].pop()
        body, sidecar = project(
            trace, **_METADATA, query=Query("Что нарисовано на схеме?")
        )
        self.assertTrue(body["visual_check_required"])
        self.assertTrue(body["conditional"])
        self.assertEqual(body["models_in_evidence"], [])
        self.assertEqual(sidecar["visual_evidence"], [])

    def test_live_clarification_does_not_invent_token_counts(self):
        class FakeRetriever:
            def search(self, query, top_k):
                return SimpleNamespace(
                    clarification="Какой номер модели?", model_status="multiple"
                )

        query = Query("Какая кнопка?")
        trace = live(FakeRetriever(), query, generator=None)
        body, sidecar = project(trace, **_METADATA, query=query)
        self.assertEqual(body["status"], "needs_clarification")
        self.assertEqual(body["clarification"], "Какой номер модели?")
        self.assertIsNone(body["reason"])
        self.assertIsNone(body["prompt_tokens"])
        self.assertEqual(body["timings_ms"]["context"], 0)
        self.assertEqual(body["timings_ms"]["validation"], 0)
        self.assertEqual(body["timings_ms"]["retrieval"], trace["retrieval_ms"])
        self.assertFalse(sidecar["visual_check_required"])

    def test_missing_measured_time_and_invalid_trace_are_rejected(self):
        trace = _trace()
        trace.pop("validation_ms")
        with self.assertRaisesRegex(ValueError, "validation"):
            project(trace, **_METADATA)
        trace = _trace()
        trace["validation"]["valid"] = False
        with self.assertRaises(GeneratorError):
            project(trace, **_METADATA)
        with self.assertRaises(GeneratorError) as failure:
            project({"status": "timeout", "error": "/private/raw.log"}, **_METADATA)
        self.assertEqual(failure.exception.kind, "timeout")
        self.assertNotIn("/private/raw.log", str(failure.exception))


if __name__ == "__main__":
    unittest.main()
