import base64
import unittest
from hashlib import sha256

from yearproj.cp5.inputs import encode
from yearproj.cp5.verification import verify

_IMAGE = "data:image/jpeg;base64," + base64.b64encode(b"\xff\xd8image\xff\xd9").decode()


def _source(kind="text", identifier="E1", **changes):
    bbox = [0.1, 0.2, 0.5, 0.6] if kind == "crop" else None
    page_id = "MAN-1_model_p002"
    region = (
        f"{page_id}:predicted:{sha256(encode(bbox).encode()).hexdigest()[:20]}"
        if bbox is not None
        else None
    )
    fields = {
        "id": identifier,
        "kind": kind,
        "doc_id": "MAN-1",
        "page_num": 2,
        "page_id": page_id,
        "pdf_sha256": "a" * 64,
        "visual_id": (region or page_id) if kind != "text" else None,
        "bbox": bbox,
        "text": "Расход 1,5 л/мин. Давление 3 bar при холодном пуске."
        if kind == "text"
        else "",
        "image_url": _IMAGE if kind != "text" else None,
        "image_sha256": "b" * 64 if kind != "text" else None,
        "region_id": region,
    }
    return fields | changes


def _response(
    text=None, citations=None, *, status="answered", clarification="", reason=""
):
    return {
        "status": status,
        "claims": [] if text is None else [{"text": text, "citations": citations}],
        "clarification": clarification,
        "reason": reason,
    }


class VerificationTests(unittest.TestCase):
    def test_text_quotes_and_localized_quantities(self):
        response = _response(
            "При холодном пуске давление 3 бар. Расход 1.5 L/min.",
            [
                {"id": "E1", "quote": "Расход 1,5 л/мин."},
                {"id": "E1", "quote": "Давление 3 bar при холодном пуске."},
            ],
        )
        result = verify(
            response, [_source()], required_facts=["при холодном пуске", "горячая вода"]
        )
        self.assertTrue(result["valid"])
        self.assertFalse(result["semantic_verified"])
        self.assertEqual(result["required_facts"]["literal_present"], 1)
        self.assertEqual(
            [q["status"] for q in result["claims"][0]["quantities"]],
            ["found_in_cited_text", "found_in_cited_text"],
        )

    def test_rejects_locally_unsubstantiated_units_and_fabricated_quotes(self):
        cite = [{"id": "E1", "quote": "Расход 1,5 л/мин."}]
        for claim in ("Расход 1.2 L/min.", "Расход 1.5 кг."):
            result = verify(_response(claim, cite), [_source()])
            self.assertFalse(result["valid"])
            self.assertIn("claims[1]:number_or_unit_not_in_quote", result["errors"])
        result = verify(
            _response(
                "Давление повышено.", [{"id": "E1", "quote": "Давление повышено."}]
            ),
            [_source()],
        )
        self.assertIn("claims[1].citations[1]:quote_not_found", result["errors"])

    def test_cannot_quote_part_of_signed_decimal_or_grouped_number(self):
        cases = [
            ("Температура −12 °C", "12 °C"),
            ("Напряжение 1.12 V", "12 V"),
            ("Расход 1 032 л/мин", "032 л/мин"),
        ]
        for literal, excerpt in cases:
            with self.subTest(literal=literal):
                result = verify(
                    _response(excerpt, [{"id": "E1", "quote": excerpt}]),
                    [_source(text=literal)],
                )
                self.assertIn(
                    "claims[1].citations[1]:quote_not_found", result["errors"]
                )

    def test_visual_citation_requires_review_even_with_valid_bbox(self):
        result = verify(
            _response("На панели показано 230 V.", [{"id": "E2", "quote": ""}]),
            [_source(), _source("crop", identifier="E2")],
        )
        self.assertTrue(result["valid"])
        self.assertFalse(result["semantic_verified"])
        self.assertIn("claims[1]:visual_review_required", result["warnings"])
        self.assertEqual(
            result["claims"][0]["quantities"][0]["status"], "requires_visual_review"
        )

    def test_invalid_visual_metadata_and_cross_page_sources(self):
        cite = _response("Значение отмечено на схеме.", [{"id": "E2", "quote": ""}])
        cases = [
            (
                _source("page", identifier="E2", visual_id="different"),
                "invalid_visual_page_reference",
            ),
            (
                _source("crop", identifier="E2", bbox=[0.1, 0.2, 0.55, 0.6]),
                "invalid_visual_region_reference",
            ),
            (
                _source(
                    "crop", identifier="E2", image_url="data:image/jpeg;base64,abc"
                ),
                "invalid_visual_payload",
            ),
            (
                _source("text", identifier="E2", page_num=3),
                "conflicting_page_provenance",
            ),
            (
                _source("text", identifier="E2", pdf_sha256="b" * 64),
                "conflicting_page_provenance",
            ),
        ]
        for item, error in cases:
            with self.subTest(error=error):
                result = verify(cite, [_source(), item])
                self.assertFalse(result["valid"])
                self.assertIn(f"evidence[2]:{error}", result["structural_errors"])

    def test_invalid_identifiers_and_nonempty_visual_quote(self):
        response = _response("Строка отсюда.", [{"id": "E2", "quote": "Строка"}])
        self.assertIn(
            "claims[1].citations[1]:visual_quote_must_be_empty",
            verify(response, [_source("page", identifier="E2")])["errors"],
        )
        self.assertIn(
            "claims[1].citations[1]:unknown_or_invalid_evidence",
            verify(response, [_source()])["errors"],
        )
        result = verify(response, [_source(identifier="E2"), _source(identifier="E2")])
        self.assertIn("evidence[2]:duplicate_evidence_id", result["errors"])

    def test_partial_clarification_and_refusal_protocol(self):
        self.assertTrue(
            verify(
                _response(status="needs_clarification", clarification="Какая модель?"),
                [],
            )["valid"]
        )
        self.assertTrue(
            verify(
                _response(status="insufficient_evidence", reason="Нет источника"), []
            )["valid"]
        )
        self.assertFalse(
            verify(_response(status="partial", reason="Нет источника"), [])["valid"]
        )
        self.assertFalse(verify(_response(status="needs_clarification"), [])["valid"])
        self.assertTrue(
            verify(
                _response(
                    "Холодный пуск.",
                    [{"id": "E1", "quote": "холодном пуске."}],
                    status="partial",
                    reason="Процедура горячего пуска отсутствует.",
                ),
                [_source()],
            )["valid"]
        )


if __name__ == "__main__":
    unittest.main()
