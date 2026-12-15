import unittest

from yearproj.corpus.device_differentiation import build_device_matrix


def profile(doc_id):
    return {
        "doc_id": doc_id,
        "brand": "Brand",
        "category": "Device",
        "eligible_for_index": True,
        "pdf_filename": f"{doc_id}.pdf",
        "pdf_sha256": "test-hash",
    }


def page(doc_id, number, text):
    return {
        "doc_id": doc_id,
        "page_num": number,
        "page_id": f"{doc_id}-p{number}",
        "text": text,
    }


class TestDeviceMatrix(unittest.TestCase):
    def test_confirmed_phrase_stays_on_its_evidence_page(self):
        text = "Programs\nDehydrate\nSlowly and evenly dries food\n"
        evidence_page = page("MAN-51", 16, text)
        matrix, _, applicability, diagnostics, added = build_device_matrix(
            [
                page("MAN-51", 15, "Dehydrate"),
                evidence_page,
                page("MAN-52", 1, "Manual"),
            ],
            [profile("MAN-51"), profile("MAN-52")],
            [],
            [],
            {"documents": []},
            [],
            [],
        )
        self.assertEqual(set(added), {evidence_page["page_id"]})
        (term,) = added[evidence_page["page_id"]]
        self.assertEqual(text[slice(*term["source_span"])], term["matched_text"])
        self.assertEqual(matrix[1]["unobserved_group_feature_keys"], ["dehydrate"])
        by_doc = {row["doc_id"]: row for row in applicability}
        self.assertEqual(by_doc["MAN-51"]["presence"], "present")
        self.assertEqual(by_doc["MAN-51"]["scope"], "unknown")
        self.assertEqual(by_doc["MAN-52"]["presence"], "unknown")
        self.assertEqual(diagnostics[-1]["pages_with_search_candidates"], 1)

    def test_variant_specific_claim_has_no_search_suffix(self):
        evidence_page = page(
            "MAN-17",
            56,
            "Descriptions of CO2 Cylinder Installation and Sparkling Water Functions (only for RF33H9960S4)",
        )
        _, _, applicability, _, added = build_device_matrix(
            [evidence_page],
            [profile("MAN-16"), profile("MAN-17")],
            [],
            [],
            {"documents": []},
            [],
            [],
        )
        self.assertEqual(added, {})
        feature = next(row for row in applicability if row["doc_id"] == "MAN-17")
        self.assertEqual(feature["designation"], "RF33H9960S4")
        self.assertEqual(feature["scope"], "modification")
        self.assertEqual(feature["presence"], "present")

    def test_pilot_negative_applies_only_to_named_modification(self):
        evidence_page = page("MAN-63", 6, "Americano")
        observation = {
            "evidence_id": "D63-D",
            "page_num": 6,
            "page_id": evidence_page["page_id"],
            "applicability": "Проверена таблица",
            "pdf_transcription": "Americano: X",
            "observation": "Метка в таблице",
            "status": "visually_checked_pdf",
        }
        pilot = {
            "doc_id": "MAN-63",
            "pdf_sha256": "test-hash",
            "documented_designation": "ECAM31X",
            "dimensions": {"drinks_and_modes": [observation]},
            "variant_applicability": [
                {
                    "feature_key": "americano",
                    "label": "Americano",
                    "documented_variant": "ECAM31X.6Y",
                    "status": "explicitly_unavailable",
                    "evidence_id": "D63-D",
                }
            ],
        }
        _, _, applicability, _, added = build_device_matrix(
            [evidence_page],
            [profile("MAN-63"), profile("MAN-64")],
            [],
            [],
            {"documents": []},
            [pilot],
            [],
        )
        (negative,) = (row for row in applicability if row["presence"] == "absent")
        self.assertEqual(negative["doc_id"], "MAN-63")
        self.assertEqual(negative["designation"], "ECAM31X.6Y")
        self.assertEqual(negative["evidence"]["status"], "visually_checked_pdf")
        self.assertEqual(added, {})
