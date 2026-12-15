import unittest

from yearproj.corpus.technical_lexicon import (
    build_lexicon,
    build_review_queue,
    normalize,
    normalize_with_spans,
)

COFFEE = "Кофемашина"
WASHER = "Стиральная машина"
DISHWASHER = "Посудомоечная машина"


def page(doc_id, text, page_num=1):
    return {
        "doc_id": doc_id,
        "page_num": page_num,
        "page_id": f"{doc_id}_p{page_num:03d}",
        "text": text,
        "text_source": "pymupdf",
    }


def concept(lexicon, concept_id):
    return next(item for item in lexicon if item["concept_id"] == concept_id)


def form(entry, language, term):
    return next(value for value in entry["forms"][language] if value["term"] == term)


class TechnicalLexiconTests(unittest.TestCase):
    def test_unicode_and_source_offsets(self):
        source = "  СЪЕ\u0308МНЫЙ\u00a0  блок; ＤＨＷ, Straẞe  "
        normalized, offsets = normalize_with_spans(source)
        self.assertEqual(normalized, "съемный блок; dhw, strasse")
        self.assertEqual(normalize(source), normalized)
        self.assertEqual(source[slice(*offsets[2])], "Е\u0308")
        self.assertEqual(source[slice(*offsets[7])], "\u00a0  ")
        self.assertEqual(source[slice(*offsets[14])], "Ｄ")
        self.assertEqual(normalize("  Drip\nTRAY "), "drip tray")
        self.assertEqual(normalize_with_spans(" \n "), ("", []))

    def test_verbatim_citation_uses_physical_page_and_exact_span(self):
        source = "Чистите\nПОДДОН ДЛЯ\nКАПЕЛЬ: детали ниже."
        lexicon = build_lexicon([page("MAN-62", source, 17)], {"MAN-62": COFFEE})
        tray = concept(lexicon, "coffee_drip_tray")
        self.assertEqual(tray["correspondence_status"], "expert_review_pending")
        self.assertTrue(tray["review_required"])
        attested = form(tray, "ru", "поддон для капель")
        self.assertTrue(attested["attested"])
        self.assertEqual(attested["attested_categories"], [COFFEE])
        evidence = tray["evidence"][attested["evidence_ids"][0]]
        self.assertEqual(evidence["page_num"], 17)
        self.assertEqual(evidence["page_id"], "MAN-62_p017")
        self.assertIn(evidence["quote"], source)
        self.assertEqual(source[slice(*evidence["span"])], "ПОДДОН ДЛЯ\nКАПЕЛЬ")
        proposed = form(tray, "en", "drip tray")
        self.assertEqual(proposed["provenance"], "expert_proposal")
        self.assertEqual(proposed["evidence_ids"], [])
        self.assertTrue(form(tray, "ru", "поддон")["ambiguous"])
        self.assertNotIn("поддон", tray["aliases"]["ru"])

    def test_whole_terms_scope_and_blank_line_guard(self):
        rows = [
            page("MAN-62", "DescalingX; поддон для\n\nкапель"),
            page("MAN-13", "drip tray; Descaling"),
            page("MAN-19", "Descaling; поддон для капель"),
            page("MAN-63", "Descaling", 2),
        ]
        categories = {
            "MAN-62": COFFEE,
            "MAN-13": DISHWASHER,
            "MAN-19": COFFEE,
            "MAN-63": COFFEE,
        }
        lexicon = build_lexicon(rows, categories)
        self.assertEqual([entry["concept_id"] for entry in lexicon], ["descaling"])
        self.assertEqual(lexicon[0]["evidence"][0]["page_id"], "MAN-63_p002")

    def test_evidence_and_profile_hints_are_kept_separate(self):
        rows = [
            page("MAN-13", "Drain hose"),
            page("MAN-14", "Water drain hose"),
            page("MAN-28", "Сливной шланг"),
            page("MAN-29", "Drain hose"),
        ]
        profiles = [
            {
                "doc_id": "MAN-13",
                "sections": [
                    {"page_id": "MAN-13_p001", "title": "Connecting the drain hose"}
                ],
            },
            {"doc_id": "MAN-29", "eligible_for_index": False},
        ]
        features = [
            {
                "doc_id": "MAN-13",
                "features": {
                    "component": [
                        {"page_id": "MAN-13_p001", "matched_text": "drain hose"}
                    ]
                },
            }
        ]
        categories = {
            "MAN-13": DISHWASHER,
            "MAN-14": DISHWASHER,
            "MAN-28": WASHER,
            "MAN-29": WASHER,
        }
        lexicon = build_lexicon(rows, categories, features=features, profiles=profiles)
        rebuilt = build_lexicon(
            reversed(rows), categories, features=features, profiles=reversed(profiles)
        )
        self.assertEqual(lexicon, rebuilt)
        hose = concept(lexicon, "drain_hose")
        english = form(hose, "en", "drain hose")
        self.assertEqual(english["attested_categories"], [DISHWASHER])
        evidence = hose["evidence"][english["evidence_ids"][0]]
        self.assertEqual(
            evidence["discovery_sources"],
            ["device_features_v2.2", "manual_profiles_v2.2"],
        )
        self.assertEqual(evidence["source"], "corpus_v2_page_text")
        self.assertEqual(evidence["quote"], "Drain hose")
        rows = build_review_queue(lexicon)
        reviewed_term = next(
            r for r in rows if r["term"] == "drain hose" and r["category"] == WASHER
        )
        self.assertFalse(reviewed_term["attested_in_category"])
        self.assertEqual(reviewed_term["review_status"], "pending")


if __name__ == "__main__":
    unittest.main()
