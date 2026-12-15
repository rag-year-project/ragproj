import unittest

from yearproj.corpus.section_mapping import build_section_mapping


def fixture(texts, languages=None):
    pages = [
        {"doc_id": "MAN-X", "page_id": f"p{i}", "page_num": i, "text": text}
        for i, text in enumerate(texts, 1)
    ]
    languages = languages or ["en"] * len(pages)
    audit = {
        page["page_id"]: {"language": lang, "indexable_after": bool(page["text"])}
        for page, lang in zip(pages, languages, strict=True)
    }
    return pages, audit


def entry(kind, title, page, **extra):
    return {
        "kind": kind,
        "title": title,
        "page_num": page,
        "page_id": f"p{page}",
        "quote": title,
        **extra,
    }


class TestSectionMapping(unittest.TestCase):
    def test_nested_outline_same_page_and_language_boundary(self):
        pages, audit = fixture(
            [
                "Cover",
                "Maintenance\nCleaning",
                "Rinse under water.",
                "",
                "Фильтр",
                "Body",
            ],
            ["en", "en", "en", "en", "ru", "en"],
        )
        entries = [
            entry("pdf_outline", "Maintenance", 2, level=1, outline_index=1),
            entry("pdf_outline", "Cleaning", 2, level=2, outline_index=2),
        ]
        rows, _ = build_section_mapping(
            pages, [{"doc_id": "MAN-X", "sections": entries}], audit
        )
        self.assertEqual([r["page_num"] for r in rows], [2, 2, 3])
        self.assertEqual(rows[-1]["section_path"], ["Maintenance", "Cleaning"])
        self.assertEqual(rows[-1]["section_end_page"], 4)

    def test_printed_offset_is_local_and_never_uses_toc_page(self):
        pages, audit = fixture(
            [
                "Contents",
                "Filter replacement",
                "Body",
                "Lubrication",
                "Русский",
                "Contents",
                "Heating cycle",
                "Body",
                "Start timer",
            ],
            ["en"] * 4 + ["ru"] + ["en"] * 4,
        )
        entries = [
            entry("table_of_contents", "Filter replacement", 1, printed_page=1),
            entry("table_of_contents", "Lubrication", 1, printed_page=3),
            entry("table_of_contents", "Heating cycle", 6, printed_page=1),
            entry("table_of_contents", "Start timer", 6, printed_page=3),
        ]
        rows, audit_rows = build_section_mapping(
            pages, [{"doc_id": "MAN-X", "sections": entries}], audit
        )
        self.assertEqual([r["page_num"] for r in rows], [2, 3, 4, 7, 8, 9])
        self.assertEqual(audit_rows[0]["mapped_toc_rows"], 4)
        self.assertEqual(rows[0]["evidence"][0]["printed_to_physical_offset"], 1)
        self.assertEqual(rows[-1]["evidence"][0]["printed_to_physical_offset"], 6)

    def test_conflict_or_unanchored_toc(self):
        pages, audit = fixture(
            ["Contents", "Maintenance\nCleaning", "Body", "4. Assembly"]
        )
        entries = [
            entry("table_of_contents", "Cleaning", 1, printed_page=1),
            entry("table_of_contents", "4. Assembly", 1, printed_page=3),
            entry("table_of_contents", "Waste disposal", 1, printed_page=2),
            entry("pdf_outline", "Maintenance", 2, level=1, outline_index=1),
            entry("page_heading", "4. Assembly", 4),
        ]
        rows, summary = build_section_mapping(
            pages, [{"doc_id": "MAN-X", "sections": entries}], audit
        )
        self.assertEqual(
            [r["section_path"] for r in rows],
            [
                ["Maintenance"],
                ["Maintenance"],
                ["Assembly"],
            ],
        )
        self.assertEqual(summary[0]["mapped_toc_rows"], 1)
