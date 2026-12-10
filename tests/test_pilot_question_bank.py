"""Регрессии валидатора на публичном снимке и его изолированных мутациях."""

import json
import shutil
import tempfile
import unittest
from pathlib import Path

from scripts.validate_pilot_question_bank import BANK, validate


class PilotBankValidatorTest(unittest.TestCase):
    def assert_rejects(self, message, *, change_rows=None, change_summary=None):
        with tempfile.TemporaryDirectory() as directory:
            bank = Path(directory)
            for path in BANK.iterdir():
                shutil.copyfile(path, bank / path.name)
            if change_rows is not None:
                path = bank / "development_validation.jsonl"
                rows = [
                    json.loads(line)
                    for line in path.read_text(encoding="utf-8").splitlines()
                ]
                change_rows(rows)
                path.write_text(
                    "\n".join(json.dumps(row, ensure_ascii=False) for row in rows)
                    + "\n",
                    encoding="utf-8",
                )
            if change_summary is not None:
                path = bank / "summary.json"
                summary = json.loads(path.read_text(encoding="utf-8"))
                change_summary(summary)
                path.write_text(json.dumps(summary), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, message):
                validate(bank)

    def test_open_bank_and_release_remain_separate(self):
        result = validate(BANK)
        self.assertEqual(result["open_questions"], 184)
        self.assertEqual(result["sealed_questions_checked"], 0)
        with self.assertRaisesRegex(ValueError, "human approval required"):
            validate(BANK, release=True)

    def test_legacy_hash_must_match(self):
        self.assert_rejects(
            "legacy SHA-256",
            change_summary=lambda row: row.update(legacy_sha256="0" * 64),
        )

    def test_source_and_categories(self):
        cases = (
            ("missing or invalid source", lambda row: row.pop("source")),
            ("model_context", lambda row: row.update(model_context="made_up")),
            ("complexity", lambda row: row.update(complexity=[])),
            ("visual_required", lambda row: row.update(visual_required=1)),
            ("modality", lambda row: row.update(modality="made_up")),
            ("outcome", lambda row: row.update(outcome="made_up")),
        )
        for message, change in cases:
            with self.subTest(message=message):
                self.assert_rejects(
                    message, change_rows=lambda rows, change=change: change(rows[0])
                )

    def test_outcome_and_evidence_status_must_agree(self):
        self.assert_rejects(
            "evidence_status and outcome disagree",
            change_rows=lambda rows: rows[0].update(evidence_status="support_only"),
        )

    def test_page_number_rejects_bool_even_if_page_1_exists(self):
        def replace_page(rows):
            first_page = next(
                item
                for r in rows
                for group in r["evidence_sets"]
                for item in group
                if item["page_num"] == 1
            )
            first_page["page_num"] = True

        self.assert_rejects("invalid physical page", change_rows=replace_page)

    def test_duplicate_physical_page_is_forbidden_inside_one_set(self):
        def duplicate(rows):
            group = rows[0]["evidence_sets"][0]
            group.append(group[0])

        self.assert_rejects(
            "duplicate physical page inside evidence set", change_rows=duplicate
        )

    def test_evidence_must_use_objects_and_lists(self):
        for evidence, message in (
            ({"group": []}, "evidence_sets must be a list"),
            ([{"doc_id": "MAN-1"}], "evidence set must be a nonempty list"),
            ([[["MAN-1", 1]]], "evidence item must be an object"),
        ):
            with self.subTest(evidence=evidence):
                self.assert_rejects(
                    message,
                    change_rows=lambda rows, evidence=evidence: rows[0].update(
                        evidence_sets=evidence
                    ),
                )

    def test_cross_split_physical_page_overlap_is_rejected(self):
        def overlap(rows):
            development = next(r for r in rows if r["split"] == "development")
            validation = next(r for r in rows if r["split"] == "validation")
            validation["evidence_sets"][0].append(development["evidence_sets"][0][0])

        self.assert_rejects(
            "physical page overlap between development and validation",
            change_rows=overlap,
        )

    def test_cross_split_coverage_man_overlap_is_rejected(self):
        def overlap(rows):
            development = next(r for r in rows if r["split"] == "development")
            validation = next(r for r in rows if r["split"] == "validation")
            validation["coverage_doc_id"] = development["coverage_doc_id"]

        self.assert_rejects(
            "coverage MAN overlap between development and validation",
            change_rows=overlap,
        )
