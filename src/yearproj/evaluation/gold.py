"""Загрузка Gold v2 с проверкой исходных данных."""

import json
from hashlib import file_digest

from yearproj.config import PROJECT_ROOT as ROOT
from yearproj.retrieval.retrieval_v3_data import verify_checksums

GOLD_DIR = ROOT / "data/meta/lexical_gold_v2"
APPROVED = GOLD_DIR / "approved_2026-12-08"


def load_approved_gold() -> tuple[dict, dict]:
    """Прочитать утверждённый выпуск и проверить хеши выпуска и его входов."""
    verify_checksums(APPROVED / "SHA256SUMS")
    provenance = json.loads((APPROVED / "provenance.json").read_bytes())
    for name, expected in provenance["sources_sha256"].items():
        with (ROOT / name).open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(
                    f"SHA-256 входа утверждённого прогона не совпадает: {name}"
                )
    gold = json.loads((APPROVED / "pilot.json").read_bytes())
    answers = json.loads((APPROVED / "answers.json").read_bytes())
    if gold["status"] != "approved" or answers["status"] != "approved":
        raise ValueError("Для официального прогона нужен утверждённый снимок")
    return gold, answers
