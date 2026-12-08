"""Адаптация командного benchmark.csv к оценке физических страниц."""

import csv
import json
from collections.abc import Mapping
from pathlib import Path

from .evaluation_pipeline import EvidenceGroup, GoldQuestion, PageJudgment
from .retrieval_metrics import PageKey


def _keys(row: dict, prefix: str, page_ids: Mapping[PageKey, str] | None) -> tuple[PageKey, ...]:
    """Убедиться в соответствии физических номеров и стабильных ID."""
    numbers = json.loads(row[f"{prefix}_pages"] or "[]")
    identifiers = json.loads(row[f"{prefix}_page_ids"] or "[]")
    if (not isinstance(numbers, list) or not isinstance(identifiers, list)
            or len(numbers) != len(identifiers)
            or any(type(n) is not int or n < 1 for n in numbers)
            or any(not isinstance(i, str) or not i for i in identifiers)):
        raise ValueError(f"Некорректные ссылки в вопросе {row['q_id']}")
    keys = tuple((row["doc_id"], n) for n in numbers)
    if len(keys) != len(set(keys)) or (page_ids is not None and any(
            page_ids.get(key) != token for key, token in zip(keys, identifiers, strict=True)
    )):
        raise ValueError(f"Повтор или несоответствие page_id в вопросе {row['q_id']}")
    return keys


def load_benchmark(
    path: Path, *, draft: bool = False, split: str = "", annotated_only: bool = False,
    page_ids: Mapping[PageKey, str] | None = None,
) -> list[GoldQuestion]:
    """Прочитать PR №10. pdf_checked разрешается только в сценарии draft."""
    if split not in {"", "train", "validation", "test"}:
        raise ValueError("Неизвестная выборка benchmark.csv")
    result = []
    seen = set()
    with path.open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            q_id = row["q_id"]
            if not q_id or q_id in seen:
                raise ValueError(f"Пустой или повторный q_id: {q_id}")
            seen.add(q_id)
            if split and split != row["split"]:
                continue
            primary, alternatives = (_keys(row, prefix, page_ids) for prefix in ("target", "alternative"))
            status = "unknown"
            groups = None
            replacements = ()
            if row["annotation_status"] == "confirmed" and row["review_status"] == "team_approved":
                status = "confirmed"
            elif row["review_status"] == "pdf_checked":
                status = "proposed"
            if status != "unknown" and not primary:
                raise ValueError(f"Для суждения отсутствуют страницы {q_id}")
            if set(primary) & set(alternatives) or (alternatives and (len(primary) != 1
                    or row["page_semantics"] != "required_pages")):
                raise ValueError(f"Неоднозначная замена страниц в вопросе {q_id}")
            active = status == "confirmed" or (draft and status == "proposed")
            if active and row["page_semantics"] == "required_pages":
                combinations = (frozenset(primary), *(frozenset({key}) for key in alternatives))
                groups = (EvidenceGroup("required_answer", combinations, True),)
            if active and alternatives:
                replacements = (primary + alternatives,)
            if active or not annotated_only:
                result.append(GoldQuestion(
                    q_id, tuple(PageJudgment(key, 3 if status != "unknown" else None, status)
                                for key in primary + alternatives),
                    groups, answer_type=row["question_type"],
                    interchangeable_pages=replacements,
                ))
    return result
