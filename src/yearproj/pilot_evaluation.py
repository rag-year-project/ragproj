"""Офлайн-адаптер открытого банка к общим оценщикам поиска и ответа."""

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path
from typing import Any, cast

from .answer_evaluation import AnswerReview, ClaimReview, Rating, score_answer
from .evaluation_pipeline import EvidenceGroup, GoldQuestion, PageJudgment
from .retrieval_metrics import PageKey

OVERLAY_SCHEMA = "benchmark_pilot_v1_gold_v2_overlay.v1"
OVERLAY_SHA256 = "50e9dec5a2590a56c26083f3e5c2a429a43216e7d5f1a8e46b939e7c4855dd67"
GOLD_V2_FILES = {
    "pilot.json": "6fac5718fb2831bfd9ef33b7c6341ce8462b9d62aa5eec389c0489268e9855bc",
    "answers.json": "f854af813411032ff673a3d0079ac76e23f6abe0aa5c7c4e5aff53d2e46f63eb",
}


@dataclass(frozen=True)
class PilotReference:
    """Эталон для общего оценщика вместе с источником и причинами null."""

    gold: GoldQuestion
    evidence_scope: str
    null_reasons: Mapping[str, str]


def _list(value: Any) -> list:
    if not isinstance(value, list):
        raise TypeError("Ожидается JSON-массив")
    return value


def _key(doc_id: str, page_num: int) -> PageKey:
    # Общий PageJudgment/EvidenceGroup также проверяет канонический ключ.
    if not isinstance(doc_id, str) or type(page_num) is not int or page_num < 1:
        raise ValueError("Физический ключ должен содержать MAN и положительное целое")
    return doc_id, page_num


def _alternative(keys: Sequence[PageKey]) -> frozenset[PageKey]:
    group = frozenset(keys)
    if not group or len(group) != len(keys):
        raise ValueError("Комбинация должна содержать разные физические страницы")
    return group


def _judgments(rows: list) -> tuple[PageJudgment, ...]:
    result = tuple(
        PageJudgment(_key(r["doc_id"], r["page_num"]), r.get("grade"), r["status"])
        for r in rows
        if r["status"] == "confirmed"
    )
    if len({j.key for j in result}) != len(result):
        raise ValueError("Повторное суждение о физической странице")
    return result


def _groups(rows: list) -> tuple[EvidenceGroup, ...]:
    result = []
    for row in rows:
        answerable = row["answerable"] if row["status"] == "confirmed" else None
        required = row["required"]
        if (
            answerable is not None
            and type(answerable) is not bool
            or type(required) is not bool
        ):
            raise ValueError("Разрешимость и обязательность должны быть явно указаны")
        result.append(
            EvidenceGroup(
                row["component_id"],
                tuple(
                    _alternative([_key(*k) for k in option])
                    for option in row["alternatives"]
                ),
                answerable,
                required,
            )
        )
    if len({g.component_id for g in result}) != len(result):
        raise ValueError("Повторный идентификатор компонента ответа")
    return tuple(result)


def load_gold_v2_overlay(path: Path) -> dict[str, GoldQuestion]:
    """Загрузить утверждённые суждения и компоненты под открытыми ID банка."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    serialized = json.dumps(
        payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    )
    if sha256(serialized.encode("utf-8")).hexdigest() != OVERLAY_SHA256:
        raise ValueError("Неизвестная версия переноса Gold v2")
    output = {}
    for record in payload["records"]:
        q_id = record["bank_id"]
        if q_id in output or not q_id:
            raise ValueError("Дубли идентификаторов переноса Gold v2")
        output[q_id] = GoldQuestion(
            q_id,
            _judgments(record["judgments"]),
            _groups(record["components"]),
            frozenset(record["relevant_docs"]) or None,
            record["modality"],
            record["graded"],
            payload["minimum_relevance"],
            tuple(
                tuple(_key(*key) for key in group)
                for group in record["interchangeable_pages"]
            ),
        )
    return output


def build_gold_v2_overlay(
    rows: Sequence[Mapping[str, Any]],
    pilot_path: Path,
    answers_path: Path,
) -> dict[str, Any]:
    """Воспроизвести перенос, сверив исходные снимки SHA-256 и тексты 12 вопросов."""
    pilot_bytes = pilot_path.read_bytes()
    answer_bytes = answers_path.read_bytes()
    if sha256(pilot_bytes).hexdigest() != GOLD_V2_FILES["pilot.json"] or (
        sha256(answer_bytes).hexdigest() != GOLD_V2_FILES["answers.json"]
    ):
        raise ValueError("Входные снимки Gold v2 не соответствуют утверждённой версии")
    pilot, answers = json.loads(pilot_bytes), json.loads(answer_bytes)
    wanted = {str(q["q_id"]): q for q in pilot["questions"]}
    answers_by_id = {str(q["q_id"]): q for q in answers["answers"]}
    records = []
    for row in rows:
        if row["evidence_status"] != "historical_relevance":
            continue
        old_id = str(row["legacy_id"])
        q, answer = wanted[old_id], answers_by_id[old_id]
        if (row["question"], row["reference_answer"]) != (
            q["question_original"],
            answer["reference_answer"],
        ):
            raise ValueError(f"Текст переноса изменён для {row['id']}")
        old_keys = {
            _key(item["doc_id"], item["page_num"])
            for group in row["evidence_sets"]
            for item in group
        }
        additional = [
            [item["doc_id"], item["page_num"]]
            for item in q["judgments"]
            if item["status"] == "confirmed"
            and item["grade"] >= pilot["minimum_relevance"]
            and _key(item["doc_id"], item["page_num"]) not in old_keys
        ]
        records.append(
            {
                "bank_id": row["id"],
                "gold_q_id": old_id,
                "modality": q["answer_type"],
                "graded": q["graded"],
                "relevant_docs": q["relevant_docs"],
                "interchangeable_pages": q.get("interchangeable_pages", []),
                "judgments": q["judgments"],
                "components": answer["components"],
                "added_positive_pages": sorted(additional),
                "answerability": answer["answerability"],
                "needs_model_clarification": answer["needs_model_clarification"],
                "q3_device_applicability": answer["q3_device_applicability"],
                "q3_response_guidance": answer["q3_response_guidance"],
                "forbidden_inference": answer["forbidden_inference"],
            }
        )
    return {
        "schema": OVERLAY_SCHEMA,
        "source": {"version": pilot["version"], "sha256": GOLD_V2_FILES},
        "minimum_relevance": pilot["minimum_relevance"],
        "records": records,
    }


def _null_reasons(gold: GoldQuestion, scope: str) -> dict[str, str]:
    reasons = {}
    if not any(
        j.grade is not None and j.grade >= gold.minimum_relevance
        for j in gold.judgments
    ):
        reasons["page_recall_10"] = "no_positive_page_judgments"
    required = [
        g for g in gold.groups or () if g.required and g.answerable is not False
    ]
    if not required:
        reasons["complete_evidence_10"] = (
            scope if gold.groups is None else "no_answerable_components"
        )
    elif any(g.answerable is None or not g.alternatives for g in required):
        reasons["complete_evidence_10"] = "unresolved_required_components"
    return reasons


def adapt_bank_row(
    row: Mapping[str, Any],
    *,
    approved: GoldQuestion | None = None,
    allow_preliminary: bool = False,
) -> PilotReference:
    """Сохранить разницу между целым набором, компонентами и релевантностью страницы."""
    q_id = row["id"]
    review = row["human_review"]["status"]
    evidence = row["evidence_status"]
    outcome = row["outcome"]
    if approved is not None and (
        approved.q_id != q_id or evidence != "historical_relevance"
    ):
        raise ValueError("Перенос Gold v2 не соответствует записи банка")
    if approved is not None and review != "rejected":
        gold = replace(approved, q_id=q_id)
        return PilotReference(
            gold, "approved_gold_v2", _null_reasons(gold, "approved_gold_v2")
        )

    scope = evidence
    judgments = ()
    groups = None
    if review == "rejected":
        scope = "rejected_by_reviewer"
    elif review == "approved" and "components" in row:
        scope = "approved_components"
        groups = _groups(_list(row["components"]))
    elif (
        evidence in {"sufficient_sets", "draft_sufficient_sets"}
        and outcome == "answerable"
    ):
        if (
            review == "approved"
            and evidence == "sufficient_sets"
            or (allow_preliminary and evidence == "draft_sufficient_sets")
        ):
            alternatives = tuple(
                _alternative(
                    [_key(item["doc_id"], item["page_num"]) for item in _list(group)]
                )
                for group in _list(row["evidence_sets"])
            )
            if not alternatives:
                raise ValueError(
                    "Для достаточного доказательства нужны непустые варианты"
                )
            groups = (EvidenceGroup("complete_answer", alternatives, answerable=True),)
        else:
            scope = "pending_expert_review"
    elif (
        evidence in {"sufficient_sets", "draft_sufficient_sets"}
        and outcome == "partial"
    ):
        scope = "partial_requires_components"
    if review == "approved":
        judgments = _judgments(_list(row.get("page_judgments", [])))

    gold = GoldQuestion(q_id, judgments, groups, answer_type=row.get("modality", ""))
    return PilotReference(gold, scope, _null_reasons(gold, scope))


def _rating(value: object) -> Rating | None:
    if value is None:
        return None
    if type(value) is not int or value not in {0, 1, 2}:
        raise ValueError("Экспертная оценка должна быть целой от 0 до 2")
    return cast(Rating, value)


def adapt_answer_review(record: Mapping[str, Any]) -> AnswerReview:
    """Прочитать явные оценки эксперта, не выводя их из ответа, ссылок или статуса."""
    reviewer = record.get("reviewer")
    if (
        record.get("status") not in {"reviewed", "approved"}
        or (not isinstance(reviewer, str) or not reviewer.strip())
        or record.get("review_source") != "human"
    ):
        raise ValueError("Для оценок нужен завершённый бланк человеческого ревью")
    claims = []
    for item in _list(record.get("claims", [])):
        cited = item["cited"]
        if type(cited) is not bool:
            raise ValueError("Утверждение должно явно отмечать наличие ссылки")
        citations = tuple(
            _rating(r) for r in _list(item.get("citation_correctness", []))
        )
        if citations and not cited:
            raise ValueError("Нет ссылки для оценки корректности цитирования")
        claims.append(
            ClaimReview(
                _rating(item.get("correctness")),
                _rating(item.get("faithfulness")),
                cited,
                citations,
            )
        )
    ratings = record.get("component_ratings")
    return AnswerReview(
        tuple(claims),
        tuple(_rating(r) for r in _list(ratings)) if ratings is not None else None,
        _rating(record.get("clarification_quality")),
        _rating(record.get("abstention_quality")),
    )


def score_human_answer(record: Mapping[str, Any] | None) -> dict[str, Any]:
    """Вернуть null и причину для непроверенных или неприменимых оценок ответа."""
    if record is None or record.get("status") == "pending":
        scores = score_answer(AnswerReview(()))
        reason = "pending_human_review"
    else:
        scores = score_answer(adapt_answer_review(record))
        reason = "not_applicable_or_not_judged"
    return {
        "scores": scores,
        "null_reasons": {k: reason for k, value in scores.items() if value is None},
    }
