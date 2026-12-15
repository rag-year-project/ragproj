"""Evaluate saved public RAG answers with a local judge or prepare expert review."""

import argparse
import asyncio
import hashlib
import json
import os
from collections import Counter, defaultdict
from collections.abc import Mapping
from contextlib import AsyncExitStack
from importlib.metadata import version
from math import isfinite
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from time import perf_counter_ns
from typing import Any, Protocol
from urllib.parse import urlsplit

from yearproj.evaluation.answer_evaluation import (
    AnswerReview,
    ClaimReview,
    grounded_answer_success,
    score_answer,
)

RAGAS_VERSION = "0.4.4"
METRICS = ("faithfulness", "context_recall", "context_precision", "answer_relevancy")
PUBLIC_SPLITS = {"gold_v2", "development", "validation"}
FACTUAL_STATUSES = {"answered", "partial"}
EXPECTED_ANSWER_STATUSES = {"answered", "answerable"}
EXPECTED_BEHAVIOR = {
    "answerable": "answered",
    "answered": "answered",
    "partly_answerable": "partial",
    "partial": "partial",
    "clarify": "needs_clarification",
    "needs_clarification": "needs_clarification",
    "insufficient_evidence": "insufficient_evidence",
}
CONTEXT_METRICS = {"context_recall", "context_precision"}


class Scorer(Protocol):
    """Modern single-turn metric interface from RAGAS collections."""

    async def ascore(self, **kwargs: Any) -> Any: ...


def read_jsonl(path: Path) -> list[dict]:
    """Load one JSON object per nonblank line with source line diagnostics."""
    records = []
    with path.open(encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            if line.strip():
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError(f"{path.name}:{number}: expected a JSON object")
                records.append(row)
    return records


def case_id(row: Mapping) -> tuple[str, str, str]:
    """Identify each configuration, split and user query without normalizing IDs."""
    qid = row.get("q_id", row.get("id"))
    split = row.get("split")
    if split == "gold":
        split = "gold_v2"
    configuration = (
        row.get("configuration", row.get("config_id", row.get("config"))) or "default"
    )
    if split not in PUBLIC_SPLITS:
        raise ValueError("The runner accepts only gold_v2, development and validation")
    if not isinstance(qid, (str, int)) or isinstance(qid, bool) or not str(qid).strip():
        raise ValueError("Each public case requires a nonempty q_id")
    if not isinstance(configuration, str) or not configuration.strip():
        raise ValueError("configuration must be a nonempty string")
    return configuration, split, str(qid)


def validate_cases(rows: list[dict]) -> None:
    """Prevent double weighting and reject incompatible input types before judging."""
    keys = [case_id(row) for row in rows]
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate (configuration, split, q_id)")
    for row in rows:
        if not isinstance(row.get("question"), str) or not row["question"].strip():
            raise ValueError(f"{case_id(row)}: nonempty question required")
        contexts = row.get("contexts", [])
        if not isinstance(contexts, list) or any(
            not isinstance(s, str) for s in contexts
        ):
            raise ValueError(f"{case_id(row)}: contexts must be a list of strings")
        response = row.get("response")
        if response is not None and not isinstance(response, dict):
            raise ValueError(f"{case_id(row)}: response must be an object or null")


def response_parts(row: Mapping) -> tuple[Mapping, list[dict], str]:
    """Use the saved answer or join only saved validated claims."""
    response = row.get("response") or {}
    claims = response.get("claims") or []
    if not isinstance(claims, list) or any(
        not isinstance(claim, dict) for claim in claims
    ):
        raise ValueError(f"{case_id(row)}: response.claims must be a list of objects")
    answer = response.get("answer") or ""
    if not isinstance(answer, str):
        raise TypeError(f"{case_id(row)}: response.answer must be a string")
    if not answer.strip():
        answer = factual_text(claims)
    return response, claims, answer.strip()


def factual_text(claims: list[dict]) -> str:
    """Exclude clarifications and applicability notes from the claims sent for faithfulness."""
    texts = [claim.get("text", claim.get("statement", "")) for claim in claims]
    return "\n".join(
        text.strip() for text in texts if isinstance(text, str) and text.strip()
    )


def metric_plan(row: Mapping) -> dict[str, dict | str]:
    """Return RAGAS fields or an explicit reason for each excluded observation."""
    question = row["question"]
    response, claims, answer = response_parts(row)
    status = response.get("status")
    contexts = [part for part in row.get("contexts", []) if part.strip()]
    expected = row.get("expected_outcome")
    technical = bool(row.get("technical_error") or response.get("technical_error"))
    reference = row.get("reference_answer")
    resolvable_reference = row.get("resolvable_reference")
    plan: dict[str, dict | str] = {}

    if technical:
        reason = "technical_failure"
    elif status not in FACTUAL_STATUSES or not claims or not answer:
        reason = "no_factual_answer"
    else:
        reason = None
    claim_text = factual_text(claims)
    plan["faithfulness"] = (
        reason
        or ("no_context" if not contexts else None)
        or (
            {
                "user_input": question,
                "response": claim_text,
                "retrieved_contexts": contexts,
            }
            if claim_text
            else "no_factual_claim_text"
        )
    )
    plan["answer_relevancy"] = reason or (
        {"user_input": question, "response": answer}
        if status == "answered" and expected in EXPECTED_ANSWER_STATUSES
        else "partial_or_non_answerable_scenario"
    )

    if expected == "partial":
        reference = resolvable_reference
    if row.get("visual_required") is True:
        context_plan = "visual_reference_for_text_context"
    elif expected not in EXPECTED_ANSWER_STATUSES | {"partial"}:
        context_plan = "non_answerable_reference_scenario"
    elif not isinstance(reference, str) or not reference.strip():
        context_plan = (
            "missing_resolvable_reference"
            if expected == "partial"
            else "missing_reference"
        )
    elif not contexts:
        context_plan = "no_context"
    else:
        context_plan = {
            "user_input": question,
            "reference": reference,
            "retrieved_contexts": contexts,
        }
    plan["context_recall"] = context_plan
    plan["context_precision"] = context_plan
    return plan


def loopback_url(value: str) -> str:
    """Accept only explicit local HTTP endpoints without credentials or URL params."""
    url = urlsplit(value)
    if (
        url.scheme not in {"http", "https"}
        or url.hostname not in {"localhost", "127.0.0.1", "::1"}
        or url.username is not None
        or url.password is not None
        or url.query
        or url.fragment
        or url.path.rstrip("/") != "/v1"
    ):
        raise ValueError("Use an explicit local OpenAI-compatible URL ending in /v1")
    return value.rstrip("/") + "/"


async def make_scorers(
    stack: AsyncExitStack, args: argparse.Namespace
) -> dict[str, Scorer]:
    """Load RAGAS only for an explicitly requested run against loopback."""
    installed = version("ragas")
    if installed != RAGAS_VERSION:
        raise ValueError(f"Install ragas=={RAGAS_VERSION}; found {installed}")

    # RAGAS constructs analytics event records before checking its opt-out flag.
    # Keep the temporary analytics ID in the local run and disable transmissions.
    os.environ["RAGAS_DO_NOT_TRACK"] = "true"
    os.environ["XDG_DATA_HOME"] = stack.enter_context(
        TemporaryDirectory(prefix="ragas-local-")
    )

    import instructor
    from httpx import AsyncClient
    from openai import AsyncOpenAI
    from ragas.embeddings.base import embedding_factory
    from ragas.llms import llm_factory
    from ragas.metrics.collections import (
        AnswerRelevancy,
        ContextPrecision,
        ContextRecall,
        Faithfulness,
    )

    async def client(value: str) -> AsyncOpenAI:
        return await stack.enter_async_context(
            AsyncOpenAI(
                base_url=loopback_url(value),
                api_key="local-only",
                timeout=args.timeout,
                max_retries=0,
                http_client=AsyncClient(trust_env=False, follow_redirects=False),
            )
        )

    judge = llm_factory(
        args.judge_model,
        client=await client(args.judge_url),
        mode=instructor.Mode.MD_JSON,
        temperature=0.0,
        max_tokens=args.judge_max_tokens,
    )
    scorers = {
        "faithfulness": Faithfulness(llm=judge),
        "context_recall": ContextRecall(llm=judge),
        "context_precision": ContextPrecision(llm=judge),
    }
    if args.embedding_url:
        embeddings = embedding_factory(
            "openai",
            model=args.embedding_model,
            client=await client(args.embedding_url),
            interface="modern",
        )
        scorers["answer_relevancy"] = AnswerRelevancy(
            llm=judge, embeddings=embeddings, strictness=args.strictness
        )
    return scorers


def judgement_key(row: Mapping) -> dict:
    configuration, split, qid = case_id(row)
    return {"configuration": configuration, "split": split, "q_id": qid}


async def judge_rows(
    rows: list[dict],
    scorers: Mapping[str, Scorer],
    metrics: set[str],
    timeout: float,
    setup_error: str | None = None,
    *,
    reuse_context_scores: bool = False,
) -> list[dict]:
    """Score eligible cases and preserve all denominators and runtime failures."""
    results = []
    context_scores: dict[tuple[str, str], float] = {}
    for row in rows:
        response, _, _ = response_parts(row)
        plan = metric_plan(row)
        measured = {}
        for metric, supplied in plan.items():
            reason = None
            value = None
            elapsed = None
            cache_hit = False
            if isinstance(supplied, str):
                reason = supplied
            elif metric not in metrics:
                reason = "metric_not_requested"
            elif setup_error:
                reason = setup_error
            elif metric not in scorers:
                reason = (
                    "embedding_not_configured"
                    if metric == "answer_relevancy" and scorers
                    else "judge_not_configured"
                )
            else:
                key = None
                if reuse_context_scores and metric in CONTEXT_METRICS:
                    data = json.dumps(
                        supplied, ensure_ascii=False, sort_keys=True
                    ).encode()
                    key = metric, hashlib.sha256(data).hexdigest()
                if key in context_scores:
                    value, cache_hit = context_scores[key], True
                else:
                    start = perf_counter_ns()
                    try:
                        async with asyncio.timeout(timeout):
                            result = await scorers[metric].ascore(**supplied)
                        if result.value is not None and isfinite(float(result.value)):
                            value = float(result.value)
                            if key is not None:
                                context_scores[key] = value
                        else:
                            reason = "judge_returned_no_finite_value"
                    except Exception as exc:  # noqa: BLE001 - one external metric call
                        reason = f"judge_error:{type(exc).__name__}"
                    elapsed = (perf_counter_ns() - start) / 1_000_000
            measured[metric] = {"value": value, "reason": reason, "elapsed_ms": elapsed}
            if cache_hit:
                measured[metric]["cache_hit"] = True
        results.append(
            {
                **judgement_key(row),
                "status": response.get("status"),
                "expected_outcome": row.get("expected_outcome"),
                "metrics": measured,
            }
        )
    return results


def expert_row(row: Mapping) -> dict:
    """Provide original public data and an empty record for a human reviewer."""
    response, claims, answer = response_parts(row)
    query = row.get("query") or {}

    def observed_links(claim: dict) -> Any:
        return (
            claim.get("citation_ids")
            or claim.get("citations")
            or claim.get("references")
        )

    return {
        **judgement_key(row),
        "question": row["question"],
        "question_device": {
            key: query.get(key) for key in ("brand", "category", "model")
        },
        "reference_answer": row.get("reference_answer"),
        "expected_outcome": row.get("expected_outcome"),
        "answer": answer or None,
        "response": response or None,
        "contexts": row.get("contexts", []),
        "citations": row.get("citations"),
        "technical_error": row.get("technical_error")
        or response.get("technical_error"),
        "review_status": "pending",
        "reviewer": None,
        "reviewed_at": None,
        "review": {
            "claims": [
                {
                    "correctness": None,
                    "faithfulness": None,
                    "cited": bool(observed_links(claim)),
                    "citation_correctness": [],
                }
                for claim in claims
            ],
            "component_ratings": None,
            "applicability": None,
            "clarification_quality": None,
            "abstention_quality": None,
        },
    }


def human_scores(rows: list[dict], reviews: list[dict]) -> list[dict]:
    """Use score_answer only after an explicit named human approval."""
    references = {case_id(row): row for row in rows}
    if len({case_id(review) for review in reviews}) != len(reviews):
        raise ValueError("Duplicate human review for the same case")
    results = []
    for review in reviews:
        case = case_id(review)
        if case not in references:
            raise ValueError(f"{case}: human review does not match evaluated output")
        if review.get("review_status") != "approved":
            continue
        if not review.get("reviewer") or not review.get("reviewed_at"):
            raise ValueError(f"{case}: an approved human review requires name and date")
        if references[case].get("technical_error") or response_parts(references[case])[
            0
        ].get("technical_error"):
            raise ValueError(
                f"{case}: technical failures are not answer-quality judgments"
            )
        values = review["review"]
        claims = []
        for claim in values["claims"]:
            if type(claim["cited"]) is not bool:
                raise ValueError(f"{case}: cited must be a Boolean")
            claims.append(
                ClaimReview(
                    correctness=claim["correctness"],
                    faithfulness=claim["faithfulness"],
                    cited=claim["cited"],
                    citation_correctness=tuple(claim.get("citation_correctness", [])),
                )
            )
        factual_count = len(response_parts(references[case])[1])
        if len(claims) != factual_count:
            raise ValueError(
                f"{case}: the review must cover the saved claims by position"
            )
        component_ratings = values.get("component_ratings")
        answer_review = AnswerReview(
            claims=tuple(claims),
            component_ratings=tuple(component_ratings)
            if component_ratings is not None
            else None,
            clarification_quality=values.get("clarification_quality"),
            abstention_quality=values.get("abstention_quality"),
        )
        original = references[case]
        results.append(
            {
                **judgement_key(review),
                "metrics": score_answer(answer_review),
                "proposed_gasr": grounded_answer_success(
                    answer_review,
                    expected_status=EXPECTED_BEHAVIOR.get(
                        original.get("expected_outcome")
                    ),
                    observed_status=response_parts(original)[0].get("status"),
                    applicability=values.get("applicability"),
                ),
            }
        )
    return results


def human_summaries(scores: list[dict]) -> list[dict]:
    """Aggregate only approved human reviews, grouped by split and configuration."""
    groups = defaultdict(list)
    for item in scores:
        groups[item["configuration"], item["split"]].append(item["metrics"])
    summaries = []
    for (configuration, split), rows in groups.items():
        measures = {}
        for name in rows[0]:
            known = [row[name] for row in rows if row[name] is not None]
            measures[name] = {"mean": mean(known) if known else None, "n": len(known)}
        summaries.append(
            {"configuration": configuration, "split": split, "metrics": measures}
        )
    return summaries


def end_to_end_rows(rows: list[dict], reviews: list[dict]) -> list[dict]:
    """Use the complete attempted cohort; unknown reviews remain unknown, failures stay zero."""
    reviewed = {case_id(row): row["proposed_gasr"] for row in reviews}
    output = []
    for row in rows:
        response = response_parts(row)[0]
        technical = bool(row.get("technical_error") or response.get("technical_error"))
        verdict = (
            grounded_answer_success(
                None, expected_status=None, observed_status=None, technical_failure=True
            )
            if technical
            else reviewed.get(case_id(row))
        )
        output.append(
            {
                **judgement_key(row),
                "value": verdict,
                "reason": "technical_failure"
                if technical
                else "expert_review_required"
                if verdict is None
                else None,
            }
        )
    return output


def summaries(results: list[dict]) -> list[dict]:
    """Keep Gold, experiment splits, expected scenarios, and observed outcomes distinct."""
    groups = defaultdict(list)
    for row in results:
        key = row["configuration"], row["split"], row["expected_outcome"], row["status"]
        groups[key].append(row)

    items = []
    for (config, split, expected, status), rows in groups.items():
        computed = {}
        for metric in METRICS:
            measures = [row["metrics"][metric] for row in rows]
            known = [bound["value"] for bound in measures if bound["value"] is not None]
            computed[metric] = {
                "mean": mean(known) if known else None,
                "n": len(known),
                "null_reasons": dict(
                    Counter(bound["reason"] for bound in measures if bound["reason"])
                ),
            }
        items.append(
            {
                "configuration": config,
                "split": split,
                "expected_outcome": expected,
                "status": status,
                "rows": len(rows),
                "metrics": computed,
            }
        )
    return items


def settings() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expert-queue", type=Path)
    parser.add_argument("--human-reviews", type=Path)
    parser.add_argument("--judge-url")
    parser.add_argument("--judge-model")
    parser.add_argument("--judge-revision")
    parser.add_argument("--embedding-url")
    parser.add_argument("--embedding-model")
    parser.add_argument("--embedding-revision")
    parser.add_argument("--calibration", type=Path)
    parser.add_argument(
        "--reuse-context-scores",
        action="store_true",
        help="Share successful scores for byte-identical ordered judge inputs in this run",
    )
    parser.add_argument("--timeout", type=float, default=90)
    parser.add_argument("--judge-max-tokens", type=int, default=1024)
    parser.add_argument("--strictness", type=int, default=3)
    parser.add_argument("--metrics", nargs="+", choices=METRICS, default=METRICS)
    parser.add_argument(
        "--limit", type=int, help="Only judge the first N rows in the exported order"
    )
    args = parser.parse_args()
    if bool(args.judge_url) != bool(args.judge_model):
        parser.error("--judge-url and --judge-model must be specified together")
    if args.judge_url and not args.calibration:
        parser.error(
            "Benchmark judging requires --calibration from calibrate_rag_judge.py"
        )
    if (
        bool(args.embedding_url) != bool(args.embedding_model)
        or args.embedding_url
        and not args.judge_url
    ):
        parser.error("embedding URL and model require an explicitly configured judge")
    if (
        args.timeout <= 0
        or args.judge_max_tokens <= 0
        or args.strictness <= 0
        or args.limit is not None
        and args.limit <= 0
    ):
        parser.error("timeouts, count limits and answer strictness must be positive")
    for endpoint in (args.judge_url, args.embedding_url):
        if endpoint is not None:
            try:
                loopback_url(endpoint)
            except ValueError as exc:
                parser.error(str(exc))
    return args


def verify_calibration(args: argparse.Namespace, rows: list[dict]) -> None:
    """Связать оценку с прошедшей калибровкой именно этой конфигурации."""
    calibration = json.loads(args.calibration.read_text(encoding="utf-8"))
    fields = (
        "judge_model",
        "judge_revision",
        "embedding_model",
        "embedding_revision",
        "strictness",
        "judge_max_tokens",
        "timeout",
    )
    if (
        calibration.get("passed") is not True
        or calibration.get("dataset") != "synthetic_judge_calibration"
        or calibration.get("ragas_version") != RAGAS_VERSION
        or any(calibration.get(field) != getattr(args, field) for field in fields)
    ):
        raise ValueError("Судья и параметры должны совпадать с пройденной калибровкой")
    for row in rows:
        runtime = (row.get("run_configuration") or {}).get("runtime") or {}
        generator_pins = {
            runtime.get("model_revision"),
            *runtime.get("weights", {}).values(),
        }
        if row.get(
            "model"
        ) == args.judge_model or args.judge_revision in generator_pins - {None}:
            raise ValueError(
                "Судья должен отличаться от генератора оцениваемых ответов"
            )


async def run(args: argparse.Namespace) -> int:
    rows = read_jsonl(args.input)
    validate_cases(rows)
    if args.judge_url:
        verify_calibration(args, rows)
    if args.expert_queue:
        args.expert_queue.parent.mkdir(parents=True, exist_ok=True)
        with args.expert_queue.open("w", encoding="utf-8") as file:
            for row in rows:
                file.write(json.dumps(expert_row(row), ensure_ascii=False) + "\n")

    async with AsyncExitStack() as stack:
        scorers = {}
        setup_error = None
        if args.judge_url:
            try:
                scorers = await make_scorers(stack, args)
            except Exception as exc:  # noqa: BLE001 - preserve available offline outputs
                setup_error = f"judge_setup_error:{type(exc).__name__}"
        measured = await judge_rows(
            rows[: args.limit],
            scorers,
            set(args.metrics),
            args.timeout,
            setup_error,
            reuse_context_scores=args.reuse_context_scores,
        )

    human = (
        human_scores(rows, read_jsonl(args.human_reviews)) if args.human_reviews else []
    )
    with args.input.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    report = {
        "input_sha256": digest,
        "input_rows": len(rows),
        "rows_selected_for_judging": len(measured),
        "ragas": {
            "version": RAGAS_VERSION,
            "judge_model": args.judge_model,
            "judge_revision": args.judge_revision,
            "judge_temperature": 0.0 if args.judge_model else None,
            "judge_max_tokens": args.judge_max_tokens if args.judge_model else None,
            "embedding_model": args.embedding_model,
            "embedding_revision": args.embedding_revision,
            "answer_relevancy_strictness": args.strictness,
            "metrics_requested": args.metrics,
            "metric_timeout_seconds": args.timeout,
            "setup_error": setup_error,
            "reuse_context_scores": args.reuse_context_scores,
            "computed_values": sum(
                metric["value"] is not None
                for row in measured
                for metric in row["metrics"].values()
            ),
        },
        "summary": summaries(measured),
        "questions": measured,
        "human_reviews_scored": human,
        "human_review_summary": human_summaries(human),
        "proposed_end_to_end": end_to_end_rows(rows, human),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return int(setup_error is not None)


if __name__ == "__main__":
    raise SystemExit(asyncio.run(run(settings())))
