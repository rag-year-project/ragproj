"""Координация рабочего RAG и детерминированная проверка формы и цитат."""

from __future__ import annotations

import json
import re
import unicodedata
from copy import deepcopy
from dataclasses import dataclass, replace
from functools import lru_cache
from hashlib import sha256
from secrets import token_hex
from time import perf_counter
from typing import TYPE_CHECKING, Literal, Protocol

from yearproj.context.context_builder import (
    ContextBuilder,
    ContextResult,
    ContextSource,
    EvidenceFragment,
    render_context,
)
from yearproj.generation.rag_extract import CitedExtractGenerator
from yearproj.generation.rag_generation import GeneratorError, ScopedGenerator
from yearproj.generation.rag_prompt import (
    FRAGMENT_PROMPTS,
    REASONS,
    PromptVersion,
    messages,
)
from yearproj.generation.rag_recovery import rejection_reason
from yearproj.retrieval.rag_retrieval import RetrievalRun, source_matches_model
from yearproj.retrieval.retrieval_context import model_key
from yearproj.retrieval.staged_retrieval import Query

if TYPE_CHECKING:
    from yearproj.generation.rag_generation import Generator

Status = Literal["answered", "partial", "needs_clarification", "insufficient_evidence"]
STATUSES = ("answered", "partial", "needs_clarification", "insufficient_evidence")
_CLAIM_FIELDS = {"text", "citations"}
_SOURCE_FIELDS = {"id", "quote"}
_FIELDS = {"status", "claims", "clarification", "reason"}
_MINIMAL_FIELDS = _FIELDS - {"clarification"}
_CLARIFICATION_QUESTIONS = {
    "model_unknown": (
        "Какой точный номер модели указан на устройстве?",
        "What exact model number is shown on the device?",
    ),
    "insufficient_support": (
        "Можете уточнить условия, к которым относится вопрос?",
        "Can you clarify the conditions your question refers to?",
    ),
    "conflicting_sources": (
        "Можете уточнить модель и версию устройства?",
        "Can you confirm the model and version of the device?",
    ),
    "visual_required": (
        "Можете показать нужный фрагмент или описать видимые обозначения?",
        "Can you show the relevant detail or describe the visible markings?",
    ),
}
_SOURCE_LABEL = re.compile(
    r"https?://|www\.|\bMAN-\d+\b|\b(?:page|стр(?:аница|анице)?\.?|p\.)\s*\d+",
    re.IGNORECASE,
)
_NUMBER = re.compile(r"(?<![\w.,])[-+−]?\d+(?:[.,]\d+)?(?!\w|[.,]\d)")
_UNIT_FORMS = {
    "temperature_c": r"°\s*[cс]",
    "temperature_f": r"°\s*[fф]",
    "seconds": r"сек(?:унд[уыа]?)?|seconds?|sec",
    "minutes": r"мин(?:ут[уыа]?)?|minutes?|min",
    "hours": r"час(?:а|ов)?|hours?|hrs?",
    "ml": r"мл|ml",
    "litres": r"литр(?:ов|а)?|л|lit(?:re|er)s?",
    "volts": r"вольт(?:а|ов)?|в|volts?|v",
    "pressure": r"бар|bar",
}
_UNITS = [
    (name, re.compile(rf"\s*(?:{forms})(?!\w)", re.IGNORECASE))
    for name, forms in _UNIT_FORMS.items()
]
_NULLABLE = {"type": ["string", "null"]}


def _object(properties: dict) -> dict:
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


RESPONSE_SCHEMA = _object(
    {
        "status": {"type": "string", "enum": list(STATUSES)},
        "claims": {
            "type": "array",
            "maxItems": 6,
            "items": _object(
                {
                    "text": {"type": "string", "minLength": 3, "maxLength": 220},
                    "citations": {
                        "type": "array",
                        "minItems": 1,
                        "maxItems": 3,
                        "items": _object(
                            {
                                "id": {
                                    "type": "string",
                                    "minLength": 4,
                                    "maxLength": 40,
                                },
                                "quote": {
                                    "type": "string",
                                    "minLength": 6,
                                    "maxLength": 160,
                                },
                            }
                        ),
                    },
                }
            ),
        },
        "clarification": _NULLABLE,
        "reason": {"enum": [*REASONS, None]},
    }
)


def fragment_schema(*, id_only: bool, minimal: bool = False) -> dict:
    """Сохранить прежнюю форму или оставить модели только факты, ссылки и причину."""
    if minimal and not id_only:
        raise ValueError("Минимальная схема требует цитат по идентификатору")
    schema = deepcopy(RESPONSE_SCHEMA)
    properties = schema["properties"]
    claims = properties["claims"]["items"]["properties"]
    if minimal:
        del properties["clarification"]
        claims["citations"]["items"] = {
            "type": "string",
            "minLength": 2,
            "maxLength": 40,
        }
        return _object(properties)
    fields = claims["citations"]["items"]["properties"]
    fields["id"]["minLength"] = 2
    if id_only:
        del fields["quote"]
    else:
        fields["quote"]["minLength"] = 1
    claims["citations"]["items"] = _object(fields)
    return schema


class InvalidResponse(ValueError):
    """Нарушение схемы, чисел или локальной атрибуции."""


class PromptBudgetError(ValueError):
    """Промпт и резерв не помещаются в заданное окно."""


class Retriever(Protocol):
    """Рабочий поиск принимает вопрос, контекст пользователя и глубину выдачи."""

    method: str

    def search(self, query: Query, top_k: int = 10) -> RetrievalRun: ...


@dataclass(frozen=True)
class Citation:
    """Цитата привязана к исходному фрагменту, а не всему объединённому тексту."""

    id: str
    quote: str
    source: ContextSource


@dataclass(frozen=True)
class FragmentCitation(Citation):
    source_span: tuple[int, int]
    page_span: tuple[int, int] | None


@dataclass(frozen=True)
class Claim:
    text: str
    citations: tuple[Citation, ...]


@dataclass(frozen=True)
class RAGResponse:
    status: Status
    answer: str
    claims: tuple[Claim, ...]
    conditional: bool
    models_in_evidence: tuple[str, ...]
    clarification: str | None
    reason: str | None
    visual_check_required: bool


@dataclass(frozen=True)
class RecoveryReport:
    """Результат независимой проверки исходных выдержек."""

    retained_claims: int
    rejections: tuple[str, ...]
    fallback_attempted: bool


@dataclass(frozen=True)
class RAGTrace:
    """Рабочий результат, происхождение контекста и независимые замеры."""

    response: RAGResponse
    retrieval: RetrievalRun
    context: ContextResult
    model_id: str
    prompt_version: PromptVersion
    attempts: tuple[str, ...]
    timings_ms: dict[str, float]
    prompt_tokens: int | None
    completion_tokens: int | None
    budget_unit: Literal["tokens", "utf8_bytes_estimate"]
    shown_contexts: tuple[str, ...] | None
    finish_reasons: tuple[str | None, ...] = ()
    validation_errors: tuple[str | None, ...] = ()
    answer_mode: Literal["generative", "partial_recovery", "extractive"] = "generative"
    recovery: RecoveryReport | None = None


class GenerationRunError(RuntimeError):
    """Сохранить наблюдения неуспешного запроса для офлайн-анализа."""

    def __init__(
        self,
        cause: Exception,
        retrieval: RetrievalRun,
        context: ContextResult,
        attempts: tuple[str, ...],
        timings_ms: dict[str, float],
        prompt_tokens: int | None = None,
        completion_tokens: int | None = None,
        *,
        finish_reasons: tuple[str | None, ...] = (),
        validation_errors: tuple[str | None, ...] = (),
        budget_unit: Literal["tokens", "utf8_bytes_estimate"] = "utf8_bytes_estimate",
    ) -> None:
        super().__init__(str(cause))
        self.cause = cause
        self.retrieval = retrieval
        self.context = context
        self.attempts = attempts
        self.timings_ms = timings_ms
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.finish_reasons = finish_reasons
        self.validation_errors = validation_errors
        self.budget_unit = budget_unit
        self.recovery: RecoveryReport | None = None


def _unique_object(items) -> dict:
    values = dict(items)
    if len(values) != len(items):
        raise InvalidResponse("Повтор ключа JSON")
    return values


def _normalize(value: str) -> str:
    return " ".join(
        unicodedata.normalize("NFKC", value).replace("\u00ad", "").split()
    ).casefold()


def _number_values(value: str) -> set[str]:
    return {_number_key(item) for item in _NUMBER.findall(value)}


def _number_key(text: str) -> str:
    return text.replace(",", ".").replace("−", "-").lstrip("+")


def _number_units(value: str) -> set[tuple[str, str]]:
    return {
        (_number_key(number[0]), name)
        for number in _NUMBER.finditer(value)
        for name, pattern in _UNITS
        if pattern.match(value, number.end())
    }


def _claim_text(value: object) -> str:
    if (
        not isinstance(value, str)
        or not value.strip()
        or len(value) > 2000
        or _SOURCE_LABEL.search(value)
    ):
        raise InvalidResponse("Некорректный текст утверждения или неразрешённая ссылка")
    return value.strip()


def _claims(
    items: list,
    available: dict[str, ContextSource],
    *,
    fragments: dict[str, EvidenceFragment] | None = None,
    id_only: bool = False,
    direct_ids: bool = False,
) -> tuple[Claim, ...]:
    claims = []
    link_fields = {"id"} if id_only else _SOURCE_FIELDS
    for item in items:
        if not isinstance(item, dict) or item.keys() != _CLAIM_FIELDS:
            raise InvalidResponse("Утверждение должно иметь text и citations")
        text = _claim_text(item["text"])
        links = item["citations"]
        if not isinstance(links, list) or not 1 <= len(links) <= 3:
            raise InvalidResponse("У утверждения должно быть от одной до трёх цитат")
        citations = []
        seen = set()
        for link in links:
            if direct_ids and isinstance(link, str):
                identifier = link
            elif direct_ids or (
                not isinstance(link, dict)
                or link.keys() != link_fields
                or not isinstance(link["id"], str)
            ):
                raise InvalidResponse("Неверная структура цитаты")
            else:
                identifier = link["id"]
            if identifier in seen:
                raise InvalidResponse("Цитата вне текущего контекста или повтор цитаты")
            if fragments is not None:
                fragment = fragments.get(identifier)
                if fragment is None:
                    raise InvalidResponse("Фрагмент вне текущего контекста")
                if not id_only and link["quote"] != fragment.text:
                    raise InvalidResponse(
                        "Цитата должна дословно совпадать с фрагментом"
                    )
                citations.append(
                    FragmentCitation(
                        identifier,
                        fragment.text,
                        fragment.source,
                        (fragment.start, fragment.end),
                        fragment.page_span,
                    )
                )
            else:
                source = available.get(identifier)
                if source is None:
                    raise InvalidResponse("Цитата вне текущего контекста")
                quote = link["quote"]
                if not isinstance(quote, str) or not 6 <= len(_normalize(quote)) <= 600:
                    raise InvalidResponse("У цитаты должен быть короткий точный текст")
                if _normalize(quote) not in _normalize(source.source_text):
                    raise InvalidResponse(
                        "Цитата выходит за текст указанного источника"
                    )
                citations.append(Citation(identifier, quote, source))
            seen.add(identifier)
        cited_text = " ".join(c.quote for c in citations)
        if not _number_values(text) <= _number_values(cited_text):
            raise InvalidResponse(
                "В утверждении есть число, отсутствующее в его цитатах"
            )
        if not _number_units(text) <= _number_units(cited_text):
            raise InvalidResponse(
                "В утверждении единицы измерения расходятся с его цитатами"
            )
        if len({c.source.hit.doc_id for c in citations}) > 1:
            raise InvalidResponse(
                "Сформулируйте инструкции из разных руководств отдельными утверждениями"
            )
        claims.append(Claim(text, tuple(citations)))
    return tuple(claims)


def _render_answer(response: RAGResponse, query: Query) -> str:
    russian = bool(re.search(r"[А-Яа-яЁё]", query.text))
    lines = []
    if response.conditional:
        lines.append(
            "Применимость к вашему устройству требует сверки."
            if russian
            else "Applicability to your device needs verification."
        )
    for claim in response.claims:
        labels = "; ".join(
            dict.fromkeys(
                f"{c.source.hit.doc_id}, {'стр.' if russian else 'p.'} {c.source.hit.page_num}"
                for c in claim.citations
            )
        )
        lines.append(f"{claim.text} [{labels}]")
    if response.clarification:
        lines.append(response.clarification)
    elif response.status == "partial":
        lines.append(
            "Остальные части вопроса требуют дополнительных доказательств."
            if russian
            else "The remaining parts require additional evidence."
        )
    if not lines:
        lines.append(
            "В доступных доказательствах недостаточно сведений для ответа."
            if russian
            else "The available evidence is insufficient to answer."
        )
    return "\n".join(lines)


def validate_response(
    raw: str, context: ContextResult, *, prompt_version: PromptVersion = "grounded-v1"
) -> RAGResponse:
    """Проверить форму, числа и физическую атрибуцию. Смысл проверяет эксперт."""
    if not isinstance(raw, str) or len(raw) > 32_768:
        raise InvalidResponse("Некорректный размер ответа")
    try:
        data = json.loads(raw, object_pairs_hook=_unique_object)
    except json.JSONDecodeError as exc:
        raise InvalidResponse("Ожидается один JSON-объект без внешнего текста") from exc
    minimal = prompt_version == "fragments-minimal-v2"
    if (
        not isinstance(data, dict)
        or data.keys() != (_MINIMAL_FIELDS if minimal else _FIELDS)
        or data["status"] not in STATUSES
    ):
        raise InvalidResponse("Неверная схема ответа")
    status, items, reason = (data[k] for k in ("status", "claims", "reason"))
    question = data.get("clarification")
    if not isinstance(items, list) or len(items) > 6:
        raise InvalidResponse("claims должен быть списком до шести элементов")
    if reason is not None and reason not in REASONS:
        raise InvalidResponse("Неизвестная причина")
    if minimal and status == "needs_clarification":
        if reason not in _CLARIFICATION_QUESTIONS:
            raise InvalidResponse("Причина не задаёт уточняющий вопрос")
        russian = bool(re.search(r"[А-Яа-яЁё]", context.question.text))
        question = _CLARIFICATION_QUESTIONS[reason][0 if russian else 1]
    if question is not None and (
        not _claim_text(question).endswith("?")
        or len(question) > 350
        or not _number_values(question) <= _number_values(context.question.text)
    ):
        raise InvalidResponse(
            "Уточнение должно быть коротким вопросом без новых технических чисел"
        )
    if status == "answered" and (
        not items or question is not None or reason is not None
    ):
        raise InvalidResponse("Полный ответ требует утверждений и исключает уточнение")
    if status == "partial" and (not items or reason is None):
        raise InvalidResponse("Частичный ответ требует утверждения и причины")
    if status == "needs_clarification" and (
        items or question is None or reason is None
    ):
        raise InvalidResponse(
            "Уточнение требует вопроса, причины и пустого списка утверждений"
        )
    if status == "insufficient_evidence" and (
        items or question is not None or reason is None
    ):
        raise InvalidResponse(
            "Недостаточность требует причину и отсутствие утверждений"
        )
    claims = _claims(
        items,
        context.citations(),
        fragments=context.fragment_citations()
        if prompt_version in FRAGMENT_PROMPTS
        else None,
        id_only=prompt_version in {"fragments-id-v1", "fragments-minimal-v2"},
        direct_ids=minimal,
    )
    question_text = _normalize(context.question.text).rstrip("?.! ")
    if any(_normalize(claim.text).rstrip("?.! ") == question_text for claim in claims):
        raise InvalidResponse("Утверждение повторяет вопрос и не содержит ответа")
    source_models = tuple(
        dict.fromkeys(
            c.source.model
            for claim in claims
            for c in claim.citations
            if c.source.model
        )
    )
    documents = {c.source.hit.doc_id for claim in claims for c in claim.citations}
    user_model = model_key(context.question.model)
    if user_model and any(
        not source_matches_model(context.question.model, c.source.model)
        for claim in claims
        for c in claim.citations
    ):
        raise InvalidResponse(
            "Источник не подтверждает явно указанную модель устройства"
        )
    if len(documents) > 1 and not user_model:
        raise InvalidResponse(
            "Утверждения из разных инструкций требуют подтверждённой общей модели"
        )
    conditional = bool(claims) and "needs_model_confirmation" in context.limits
    result = RAGResponse(
        status,
        "",
        claims,
        conditional,
        source_models,
        question,
        reason,
        "visual_check_required" in context.limits,
    )
    return RAGResponse(
        result.status,
        _render_answer(result, context.question),
        result.claims,
        result.conditional,
        result.models_in_evidence,
        result.clarification,
        result.reason,
        result.visual_check_required,
    )


def _refusal(context: ContextResult) -> RAGResponse:
    return validate_response(
        '{"status":"insufficient_evidence","claims":[],"reason":"insufficient_support","clarification":null}',
        context,
    )


def _sum_known(first: int | None, second: int | None) -> int | None:
    return first + second if first is not None and second is not None else None


@dataclass
class RAGPipeline:
    """Связать неизменённый retrieval, Context Builder, генератор и валидацию."""

    retriever: Retriever
    builder: ContextBuilder
    generator: Generator
    prompt_version: PromptVersion = "grounded-v1"
    citation_format: Literal["expanded", "compact"] = "compact"
    strategy: Literal["C1", "C2", "C3", "C4"] = "C1"
    context_window: int = 4096
    max_output_tokens: int = 512
    top_k: int = 10
    repair_enabled: bool = True
    allow_recovery: bool = False
    extractive_fallback: CitedExtractGenerator | None = None
    propagate_backend_errors: bool = False

    @property
    def evidence_format(self) -> Literal["expanded", "compact", "fragments"]:
        return (
            "fragments"
            if self.prompt_version in FRAGMENT_PROMPTS
            else self.citation_format
        )

    def _check_recovered(
        self, claim: Claim, context: ContextResult, model_status: str
    ) -> str | None:
        if len(claim.citations) != 1:
            return "для дословного восстановления нужен один проверяемый источник"
        citation = claim.citations[0]
        return rejection_reason(
            context.question,
            model_status=model_status,
            claim_text=claim.text,
            quote=citation.quote,
            source=citation.source,
            page_text=self.builder.source.evidence_text(*citation.source.hit.key),
        )

    def _recover_claims(
        self, error: GenerationRunError, rejections: list[str]
    ) -> RAGResponse | None:
        """Восстановить только независимо проверенные предложения из одного ответа."""
        for raw in error.attempts:
            try:
                payload = json.loads(raw, object_pairs_hook=_unique_object)
            except (InvalidResponse, json.JSONDecodeError):
                continue
            if (
                not isinstance(payload, dict)
                or payload.get("status") not in ("answered", "partial")
                or payload.get("reason") in ("conflicting_sources", "outside_corpus")
                or not isinstance(payload.get("claims"), list)
                or not 1 <= len(payload["claims"]) <= 6
            ):
                continue
            candidate = {
                "status": "partial",
                "claims": [],
                "reason": "insufficient_support",
            }
            if self.prompt_version != "fragments-minimal-v2":
                candidate["clarification"] = None
            for index, item in enumerate(payload["claims"], 1):
                try:
                    checked = validate_response(
                        json.dumps({**candidate, "claims": [item]}),
                        error.context,
                        prompt_version=self.prompt_version,
                    )
                    reason = self._check_recovered(
                        checked.claims[0], error.context, error.retrieval.model_status
                    )
                except InvalidResponse as exc:
                    reason = str(exc)
                if reason is None:
                    candidate["claims"].append(item)
                else:
                    rejections.append(f"Утверждение {index} · {reason}")
            if candidate["claims"]:
                try:
                    return validate_response(
                        json.dumps(candidate),
                        error.context,
                        prompt_version=self.prompt_version,
                    )
                except InvalidResponse as exc:
                    rejections.append(str(exc))
        return None

    def _extraction(
        self, prior: RAGTrace | GenerationRunError, rejections: list[str]
    ) -> RAGTrace | None:
        """Один ограниченный выбор выдержки из уже отобранных источников."""
        backend = self.extractive_fallback
        context = prior.context
        if (
            backend is None
            or prior.retrieval.model_status != "confirmed"
            or "visual_check_required" in context.limits
        ):
            return None
        start = perf_counter()
        rendered = render_context(
            context.evidence,
            citation_format="compact",
            reference_scope=context.reference_scope,
        )
        system, user = messages(context.question, rendered, "grounded-v1")
        max_tokens = min(self.max_output_tokens, 32)
        result = generated = None
        validation_ms = 0.0
        try:
            cost = backend.count_messages(system, user)
            if cost is None or cost + max_tokens > self.context_window:
                rejections.append("не подтверждён входной бюджет дословного извлечения")
                return None
            generated = backend.generate(system, user, max_tokens=max_tokens)
        except (GeneratorError, TimeoutError) as exc:
            if self.propagate_backend_errors:
                raise
            reason = f"Дословное извлечение · {exc}"
            generated = exc.partial if isinstance(exc, GeneratorError) else None
        else:
            validation_started = perf_counter()
            try:
                result = validate_response(generated.text, context)
                reason = (
                    self._check_recovered(
                        result.claims[0], context, prior.retrieval.model_status
                    )
                    if len(result.claims) == 1 and result.status == "partial"
                    else "дословное извлечение не выбрало одну подтверждаемую выдержку"
                )
            except InvalidResponse as exc:
                reason = str(exc)
            validation_ms = (perf_counter() - validation_started) * 1000

        elapsed = (perf_counter() - start) * 1000
        timings = dict(prior.timings_ms)
        timings["generation"] += elapsed - validation_ms
        timings["validation"] += validation_ms
        timings["total"] += elapsed
        attempts = prior.attempts
        finish_reasons = prior.finish_reasons
        validation_errors = (*prior.validation_errors, reason)
        prompt_tokens, completion_tokens = prior.prompt_tokens, prior.completion_tokens
        if generated is not None:
            attempts += (generated.raw_text or generated.text,)
            finish_reasons += (generated.finish_reason,)
            prompt_tokens = _sum_known(prompt_tokens, generated.input_tokens)
            completion_tokens = _sum_known(completion_tokens, generated.output_tokens)
        if reason is not None:
            rejections.append(reason)
            report = RecoveryReport(0, tuple(rejections), fallback_attempted=True)
            if isinstance(prior, GenerationRunError):
                prior.attempts = attempts
                prior.finish_reasons = finish_reasons
                prior.validation_errors = validation_errors
                prior.timings_ms = timings
                prior.prompt_tokens = prompt_tokens
                prior.completion_tokens = completion_tokens
                prior.recovery = report
                return None
            return replace(
                prior,
                attempts=attempts,
                finish_reasons=finish_reasons,
                validation_errors=validation_errors,
                timings_ms=timings,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                recovery=report,
            )

        assert result is not None and generated is not None
        return RAGTrace(
            result,
            prior.retrieval,
            context,
            backend.model_id,
            self.prompt_version,
            attempts,
            timings,
            prompt_tokens,
            completion_tokens,
            "tokens",
            generated.shown_contexts,
            finish_reasons,
            validation_errors,
            answer_mode="extractive",
            recovery=RecoveryReport(1, tuple(rejections), fallback_attempted=True),
        )

    def answer(self, query: Query) -> RAGTrace:
        try:
            trace = self._answer(query)
        except GenerationRunError as error:
            if not self.allow_recovery:
                raise
            # В сервисе восстанавливаем ошибки формата и обрезанный вывод.
            # Сбой связи нельзя скрывать ответом из предыдущей попытки.
            if self.propagate_backend_errors and (
                isinstance(error.cause, TimeoutError)
                or (
                    isinstance(error.cause, GeneratorError)
                    and error.cause.kind not in {"truncated", "invalid_response"}
                )
            ):
                raise
            rejections = [str(error.cause)]
            started = perf_counter()
            recovered = self._recover_claims(error, rejections)
            if recovered is not None:
                timings = dict(error.timings_ms)
                elapsed = (perf_counter() - started) * 1000
                timings["validation"] += elapsed
                timings["total"] += elapsed
                return RAGTrace(
                    recovered,
                    error.retrieval,
                    error.context,
                    self.generator.model_id,
                    self.prompt_version,
                    error.attempts,
                    timings,
                    error.prompt_tokens,
                    error.completion_tokens,
                    error.budget_unit,
                    None,
                    error.finish_reasons,
                    error.validation_errors,
                    answer_mode="partial_recovery",
                    recovery=RecoveryReport(
                        len(recovered.claims), tuple(rejections), False
                    ),
                )
            fallback = self._extraction(error, rejections)
            if fallback is not None:
                return fallback
            if error.recovery is None:
                error.recovery = RecoveryReport(
                    0, tuple(rejections), fallback_attempted=False
                )
            raise
        if not self.allow_recovery:
            return trace
        if isinstance(self.generator, CitedExtractGenerator):
            rejections = tuple(
                reason
                for claim in trace.response.claims
                if (
                    reason := self._check_recovered(
                        claim, trace.context, trace.retrieval.model_status
                    )
                )
                is not None
            )
            result = _refusal(trace.context) if rejections else trace.response
            return replace(
                trace,
                response=result,
                answer_mode="extractive",
                recovery=RecoveryReport(len(result.claims), rejections, False),
            )
        if (
            trace.response.status == "insufficient_evidence"
            and trace.response.reason == "insufficient_support"
            and trace.context.evidence
        ):
            rejections = []
            fallback = self._extraction(trace, rejections)
            if fallback is not None:
                return fallback
            if rejections:
                return replace(
                    trace,
                    recovery=RecoveryReport(
                        0, tuple(rejections), fallback_attempted=False
                    ),
                )
        return trace

    def _answer(self, query: Query) -> RAGTrace:
        started = perf_counter()
        retrieval = self.retriever.search(query, top_k=self.top_k)
        ranked_at = perf_counter()
        clarification = retrieval.clarification

        def prompt(
            evidence: str,
            repair: bool = False,
            *,
            version: PromptVersion = self.prompt_version,
        ) -> tuple[str, str]:
            return messages(
                query,
                evidence,
                version,
                routing_clarification=clarification,
                repair=repair,
            )

        limit = self.context_window - self.max_output_tokens
        if limit < 1 or self.max_output_tokens < 1:
            raise PromptBudgetError(
                "Окно должно включать положительный резерв на генерацию"
            )
        base_messages = prompt("")
        exact = self.generator.count_messages(*base_messages) is not None

        @lru_cache(maxsize=256)
        def count(
            evidence: str,
            repair: bool = False,
            *,
            version: PromptVersion = self.prompt_version,
        ) -> int:
            system, user = prompt(evidence, repair, version=version)
            if exact:
                total = self.generator.count_messages(system, user)
                if total is None:
                    raise PromptBudgetError("Провайдер перестал считать токены")
                return total
            return len(system.encode("utf-8")) + len(user.encode("utf-8")) + 64

        def budget_count(evidence: str) -> int:
            # Match excerpts across fragment variants and reserve the repair template.
            versions = (
                FRAGMENT_PROMPTS
                if self.evidence_format == "fragments"
                else (self.prompt_version,)
            )
            return max(
                count(evidence, repair, version=version)
                for version in versions
                for repair in repair_attempts
            )

        repair_attempts = (False, True) if self.repair_enabled else (False,)
        if budget_count("") > limit:
            raise PromptBudgetError("Промпт и пользовательский вопрос превышают окно")
        # Keep IDs stable across response schemas for the same evidence-selection
        # configuration. Page Oracle and the working pipeline have distinct scopes.
        scope_inputs = (
            query,
            retrieval.hits,
            self.retriever.method,
            self.strategy,
            self.context_window,
            self.max_output_tokens,
            self.repair_enabled,
        )
        scope = (
            sha256(repr(scope_inputs).encode("utf-8")).hexdigest()[:8]
            if self.evidence_format == "fragments"
            else token_hex(6)
        )
        context = self.builder.build(
            query,
            retrieval.hits,
            token_budget=limit,
            tokenizer=budget_count,
            method=self.retriever.method,
            clarification=clarification or None,
            citation_format=self.evidence_format,
            strategy=self.strategy,
            reference_scope=scope,
        )
        context_at = perf_counter()
        generation_ms = validation_ms = 0.0
        inputs, outputs = [], []
        attempts = []
        finish_reasons = []
        validation_errors = []
        shown_contexts = None

        def timings() -> dict[str, float]:
            return {
                "retrieval": (ranked_at - started) * 1000,
                "context": (context_at - ranked_at) * 1000,
                "generation": generation_ms,
                "validation": validation_ms,
                "total": (perf_counter() - started) * 1000,
            }

        if not context.evidence:
            result = _refusal(context)
        else:
            citation_ids = tuple(
                context.fragment_citations()
                if self.evidence_format == "fragments"
                else context.citations()
            )
            for repair in repair_attempts:
                if count(context.text, repair) > limit:
                    raise GenerationRunError(
                        PromptBudgetError("Исправляющий промпт не помещается в окно"),
                        retrieval,
                        context,
                        tuple(attempts),
                        timings(),
                        sum(inputs) if inputs and None not in inputs else None,
                        sum(outputs) if outputs and None not in outputs else None,
                        finish_reasons=tuple(finish_reasons),
                        validation_errors=tuple(validation_errors),
                        budget_unit="tokens" if exact else "utf8_bytes_estimate",
                    )
                begin = perf_counter()
                try:
                    prepared = prompt(context.text, repair)
                    if isinstance(self.generator, ScopedGenerator):
                        generated = self.generator.generate_scoped(
                            *prepared,
                            max_tokens=self.max_output_tokens,
                            citation_ids=citation_ids,
                        )
                    else:
                        generated = self.generator.generate(
                            *prepared,
                            max_tokens=self.max_output_tokens,
                        )
                except (GeneratorError, TimeoutError) as exc:
                    generation_ms += (perf_counter() - begin) * 1000
                    partial = exc.partial if isinstance(exc, GeneratorError) else None
                    finish_reasons.append(partial.finish_reason if partial else None)
                    validation_errors.append(None)
                    if partial is not None:
                        attempts.append(
                            partial.raw_text
                            if partial.raw_text is not None
                            else partial.text
                        )
                        inputs.append(partial.input_tokens)
                        outputs.append(partial.output_tokens)
                    raise GenerationRunError(
                        exc,
                        retrieval,
                        context,
                        tuple(attempts),
                        timings(),
                        sum(inputs) if inputs and None not in inputs else None,
                        sum(outputs) if outputs and None not in outputs else None,
                        finish_reasons=tuple(finish_reasons),
                        validation_errors=tuple(validation_errors),
                        budget_unit="tokens" if exact else "utf8_bytes_estimate",
                    ) from exc
                generation_ms += (perf_counter() - begin) * 1000
                finish_reasons.append(generated.finish_reason)
                attempts.append(
                    generated.raw_text
                    if generated.raw_text is not None
                    else generated.text
                )
                inputs.append(generated.input_tokens)
                outputs.append(generated.output_tokens)
                begin = perf_counter()
                try:
                    result = validate_response(
                        generated.text, context, prompt_version=self.prompt_version
                    )
                except InvalidResponse as exc:
                    validation_ms += (perf_counter() - begin) * 1000
                    validation_errors.append(str(exc))
                    if repair == repair_attempts[-1]:
                        raise GenerationRunError(
                            exc,
                            retrieval,
                            context,
                            tuple(attempts),
                            timings(),
                            sum(inputs) if inputs and None not in inputs else None,
                            sum(outputs) if outputs and None not in outputs else None,
                            finish_reasons=tuple(finish_reasons),
                            validation_errors=tuple(validation_errors),
                            budget_unit="tokens" if exact else "utf8_bytes_estimate",
                        ) from exc
                else:
                    validation_ms += (perf_counter() - begin) * 1000
                    validation_errors.append(None)
                    shown_contexts = generated.shown_contexts
                    break
        return RAGTrace(
            result,
            retrieval,
            context,
            self.generator.model_id,
            self.prompt_version,
            tuple(attempts),
            timings(),
            sum(inputs) if inputs and None not in inputs else None,
            sum(outputs) if outputs and None not in outputs else None,
            "tokens" if exact else "utf8_bytes_estimate",
            shown_contexts,
            tuple(finish_reasons),
            tuple(validation_errors),
        )
