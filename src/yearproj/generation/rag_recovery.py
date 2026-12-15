"""Консервативная проверка дословных выдержек для частичного ответа."""

import re
import unicodedata

from yearproj.context.context_builder import ContextSource
from yearproj.retrieval.lexical_retrieval import tokenize
from yearproj.retrieval.rag_retrieval import source_matches_model
from yearproj.retrieval.staged_retrieval import Query

_BOUNDARY = re.compile(r"(?<=[.!?])\s+|\n\s*\n")
_STOP_WORDS = {
    "если",
    "еслибы",
    "нужно",
    "нужен",
    "можно",
    "может",
    "можете",
    "это",
    "этого",
    "пожалуйста",
    "подскажите",
    "расскажите",
    "помогите",
    "какой",
    "какая",
    "какие",
    "этот",
    "данного",
    "прибор",
    "прибора",
    "устройство",
    "устройства",
    "модель",
    "модели",
    "функция",
    "функцию",
    "функции",
    "what",
    "can",
    "could",
    "would",
    "please",
    "this",
    "device",
    "model",
    "does",
    "function",
    "should",
}
_ALIASES = (
    (("блок", "узел", "group", "unit"), "component"),
    (("съем", "снима", "выним", "извле", "выдви", "снять", "remov"), "remove"),
    (("отклю", "выклю", "disab"), "disable"),
)
_DEPENDENT = re.compile(
    r"^(?:для этого|после этого|затем|далее|теперь|в этом случае|после чего|"
    r"нажмите|удерживайте|потяните|выньте|убедитесь|подключите|отсоедините|"
    r"then|next|after that|to do so|press|hold|remove|pull|ensure)\b",
    re.IGNORECASE,
)
_WARNING = re.compile(
    r"\b(?:опасно|опасност\w*|внимание|нельзя|запрещ\w*|"
    r"предупрежден\w*|do not|must not|danger|warning|caution)\b",
    re.IGNORECASE,
)
_HAZARD = re.compile(
    r"\b(?:электропровод\w*|напряжен\w*|газов\w*|газ|давлен\w*|"
    r"разборк\w*|сервисн\w*|ожог\w*|электроудар\w*|mains|voltage|gas|"
    r"pressure|disassembl\w*|electric shock)\b",
    re.IGNORECASE,
)
_VISUAL = re.compile(
    r"\b(?:рисунк\w*|иллюстрац\w*|фотографи\w*|diagram|figure)\b", re.IGNORECASE
)
_CLAIM_BOUNDARY = re.compile(r"^[^\W\d_].*\.$", re.DOTALL)
_AUTOHEAT = re.compile(r"\bавтоматическ\w*\s+подогрев\w*", re.IGNORECASE)


def _space(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", value).replace("\u00ad", "").split())


def _anchors(value: str) -> set[str]:
    terms = set()
    for token in tokenize(_AUTOHEAT.sub("автоподогрев", value)):
        token = token.casefold()
        if len(token) >= 4 and token.isalpha() and token not in _STOP_WORDS:
            terms.add(
                next(
                    (key for forms, key in _ALIASES if token.startswith(forms)),
                    token[:5],
                )
            )
    return terms


def rejection_reason(
    query: Query,
    *,
    model_status: str,
    claim_text: str,
    quote: str,
    source: ContextSource,
    page_text: str,
) -> str | None:
    """Допустить только самостоятельное предложение из диапазона известной модели."""
    if model_status != "confirmed" or not source_matches_model(
        query.model, source.model
    ):
        return "применимость источника к точной модели не подтверждена"
    if (
        source.hit.start is None
        or _HAZARD.search(query.text)
        or _VISUAL.search(query.text)
    ):
        return "табличное, визуальное или потенциально опасное действие требует полной проверки"

    candidate = _space(claim_text)
    quote_text = _space(quote)
    if (
        not _CLAIM_BOUNDARY.fullmatch(candidate)
        or not candidate[0].isupper()
        or "..." in candidate
        or _DEPENDENT.search(candidate)
        or candidate not in quote_text
    ):
        return "утверждение не совпадает с самостоятельной исходной выдержкой"

    sentences = [_space(part) for part in _BOUNDARY.split(page_text)]
    if candidate not in sentences:
        return "не подтверждены физические границы полного предложения"

    attributes = _anchors(f"{query.brand} {query.category} {query.model}")
    candidate_terms = _anchors(candidate)
    requested = [_anchors(part) - attributes for part in re.split(r"[?;]", query.text)]
    matched = [
        terms for terms in requested if len(terms) >= 2 and terms <= candidate_terms
    ]
    if not matched:
        return "выдержка не совпадает с предметом и действием вопроса"

    # Warnings on the canonical page can veto a recovery but never supply new text.
    # Reject even exact, relevant facts when a warning about the same object is omitted.
    for warning in sentences:
        if (
            warning != candidate
            and _WARNING.search(warning)
            and any(len(terms & _anchors(warning)) >= 2 for terms in matched)
        ):
            return "в выдержке не сохранено связанное предупреждение производителя"
    return None
