"""Лексическое ранжирование мануалов и физических страниц без доступа к эталону."""

import math
import re
from collections import defaultdict
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from time import perf_counter_ns
from typing import TypeVar

from yearproj.corpus.corpus_loader import Page

from .lexical_retrieval import BM25Retriever, SearchResult, tokenize
from .retrieval_context import exact_model_pattern, model_key
from .retrieval_v3_data import Release
from .tfidf_retrieval import TfidfRetriever

Key = TypeVar("Key", bound=Hashable)
_CONFIRMED_MODELS = {"documented_scope", "matched_pdf_text"}
_LAYOUT = r"духов(?:ой|ого|ому|ым|ом)\s+шкаф\w*|духовк\w*"
_FEATURES = re.compile(r"[\w+]+", re.UNICODE)
_CATEGORY_FORMS = {"духовойшкаф": _LAYOUT, "кофемашина": r"кофемашин\w*"}


def category_key(category: str) -> str:
    """Сопоставить используемые в запросах варианты категории с паспортами."""
    tokens = model_key(category)
    if tokens in {"духовка", "духовойшкаф", "электрическийдуховойшкаф", "встраиваемыйдуховойшкаф"}:
        return "духовойшкаф"
    if tokens in {"кофемашина", "кофеварка", "espresso", "coffeemachine"}:
        return "кофемашина"
    return tokens


def _brand_pattern(brand: str) -> str:
    """Нормализовать распространённые написания De’Longhi и границы названия."""
    spelling = r"de[’'\s-]?longhi" if model_key(brand) == "delonghi" else re.escape(brand)
    return rf"(?<!\w)(?:{spelling})(?!\w)"


def _category_pattern(category: str) -> str:
    """Применить согласованные морфологические варианты категории."""
    spelling = _CATEGORY_FORMS.get(category_key(category), re.escape(category))
    return rf"(?<!\w)(?:{spelling})(?!\w)"


def content_query(text: str, brand: str, category: str) -> str:
    """Удалить маркеры вынесенного контекста, сохранив условия задачи."""
    if brand:
        text = re.sub(_brand_pattern(brand), "", text, flags=re.I)
    if category:
        text = re.sub(_category_pattern(category), "", text, flags=re.I)
    return " ".join(text.split())


def rrf(rankings: Iterable[tuple[Sequence[Key], float]], constant: int = 10) -> dict[Key, float]:
    """Сложить взвешенные обратные ранги, начиная с единицы."""
    scores: dict[Key, float] = {}
    for ranking, weight in rankings:
        for rank, key in enumerate(dict.fromkeys(ranking), start=1):
            scores[key] = scores.get(key, 0.0) + weight / (constant + rank)
    return scores


def _doc_order(doc_id: str) -> int:
    """Использовать числовой порядок MAN ID при равенстве оценок."""
    return int(doc_id.removeprefix("MAN-"))


def _phrase_tokens(text: str) -> tuple[str, ...]:
    """Токенизировать признаки, сохранив плюс в названиях программ."""
    return tuple(_FEATURES.findall(text.casefold().replace("ё", "е")))


def _contains(tokens: tuple[str, ...], phrase: tuple[str, ...]) -> bool:
    """Сопоставить полную последовательность токенов признака."""
    return bool(phrase) and any(
        tokens[i:i + len(phrase)] == phrase for i in range(len(tokens) - len(phrase) + 1)
    )


@dataclass(frozen=True)
class Query:
    """Операционный вход поиска с контекстом, доступным пользователю."""

    text: str
    brand: str = ""
    category: str = ""
    model: str = ""


def extract_query(text: str, release: Release) -> Query:
    """Извлечь однозначные буквальные маркеры из пользовательского ввода.

    Если найдено несколько разных брендов, категорий или моделей, поле
    остаётся пустым. Контрольные сценарии Q0/Q1 создают Query напрямую.
    """
    brands = {
        model_key(profile["brand"]): profile["brand"] for profile in release.profiles.values()
        if profile["brand"] and re.search(_brand_pattern(profile["brand"]), text, flags=re.I)
    }
    categories = {
        category_key(profile["category"]): profile["category"] for profile in release.profiles.values()
        if profile["category"] and re.search(_category_pattern(profile["category"]), text, flags=re.I)
    }
    literal = text.casefold()
    spans = {
        match.span() for key in release.model_keys
        if len(key) >= 5 and any(c.isalpha() for c in key) and any(c.isdigit() for c in key)
        for match in exact_model_pattern(key).finditer(literal)
    }
    # Код с полным суффиксом поглощает более короткий ключ в том же месте.
    models = {text[start:end] for start, end in spans if not any(
        other_start <= start and end <= other_end and (start, end) != (other_start, other_end)
        for other_start, other_end in spans
    )}
    brand = next(iter(brands.values())) if len(brands) == 1 else ""
    category = next(iter(categories.values())) if len(categories) == 1 else ""
    model = next(iter(models)) if len(models) == 1 else ""
    return Query(content_query(text, brand, category), brand, category, model)


@dataclass(frozen=True)
class SearchPlan:
    """Переключатели контролируемых абляций с общим глобальным IDF."""

    first: str = "combined"
    mode: str = "soft"
    depth: int = 5
    restrict_context: bool = True
    limit_eligible: bool = True
    matrix: str = ""
    expand: bool = False
    sections: bool = False
    split: bool = False
    legacy: bool = False


_DEFAULT_SEARCH_PLAN = SearchPlan()


@dataclass(frozen=True)
class ManualResult:
    """Документная оценка и явно отмеченные диагностические признаки."""

    doc_id: str
    score: float
    features: tuple[str, ...] = ()


@dataclass(frozen=True)
class DocumentSelection:
    """Документные ранги и последовательность областей внешнего поиска."""

    manuals: tuple[ManualResult, ...]
    scope: frozenset[str]
    shortlist: frozenset[str]
    primary_scope: frozenset[str]
    fallback_scopes: tuple[frozenset[str], ...]
    exact_candidates: tuple[str, ...]
    related_candidates: tuple[str, ...]
    model_status: str
    clarification: str
    fallback: bool
    scope_reason: str


@dataclass(frozen=True)
class StagedResult:
    """Полные ранги для трассировки, физические страницы и время этапов."""

    manuals: tuple[ManualResult, ...]
    pages: tuple[SearchResult, ...]
    scope: frozenset[str]
    shortlisted: frozenset[str]
    exact_candidates: tuple[str, ...]
    related_candidates: tuple[str, ...]
    model_status: str
    clarification: str
    fallback: bool
    stage1_ns: int
    stage2_ns: int
    expanded_terms: tuple[str, ...]
    effective_page_scope: frozenset[str] | None = None


class _Index:
    """Адаптер существующих ранкеров, отсекающий страницы без пересечения."""

    def __init__(self, pages: Sequence[Page], create: Callable, analyzer: Callable):
        """Построить индекс и запомнить токены для проверки нулевых оценок."""
        self.engine = create(pages) if pages else None
        self.analyzer = analyzer
        self.terms = {(p.doc_id, p.page_num): frozenset(analyzer(p.text)) for p in pages}

    def rank(self, text: str, scope: frozenset[str] | None = None,
             weights: Mapping[str, float] | None = None, *,
             legacy: bool = False) -> list[SearchResult]:
        """Получить все содержательные совпадения и сохранить их порядок."""
        terms = set(self.analyzer(text)) | set(weights or ())
        if self.engine is None or not terms:
            return []
        hits = self.engine.search(text, len(self.terms), allowed_docs=scope, term_weights=weights)
        if legacy:
            return hits
        return [hit for hit in hits if hit.score or
                not terms.isdisjoint(self.terms[hit.doc_id, hit.page_num])]


def aggregate_pages(hits: Iterable[SearchResult], top_n: int) -> dict[str, float]:
    """Взять MaxP при N=1 или среднее лучших N совпавших страниц."""
    if top_n < 1:
        raise ValueError("N должно быть положительным")
    scores: defaultdict[str, list[float]] = defaultdict(list)
    for hit in hits:
        if len(scores[hit.doc_id]) < top_n:
            scores[hit.doc_id].append(hit.score)
    return {doc_id: sum(items) / len(items) for doc_id, items in scores.items()}


class StagedRetriever:
    """Двухэтапный поиск с раздельными индексами и трассируемой неопределённостью."""

    def __init__(self, release: Release, *, family: str = "bm25",
                 analyzer: Callable[[str], list[str]] = tokenize, expanded: bool = False,
                 k1: float = 1.5, b: float = 0.75, sublinear: bool = False):
        """Построить постраничный индекс и индексы трёх представлений мануалов."""
        if family not in {"bm25", "tfidf"}:
            raise ValueError(f"Неизвестное семейство {family}")
        self.release = release
        self.analyzer = analyzer
        self.pages = release.expanded.pages if expanded else release.original.pages
        self.source = {(p.doc_id, p.page_num): p for p in release.original.pages}
        self.eligible = frozenset(doc for doc, profile in release.profiles.items()
                                  if profile["eligible_for_index"])
        self.document_ids = frozenset(release.profiles)
        self.indexed_pages = sum(bool(analyzer(p.text)) for p in self.pages)
        self._titles = {key: frozenset(analyzer(" ".join(titles)))
                        for key, titles in release.sections.items()}
        self._features = self._positive_features()
        self._phrase_terms = self._lexical_forms()

        def create(items: Sequence[Page]) -> BM25Retriever | TfidfRetriever:
            """Переиспользовать настройки семейства во всех сопоставимых индексах."""
            if family == "bm25":
                return BM25Retriever(items, k1=k1, b=b, tokenizer=analyzer)
            return TfidfRetriever(items, tokenizer=analyzer, sublinear_tf=sublinear)

        self._page_index = _Index(self.pages, create, analyzer)
        grouped = defaultdict(list)
        for p in release.original.pages:
            grouped[p.doc_id].append(p.text)
        self._manuals = {}
        for representation in ("full", "profile", "metadata"):
            entries = []
            for doc, profile in release.profiles.items():
                if representation == "full":
                    value = "\n".join(grouped[doc])
                elif doc not in self.eligible:
                    continue
                elif representation == "profile":
                    value = profile.get("profile_text", "")
                else:
                    value = "\n".join([profile["brand"], profile["category"],
                                       *profile.get("characteristic_terms", []),
                                       *(row["title"] for row in profile.get("sections", []))])
                if value.strip():
                    entries.append(Page(doc, 1, value))
            self._manuals[representation] = _Index(entries, create, analyzer)

    def _positive_features(self) -> dict[str, frozenset[tuple[str, ...]]]:
        """Использовать только визуально проверенные положительные наблюдения."""
        confirmed = defaultdict(set)
        observations = self.release.applicability + tuple(
            dict(item, doc_id=row["doc_id"]) for row in self.release.matrix
            for item in row["observations"]
        )
        for row in observations:
            evidence = row.get("evidence") or {}
            if (row.get("presence") == "present" and row.get("scope") not in {None, "unknown"}
                    and evidence.get("status") == "visually_checked_pdf"):
                label = _phrase_tokens(row.get("label") or row["feature_key"].replace("_", " "))
                if label:
                    confirmed[row["doc_id"]].add(label)
        return {doc: frozenset(items) for doc, items in confirmed.items()}

    def _lexical_forms(self) -> tuple[tuple[dict, dict, tuple], ...]:
        """Выбрать корпусно засвидетельствованные формы высокого доверия."""
        return tuple(
            (entry, form, tuple(self.analyzer(form["term"])))
            for entry in self.release.lexicon if entry["confidence"] == "high"
            for forms in entry["forms"].values() for form in forms
            if form["attested"] and not form["ambiguous"]
        )

    def _scope(self, query: Query, plan: SearchPlan) -> tuple[frozenset[str], bool]:
        """Ограничить область по известным полям с явным fallback при пустом матче."""
        universe = self.eligible if plan.limit_eligible else self.document_ids
        if not plan.restrict_context or not (query.brand or query.category):
            return universe, False
        selected = frozenset(
            doc for doc in universe if
            (not query.brand or model_key(query.brand) == model_key(self.release.profiles[doc]["brand"]))
            and (not query.category or category_key(query.category)
                 == category_key(self.release.profiles[doc]["category"]))
        )
        return (selected, False) if selected else (universe, True)

    def _models(self, query: Query, scope: frozenset[str]) -> tuple[tuple[str, ...], str]:
        """Сверить полное обозначение и отделить каталог от подтверждённого PDF."""
        if not query.model:
            return (), "unspecified"
        entries = [entry for entry in self.release.model_keys.get(model_key(query.model), ())
                   if entry["doc_id"] in scope]
        candidates = tuple(sorted({entry["doc_id"] for entry in entries}, key=_doc_order))
        if not candidates:
            return (), "unresolved"
        if len(candidates) > 1:
            return candidates, "multiple"
        if all(entry["status"] in _CONFIRMED_MODELS for entry in entries):
            return candidates, "confirmed"
        return candidates, "catalogue_or_conflict"

    def _expansion(self, query: Query, scope: frozenset[str]) -> dict[str, float]:
        """Добавить до четырёх засвидетельствованных токенов подходящих языков."""
        if not query.category:
            return {}
        tokens = tuple(self.analyzer(query.text))
        languages = set().union(*(self.release.languages.get(doc, ()) for doc in scope))
        category = category_key(query.category)
        concepts = {
            entry["concept_id"] for entry, form, phrase in self._phrase_terms
            if category in {category_key(c) for c in form["attested_categories"]}
            and _contains(tokens, phrase)
        }
        additions: dict[str, float] = {}
        for entry, form, phrase in self._phrase_terms:
            if entry["concept_id"] not in concepts:
                continue
            if category not in {category_key(c) for c in form["attested_categories"]}:
                continue
            language = next(lang for lang, forms in entry["forms"].items() if form in forms)
            if language not in languages:
                continue
            for term in phrase:
                if term not in tokens and len(additions) < 4:
                    additions[term] = 0.25
        return additions

    def _manual_rank(self, query: Query, method: str, page_hits: Sequence[SearchResult],
                     scope: frozenset[str], matrix: str, models: tuple[str, ...]) -> tuple[ManualResult, ...]:
        """Ранжировать паспорта, страницы или их ранговое объединение."""
        page_scores = aggregate_pages(page_hits, 3 if method == "topn" else 1)
        order = sorted(page_scores, key=lambda doc: (-page_scores[doc], _doc_order(doc)))
        if method in {"maxp", "topn"}:
            scores = page_scores
        else:
            source = method if method in self._manuals else "profile"
            index = self._manuals[source]
            allowed = frozenset(doc for doc, _ in index.terms) & scope
            profiles = index.rank(query.text, allowed)
            scores = {hit.doc_id: hit.score for hit in profiles}
            ordered_profiles = list(scores)
            missing = scope - allowed
            if missing or method in {"combined", "section_profile"} or matrix:
                rankings = [(ordered_profiles, 1.0)]
                if method in {"combined", "section_profile"}:
                    rankings.append((order, 1.0))
                elif missing:
                    rankings.append(([doc for doc in order if doc in missing], 0.5))
                if method == "section_profile":
                    titles = self._manuals["metadata"].rank(query.text, allowed)
                    rankings.append(([hit.doc_id for hit in titles], 0.5))
                scores = rrf(rankings)

        matches = defaultdict(list)
        if matrix:
            tokens = _phrase_tokens(query.text)
            for doc in sorted(scope, key=_doc_order):
                for phrase in sorted(self._features.get(doc, ())):
                    if _contains(tokens, phrase):
                        matches[doc].append(" ".join(phrase))
                        group = self.release.profiles[doc]
                        peers = [peer for peer in scope
                                 if all(model_key(self.release.profiles[peer][key]) == model_key(group[key])
                                        for key in ("brand", "category"))]
                        count = sum(phrase in self._features.get(peer, ()) for peer in peers)
                        rarity = math.log1p(len(peers) / count) if matrix == "rare" else 1
                        scores[doc] = scores.get(doc, 0.0) + 0.035 * rarity

        # Несколько вариантов модели получают один и тот же приоритет.
        if models:
            bonus = 1 + max((abs(score) for score in scores.values()), default=0.0)
            scores = {doc: score / bonus for doc, score in scores.items()}
            for doc in models:
                scores[doc] = scores.get(doc, 0.0) + 2
        return tuple(ManualResult(doc, scores[doc], tuple(matches[doc]))
                     for doc in sorted(scores, key=lambda d: (-scores[d], _doc_order(d))))

    def _page_rank(self, query: Query, scope: frozenset[str], plan: SearchPlan,
                   weights: Mapping[str, float]) -> list[SearchResult]:
        """Найти страницы и при необходимости учесть разделы и части вопроса."""
        hits = self._page_index.rank(query.text, scope, weights or None, legacy=plan.legacy)
        lookup = {(hit.doc_id, hit.page_num): hit for hit in hits}
        rankings = [(list(lookup), 1.0)]
        if plan.sections:
            terms = set(self.analyzer(query.text))
            overlap = {key: len(terms & self._titles[key])
                       if key in self._titles else 0 for key in lookup}
            headings = sorted((key for key in lookup if overlap[key]), key=lambda key: -overlap[key])
            rankings.append((headings, 0.35))
        if plan.split:
            clauses = [part.strip() for part in re.split(r"[?;]", query.text) if part.strip()]
            for clause in clauses if len(clauses) > 1 else ():
                part = self._page_index.rank(clause, scope)
                keys = [(hit.doc_id, hit.page_num) for hit in part]
                for key, hit in zip(keys, part, strict=True):
                    lookup.setdefault(key, hit)
                rankings.append((keys, 0.5 / len(clauses)))
        if len(rankings) == 1:
            return hits
        fused = rrf(rankings)
        return [lookup[key] for key in sorted(fused, key=lambda key: -fused[key])]

    def rank_documents(self, query: Query, plan: SearchPlan = _DEFAULT_SEARCH_PLAN) -> DocumentSelection:
        """Подготовить MAN и допустимые области без повторного скоринга страниц."""
        if plan.depth < 1:
            raise ValueError("Для документного этапа нужна положительная глубина")
        selection, _, _ = self._document_stage(query, plan, None)
        return selection

    def _document_stage(
        self, query: Query, plan: SearchPlan, forced_scope: frozenset[str] | None,
    ) -> tuple[DocumentSelection, list[SearchResult], dict[str, float]]:
        """Разделяемая первая стадия и уже рассчитанная выдача для MaxP."""
        scope, fallback = self._scope(query, plan) if forced_scope is None else (forced_scope, False)
        models, status = self._models(query, scope)
        weights = self._expansion(query, scope) if plan.expand else {}
        # Агрегация страниц на первом этапе требует глобальной выдачи по области.
        needs_pages = plan.first in {"maxp", "topn", "combined", "section_profile"}
        if plan.first in {"full", "profile", "metadata"}:
            needs_pages = bool(scope - {doc for doc, _ in self._manuals[plan.first].terms})
        hits = self._page_index.rank(query.text, scope, weights or None, legacy=plan.legacy) if needs_pages else []
        manuals = self._manual_rank(query, plan.first, hits, scope, plan.matrix, models)
        shortlisted = frozenset(hit.doc_id for hit in manuals[:plan.depth])
        if status in {"confirmed", "multiple"} and plan.mode == "hard":
            shortlisted = frozenset(models)
        related = tuple(sorted({
            doc for row in self.release.relations if set(row["doc_ids"]) <= shortlisted
            for doc in row["doc_ids"]
        }, key=_doc_order))
        margin = (
            (manuals[0].score - manuals[1].score) / max(abs(manuals[0].score), 1e-12)
            if len(manuals) > 1 else 1.0
        )
        clarification = ""
        if (status in {"multiple", "unresolved", "catalogue_or_conflict"} or not manuals
                or (status != "confirmed" and (margin <= 0.12 or related))):
            clarification = "Какие кнопки или названия программ видны на панели?"
        if plan.mode == "hard" and not shortlisted:
            fallback = True
        page_scope = shortlisted if plan.mode == "hard" and shortlisted else scope
        universe = self.eligible if plan.limit_eligible else self.document_ids
        fallbacks = []
        if page_scope != scope:
            fallbacks.append(scope)
        if scope != universe and forced_scope is None and plan.mode in {"hard", "soft"}:
            fallbacks.append(universe)
        reason = "eligible" if plan.limit_eligible else "global"
        if forced_scope is not None:
            reason = "oracle"
        elif plan.restrict_context and (query.brand or query.category):
            reason = "metadata_fallback" if scope == universe and fallback else "metadata"
        if plan.mode == "hard" and status in {"confirmed", "multiple"}:
            reason += "_model"
        return (DocumentSelection(manuals, scope, shortlisted, page_scope, tuple(fallbacks),
                                  models, related, status, clarification, fallback, reason),
                hits, weights)

    def search(self, query: Query, plan: SearchPlan = _DEFAULT_SEARCH_PLAN, *, top_k: int = 100,
               forced_scope: frozenset[str] | None = None) -> StagedResult:
        """Выполнить два этапа с глобальным IDF и явной диагностикой неопределённости.

        forced_scope предназначен только для внешней оценки Oracle.
        """
        if type(top_k) is not int or top_k < 1 or plan.depth < 1:
            raise ValueError("Для этапов нужны положительные глубины")
        if forced_scope is not None and not forced_scope <= self.document_ids:
            raise ValueError("Неизвестный документ Oracle")
        start = perf_counter_ns()
        selection, hits, weights = self._document_stage(query, plan, forced_scope)
        midpoint = perf_counter_ns()
        manuals, scope = selection.manuals, selection.scope
        shortlisted, fallback = selection.shortlist, selection.fallback
        page_scope = selection.primary_scope
        if not (page_scope == scope and hits and not (plan.sections or plan.split)):
            hits = self._page_rank(query, page_scope, plan, weights)
        for retry_scope in selection.fallback_scopes:
            if hits:
                break
            fallback = True
            page_scope = retry_scope
            hits = self._page_rank(query, page_scope, plan, weights)
        if plan.mode == "soft" and manuals and hits:
            doc_rank = {hit.doc_id: rank for rank, hit in enumerate(manuals[:plan.depth], 1)}
            ranks = {key: i for i, key in enumerate(((p.doc_id, p.page_num) for p in hits), 1)}
            hits.sort(key=lambda hit: (
                -(1 / (10 + ranks[hit.doc_id, hit.page_num])
                  + (0.18 / (10 + doc_rank[hit.doc_id]) if hit.doc_id in doc_rank else 0))
            ))
        if plan.mode != "hard":
            shortlisted = scope
        # Для совместимости с обычным контрактом score остаётся исходной оценкой,
        # rank отражает итоговое ранжирование, а text всегда берётся из v2.
        results = tuple(
            replace(hit, rank=rank, text=self.evidence_text(hit.doc_id, hit.page_num))
            for rank, hit in enumerate(hits[:top_k], 1)
        )
        return StagedResult(manuals, results, scope, shortlisted, selection.exact_candidates,
                            selection.related_candidates, selection.model_status,
                            selection.clarification, fallback, midpoint - start,
                            perf_counter_ns() - midpoint, tuple(weights), page_scope)

    def evidence_text(self, doc_id: str, page_num: int) -> str:
        """Вернуть исходный текст v2 по физической странице для цитирования."""
        return self.source[doc_id, page_num].text
