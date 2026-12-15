"""Page-local vocabulary expansion with provenance and bounded matching."""

import re
from collections import defaultdict
from dataclasses import dataclass

from .technical_lexicon import normalize, normalize_with_spans

CONFIDENCE = {"medium": 0, "high": 1}
WORD = re.compile(r"\w+")
CONTEXT_BOUNDARY = re.compile(r"(?<=[.!?;])\s+|\n\s*\n")
PARAGRAPH_BREAK = re.compile(r"\n\s*\n")
RESTRICTED = re.compile(
    r"\b(?:no|not|never|without|cannot|can['’]t|\w+n['’]t|absent|unavailable|only|optional|warning|caution|"
    r"if equipped|if available|depending on|some models|other models|sold separately|"
    r"не|нет|без|нельзя|запрещ\w*|внимание|предупрежден\w*|осторожно|"
    r"только|опциональн\w*|дополнительная комплектация|при наличии|"
    r"в зависимости от|некотор\w+ модел\w*|друг\w+ модел\w*|приобретается отдельно)\b"
)
CONTEXT_QUALIFIER = re.compile(
    r"\b(?:warning|caution|внимание|предупреждение|осторожно|"
    r"applies to (?:the )?model|for (?:the )?models?\s+[a-z][a-z0-9.-]*\d|"
    r"относится к модел\w*|для модел\w*\s+[a-z][a-z0-9.-]*\d)\b"
)
PROTECTED = re.compile(r"[\d<>≤≥=±%℃℉]")


def pattern(term):
    return re.compile(rf"(?<!\w){re.escape(normalize(term))}(?!\w)")


def token_count(text):
    # Mirror the pinned retriever's counting convention for budget accounting.
    return len(WORD.findall(text.lower()))


@dataclass(frozen=True)
class Limits:
    max_concepts: int = 4
    max_synonyms: int = 2
    max_ratio: float = 0.08
    max_tokens: int = 20
    minimum_confidence: str = "high"
    section_following_pages: int = 4
    max_section_titles: int = 2
    max_section_tokens: int = 8


class PageVocabulary:
    def __init__(self, lexicon, limits):
        self.limits = limits
        self.by_category = defaultdict(dict)
        for record in lexicon:
            if CONFIDENCE[record["confidence"]] < CONFIDENCE[limits.minimum_confidence]:
                continue
            for language, forms in record["forms"].items():
                for form in forms:
                    for category in form["attested_categories"]:
                        key = normalize(form["term"])
                        self.by_category[category].setdefault(key, []).append(
                            (record, language, form)
                        )
        self.patterns = {
            category: re.compile(
                r"(?<!\w)(?:"
                + "|".join(
                    re.escape(term)
                    for term in sorted(forms, key=lambda term: (-len(term), term))
                )
                + r")(?!\w)"
            )
            for category, forms in self.by_category.items()
            if forms
        }

    def candidates(self, page, category, page_language):
        matcher = self.patterns.get(category)
        if matcher is None or page_language not in {"ru", "en", "mixed"}:
            return [], []
        original = page["text"]
        normalized, spans = normalize_with_spans(original)
        added = []
        rejected = []
        for match in matcher.finditer(normalized):
            start = spans[match.start()][0]
            end = spans[match.end() - 1][1]
            possible = [
                (record, language, form)
                for record, language, form in self.by_category[category][match[0]]
                if page_language in {language, "mixed"}
            ]
            if not possible:
                continue
            excerpt = original[max(0, start - 155) : end + 155]
            left = original[max(0, start - 155) : start]
            right = original[end : end + 155]
            preceding = CONTEXT_BOUNDARY.split(left)
            local = (
                preceding[-1]
                + original[start:end]
                + CONTEXT_BOUNDARY.split(right, maxsplit=1)[0]
            )
            qualifier = CONTEXT_QUALIFIER.search(normalize(" ".join(preceding[-2:])))
            ambiguous = (
                len({(record["concept_id"], lang) for record, lang, _ in possible}) > 1
            )
            for record, language, form in possible:
                trace = {
                    "concept_id": record["concept_id"],
                    "matched_text": original[start:end],
                    "source_span": [start, end],
                    "source_language": language,
                    "confidence": record["confidence"],
                }
                reason = None
                if ambiguous or form["ambiguous"]:
                    reason = "ambiguous_term"
                elif PARAGRAPH_BREAK.search(original[start:end]):
                    reason = "paragraph_boundary"
                elif qualifier or RESTRICTED.search(normalize(local)):
                    reason = "restricted_context"
                if reason:
                    rejected.append(
                        {
                            **trace,
                            "reason": reason,
                            "context": excerpt,
                        }
                    )
                    continue
                for target, kind in (
                    (language, "semantic"),
                    ("ru" if language == "en" else "en", "bilingual"),
                ):
                    for candidate in record["forms"][target]:
                        term = candidate["term"]
                        if (
                            candidate["ambiguous"]
                            or PROTECTED.search(term)
                            or pattern(term).search(normalized)
                        ):
                            continue
                        added.append(
                            {
                                **trace,
                                "kind": kind,
                                "text": term,
                                "language": target,
                                "source": "technical_lexicon",
                                "term_provenance": candidate["provenance"],
                                "source_form_evidence_ids": form["evidence_ids"],
                            }
                        )
        added.sort(
            key=lambda item: (
                -len(normalize(item["matched_text"])),
                item["source_span"][0],
            )
        )
        return added, rejected


def limit_fragments(original, candidates, limits):
    """Select distinct fragments with a shared token budget across mechanisms."""
    budget = min(limits.max_tokens, int(token_count(original) * limits.max_ratio))
    normalized = normalize(original)
    used = set()
    concepts = set()
    synonyms = defaultdict(int)
    section_count = section_tokens = 0
    selected = []
    for item in candidates:
        phrase = item["text"]
        size = token_count(phrase)
        key = normalize(phrase)
        if (
            not size
            or size > budget
            or key in used
            or pattern(phrase).search(normalized)
        ):
            continue
        kind = item["kind"]
        concept = item.get("concept_id")
        if kind == "section":
            if (
                section_count == limits.max_section_titles
                or section_tokens + size > limits.max_section_tokens
            ):
                continue
            section_count += 1
            section_tokens += size
        if concept:
            if (
                concept not in concepts
                and len(concepts) == limits.max_concepts
                or synonyms[concept] == limits.max_synonyms
            ):
                continue
            concepts.add(concept)
            synonyms[concept] += 1
        selected.append({**item, "tokens": size})
        used.add(key)
        normalized += " " + key
        budget -= size
    return selected
