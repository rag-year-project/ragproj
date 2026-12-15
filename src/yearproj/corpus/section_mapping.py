"""Conservative section mapping on physical pages, without benchmark input."""

import re
from collections import defaultdict
from itertools import groupby, pairwise

from .manual_sections import CONTENTS, NUMBERED_HEADING

NUMBER = re.compile(r"^\s*(\d+(?:\.\d+)*)(?:[.)])?\s+")
WORDS = re.compile(r"[^\W\d_]+", re.UNICODE)
GENERIC = {
    "content",
    "general",
    "overview",
    "intro",
    "introduction",
    "english",
    "russian",
    "русский",
    "содержание",
    "оглавление",
    "введение",
}
PRIORITY = {"pdf_outline": 0, "table_of_contents": 1, "page_heading": 2}
NON_CONTENT = re.compile(
    r"^(?:notes|memo|for your notes|для заметок|заметки|реклама|advertisement)$",
    re.IGNORECASE,
)


def title_key(title):
    title = NUMBER.sub("", title)
    return " ".join(WORDS.findall(title.casefold().replace("ё", "е")))


def _heading_keys(text):
    return {
        title_key(line) for line in text.splitlines() if 3 <= len(line.strip()) <= 110
    }


def _numbered_starts(text):
    """Supplement missing outline events with conservative physical boundaries."""
    keys = set()
    for line in text.splitlines()[:30]:
        line = line.strip()
        number = NUMBER.match(line)
        if (
            number
            and ("." in number[1] or int(number[1]) < 30)
            and 1 <= len(title_key(line).split()) <= 8
            and NUMBER.sub("", line)[:1].isupper()
            and not line.endswith((".", ":", ";"))
        ):
            keys.add((number[1], title_key(line)))
    return keys


def _script_matches(title, language):
    cyrillic = bool(re.search(r"[а-яё]", title, re.IGNORECASE))
    latin = bool(re.search(r"[a-z]", title, re.IGNORECASE))
    return (language == "ru" and cyrillic) or (
        language == "en" and latin and not cyrillic
    )


def _safe_title(title, language):
    key = title_key(title)
    return (
        bool(key)
        and key not in GENERIC
        and not CONTENTS.fullmatch(key)
        and _script_matches(title, language)
        and not re.search(r"\d|[!?;<>]|[.:]\s", NUMBER.sub("", title))
        and not title.endswith((".", ":"))
        and len(key.split()) <= 8
    )


def _toc_candidates(entries, languages, headings, pages, blocks):
    """Infer a local printed offset only from corroborating exact headings."""
    anchors = defaultdict(set)
    candidates = defaultdict(list)
    for entry in entries:
        if entry["kind"] != "table_of_contents" or "printed_page" not in entry:
            continue
        origin = entry["page_num"]
        block = blocks.get(origin)
        if block is None:
            continue
        key = title_key(entry["title"])
        possible = [
            n
            for n in pages
            if n > origin
            and blocks.get(n) == block
            and key in headings[n]
            and _safe_title(entry["title"], languages[n])
        ]
        if len(possible) == 1:
            destination = possible[0]
            offset = destination - entry["printed_page"]
            anchors[(block, offset)].add((destination, key))
            candidates[origin].append((entry, destination, offset))
    for origin, matches in candidates.items():
        for entry, destination, offset in matches:
            support = anchors[(blocks[origin], offset)]
            if len({page for page, _ in support}) >= 2:
                yield (
                    destination,
                    {
                        **entry,
                        "printed_to_physical_offset": offset,
                        "offset_support_pages": sorted({page for page, _ in support}),
                    },
                )


def _events(pages, entries, languages, headings, blocks, toc_pages):
    events = defaultdict(list)
    for entry in entries:
        destination, kind = entry["page_num"], entry["kind"]
        if kind not in {"pdf_outline", "page_heading"} or destination not in pages:
            continue
        title = entry["title"]
        if kind == "page_heading" and (
            destination in toc_pages
            or title_key(title) not in headings[destination]
            or not NUMBERED_HEADING.match(title)
            or not _safe_title(title, languages[destination])
        ):
            continue
        events[destination].append(entry)
    for destination, entry in _toc_candidates(
        entries, languages, headings, pages, blocks
    ):
        events[destination].append(entry)
    return events


def _path_entries(entry, stack, source):
    if source == "pdf_outline":
        level = entry.get("level", 1)
        stack[source] = [
            (depth, parent) for depth, parent in stack[source] if depth < level
        ]
        stack[source].append((level, entry))
        return [item for _, item in stack[source]]
    number = NUMBER.match(entry["title"])
    if number:
        parts = tuple(number[1].split("."))
        stack["numbered"][parts] = entry
        return [
            stack["numbered"][parts[:i]]
            for i in range(1, len(parts) + 1)
            if parts[:i] in stack["numbered"]
        ]
    return [entry]


def _ranges(pages, events, languages, blocks, max_following):
    stack = defaultdict(list)
    stack["numbered"] = {}
    previous_block = None
    ordered = [*sorted(events.items()), (max(pages) + 1, [])]
    for (page_num, entries), (next_page, _) in pairwise(ordered):
        language = languages[page_num]
        block = blocks.get(page_num)
        if block != previous_block or block is None:
            stack["pdf_outline"].clear()
            stack["numbered"].clear()
        previous_block = block
        # Preserve PDF outline order, including several starts on the same page.
        order = sorted(
            entries,
            key=lambda entry: (PRIORITY[entry["kind"]], entry.get("outline_index", 0)),
        )
        outlines = {title_key(e["title"]) for e in order if e["kind"] == "pdf_outline"}
        has_outline = bool(outlines)
        seen = set()
        accepted = []
        for entry in order:
            source = entry["kind"]
            title = entry["title"]
            key = title_key(title)
            confirmed = key in _heading_keys(pages[page_num]["text"])
            if source == "pdf_outline" and not confirmed:
                level = entry.get("level", 1)
                stack[source] = [
                    (depth, parent) for depth, parent in stack[source] if depth < level
                ]
                continue
            if key in seen or not _safe_title(title, language) or block is None:
                continue
            seen.add(key)
            if has_outline and source != "pdf_outline":
                # A conflicting TOC stays out of a page with an outline destination.
                continue
            accepted.append((entry, _path_entries(entry, stack, source)))
        for index, (entry, path) in enumerate(accepted):
            source = entry["kind"]
            limit = page_num
            if index == len(accepted) - 1 and source != "page_heading":
                limit = min(next_page - 1, page_num + max_following, max(pages))
            candidates = [page_num]
            start_headings = _numbered_starts(pages[page_num]["text"])
            for n in range(page_num + 1, limit + 1):
                # A new numbered heading takes precedence over a guessed continuation.
                if (
                    blocks.get(n) != block
                    or _numbered_starts(pages[n]["text"]) - start_headings
                ):
                    break
                candidates.append(n)
            yield entry, path, candidates


def build_section_mapping(pages, section_rows, diagnostics, *, max_following=4):
    """Return one row per page and applicable section, plus reconciliation counts."""
    per_doc = defaultdict(dict)
    for page in pages:
        per_doc[page["doc_id"]][page["page_num"]] = page
    mapping = []
    reconciliation = []
    for document in section_rows:
        doc_id = document["doc_id"]
        physical = per_doc[doc_id]
        if not physical or doc_id == "MAN-19":
            continue
        entries = document["sections"]
        languages = {
            n: diagnostics[p["page_id"]]["language"] for n, p in physical.items()
        }
        headings = {n: _heading_keys(p["text"]) for n, p in physical.items()}
        toc_pages = {
            entry["page_num"]
            for entry in entries
            if entry["kind"] == "table_of_contents"
        }
        blocks = {}
        for block, (language, numbers) in enumerate(
            groupby(sorted(physical), key=lambda n: languages[n])
        ):
            if language in {"ru", "en"}:
                blocks.update((n, block) for n in numbers)
        events = _events(physical, entries, languages, headings, blocks, toc_pages)
        for entry in entries:
            if entry["kind"] == "page_heading" and entry["page_num"] in physical:
                events.setdefault(entry["page_num"], [])
        for n, page in physical.items():
            if n in toc_pages or any(
                NON_CONTENT.fullmatch(line.strip())
                for line in page["text"].splitlines()[:12]
            ):
                events.setdefault(n, [])
        mapped_toc = set()
        for entry, path, candidates in _ranges(
            physical, events, languages, blocks, max_following
        ):
            if not candidates:
                continue
            start, end = candidates[0], candidates[-1]
            language = languages[start]
            if entry["kind"] == "table_of_contents":
                mapped_toc.add(
                    (entry["page_num"], entry["title"], entry["printed_page"])
                )
            safe_path = [
                item
                for item in path
                if _safe_title(item["title"], language)
                and blocks.get(item["page_num"]) == blocks.get(start)
            ]
            # Bad/foreign outline parents cannot leak into the rendered path.
            if not safe_path or safe_path[-1] != entry:
                safe_path.append(entry)
            safe_path = safe_path[-2:]
            for n in candidates:
                page = physical[n]
                if (
                    n in toc_pages
                    or not diagnostics[page["page_id"]]["indexable_after"]
                ):
                    continue
                mapping.append(
                    {
                        "doc_id": doc_id,
                        "page_id": page["page_id"],
                        "page_num": n,
                        "section_path": [
                            NUMBER.sub("", item["title"]) for item in safe_path
                        ],
                        "source": entry["kind"],
                        "confidence": "medium"
                        if entry["kind"] == "page_heading"
                        else "high",
                        "section_start_page": start,
                        "section_end_page": end,
                        "language": language,
                        "evidence": safe_path,
                    }
                )
        reconciliation.append(
            {
                "doc_id": doc_id,
                "toc_rows": sum(e["kind"] == "table_of_contents" for e in entries),
                "mapped_toc_rows": len(mapped_toc),
            }
        )
    return mapping, reconciliation
