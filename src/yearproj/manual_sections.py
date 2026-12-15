"""Collect sourced section titles from the v2 PDF audit and page text."""

import re
from itertools import pairwise

CONTENTS = re.compile(
    r"(?:table of contents|contents|содержание|оглавление)", re.IGNORECASE
)
CONTENTS_WITH_PREFIX = re.compile(
    r"[\w][\w -]{0,40} (?:содержание|оглавление)", re.IGNORECASE
)
LEADERS = re.compile(r"(?:[.…·]\s*){2,}")
PAGE_LABEL = r"(?P<first>[1-9]\d{0,2})(?:\s*[-–]\s*(?P<last>[1-9]\d{0,2}))?"
LEADER_ENTRY = re.compile(rf"(?P<title>.+?){LEADERS.pattern}{PAGE_LABEL}\s*$")
BARE_LABEL = re.compile(rf"{PAGE_LABEL}\s*$")
PREFIX_ENTRY = re.compile(rf"{PAGE_LABEL}\s+(?P<title>\D.+)")
SECTION_NUMBER = re.compile(r"^(?:\d+(?:\.\d+)*\.?|[IVX]+\.)\s+")
NUMBERED_HEADING = re.compile(r"^(?:\d+\.(?:\d+(?:\.\d+)*\.?)?|[IVX]+\.)\s+")
GENERIC_HEADING = re.compile(
    r"^(?:warning|caution|notice|внимание|осторожно|примечание)[.!:]?$",
    re.IGNORECASE,
)
HEADING_CUES = re.compile(
    r"\b(?:about|appliance|assembl\w*|care|clean\w*|components?|"
    r"control\w*|cook\w*|cycles?|descal\w*|description|error\w*|"
    r"functions?|install\w*|introduction|maintenance|menu|modes?|"
    r"operat\w*|parts?|prepar\w*|program\w*|safety|settings?|"
    r"specifications?|starting|storage|technical|troubleshoot\w*|"
    r"безопасност\w*|введени\w*|включени\w*|диспле\w*|"
    r"комплектаци\w*|компонент\w*|меню|назначени\w*|настрой\w*|"
    r"неисправност\w*|обслуживани\w*|ополаскивани\w*|описани\w*|"
    r"очист\w*|панел\w*|подготов\w*|приготовлени\w*|программ\w*|"
    r"режим\w*|сборк\w*|техническ\w*|управлени\w*|установ\w*|"
    r"устройств\w*|уход\w*|фильтр\w*|функци\w*|чистк\w*|"
    r"эксплуатаци\w*)\b",
    re.IGNORECASE,
)


def normalized(line: str) -> str:
    return " ".join(line.replace("\u2060", "").split())


def usable_title(title: str) -> bool:
    return (
        3 <= len(title) <= 100
        and sum(char.isalpha() for char in title) >= 3
        and not CONTENTS.fullmatch(title)
        and not title.endswith((":", ";", "."))
        and not LEADERS.search(title)
        and len(title.split()) <= 12
    )


def citation(page: dict, quote: str) -> dict:
    return {"page_num": page["page_num"], "page_id": page["page_id"], "quote": quote}


def contents_entries(
    page: dict, lines: list[str], heading_indices: list[int]
) -> list[dict]:
    """Read intact TOC rows and keep printed page labels as stated."""
    rows = []
    # Some PDF text layers put the visible contents heading after the contents.
    start = min(heading_indices) + 1
    if start >= len(lines) - 2:
        start = 0
    end = min(start + 220, len(lines))
    for i in range(start, end):
        line = normalized(lines[i])
        if not line or CONTENTS.fullmatch(line):
            continue
        match = LEADER_ENTRY.fullmatch(line)
        title = match["title"] if match else line
        quote = lines[i]
        has_leaders = match is not None
        if match is None:
            suffix = LEADERS.search(line)
            following = next(
                (j for j in range(i + 1, min(i + 3, end)) if lines[j].strip()), None
            )
            if following is not None:
                match = BARE_LABEL.fullmatch(normalized(lines[following]))
                if match:
                    title = line[: suffix.start()] if suffix else line
                    quote = "".join(lines[i : following + 1])
                    has_leaders = suffix is not None
            if match is None:
                match = PREFIX_ENTRY.fullmatch(line)
                if match:
                    title = match["title"]
        if match is None:
            continue
        title = title.strip(" \t●•*ƒ‡-–.,(/]")
        if not usable_title(title):
            continue
        first = int(match["first"])
        last = int(match["last"]) if match["last"] else None
        if last is not None and last < first:
            continue
        entry = {
            "title": title,
            "kind": "table_of_contents",
            "status": "text_candidate",
            "printed_page": first,
            **citation(page, quote.strip()),
        }
        if last is not None:
            entry["printed_page_end"] = last
        rows.append((entry, has_leaders))
    # Standalone numbers can be unrelated to the preceding line. Require
    # multiple rows and keep loose matches away from dotted-leader TOCs.
    explicit = [row for row, has_leaders in rows if has_leaders]
    if len(explicit) >= 3:
        return explicit[:35]
    if len(rows) >= 5:
        numbers = [row["printed_page"] for row, _ in rows]
        ordered = sum(a <= b for a, b in pairwise(numbers))
        if ordered >= 0.85 * (len(numbers) - 1):
            return [row for row, _ in rows[:35]]
    return []


def audit_headings(page: dict, lines: list[str], diagnostic: dict) -> list[dict]:
    """Retain layout candidates that are present as complete v2 text lines."""
    by_title = {normalized(line): line.strip() for line in lines if line.strip()}
    result = []
    for candidate in diagnostic.get("headings_candidates", []):
        title = normalized(candidate)
        if title not in by_title or not usable_title(title):
            continue
        clean = SECTION_NUMBER.sub("", title).strip(" \t,(/]*ƒ‡")
        if (
            not clean[0:1].isupper()
            or GENERIC_HEADING.fullmatch(clean)
            or clean.startswith("•")
            or not (HEADING_CUES.search(title) or NUMBERED_HEADING.match(title))
        ):
            continue
        result.append(
            {
                "title": title,
                "kind": "page_heading",
                "status": "layout_candidate",
                **citation(page, by_title[title]),
            }
        )
    return result


def extract_sections(
    pages: list[dict],
    *,
    outline: list | None = None,
    diagnostics: dict[str, dict] | None = None,
) -> list[dict]:
    """Return PDF bookmarks, printed TOC rows and selected page headings."""
    pages_by_num = {page["page_num"]: page for page in pages}
    bookmarks = []
    for index, (level, label, destination) in enumerate(outline or [], start=1):
        if destination not in pages_by_num or not label.strip():
            continue
        bookmarks.append(
            {
                "title": normalized(label),
                "kind": "pdf_outline",
                "status": "pdf_bookmark",
                "level": level,
                "outline_index": index,
                **citation(pages_by_num[destination], label),
            }
        )

    toc = []
    headings = []
    seen = set()
    for page in sorted(pages, key=lambda row: row["page_num"]):
        lines = page["text"].splitlines(keepends=True)
        starts = [
            idx
            for idx, line in enumerate(lines)
            if CONTENTS.fullmatch(normalized(line))
            or CONTENTS_WITH_PREFIX.fullmatch(normalized(line))
        ]
        if starts:
            entries = contents_entries(page, lines, starts)
            if entries:
                toc.extend(entries)
                continue
        if len(headings) >= 40 or not diagnostics:
            continue
        for entry in audit_headings(page, lines, diagnostics.get(page["page_id"], {})):
            key = SECTION_NUMBER.sub("", entry["title"]).casefold()
            if key not in seen:
                seen.add(key)
                headings.append(entry)
    return bookmarks + toc + headings[:40]
