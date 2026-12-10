"""Document identifiers used by the current corpus."""

import re


def canonical_doc_id(value: str) -> str:
    """Accept an ID or a filename stem from the current corpus."""
    match = re.fullmatch(r"(MAN-[1-9][0-9]*)(?:_.+)?", value)
    return match[1] if match else value
