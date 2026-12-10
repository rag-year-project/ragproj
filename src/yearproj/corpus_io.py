"""Atomic JSONL output for corpus artifacts."""

import json
from pathlib import Path
from tempfile import NamedTemporaryFile


def write_jsonl(output: Path, pages: list[dict]) -> None:
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="\n", dir=output.parent, delete=False
    ) as stream:
        temporary = Path(stream.name)
        try:
            for page in pages:
                stream.write(json.dumps(page, ensure_ascii=False) + "\n")
            stream.close()
            temporary.replace(output)
        finally:
            stream.close()
            temporary.unlink(missing_ok=True)
