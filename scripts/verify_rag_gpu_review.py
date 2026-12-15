"""Проверить ручное ревью диагностического префикса перед полным прогоном."""

import argparse
import hashlib
import json
from pathlib import Path


def load_review_inputs(
    phase: str, directory: Path, protocol_path: Path
) -> tuple[dict, list[dict], str]:
    items = json.loads(protocol_path.read_text(encoding="utf-8"))[phase]
    protocol = {str(item["id"]): item for item in items}
    log = directory / f"{phase}.jsonl"
    with log.open("rb") as stream:
        prefix = [stream.readline() for _ in items]
        if phase == "oracle" and stream.readline():
            raise ValueError(f"{log.name}: лишние записи")
    if any(not line.endswith(b"\n") for line in prefix):
        raise ValueError(f"{log.name}: неполный диагностический журнал")
    rows = [json.loads(line) for line in prefix]
    if len(protocol) != len(rows) or {row["q_id"] for row in rows} != protocol.keys():
        raise ValueError(f"{log.name}: префикс не соответствует набору диагностики")
    return protocol, rows, hashlib.sha256(b"".join(prefix)).hexdigest()


def verify_review(phase: str, directory: Path, protocol_path: Path) -> None:
    protocol, rows, digest = load_review_inputs(phase, directory, protocol_path)
    runtime = json.loads((directory / "runtime.json").read_text(encoding="utf-8"))
    review_path = directory / f"{phase}-review.json"
    review = json.loads(review_path.read_text(encoding="utf-8"))
    reviewer = review.get("reviewer")
    decisions = review.get("decisions", {})
    if not isinstance(reviewer, str) or not reviewer.strip():
        raise ValueError(f"{review_path.name}: укажите рецензента")
    if review.get("journal_sha256") != digest or decisions.keys() != protocol.keys():
        raise ValueError(f"{review_path.name}: хеш или состав решений не совпадает")

    for row in rows:
        key = row["q_id"]
        response = row.get("response")
        status = (response or {}).get("status")
        if row.get("technical_error") or not response:
            raise ValueError(f"{phase}, {key}: технический сбой или отсутствует ответ")
        if row["run_configuration"]["runtime"] != runtime:
            raise ValueError(f"{phase}, {key}: изменился runtime")
        if phase == "oracle":
            expected = (
                {"needs_clarification", "insufficient_evidence"}
                if protocol[key]["category"] == "visual"
                else {"answered", "partial"}
            )
            if status not in expected:
                raise ValueError(f"{phase}, {key}: статус Oracle вне протокола")
        decision = decisions[key]
        notes = decision.get("notes")
        if (
            decision.get("approved") is not True
            or not isinstance(notes, str)
            or not notes.strip()
        ):
            raise ValueError(f"{phase}, {key}: отсутствует положительное решение с обоснованием")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("oracle", "working"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("protocol", type=Path)
    parser.add_argument(
        "--template", action="store_true", help="напечатать пустую форму для рецензента"
    )
    args = parser.parse_args()
    try:
        if args.template:
            protocol, _, digest = load_review_inputs(
                args.phase, args.directory, args.protocol
            )
            template = {
                "reviewer": "",
                "journal_sha256": digest,
                "decisions": {
                    key: {
                        "acceptance": item["acceptance"],
                        "approved": None,
                        "notes": "",
                    }
                    for key, item in protocol.items()
                },
            }
            print(json.dumps(template, ensure_ascii=False, indent=2))
        else:
            verify_review(args.phase, args.directory, args.protocol)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()
