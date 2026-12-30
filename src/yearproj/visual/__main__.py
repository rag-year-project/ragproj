"""CLI for the CP5 research branch."""

import argparse
import json
from pathlib import Path

from .corpus import inventory
from .pilot import pilot
from .pipeline import build, config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["pilot", "build", "audit"])
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--pdf-root", type=Path, default=Path("data/raw/drive_manuals"))
    parser.add_argument("--output", type=Path, default=Path("outputs/cp5"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--dpi", type=int, default=180)
    parser.add_argument("--format", choices=["jpeg", "png"], default="jpeg")
    parser.add_argument("--quality", type=int, default=92)
    parser.add_argument("--no-crops", action="store_true")
    args = parser.parse_args()
    if args.command == "pilot":
        print(json.dumps(pilot(args.data_root, args.pdf_root, args.output)))
        return
    docs = inventory(args.pdf_root, args.data_root)
    if args.command == "build":
        if args.dpi < 1 or args.workers < 1 or not 1 <= args.quality <= 100:
            parser.error("positive DPI and worker count required, JPEG quality 1..100")
        result = build(
            docs,
            args.output,
            config(args.dpi, args.format, args.quality, not args.no_crops),
            args.workers,
        )
        print(json.dumps(result))
        if result["errors"] or any(
            d["status"] not in ("ready", "excluded") for d in docs
        ):
            raise SystemExit(1)
    else:
        from .audit import audit

        result = audit(docs, args.output)
        print(json.dumps(result))
        if not result["complete"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
