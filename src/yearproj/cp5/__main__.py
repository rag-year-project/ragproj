"""Офлайн-эксперименты CP5. Из корня проекта: python -m yearproj.cp5 --help."""

import argparse
import json
from pathlib import Path

from yearproj.retrieval.dense_encoder import E5

from .adapters import E5_INDEX, MODES, backend, replay, run
from .inputs import ARCHIVE, bank, digest, encode, read
from .protocol import CONTEXT, attach, export, paired, save


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for action in ("replay", "run", "export", "retrieve", "generate", "compare"):
        sub = commands.add_parser(action)
        if action in ("replay", "run"):
            sub.add_argument(
                "bank",
                choices=["development", "validation"]
                + (["visual"] if action == "run" else []),
            )
            sub.add_argument(
                "method",
                choices=list(MODES),
            )
            if action == "run":
                sub.add_argument("mode", choices=["oracle", "routed", "end_to_end"])
        else:
            sub.add_argument("base", type=Path)
            if action == "export":
                sub.add_argument("--context", choices=list(CONTEXT))
                sub.add_argument("--include-regions", action="store_true")
                sub.add_argument(
                    "--pool", choices=["common", "rendered"], default="common"
                )
            elif action == "compare":
                sub.add_argument("other", type=Path)
            else:
                sub.add_argument("config", type=Path)
                sub.add_argument("records", type=Path)
        sub.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.action == "compare":
        comparison = paired(args.base, args.other)
        with args.output.open("x", encoding="utf-8") as out:
            print(encode(comparison), file=out)
    elif args.action == "export":
        export(
            args.base,
            args.output,
            args.context,
            args.pool,
            include_regions=args.include_regions,
        )
    elif args.action in ("retrieve", "generate"):
        attach(
            args.base,
            args.output,
            json.loads(args.config.read_bytes()),
            read(args.records),
            args.action == "generate",
        )
    else:
        rows = bank(args.bank)
        method = args.method
        mode = getattr(args, "mode", MODES[method])
        system = {
            "method": method,
            "configuration": "A" if method == "bm25" else method,
            "source": args.action,
        }
        if args.action == "replay":
            system.update(
                archive=digest(ARCHIVE / "open_rankings.jsonl.gz"),
                manifest=json.loads(
                    (ARCHIVE / "open_rankings_manifest.json").read_bytes()
                ),
            )
            preds = replay(rows, method)
        else:
            if method == "e5":
                system.update(
                    model=E5.model_id,
                    revision=E5.revision,
                    index_sha256=digest(E5_INDEX),
                )
            preds = run(backend(method), rows, mode)
        save(args.output, args.bank, rows, preds, mode, system)


if __name__ == "__main__":
    main()
