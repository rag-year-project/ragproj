"""Serial offline Windows/WSL launcher for the frozen CP5 development protocol."""

import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import time
import traceback
from collections import Counter
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from http.client import HTTPConnection, HTTPException
from importlib.metadata import version
from pathlib import Path
from uuid import uuid4

from .inputs import BANK, ROOT, digest, read

WSL = ["wsl.exe", "-d", "Ubuntu", "--", "bash", "scripts/cp5_vlm.sh"]
MODES = ("oracle", "routed", "end_to_end")
MODELS = ("colpali", "colqwen")
SOURCES = dict.fromkeys("ABC", "baseline/visual-bm25-end_to_end") | {
    "D1": "runs/common-colpali-end_to_end",
    "D2": "runs/common-colqwen-end_to_end",
    "E": "runs/common-colqwen-end_to_end-e5",
}
WEIGHTS = {
    "model-00001-of-00002.safetensors": "4706678a55bb40df34f0e65939d7ee4cb6f41df1fac29a1fb9402d35a1d96a64",
    "model-00002-of-00002.safetensors": "0d97e225d93f2bf10c89ea87495d6df1e1dd7004c07ad43d7b713aeeb36c982d",
    "model.safetensors": "2f6dbf32fc2db5b045d74ae73b148425d6e03cc1106a047cdcc7e72b6dc53aba",
}


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    tmp.replace(path)


def load(path):
    return json.loads(path.read_bytes())


def check_cuda():
    import torch

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Нужна доступная CUDA с BF16")
    free, total = torch.cuda.mem_get_info()
    print(torch.cuda.get_device_name(), "free/total MiB", free >> 20, total >> 20)
    if free < 6 * 2**30:
        raise RuntimeError(
            "Свободно менее 6 ГиБ VRAM. Освободите GPU и повторите запуск."
        )
    torch.ones(1, device="cuda", dtype=torch.bfloat16).cpu()


def check_port():
    with socket.socket() as sock:
        sock.settimeout(1)
        if sock.connect_ex(("127.0.0.1", 18085)) == 0:
            raise RuntimeError("Порт 18085 занят. Чужой сервер оставлен без изменений.")


def preflight(root, log):
    from huggingface_hub.constants import HF_HUB_CACHE

    from .protocol import VISUAL, visual_pages

    check_port()
    if shutil.disk_usage(root).free < 4 * 2**30:
        raise RuntimeError("Нужно 4 ГиБ свободного места для индексов и результатов")
    command(
        [sys.executable, "-X", "utf8", "-u", "-m", "yearproj.cp5.full", "--cuda"], log
    )
    command([*WSL, "check"], log)
    pins = load(ROOT / "reports/cp5/final/measurements/fingerprints.json")
    for path, sha in pins["corpus"].items():
        if digest(ROOT / path) != sha:
            raise ValueError(f"Изменён вход {path}")
    for model in MODELS:
        pin = pins["snapshots"][model]["identity"]
        folder = (
            Path(HF_HUB_CACHE)
            / ("models--" + pin["model"].replace("/", "--"))
            / "snapshots"
            / pin["revision"]
        )
        for name in ("config", "preprocessor_config", "tokenizer", "tokenizer_config"):
            load(folder / f"{name}.json")
        if model == "colpali":
            load(folder / "model.safetensors.index.json")
        for file, sha in WEIGHTS.items():
            if (model == "colqwen") == (file == "model.safetensors"):
                log(f"SHA256 {model} {file}")
                if digest(folder / file) != sha:
                    raise ValueError(folder / file)
    pages = visual_pages()
    if len(pages) != 5020 or sum(p["text_indexable"] for p in pages.values()) != 4969:
        raise ValueError("Unexpected corpus size")
    for n, page in enumerate(pages.values(), 1):
        path = VISUAL / page["image_path"]
        if (
            not path.resolve().is_relative_to(VISUAL.resolve())
            or digest(path) != page["image_sha256"]
        ):
            raise ValueError(path)
        if n % 1000 == 0:
            log(f"SHA256 {n}/{len(pages)}")


def command(args, log):
    log(subprocess.list2cmdline(args))
    with subprocess.Popen(
        args,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    ) as proc:
        try:
            for line in proc.stdout:
                log(line.rstrip())
            if proc.wait():
                raise subprocess.CalledProcessError(proc.returncode, args)
        except BaseException:
            if proc.poll() is None:
                proc.terminate()
            raise


@contextmanager
def server(root, log):
    check_port()
    log("WSL Ubuntu • Qwen3-VL • журнал logs/server.log")
    with (root / "logs/server.log").open("ab") as out:
        proc = subprocess.Popen(
            [*WSL, "managed"],
            stdin=subprocess.PIPE,
            stdout=out,
            stderr=subprocess.STDOUT,
        )
        try:
            for attempt in range(300):
                if proc.poll() is not None:
                    raise RuntimeError("WSL server exited. See logs/server.log")
                conn = HTTPConnection("127.0.0.1", 18085, timeout=2)
                try:
                    conn.request("GET", "/health")
                    if conn.getresponse().status == 200:
                        break
                except (OSError, HTTPException):
                    pass
                finally:
                    conn.close()
                if attempt % 20 == 0:
                    log("Ожидание проверки весов и готовности сервера")
                time.sleep(1)
            else:
                raise TimeoutError("WSL server startup")
            yield proc
        finally:
            proc.stdin.close()
            proc.wait(timeout=120)
            log("Процесс WSL завершён")


@dataclass(frozen=True)
class Step:
    output: str
    module: str
    args: tuple
    seconds: int = 5

    def cli(self, root, target):
        args = [
            str(target) if a == "@" else str(root / a[1:]) if a.startswith("$") else a
            for a in self.args
        ]
        return [
            sys.executable,
            "-X",
            "utf8",
            "-u",
            "-m",
            "yearproj.cp5" + self.module,
            *args,
        ]


def plan(smoke):
    yield Step("baseline", ".baselines", ("@",), 30)
    runs = [f"$baseline/visual-{t}-{m}" for m in MODES for t in ("bm25", "tfidf", "e5")]
    for model in MODELS:
        for pool in ("common",) if smoke else ("common", "rendered"):
            for mode in ("end_to_end",) if smoke else MODES:
                name = f"{pool}-{model}-{mode}"
                data = f"$search/{name}"
                base = f"$baseline/visual-bm25-{mode}"
                e5 = f"$baseline/visual-e5-{mode}"
                pilot = ("--pilot", "reports/cp5/final/pilot.json") if smoke else ()
                seconds = 30 if smoke else 90
                if not smoke and pool == "common" and mode == "oracle":
                    seconds += 1600 if model == "colpali" else 2400
                yield Step(
                    data[1:],
                    ".engine",
                    (
                        model,
                        f"$baseline/{mode}-{pool}",
                        f"$indexes/{model}",
                        "@",
                        "--device",
                        "cuda",
                        "--batch",
                        "1",
                        "--shard-pages",
                        "24",
                        "--resume",
                        *pilot,
                    ),
                    seconds,
                )
                if smoke:
                    continue
                run = f"$runs/{name}"
                runs.append(run)
                yield Step(
                    run[1:],
                    "",
                    (
                        "retrieve",
                        base,
                        data + "/config.json",
                        data + "/hits.jsonl",
                        "@",
                    ),
                )
                if pool == "common":
                    for t in ("bm25", "e5"):
                        fused = run + "-" + t
                        runs.append(fused)
                        yield Step(
                            fused[1:],
                            ".fusion",
                            (
                                "attach",
                                base,
                                f"$baseline/visual-{t}-{mode}",
                                run,
                                "@",
                                "--weight",
                                "0.5",
                                "--depth",
                                "10",
                            ),
                        )
                    for other in (run, run + "-bm25", run + "-e5"):
                        yield Step(
                            f"comparisons/{Path(other).name}-vs-e5.json",
                            "",
                            ("compare", e5, other, "@"),
                            15,
                        )
                elif model == "colqwen":
                    yield Step(
                        f"comparisons/{name}-vs-colpali.json",
                        "",
                        ("compare", run.replace("colqwen", "colpali"), run, "@"),
                        15,
                    )
    yield Step("tables", ".tables", ("@", *runs), 25)
    variants = ["B"] if smoke else list(SOURCES)
    for v in variants:
        yield Step(
            f"contexts/{v}.jsonl",
            "",
            ("export", "$" + SOURCES[v], "@", "--context", v[0]),
        )
    for v in variants:
        ids = ("--ids", "V084") if smoke else ()
        yield Step(
            f"generation/{v}",
            ".multimodal",
            (
                f"$contexts/{v}.jsonl",
                v[0],
                "@",
                "--resume",
                "--max-pages",
                "2",
                "--max-tokens",
                "384",
                *ids,
            ),
            15 if smoke else 600,
        )
    if not smoke:
        for v in variants:
            yield Step(
                f"answers/{v}",
                "",
                (
                    "generate",
                    "$" + SOURCES[v],
                    f"$generation/{v}/config.json",
                    f"$generation/{v}/answers.jsonl",
                    "@",
                ),
            )
        for v in variants[1:]:
            yield Step(
                f"comparisons/{v}-vs-A.json",
                "",
                ("compare", "$answers/A", f"$answers/{v}", "@"),
                15,
            )


def manifest(path):
    files = (
        sorted(p for p in path.rglob("*") if p.is_file()) if path.is_dir() else [path]
    )
    if not files:
        raise ValueError(f"Empty stage {path}")
    return {
        str(p.relative_to(path)) if path.is_dir() else ".": digest(p) for p in files
    }


def summarize(root, smoke):
    rows = {}
    lines = [
        "# CP5 • " + ("Smoke" if smoke else "Visual development"),
        "",
        "Текстовые выдачи взяты из закреплённого архива. Экспертной оценки ответов нет.",
        "Подробные метрики поиска в tables/scores.csv, ранги в tables/ranks.csv.",
        "Профили GPU в search/*/profile.json, ответы и источники в generation/*/trace.jsonl.",
        "",
        "| Поиск | CER@10 | Recall@10 | MRR@10 |",
        "|---|---:|---:|---:|",
    ]
    for folder in ("baseline", "runs"):
        for path in sorted((root / folder).glob("*/summary.json")):
            metrics = load(path)["overall"]["metrics"]
            vals = {k: metrics[k]["mean"] for k in ("cer@10", "recall@10", "mrr@10")}
            rows[path.parent.name] = vals
            lines.append(
                f"| {path.parent.name} | "
                + " | ".join(f"{v:.4f}" for v in vals.values())
                + " |"
            )
    counts = {}
    lines.extend(["", "## Статусы генерации", ""])
    for v in ["B"] if smoke else SOURCES:
        answers = read(root / f"generation/{v}/answers.jsonl")
        if len({a["id"] for a in answers}) != (1 if smoke else 74) or len(answers) != (
            1 if smoke else 74
        ):
            raise ValueError(f"Incomplete answers {v}")
        counts[v] = dict(Counter(a["status"] for a in answers))
        lines.append(
            f"- **{v}** — " + ", ".join(f"{k} {n}" for k, n in counts[v].items())
        )
    if len(rows) != (9 if smoke else 33):
        raise ValueError("Incomplete retrieval metrics")
    save(
        root / "summary.json",
        {
            "smoke": smoke,
            "retrieval": rows,
            "statuses": counts,
            "expert_assessment": None,
        },
    )
    (root / "SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def execute(root, steps, smoke, log):
    cfg = root / "config.json"
    files = [
        *Path(__file__).parent.glob("*.py"),
        ROOT / "uv.lock",
        ROOT / "scripts/cp5_vlm.sh",
        ROOT / "reports/cp5/final/measurements/fingerprints.json",
        ROOT / "reports/cp5/final/pilot.json",
        ROOT / "reports/cp5/final/rankings.json.gz",
        ROOT / "reports/cp5/tables/runs.jsonl",
        ROOT / "reports/rag_stabilization/model_pins.json",
        BANK / "dataset.jsonl",
        BANK / "grounding.jsonl",
    ]
    config = {
        "smoke": smoke,
        "seed": 42,
        "python": sys.version,
        "versions": {
            k: version(k)
            for k in (
                "torch",
                "transformers",
                "pillow",
                "psutil",
                "numpy",
                "huggingface_hub",
                "tokenizers",
                "scikit-learn",
            )
        },
        "inputs": {str(p.relative_to(ROOT)): digest(p) for p in files},
        "sources": SOURCES,
        "weights": WEIGHTS,
        "steps": [
            {"output": s.output, "cli": s.cli(root, root / s.output)} for s in steps
        ],
    }
    state = root / "progress.json"
    journal = load(state) if state.exists() else {"completed": {}}
    done = journal["completed"]
    if not cfg.exists():
        if state.exists():
            raise ValueError("Отсутствует исходный config.json")
        save(cfg, config)
    if list(done) != [s.output for s in steps[: len(done)]]:
        raise ValueError("Unexpected checkpoint sequence")
    for name, info in done.items():
        if manifest(root / name) != info["files"]:
            raise ValueError(f"Повреждены результаты {name}")
    log(f"Проверено готовых этапов {len(done)}/{len(steps)}")
    if load(cfg) != config:
        if (
            len(done) == len(steps)
            and (root / "SUMMARY.md").is_file()
            and (root / "summary.json").is_file()
        ):
            log(
                f"Сохранён завершённый запуск с другой конфигурацией • {root / 'SUMMARY.md'}"
            )
            return
        raise ValueError(
            "Конфигурация изменилась. Сохраните каталог под другим именем перед новым запуском."
        )
    if len(done) < len(steps):
        preflight(root, log)
    with ExitStack() as stack:
        owner = None
        for i in range(len(done), len(steps)):
            s = steps[i]
            eta = sum(t.seconds for t in steps[i:])
            log(
                f"[{i + 1}/{len(steps)}] {s.output} • ориентировочно осталось {(eta + 59) // 60} мин"
            )
            if s.module == ".multimodal":
                if owner is None:
                    owner = stack.enter_context(server(root, log))
                if owner.poll() is not None:
                    raise RuntimeError("Server stopped")
            elif owner is not None:
                stack.close()
                owner = None
            start = time.monotonic()
            dest = root / s.output
            dest.parent.mkdir(parents=True, exist_ok=True)
            resumable = s.module in {".engine", ".multimodal"}
            target = (
                dest if resumable else dest.with_name(".partial-" + uuid4().hex[:8])
            )
            pending = journal.pop("pending", None)
            if pending:
                if pending["output"] != s.output or resumable:
                    raise ValueError("Unexpected pending stage")
                target = dest.with_name(pending["draft"])
                if manifest(dest if dest.exists() else target) != pending["files"]:
                    raise ValueError(f"Повреждены результаты {s.output}")
                log("Восстановлен подготовленный этап " + s.output)
            else:
                if not resumable and dest.exists():
                    raise FileExistsError(dest)
                command(s.cli(root, target), log)
                if not resumable:
                    save(
                        state,
                        {
                            "total": len(steps),
                            "completed": done,
                            "pending": {
                                "output": s.output,
                                "draft": target.name,
                                "files": manifest(target),
                            },
                        },
                    )
            if not resumable and not dest.exists():
                target.rename(dest)
            done[s.output] = {
                "seconds": round(time.monotonic() - start, 2),
                "files": manifest(dest),
            }
            save(state, {"total": len(steps), "completed": done})
    summarize(root, smoke)
    log(f"Готово • {root / 'SUMMARY.md'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--cuda", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.cuda:
        check_cuda()
        return
    import msvcrt

    os.chdir(ROOT)
    os.environ.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        OMP_NUM_THREADS="3",
        OPENBLAS_NUM_THREADS="1",
    )
    root = ROOT / "outputs" / ("cp5-smoke" if args.smoke else "cp5-full")
    (root / "logs").mkdir(parents=True, exist_ok=True)
    with (
        (ROOT / "outputs/cp5-launch.lock").open("a+b") as lock,
        (root / "logs/run.log").open("a", encoding="utf-8") as file,
    ):

        def log(message):
            line = time.strftime("%Y-%m-%d %H:%M:%S") + " " + message
            print(line, file=file, flush=True)
            print(line, flush=True)

        try:
            lock.seek(0)
            try:
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as error:
                raise RuntimeError("Уже запущен другой экземпляр CP5") from error
            log(f"CP5 • {root}")
            execute(root, list(plan(args.smoke)), args.smoke, log)
        except (Exception, KeyboardInterrupt) as error:
            log(traceback.format_exc())
            log("Остановлено. Для продолжения повторите тот же запуск.")
            raise SystemExit(1) from error


if __name__ == "__main__":
    main()
