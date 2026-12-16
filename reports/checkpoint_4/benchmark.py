"""Сбор наблюдений CP4. Запускать из корня runtime через python -I."""

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from tempfile import NamedTemporaryFile, gettempdir
from time import perf_counter
from unittest.mock import patch
from urllib.request import urlopen

from yearproj import config, service
from yearproj.retrieval.staged_retrieval import Query

HERE = Path(__file__).resolve().parent
RUNTIME = Path.cwd().resolve()
QUESTIONS = HERE / "questions.json"
MODEL = "qwen2.5-7b-instruct-q4_k_m"


def git(root, *args):
    return subprocess.check_output(["git", "-C", root, *args], text=True).strip()


def digest(path):
    return hashlib.sha256(path.read_text(encoding="utf-8").encode()).hexdigest()


def verify_runtime():
    src = RUNTIME / "src/yearproj"
    if not sys.flags.isolated or RUNTIME == HERE.parents[1]:
        raise SystemExit("Нужны python -I и отдельный корень runtime")
    for name, module in tuple(sys.modules.items()):
        if (name == "yearproj" or name.startswith("yearproj.")) and not Path(
            module.__file__
        ).resolve().is_relative_to(src):
            raise SystemExit(f"Чужой импорт {name}: {module.__file__}")
    if git(RUNTIME, "status", "--porcelain", "--", "src", "pyproject.toml", "uv.lock"):
        raise SystemExit("Изменён код или lock-файл runtime")


def wsl_config():
    """Снимок штатного запуска в Ubuntu. Не сохранять произвольные аргументы."""

    def wsl(*args):
        return subprocess.check_output(["wsl.exe", "--", *args], text=True, timeout=60)

    processes = wsl("ps", "-C", "llama-server", "-o", "args=").splitlines()
    if len(processes) != 1:
        raise ValueError("Ожидается один процесс llama-server в WSL")
    args = processes[0].split()
    flags = [
        "--host",
        "--port",
        "--threads",
        "--parallel",
        "--n-gpu-layers",
        "--ctx-size",
        "--alias",
    ]
    result = {key: args[args.index(key) + 1] for key in flags}
    result["jinja"] = "--jinja" in args
    first = args[args.index("-m") + 1]
    if (
        not first.endswith("/" + MODEL + "-00001-of-00002.gguf")
        or result["--alias"] != MODEL
    ):
        raise ValueError("Проверьте конфигурацию модели WSL")
    second = first.replace("-00001-of-", "-00002-of-")
    result["sha256"] = [
        line.split()[0] for line in wsl("sha256sum", "--", first, second).splitlines()
    ]
    result["kernel"] = wsl("uname", "-r").strip()
    return result


def server_info():
    with urlopen(service.DEFAULT_URL + "/props", timeout=5) as response:
        props = json.load(response)
    if props["model_alias"] != MODEL:
        raise ValueError("Неверная модель llama.cpp")
    return {
        "build": props["build_info"],
        "alias": MODEL,
        "file": Path(props["model_path"]).name,
        "type": props["model_ftype"],
        "slots": props["total_slots"],
        "context": props["default_generation_settings"]["n_ctx"],
        "wsl": wsl_config()
        if sys.platform == "win32" and props["model_path"].startswith("/home/")
        else None,
    }


def settings(mode):
    cpu = platform.processor()
    ram = None
    if sys.platform == "win32":
        import winreg

        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
        ) as key:
            cpu = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        ram = int(
            subprocess.check_output(
                [
                    "powershell.exe",
                    "-NoProfile",
                    "-Command",
                    "(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory",
                ]
            )
        )
    return {
        "mode": mode,
        "runtime": git(RUNTIME, "rev-parse", "HEAD"),
        "benchmark_sha256": digest(Path(__file__)),
        "questions_sha256": digest(QUESTIONS),
        "corpus": config.RELEASE,
        "archive_sha256": config.ASSETS["sha256"],
        "retrieval": json.loads(config.LEXICAL_CONFIG.read_bytes())["selected"]["bm25"],
        "platform": platform.platform(),
        "cpu": cpu,
        "logical": os.cpu_count(),
        "ram_bytes": ram,
        "python": platform.python_version(),
        "uv": subprocess.check_output(["uv", "--version"], text=True).strip(),
        "packages": {
            p: version(p) for p in ("rank-bm25", "numpy", "scikit-learn", "scipy")
        },
        "server": server_info() if mode != "search" else None,
    }


def save(path, data):
    # Замена только собственного снимка. Обрыв записи сохраняет предыдущий JSON.
    with NamedTemporaryFile(
        "w", dir=path.parent, encoding="utf-8", delete=False
    ) as out:
        json.dump(data, out, ensure_ascii=False, indent=2, allow_nan=False)
        out.write("\n")
        out.flush()
        os.fsync(out.fileno())
    os.replace(out.name, path)


def now():
    return datetime.now(UTC).isoformat()


def build(session):
    prepare = service.prepare

    def measured_prepare(data):
        session["cached"] = data.exists()
        start = perf_counter()
        try:
            return prepare(data)
        finally:
            session["prepare_s"] = perf_counter() - start

    with patch.object(service, "prepare", measured_prepare):
        start = perf_counter()
        try:
            app = service.build_service()
        finally:
            session["build_including_prepare_s"] = perf_counter() - start
    pipe = app.pipeline
    gen = pipe.generator
    session["pipeline"] = {
        "method": pipe.retriever.method,
        "top_k": pipe.top_k,
        "strategy": pipe.strategy,
        "context": pipe.context_window,
        "output": pipe.max_output_tokens,
        "prompt": pipe.prompt_version,
        "repair": pipe.repair_enabled,
        "recovery": pipe.allow_recovery,
        "model": gen.model_id,
        "timeout_s": gen._timeout,
        "temperature": gen._temperature,
        "seed": gen._seed,
        "decoding": gen.decoding,
        "fallback": pipe.extractive_fallback.backend.decoding,
    }
    return app


def ranking(run):
    return {
        "manuals": list(run.manual_ids[:10]),
        "pages": [list(h.key) for h in run.hits],
        "scope": sorted(run.effective_scope),
        "model_status": run.model_status,
        "routing_question": run.clarification,
    }


def error(exc):
    return {
        "type": type(exc).__name__,
        "message": str(exc),
        "timeout": isinstance(exc, TimeoutError),
    }


def measure(app, query, mode, row):
    pipe = app.pipeline
    outcome = None
    original = pipe.answer

    def capture(q):
        nonlocal outcome
        try:
            outcome = original(q)
            return outcome
        except service.GenerationRunError as exc:
            outcome = exc
            raise

    with patch.object(pipe, "answer", capture):
        start = perf_counter()
        try:
            if mode == "search":
                result = pipe.retriever.search(query, top_k=pipe.top_k)
            else:
                result = app.ask(query)
        except Exception as exc:  # noqa: BLE001 — сохраняем любой сбой конкретного запроса
            row["error"] = error(exc)
        finally:
            row["seconds"] = perf_counter() - start
    if "error" not in row:
        if mode == "search":
            row["ranking"] = ranking(result)
        else:
            row["response"] = result
    if outcome is not None:
        row.update(
            ranking=ranking(outcome.retrieval),
            timings_ms=outcome.timings_ms,
            attempts=len(outcome.attempts),
            validation_errors=outcome.validation_errors,
            prompt_tokens=outcome.prompt_tokens,
            completion_tokens=outcome.completion_tokens,
            context_pages=list(
                dict.fromkeys(
                    s.hit.key for e in outcome.context.evidence for s in e.sources
                )
            ),
        )
        if hasattr(outcome, "response"):
            row.update(
                answer_mode=outcome.answer_mode,
                reason=outcome.response.reason,
                claims=[
                    {
                        "text": c.text,
                        "citations": [
                            {
                                "doc_id": x.source.hit.doc_id,
                                "page": x.source.hit.page_num,
                                "quote": x.quote,
                            }
                            for x in c.citations
                        ],
                    }
                    for c in outcome.response.claims
                ],
            )


def run(mode, path, resume):
    # ОС освобождает блокировку даже при аварийном завершении процесса.
    name = hashlib.sha256(os.fsencode(os.path.normcase(path.resolve()))).hexdigest()
    with (Path(gettempdir()) / f"cp4-{name}.lock").open("a+b") as lock:
        lock.seek(0)
        if sys.platform == "win32":
            import msvcrt

            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        collect(mode, path, resume)


def collect(mode, path, resume):
    verify_runtime()
    os.environ.update(
        LLAMA_URL=service.DEFAULT_URL, LLAMA_MODEL=MODEL, RAG_TIMEOUT_SECONDS="180"
    )
    questions = json.loads(QUESTIONS.read_bytes())["questions"]
    if mode == "pilot":
        questions = questions[:1]
    if path.exists() and not resume:
        raise FileExistsError(path)
    cfg = settings(mode)
    interrupted = False
    if resume:
        data = json.loads(path.read_bytes())
        if data["config"] != cfg:
            raise ValueError("Изменилась конфигурация или версия эксперимента")
        for row in data["rows"]:
            if row.get("pending"):
                interrupted = True
                row.pop("pending")
                row["error"] = error(
                    InterruptedError("Прервано до сохранения, время неизвестно")
                )
    else:
        data = {"config": cfg, "sessions": [], "rows": []}
        with path.open("x", encoding="utf-8") as out:
            json.dump(data, out, ensure_ascii=False)
    if [q["id"] for q in questions[: len(data["rows"])]] != [
        r["id"] for r in data["rows"]
    ]:
        raise ValueError("Нарушена последовательность")
    remaining = questions[len(data["rows"]) :]
    if not remaining:
        if interrupted:
            save(path, data)
        return
    session = {"started": now(), "tool_commit": git(HERE, "rev-parse", "HEAD")}
    data["sessions"].append(session)
    save(path, data)
    try:
        app = build(session)
        verify_runtime()
    except Exception as exc:
        session["error"] = error(exc)
        save(path, data)
        raise
    for i, q in enumerate(remaining):
        query = Query(**q["query"])
        row = {
            "id": q["id"],
            "session": len(data["sessions"]),
            "first": i == 0,
            "started": now(),
            "pending": True,
        }
        data["rows"].append(row)
        save(path, data)
        measure(app, query, mode, row)
        row.pop("pending")
        save(path, data)
        print(
            row["id"],
            round(row["seconds"], 3),
            row.get("error", row.get("response", {}).get("status", "search")),
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("search", "pilot", "full"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    run(args.mode, args.output, args.resume)
