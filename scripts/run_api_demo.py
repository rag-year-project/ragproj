"""Локальный демозапуск API с проверенными корпусом, CPU llama.cpp и GGUF."""

from __future__ import annotations

import argparse
import getpass
import hashlib
import os
import platform
import shutil
import socket
import subprocess
import tarfile
import time
from pathlib import Path
from secrets import token_urlsafe
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile

import uvicorn
from pwdlib import PasswordHash

from yearproj.api.db.migrate import migrate
from yearproj.config import CORPUS_DIR, prepare

LLAMA_RELEASE = "b13098"
MODEL_NAME = "qwen2.5-0.5b-instruct-q4_k_m"
GGUF_SHA256 = "74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db"
GGUF_URL = (
    "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/"
    "9217f5db79a29953eb74d5343926648285ec7e67/"
    "qwen2.5-0.5b-instruct-q4_k_m.gguf"
)

# Официальные CPU-архивы релиза llama.cpp b13098, контрольные суммы из релиза.
ASSETS = {
    ("Linux", "x64"): (
        "ubuntu-x64.tar.gz",
        "6e9891c4d3af850a1f879aae301e2cc0c45f30d5da2efae9551788cfe2e627e8",
    ),
    ("Linux", "arm64"): (
        "ubuntu-arm64.tar.gz",
        "674b306380e26196eefc4faa1325b4fac6b98786cfe9d338274f41bcff4149ae",
    ),
    ("Darwin", "x64"): (
        "macos-x64.tar.gz",
        "4c7a54face5d5a35f72b16c0b99ecd2acc711cd92da7057f0969540b98c9cb04",
    ),
    ("Darwin", "arm64"): (
        "macos-arm64.tar.gz",
        "2a67bba7a36e5be7a5ce371c7b78e6825ea11fc65e5c6d660bc57e7b8e4a087c",
    ),
    ("Windows", "x64"): (
        "win-cpu-x64.zip",
        "edb9bea2c1365f09508dbe6e1090e31c20ba4c3af64540494da4bef56b120283",
    ),
    ("Windows", "arm64"): (
        "win-cpu-arm64.zip",
        "8e8131c5b144923c0365bd4df0ce2eb5d4b7a274904196e2a6108f2940180b69",
    ),
}


def verified(path: Path, expected: str) -> bool:
    if not path.is_file():
        return False
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == expected


def download(url: str, path: Path, sha256: str) -> None:
    if verified(path, sha256):
        return
    print(f"Загружаю {path.name}…", flush=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        stage = Path(tmp) / path.name
        with urlopen(url, timeout=90) as source, stage.open("wb") as target:
            shutil.copyfileobj(source, target)
        if not verified(stage, sha256):
            raise ValueError(f"Контрольная сумма {path.name} не совпала")
        stage.replace(path)


def platform_asset() -> tuple[str, str]:
    architecture = platform.machine().lower()
    if architecture in {"x86_64", "amd64"}:
        arch = "x64"
    elif architecture in {"aarch64", "arm64"}:
        arch = "arm64"
    else:
        raise ValueError(f"Неподдерживаемая архитектура: {architecture}")
    asset = ASSETS.get((platform.system(), arch))
    if asset is None:
        raise ValueError("Для этой ОС запустите llama.cpp вручную")
    suffix, digest = asset
    return f"llama-{LLAMA_RELEASE}-bin-{suffix}", digest


def extract_server(archive: Path, target: Path) -> Path:
    if archive.suffix == ".zip":
        with ZipFile(archive) as bundle:
            for name in bundle.namelist():
                if not (target / name).resolve().is_relative_to(target.resolve()):
                    raise ValueError("Некорректный путь в ZIP")
            bundle.extractall(target)
    else:
        with tarfile.open(archive, "r:gz") as bundle:
            bundle.extractall(target, filter="data")
    filename = "llama-server.exe" if platform.system() == "Windows" else "llama-server"
    servers = list(target.rglob(filename))
    if len(servers) != 1:
        raise ValueError("Не найден однозначный бинарный файл llama-server")
    return servers[0].resolve()


def wait_until_ready(process: subprocess.Popen[bytes], port: int) -> None:
    deadline = time.monotonic() + 90
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError("llama-server завершился. Проверьте llama.log.")
        try:
            with urlopen(f"http://127.0.0.1:{port}/health", timeout=1) as response:
                if response.status == 200:
                    return
        except OSError:
            time.sleep(0.5)
    raise RuntimeError("llama-server не успел подготовить модель. Проверьте llama.log.")


def check_port_available(port: int) -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        try:
            listener.bind(("127.0.0.1", port))
        except OSError as exc:
            raise ValueError(f"Порт {port} занят; укажите другой порт.") from exc


def configure_demo_auth() -> None:
    password = getpass.getpass(
        "Пароль для локального пользователя admin (от 8 символов): "
    )
    if len(password) < 8:
        raise ValueError("Для локального демо нужен пароль от 8 символов")
    os.environ["YEARPROJ_API_USERNAME"] = "admin"
    os.environ["YEARPROJ_API_JWT_SECRET"] = token_urlsafe(48)
    os.environ["YEARPROJ_API_PASSWORD_HASH"] = PasswordHash.recommended().hash(password)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--auth", action="store_true", help="Настроить временный JWT для Swagger"
    )
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--llama-port", type=int, default=18081)
    args = parser.parse_args()
    if not (1 <= args.port <= 65535 and 1 <= args.llama_port <= 65535):
        parser.error("Порты должны быть в диапазоне 1–65535")
    if args.port == args.llama_port:
        parser.error("Для API и llama.cpp нужны разные порты")
    try:
        check_port_available(args.port)
        check_port_available(args.llama_port)
    except ValueError as exc:
        parser.error(str(exc))
    if args.auth:
        configure_demo_auth()

    print("Применяю миграции базы данных…", flush=True)
    migrate()

    cache = CORPUS_DIR.parent / "api-demo"
    cache.mkdir(parents=True, exist_ok=True)
    print("Подготовка корпуса…", flush=True)
    prepare(CORPUS_DIR)
    asset, digest = platform_asset()
    archive = cache / asset
    gguf = cache / f"{MODEL_NAME}.gguf"
    download(
        f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_RELEASE}/{asset}",
        archive,
        digest,
    )
    download(GGUF_URL, gguf, GGUF_SHA256)

    with TemporaryDirectory(dir=cache) as tmp:
        server = extract_server(archive, Path(tmp))
        with (cache / "llama.log").open("wb") as log:
            process = subprocess.Popen(
                [
                    str(server),
                    "-m",
                    str(gguf.resolve()),
                    "--alias",
                    MODEL_NAME,
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(args.llama_port),
                    "--ctx-size",
                    "8192",
                    "--threads",
                    "2",
                    "--parallel",
                    "1",
                    "--n-gpu-layers",
                    "0",
                    "--jinja",
                ],
                cwd=server.parent,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
            try:
                wait_until_ready(process, args.llama_port)
                os.environ["YEARPROJ_LLAMA_URL"] = f"http://127.0.0.1:{args.llama_port}"
                os.environ["YEARPROJ_GENERATOR_MODEL"] = MODEL_NAME
                print(f"Откройте http://127.0.0.1:{args.port}/docs", flush=True)
                uvicorn.run("yearproj.api.main:app", host="127.0.0.1", port=args.port)
            finally:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


if __name__ == "__main__":
    main()
