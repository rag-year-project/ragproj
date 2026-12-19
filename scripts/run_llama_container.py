"""Запустить закреплённый генератор в отдельном контейнере."""

import os
from pathlib import Path
from tempfile import mkdtemp

from run_api_demo import (
    GGUF_SHA256,
    GGUF_URL,
    LLAMA_RELEASE,
    MODEL_NAME,
    download,
    extract_server,
    platform_asset,
)

from yearproj.config import CORPUS_DIR


def main() -> None:
    cache = CORPUS_DIR.parent / "api-demo"
    cache.mkdir(parents=True, exist_ok=True)
    asset, digest = platform_asset()
    archive = cache / asset
    gguf = cache / f"{MODEL_NAME}.gguf"
    download(
        f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_RELEASE}/{asset}",
        archive,
        digest,
    )
    download(GGUF_URL, gguf, GGUF_SHA256)
    # Распаковка вне постоянного тома; кэшируются только проверенные архив и веса.
    # exec заменяет Python на llama-server, чтобы Docker передавал SIGTERM напрямую.
    server = extract_server(archive, Path(mkdtemp(prefix="llama-")))
    os.chdir(server.parent)
    os.execv(
        str(server),
        [
            str(server),
            "-m",
            str(gguf.resolve()),
            "--alias",
            MODEL_NAME,
            "--host",
            "0.0.0.0",
            "--port",
            "18081",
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
    )


if __name__ == "__main__":
    main()
