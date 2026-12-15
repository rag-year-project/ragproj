#!/usr/bin/env bash
# Установка закреплённого Linux x86-64 backend без глобального CUDA toolkit.
set -euo pipefail

if [[ $# != 1 || "$(uname -s):$(uname -m)" != Linux:x86_64 ]]; then
    echo "usage (Linux x86_64): bash scripts/bootstrap_rag_gpu.sh BACKEND_DIR" >&2
    exit 2
fi
python=${RAG_PYTHON:-python3}
pins=$(dirname "$0")/../reports/rag_stabilization/model_pins.json
mkdir -p "$1"
directory=$(realpath "$1")
meta=$("$python" - "$pins" <<'PY'
import json
import sys
from pathlib import Path

pin = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))["backend"]
print(pin["release"], pin["revision"], pin["cuda12_8_x64_archive_sha256"])
PY
)
read -r release revision archive_sha <<< "$meta"
runtime_sha=900fd70d0e548873cb749794075e079171f573db9e948e013a2fbbfd39639d58
archive="llama-$release-bin-ubuntu-cuda-12.8-x64.tar.gz"
base="https://github.com/ggml-org/llama.cpp/releases/download/$release"
mkdir -p "$directory/downloads"
for pair in "$archive $archive_sha" "cudart-$archive $runtime_sha"; do
    read -r name sha <<< "$pair"
    file="$directory/downloads/$name"
    if [[ ! -f "$file" ]]; then
        curl --fail --show-error --location --retry 2 -o "$file.part" "$base/$name" >&2
        printf '%s  %s\n' "$sha" "$file.part" | sha256sum -c >&2
        mv "$file.part" "$file"
    fi
    printf '%s  %s\n' "$sha" "$file" | sha256sum -c >&2
    if [[ "$name" == "cudart-$archive" ]]; then
        tar -xf "$file" --strip-components=1 -C "$directory/llama-$release"
    else
        tar -xf "$file" -C "$directory"
    fi
done

mapfile -t servers < <(find "$directory" -type f -name llama-server)
if [[ ${#servers[@]} != 1 ]]; then
    echo "Ожидается один llama-server в $directory" >&2
    exit 2
fi
server=${servers[0]}
export LD_LIBRARY_PATH="$(dirname "$server")${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
version=$("$server" --version 2>&1) || {
    echo "$version" >&2
    echo "Проверьте системные библиотеки: LD_LIBRARY_PATH=$LD_LIBRARY_PATH ldd $server" >&2
    exit 2
}
if [[ "$version" != *"${release#b}"* || "$version" != *"${revision:0:9}"* ]]; then
    echo "Ревизия llama-server не совпадает с $release / $revision: $version" >&2
    exit 2
fi
printf '%s\n' "$server"
