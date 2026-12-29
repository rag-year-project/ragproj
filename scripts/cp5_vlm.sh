#!/usr/bin/env bash
# Start the pinned loopback server from the project root (Linux/WSL).
set -euo pipefail
if [[ ${1:-} == managed ]]; then
    # The Windows owner holds stdin open. EOF also covers closing the console.
    bash "$0" cuda </dev/null &
    child=$!
    cleanup() {
        trap - EXIT INT TERM HUP
        kill -TERM "$child" 2>/dev/null || true
        wait "$child" || true
    }
    trap cleanup EXIT INT TERM HUP
    while kill -0 "$child" 2>/dev/null; do
        if read -r -t 1; then break; else rc=$?; fi
        if (( rc <= 128 )); then break; fi
    done
    exit 0
fi
base=${CP5_LLAMA_ROOT:-"$HOME/rag-gpu-local"}
server="$base/backend/llama-b13098/llama-server"
model="$base/weights/Qwen3VL-8B-Instruct-Q4_K_M.gguf"
projector=outputs/cp5-models/mmproj-Qwen3VL-8B-Instruct-Q8_0.gguf
export LD_LIBRARY_PATH="$base/backend/libgomp/usr/lib/x86_64-linux-gnu:$base/backend/cudart-llama-b13098-bin-ubuntu-cuda-12.8-x64:/usr/lib/wsl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
printf '%s  %s\n' 67d1659bfe71b89d50b45a4ad1a9e5b997e5bb16ce5da66a6a6167abd569e9e2 "$model" \
    c6ba85508d82f42590e6eb77d5340369ab6fecf107a7561d809523d8aa5f3bfd "$projector" | sha256sum --check
"$server" --version 2>&1 | grep 7b9a6d7ec
case "${1:-cuda}" in
    check) nvidia-smi -L; exit 0 ;;
    cuda) flags=(-ngl 99 -t 4 -b 512 -ub 256) ;;
    cpu) flags=(-ngl 0 --no-mmproj-offload --no-repack -t 6 -b 256 -ub 128) ;;
    *) exit 2 ;;
esac
exec "$server" -m "$model" --mmproj "$projector" --jinja --offline \
    --host 127.0.0.1 --port 18085 --image-min-tokens 1024 --image-max-tokens 1024 \
    -c 4096 -np 1 "${flags[@]}"
