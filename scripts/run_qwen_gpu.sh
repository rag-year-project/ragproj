#!/usr/bin/env bash
# Запуск одной закреплённой модели за раз в окружении с CUDA.
set -euo pipefail

if [[ $# != 5 ]]; then
    echo "usage: bash scripts/run_qwen_gpu.sh MODEL PHASE WORK_DIR CHUNKS LLAMA_SERVER" >&2
    echo "MODEL: qwen3-vl-8b | qwen3-vl-4b | qwen2.5-7b" >&2
    echo "PHASE: verify | oracle | working | full | tokens" >&2
    exit 2
fi

variant=$1 phase=$2 experiment_dir=$3 chunks=$4 llama_server=$5
case "$phase" in verify|oracle|working|full|tokens) ;; *) exit 2 ;; esac
[[ "$variant" =~ ^(qwen3-vl-(8|4)b|qwen2\.5-7b)$ ]] || exit 2
mkdir -p "$experiment_dir"
experiment_dir=$(realpath "$experiment_dir")
chunks=$(realpath "$chunks")
llama_server=$(realpath "$llama_server")
cd "$(dirname "$0")/.."

python=${RAG_PYTHON:-.venv/bin/python}
pins=reports/rag_stabilization/model_pins.json
rankings=reports/rag_mvp/offline/open_rankings.jsonl.gz
bank=data/meta/benchmark_pilot_v1/development_validation.jsonl
printf '%s  %s\n' \
    deeb1181ad60145ca79f87b4b7e3e312efdf6a066422ce23a497446ee22d095e "$chunks" \
    ea327511d47c8c72e64887f2888299367293af39da15a9f6f1a17b1ec69c8b73 data/jsons/v2/corpus_pages.jsonl \
    1af86cf9f1303e0c87aa0c296de0464e1c49dd77ce7fa75c9d1de20a9ce3e103 "$rankings" \
    3c3b9afff4241809248b02c4f5962c399c06a35c0147277ab161146d26ab656a "$bank" | sha256sum -c
if [[ "$phase" == verify ]]; then
    exit 0
fi

version=$("$llama_server" --version 2>&1)
if [[ "$version" != *13098* || "$version" != *7b9a6d7ec* ]]; then
    echo "Требуется llama.cpp b13098 / 7b9a6d7ec" >&2
    exit 2
fi
run_dir="$experiment_dir/$variant"
mkdir -p "$run_dir/weights"
nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version --format=csv,noheader \
    | tee "$run_dir/gpu-at-launch.csv"
meta=$("$python" - "$variant" "$pins" <<'PY'
import json
import sys

variant, path = sys.argv[1:]
pins = json.load(open(path, encoding="utf-8"))
spec = pins["models"][variant]
print(f'https://huggingface.co/{spec["repository"]}/resolve/{spec["model_revision"]}')
for name, sha256 in spec["weights"].items():
    print(name, sha256)
PY
)
readarray -t entries <<< "$meta"
first_file=
for entry in "${entries[@]:1}"; do
    read -r name sha256 <<< "$entry"
    gguf="$run_dir/weights/$name"
    first_file=${first_file:-$gguf}
    if [[ ! -f "$gguf" ]]; then
        curl --fail --show-error --location --retry 2 -C - \
            -o "$gguf.part" "${entries[0]}/$name?download=true"
        printf '%s  %s\n' "$sha256" "$gguf.part" | sha256sum -c
        mv "$gguf.part" "$gguf"
    fi
    printf '%s  %s\n' "$sha256" "$gguf" | sha256sum -c
done

port=${RAG_LLAMA_PORT:-18090}
url="http://127.0.0.1:$port"
if curl --silent --fail --max-time 1 "$url/health" >/dev/null; then
    echo "Порт занят. Задайте свободный RAG_LLAMA_PORT." >&2
    exit 2
fi
server_log=$(mktemp "$run_dir/llama-server.XXXXXX.log")
"$llama_server" -m "$first_file" --no-mmproj --jinja --alias "$variant" \
    --host 127.0.0.1 --port "$port" --ctx-size 4096 --parallel 1 --n-gpu-layers 99 \
    >"$server_log" 2>&1 &
server_pid=$!
trap 'kill "$server_pid" 2>/dev/null || true; wait "$server_pid" 2>/dev/null || true' EXIT
for ((attempt=0; attempt<120; attempt++)); do
    if curl --silent --fail "$url/health" >/dev/null; then
        break
    fi
    kill -0 "$server_pid" || { tail -25 "$server_log" >&2; exit 2; }
    sleep 1
done
curl --silent --show-error --fail "$url/props" -o "$run_dir/props.json"
if ! grep -Eq 'offloaded [1-9][0-9]*/[1-9][0-9]* layers to GPU' "$server_log"; then
    echo "CUDA offload не подтверждён журналом $server_log" >&2
    exit 2
fi
"$python" - "$variant" "$pins" "$run_dir" "$llama_server" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

variant, pins, directory, server = sys.argv[1:]
data = json.loads(Path(pins).read_text())
where = Path(directory)
template = json.loads((where / "props.json").read_text()).get("chat_template")
if not isinstance(template, str) or not template:
    raise SystemExit("llama.cpp /props не вернул активный шаблон диалога")
spec = data["models"][variant]
with Path(server).open("rb") as stream:
    binary = hashlib.file_digest(stream, "sha256").hexdigest()
manifest = {
    **spec,
    "backend_revision": data["backend"]["revision"],
    "server_sha256": binary,
    "chat_template": hashlib.sha256(template.encode()).hexdigest(),
    "quantization": "Q4_K_M",
    "device": "CUDA",
    "server_context": 4096,
    "gpu_layers_requested": 99,
    "parallel_slots": 1,
    "multimodal_projector": False,
}
(where / "runtime.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
PY

common=(--chunks "$chunks" --url "$url" --context-window 3072 --max-output-tokens 384
        --prompt citation-v2 --decoding scoped --resume --runtime-manifest "$run_dir/runtime.json"
        --timeout 120)
oracle_ids=(5 6 8 14)
working_ids=(PB-L001 PB-L003 PB-L004 PB-L048)

verify_gate() {
    local gate=$1 log=$2
    shift 2
    "$python" - "$run_dir/$gate" "$run_dir/$log" "$@" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

gate, log = map(Path, sys.argv[1:3])
ids = set(sys.argv[3:])
with log.open("rb") as stream:
    prefix = [stream.readline() for _ in ids]
expected = hashlib.sha256(b"".join(prefix)).hexdigest()
entries = dict(line.split(maxsplit=1)[::-1] for line in gate.read_text().splitlines())
if entries.get(log.name) != expected:
    raise SystemExit(f"Не подтверждён SHA-256 журнала {log.name}")
rows = [json.loads(line) for line in prefix]
if ({row["q_id"] for row in rows} != ids
        or any(row["response"] is None or row["technical_error"] for row in rows)):
    raise SystemExit(f"Не пройден структурный порог для {log.name}")
PY
}
case "$phase" in
    oracle)
        "$python" scripts/run_rag_controls.py oracle "${common[@]}" --ids "${oracle_ids[@]}" \
            --model "$variant" --label "$variant-oracle-scoped" --output "$run_dir/oracle.jsonl"
        ;;
    working|full)
        # Проверка Oracle требует отдельного содержательного просмотра записанных ответов.
        verify_gate oracle-approved.sha256 oracle.jsonl "${oracle_ids[@]}"
        working=(--case-set open --rankings "$rankings" --retriever bm25
                 --generator-model "$variant" --citation-format compact)
        if [[ "$phase" == full ]]; then
            for strategy in C3 C1; do
                verify_gate working-approved.sha256 "working-$strategy.jsonl" "${working_ids[@]}"
            done
            "$python" scripts/run_text_rag.py "${common[@]}" "${working[@]}" \
                --strategy C3 --label "$variant-bm25-C3-open" --output "$run_dir/working-C3.jsonl"
        else
            for strategy in C3 C1; do
                "$python" scripts/run_text_rag.py "${common[@]}" "${working[@]}" \
                    --ids "${working_ids[@]}" --strategy "$strategy" \
                    --label "$variant-bm25-$strategy-open" --output "$run_dir/working-$strategy.jsonl"
            done
        fi
        ;;
    tokens)
        "$python" scripts/study_rag_context.py --chunks "$chunks" --output "$run_dir/tokens" \
            tokenizer --rankings "$rankings" --url "$url" --model-id "$variant" \
            --context-window 3072 --reserved-output 384 --prompt citation-v2 --strategies C1 C3
        ;;
esac
