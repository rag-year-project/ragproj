#!/usr/bin/env bash
# Запуск одной закреплённой модели за раз в окружении с CUDA.
set -euo pipefail

if [[ $# != 5 ]]; then
    echo "usage: bash scripts/run_qwen_gpu.sh MODEL PHASE WORK_DIR CHUNKS LLAMA_SERVER" >&2
    echo "MODEL: qwen3-vl-8b | qwen3-vl-4b | qwen2.5-7b" >&2
    echo "PHASE: verify | evidence-oracle | oracle | working | full | tokens" >&2
    echo "RAG_CONTEXT_WINDOW, RAG_MAX_OUTPUT_TOKENS, RAG_STRATEGY, RAG_PROMPT," >&2
    echo "RAG_DECODING, RAG_REPAIR, RAG_CITATION_FORMAT, RAG_GPU_LAYERS, RAG_RUN_TAG" >&2
    exit 2
fi

variant=$1 phase=$2 experiment_dir=$3 chunks=$4 llama_server=$5
case "$phase" in verify|evidence-oracle|oracle|working|full|tokens) ;; *) exit 2 ;; esac
[[ "$variant" =~ ^(qwen3-vl-(8|4)b|qwen2\.5-7b)$ ]] || exit 2
context=${RAG_CONTEXT_WINDOW:-3072}
output=${RAG_MAX_OUTPUT_TOKENS:-384}
strategy=${RAG_STRATEGY:-C3}
prompt=${RAG_PROMPT:-citation-v2}
decoding=${RAG_DECODING:-scoped}
repair=${RAG_REPAIR:-yes}
citation_format=${RAG_CITATION_FORMAT:-compact}
gpu_layers=${RAG_GPU_LAYERS:-99}
port=${RAG_LLAMA_PORT:-18090}
tag=${RAG_RUN_TAG:-default}
if [[ ! "$context" =~ ^(3072|4096|8192)$ || ! "$output" =~ ^(384|768|1024|1536)$
      || ! "$strategy" =~ ^(C1|C3)$
      || ! "$prompt" =~ ^(grounded-v1|structured-v1|focused-v1|citation-v2|conditional-v3|concise-v1|fragments-(copy|id)-v1|fragments-minimal-v2)$
      || ! "$decoding" =~ ^(free|json|static|scoped|tagged)$ || ! "$repair" =~ ^(yes|no)$
      || ! "$citation_format" =~ ^(compact|expanded)$
      || ! "$gpu_layers" =~ ^([1-9]|[1-9][0-9])$
      || ! "$port" =~ ^[1-9][0-9]{0,4}$ || "$port" -gt 65535
      || ! "$tag" =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]{0,39}$ ]]; then
    echo "Недопустимая конфигурация RAG. См. docs/rag_gpu_runner.md." >&2
    exit 2
fi
weights_dir=${RAG_WEIGHTS_DIR:-"$experiment_dir/weights"}
mkdir -p "$experiment_dir" "$weights_dir"
weights_dir=$(realpath "$weights_dir")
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

export LD_LIBRARY_PATH="$(dirname "$llama_server")${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
version=$("$llama_server" --version 2>&1) || { echo "$version" >&2; exit 2; }
if [[ "$version" != *13098* || "$version" != *7b9a6d7ec* ]]; then
    echo "Требуется llama.cpp b13098 / 7b9a6d7ec" >&2
    exit 2
fi
config="$context-$output-$strategy-$prompt-$decoding-$citation_format-$repair-gpu$gpu_layers"
run_dir="$experiment_dir/$variant/$config/$tag"
runtime_format=$citation_format
if [[ "$prompt" == fragments-* ]]; then
    runtime_format=fragments
fi
weights_dir="$weights_dir/$variant"
mkdir -p "$run_dir" "$weights_dir"
# Кроме журнала, блокируем служебные файлы всей конфигурации.
exec 9>"$run_dir/.runner.lock"
flock -n 9 || { echo "Конфигурация уже запущена: $run_dir" >&2; exit 2; }
gpu_log="$run_dir/gpu-at-launch.csv"
if [[ -e "$gpu_log" ]]; then
    gpu_log=$(mktemp "$run_dir/gpu-resume.XXXXXX.csv")
fi
nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version --format=csv,noheader \
    | tee "$gpu_log"
exec 8>"$weights_dir/.download.lock"
flock 8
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
    gguf="$weights_dir/$name"
    first_file=${first_file:-$gguf}
    if [[ ! -f "$gguf" ]]; then
        curl --fail --show-error --location --retry 2 -C - \
            -o "$gguf.part" "${entries[0]}/$name?download=true"
        printf '%s  %s\n' "$sha256" "$gguf.part" | sha256sum -c
        mv "$gguf.part" "$gguf"
    fi
    printf '%s  %s\n' "$sha256" "$gguf" | sha256sum -c
done
flock -u 8
exec 8>&-

url="http://127.0.0.1:$port"
if curl --silent --fail --max-time 1 "$url/health" >/dev/null; then
    echo "Порт занят. Задайте свободный RAG_LLAMA_PORT." >&2
    exit 2
fi
server_log=$(mktemp "$run_dir/llama-server.XXXXXX.log")
props=$(mktemp "$run_dir/props.XXXXXX.tmp")
"$llama_server" -m "$first_file" --no-mmproj --jinja --alias "$variant" \
    --host 127.0.0.1 --port "$port" --ctx-size "$context" --parallel 1 --n-gpu-layers "$gpu_layers" --verbosity 4 \
    >"$server_log" 2>&1 &
server_pid=$!
trap 'kill "$server_pid" 2>/dev/null || true; wait "$server_pid" 2>/dev/null || true; rm -f "$props"' EXIT
for ((attempt=0; attempt<120; attempt++)); do
    if curl --silent --fail "$url/health" >/dev/null; then
        break
    fi
    kill -0 "$server_pid" || { tail -25 "$server_log" >&2; exit 2; }
    sleep 1
done
curl --silent --show-error --fail "$url/props" -o "$props"
if ! grep -Eq 'offloaded [1-9][0-9]*/[1-9][0-9]* layers to GPU' "$server_log"; then
    echo "CUDA offload не подтверждён журналом $server_log" >&2
    exit 2
fi
"$python" - "$variant" "$pins" "$run_dir" "$llama_server" "$props" \
    "$context" "$output" "$strategy" "$prompt" "$decoding" "$runtime_format" "$repair" "$gpu_layers" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

variant, pins, directory, server, props, window, output, strategy, prompt, decoding, fmt, repair, gpu = sys.argv[1:]
data = json.loads(Path(pins).read_text())
where = Path(directory)
template = json.loads(Path(props).read_text()).get("chat_template")
if not isinstance(template, str) or not template:
    raise SystemExit("llama.cpp /props не вернул активный шаблон диалога")
spec = data["models"][variant]
with Path(server).open("rb") as stream:
    binary = hashlib.file_digest(stream, "sha256").hexdigest()
protocol = Path("reports/rag_stabilization/gpu_diagnostic_protocol.json")
manifest = {
    **spec,
    "backend_revision": data["backend"]["revision"],
    "server_sha256": binary,
    "chat_template": hashlib.sha256(template.encode()).hexdigest(),
    "quantization": "Q4_K_M",
    "device": "CUDA",
    "server_context": int(window),
    "context_window": int(window),
    "max_output_tokens": int(output),
    "strategy": strategy,
    "prompt": prompt,
    "decoding": decoding,
    "citation_format": fmt,
    "repair": repair == "yes",
    "gpu_layers_requested": int(gpu),
    "parallel_slots": 1,
    "diagnostic_protocol_sha256": hashlib.sha256(protocol.read_bytes()).hexdigest(),
    "multimodal_projector": False,
}
target = where / "runtime.json"
if target.exists():
    if json.loads(target.read_text(encoding="utf-8")) != manifest:
        raise SystemExit("Параметры сохранённого runtime изменились. Используйте новый RAG_RUN_TAG.")
else:
    with target.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(manifest, indent=2) + "\n")
PY
if [[ ! -e "$run_dir/props.json" ]]; then
    mv -- "$props" "$run_dir/props.json"
fi

protocol=reports/rag_stabilization/gpu_diagnostic_protocol.json
common=(--chunks "$chunks" --url "$url" --context-window "$context" --max-output-tokens "$output"
        --prompt "$prompt" --decoding "$decoding" --resume --runtime-manifest "$run_dir/runtime.json"
        --timeout 120 --strategy "$strategy" --citation-format "$citation_format")
if [[ "$repair" == no ]]; then
    common+=(--no-repair)
fi
working=(--case-set open --rankings "$rankings" --retriever bm25 --generator-model "$variant")

read_ids() {
    "$python" - "$protocol" "$1" <<'PY'
import json
import sys
from pathlib import Path

path, phase = sys.argv[1:]
items = json.loads(Path(path).read_text(encoding="utf-8"))[phase]
ids = [str(item["id"]) for item in items]
if not ids or len(set(ids)) != len(ids):
    raise SystemExit(f"Неправильный диагностический набор {phase}")
print("\n".join(ids))
PY
}

verify_gate() {
    local phase=$1
    "$python" scripts/verify_rag_gpu_review.py "$phase" "$run_dir" "$protocol"
}

case "$phase" in
    evidence-oracle)
        ids=$(read_ids oracle)
        readarray -t oracle_ids <<< "$ids"
        catalog=${RAG_EVIDENCE_CATALOG:-reports/rag_generation_finalization/evidence_oracle.json}
        evidence=(--evidence-catalog "$catalog")
        if [[ -n "${RAG_EVIDENCE_PDF_ROOT:-}" ]]; then
            evidence+=(--pdf-root "$RAG_EVIDENCE_PDF_ROOT")
        fi
        "$python" scripts/run_rag_controls.py evidence-oracle "${common[@]}" "${evidence[@]}" \
            --ids "${oracle_ids[@]}" --model "$variant" --label "$variant-$config-$tag-evidence-oracle" \
            --output "$run_dir/evidence-oracle.jsonl"
        ;;
    oracle)
        ids=$(read_ids oracle)
        readarray -t oracle_ids <<< "$ids"
        "$python" scripts/run_rag_controls.py oracle "${common[@]}" --ids "${oracle_ids[@]}" \
            --model "$variant" --label "$variant-$config-$tag-oracle" --output "$run_dir/oracle.jsonl"
        ;;
    working)
        # Диагностика retrieval полезна даже при провале Oracle. Полный прогон требует оба ревью.
        ids=$(read_ids working)
        readarray -t working_ids <<< "$ids"
        "$python" scripts/run_text_rag.py "${common[@]}" "${working[@]}" \
            --ids "${working_ids[@]}" --label "$variant-$config-$tag-bm25-open" \
            --output "$run_dir/working.jsonl"
        ;;
    full)
        verify_gate oracle
        verify_gate working
        "$python" scripts/run_text_rag.py "${common[@]}" "${working[@]}" \
            --label "$variant-$config-$tag-bm25-open" --output "$run_dir/working.jsonl"
        ;;
    tokens)
        formats=(expanded compact)
        if [[ "$prompt" == fragments-* ]]; then
            formats=(fragments)
        fi
        "$python" scripts/study_rag_context.py --chunks "$chunks" --output "$run_dir/tokens" \
            tokenizer --rankings "$rankings" --url "$url" --model-id "$variant" \
            --context-window "$context" --reserved-output "$output" --prompt "$prompt" --strategies C1 C3 --formats "${formats[@]}"
        ;;
esac
