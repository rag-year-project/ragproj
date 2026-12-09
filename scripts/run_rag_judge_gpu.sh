#!/usr/bin/env bash
# Независимый локальный судья и калибровка RAGAS 0.4.4.
set -euo pipefail

if [[ $# -lt 2 || $# -gt 3 || ! -x "$2" ]]; then
    echo "usage: bash scripts/run_rag_judge_gpu.sh WORK_DIR LLAMA_SERVER [ANSWERS.jsonl]" >&2
    exit 2
fi
mkdir -p "$1"
work=$(realpath "$1")
server=$(realpath "$2")
input=
if [[ $# == 3 ]]; then
    input=$(realpath -e "$3")
fi
cd "$(dirname "$0")/.."
exec 9>"$work/.judge.lock"
flock -n 9 || { echo "Судья уже запущен: $work" >&2; exit 2; }

export LD_LIBRARY_PATH="$(dirname "$server")${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
version=$("$server" --version 2>&1)
[[ "$version" == *13098* && "$version" == *7b9a6d7ec* ]] || {
    echo "Требуется llama.cpp b13098 / 7b9a6d7ec" >&2
    exit 2
}
nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version --format=csv \
    >"$work/gpu.csv"
judge_layers=${RAG_JUDGE_GPU_LAYERS:-99}
[[ "$judge_layers" =~ ^([1-9]|[1-9][0-9])$ ]] || exit 2
judge_port=18091
embedding_port=18092
judge_context=16384
for port in "$judge_port" "$embedding_port"; do
    if curl -sS --max-time 1 --noproxy '*' "http://127.0.0.1:$port/health" >/dev/null 2>&1; then
        echo "Порт $port уже занят" >&2
        exit 2
    fi
done

uv=${RAG_UV:-uv}
python="$work/venv/bin/python"
[[ -x "$python" ]] || "$uv" venv --python 3.12 "$work/venv"
if [[ ! -s "$work/requirements.lock" ]]; then
    cp scripts/rag_judge_requirements.txt "$work/requirements.in"
    "$uv" pip compile --python "$python" --generate-hashes "$work/requirements.in" \
        -o "$work/requirements.lock"
fi
"$uv" pip sync --python "$python" --require-hashes "$work/requirements.lock"
diff -u scripts/rag_judge_requirements.txt <("$uv" pip freeze --python "$python")

fetch() {
    local repo=$1 revision=$2 name=$3 sha=$4 file
    file="$work/weights/$name"
    mkdir -p "$work/weights"
    if [[ ! -f "$file" ]]; then
        curl --fail --silent --show-error --location --retry 2 -C - \
            -o "$file.part" "https://huggingface.co/$repo/resolve/$revision/$name?download=true"
        printf '%s  %s\n' "$sha" "$file.part" | sha256sum -c
        mv "$file.part" "$file"
    fi
    printf '%s  %s\n' "$sha" "$file" | sha256sum -c
}

case "${RAG_JUDGE_MODEL:-mistral-nemo}" in
    mistral-nemo)
        judge_model=mistral-nemo-instruct-2407-q4_k_m
        judge_repo=bartowski/Mistral-Nemo-Instruct-2407-GGUF
        judge_file=Mistral-Nemo-Instruct-2407-Q4_K_M.gguf
        judge_rev=a2dd64a0a76ea1bdb2bb6ab6fa5496b003c7c908
        judge_sha=7c1a10d202d8788dbe5628dc962254d10654c853cae6aaeca0618f05490d4a46
        ;;
    gemma-3-12b)
        judge_model=gemma-3-12b-it-q4_k_m
        judge_repo=bartowski/google_gemma-3-12b-it-GGUF
        judge_file=google_gemma-3-12b-it-Q4_K_M.gguf
        judge_rev=648e3a36a77c8a9f12d86e741f9dcb9089c769c4
        judge_sha=fc57f67efa46d711c346e587cbef7d049e95f3df8db2eb2271153343ef0acc7b
        ;;
    *)
        echo "RAG_JUDGE_MODEL: mistral-nemo | gemma-3-12b" >&2
        exit 2
        ;;
esac
embedding_model=bge-m3-q8_0
embedding_file=bge-m3-q8_0.gguf
embedding_rev=9eba04c5d75ba5a1595e45de734d36bef4e5cb98
embedding_sha=aa473d51f451a22f0fcf39ba3330c14bed38a385712b1113440f69df4047a173
fetch "$judge_repo" "$judge_rev" "$judge_file" "$judge_sha"
fetch ggml-org/bge-m3-Q8_0-GGUF "$embedding_rev" "$embedding_file" "$embedding_sha"

pids=()
cleanup() {
    for pid in "${pids[@]}"; do
        kill "$pid" 2>/dev/null || true
        wait "$pid" 2>/dev/null || true
    done
}
trap cleanup EXIT
judge_log=$(mktemp "$work/judge.XXXXXX.log")
embedding_log=$(mktemp "$work/embedding.XXXXXX.log")
"$server" -m "$work/weights/$judge_file" --jinja --no-mmproj --alias "$judge_model" \
    --host 127.0.0.1 --port "$judge_port" --ctx-size "$judge_context" --parallel 1 \
    --n-gpu-layers "$judge_layers" --verbosity 4 >"$judge_log" 2>&1 &
pids+=("$!")
"$server" -m "$work/weights/$embedding_file" --alias "$embedding_model" --embeddings \
    --pooling cls --host 127.0.0.1 --port "$embedding_port" --ctx-size 8192 --parallel 1 \
    --n-gpu-layers 0 >"$embedding_log" 2>&1 &
pids+=("$!")

wait_ready() {
    local port=$1 pid=$2 logfile=$3
    for ((attempt=0; attempt<120; attempt++)); do
        if ! kill -0 "$pid" 2>/dev/null; then
            tail -30 "$logfile" >&2
            return 1
        fi
        if curl -fsS --noproxy '*' --max-time 1 "http://127.0.0.1:$port/health" >/dev/null 2>&1; then
            return 0
        fi
        sleep 1
    done
    tail -30 "$logfile" >&2
    return 1
}
wait_ready "$judge_port" "${pids[0]}" "$judge_log"
wait_ready "$embedding_port" "${pids[1]}" "$embedding_log"
grep -E 'offloaded [1-9][0-9]*/[1-9][0-9]* layers to GPU' "$judge_log"
printf '%s\n' "$version" "$judge_rev $judge_sha" "$embedding_rev $embedding_sha" \
    "judge_gpu_layers=$judge_layers" "judge_context=$judge_context" \
    "embedding_context=8192" "embedding_pooling=cls" >"$work/runtime.txt"
sha256sum "$server" "$work/requirements.lock" >>"$work/runtime.txt"

args=(--judge-url "http://127.0.0.1:$judge_port/v1" --judge-model "$judge_model"
      --judge-revision "$judge_sha" --embedding-url "http://127.0.0.1:$embedding_port/v1"
      --embedding-model "$embedding_model" --embedding-revision "$embedding_sha")
# Каждая попытка сохраняет калибровку и использует её для оценки в этой же сессии.
attempt=$(mktemp -d "$work/attempt.XXXXXX")
echo "Калибровка и результаты: $attempt"
export PYTHONPATH=src
"$python" scripts/calibrate_rag_judge.py "${args[@]}" --output "$attempt/calibration.json"
if [[ -n "$input" ]]; then
    "$python" scripts/evaluate_rag_answers.py "$input" "${args[@]}" \
        --calibration "$attempt/calibration.json" \
        --output "$attempt/metrics.json" --expert-queue "$attempt/expert_review.jsonl"
fi
