#!/usr/bin/env bash
# Four vLLM servers (one per 24GB GPU), then the five benchmarks in parallel.
#   bash run_all.sh                    full sets on GPUs 0 1 2 3
#   N=5 bash run_all.sh                first 5 samples of each, to check the pipeline
#   GPUS="4 5 6 7" bash run_all.sh     use other GPU indices (exactly four)
#   FULL=1 bash run_all.sh             MATH-500 500 and ARC-C 1,172 via the harness loaders
set -euo pipefail
cd "$(dirname "$0")"
MODEL=Qwen/Qwen2.5-3B-Instruct
N_ARG="${N:+--n $N} ${FULL:+--full}"
read -r -a G <<< "${GPUS:-0 1 2 3}"
[ "${#G[@]}" -eq 4 ] || { echo "GPUS must list exactly four indices"; exit 1; }
mkdir -p logs

# The harness refuses to run while any of these is set (live.py, check_endpoint_env).
unset EFFGEN_BASE_URL OPENAI_BASE_URL OPENAI_API_BASE || true

# vLLM builds FlashInfer kernels at start-up and needs `ninja`, which pip put in
# .venv-vllm/bin; that folder is not on PATH when the env is not activated.
# The FlashInfer sampler is also turned off (vLLM's PyTorch sampler is used).
# Without these the server died with "No such file or directory: 'ninja'".
export PATH="$PWD/.venv-vllm/bin:$PATH"
export VLLM_USE_FLASHINFER_SAMPLER=0

# --- servers: as in effGen docs/models/openai-compatible.md, one per GPU, plus
# the two flags vLLM needs to accept tool_choice="auto". effGen v1.3.0 sends its
# tools natively; without them every call that offers a tool gets HTTP 400 and
# every tool-using set scores 0. Qwen2.5 uses the hermes tool-call format.
for i in 0 1 2 3; do
  port=$((8001 + i))
  if ! curl -sf "http://127.0.0.1:$port/v1/models" >/dev/null; then
    CUDA_VISIBLE_DEVICES=${G[$i]} nohup .venv-vllm/bin/vllm serve "$MODEL" --port "$port" \
      --enable-auto-tool-choice --tool-call-parser hermes \
      > "logs/vllm_gpu${G[$i]}.log" 2>&1 &
  fi
done
for port in 8001 8002 8003 8004; do
  until curl -sf "http://127.0.0.1:$port/v1/models" >/dev/null; do sleep 5; done
  echo "server on :$port ready"
done

# --- runs: GPU2 takes SimpleQA (50) then ARC-C; the rest one each
run() { .venv-effgen/bin/python run_cell.py --bench "$1" --port "$2" $N_ARG > "logs/$1.log" 2>&1; }
# Wait only for the runs: a bare `wait` would also wait for the vLLM servers
# started above, which never exit, and the report below would never print.
pids=()
run math500     8001 & pids+=($!)
run bb_easy     8002 & pids+=($!)
( run simpleqa  8003; run arc_c 8003 ) & pids+=($!)
run longmemeval 8004 & pids+=($!)
wait "${pids[@]}"

.venv-effgen/bin/python report.py | tee logs/report.txt
echo "servers are still up; stop them with:  pkill -f 'vllm serve'"
