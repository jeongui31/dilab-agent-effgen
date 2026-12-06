#!/usr/bin/env bash
# Raw Model / paper EffGen / public-code EffGen under the same conditions.
# One system per GPU, the benchmarks one after another on each:
#   GPU0 :8001 raw      all five (Raw never searches, SimpleQA included)
#   GPU1 :8002 paper    MATH-500, BB-Easy, LongMemEval, ARC-C
#   GPU2 :8003 public   the same four
# SimpleQA for the two EffGen systems runs after, together, when TAVILY_API_KEY is set.
#   N=5 bash rerun/run_rerun.sh        check, into results_rerun_test/
#   bash rerun/run_rerun.sh            full run, into results_rerun/ (resumes)
set -euo pipefail
cd "$(dirname "$0")/.."
unset EFFGEN_BASE_URL OPENAI_BASE_URL OPENAI_API_BASE || true

if [ -n "${N:-}" ]; then ROOT=results_rerun_test; else ROOT=results_rerun; fi
mkdir -p logs/rerun

if pgrep -f "run_cell.py|rerun/run_one.py" >/dev/null; then
  echo "another benchmark run is using the servers; stop it first"; exit 1
fi

export PATH="$PWD/.venv-vllm/bin:$PATH" VLLM_USE_FLASHINFER_SAMPLER=0
for i in 0 1 2; do
  port=$((8001 + i))
  curl -sf "127.0.0.1:$port/v1/models" >/dev/null && continue
  used=$(nvidia-smi -i "$i" --query-gpu=memory.used --format=csv,noheader,nounits)
  if [ "$used" -gt 1000 ]; then
    echo "GPU $i is busy (${used} MiB) and :$port is down; not starting a server"; exit 1
  fi
  CUDA_VISIBLE_DEVICES=$i nohup .venv-vllm/bin/vllm serve Qwen/Qwen2.5-3B-Instruct --port "$port" \
    --enable-auto-tool-choice --tool-call-parser hermes > "logs/vllm_gpu$i.log" 2>&1 &
done
for port in 8001 8002 8003; do
  tries=0
  until curl -sf "127.0.0.1:$port/v1/models" >/dev/null; do
    tries=$((tries + 1))
    if [ "$tries" -gt 120 ]; then echo "server :$port did not come up in 10 min"; exit 1; fi
    sleep 5
  done
  echo "server :$port ready"
done

.venv-effgen/bin/python rerun/make_samples.py

arm() {  # arm <system> <port> <bench...>
  local system=$1 port=$2; shift 2
  local b
  for b in "$@"; do
    .venv-effgen/bin/python rerun/run_one.py --system "$system" --bench "$b" --port "$port" \
      --results "$ROOT" ${N:+--n $N} > "logs/rerun/${ROOT}_${system}_${b}.log" 2>&1 \
      && echo "done   $system $b" \
      || echo "FAILED $system $b (logs/rerun/${ROOT}_${system}_${b}.log)"
  done
}

pids=()
arm raw    8001 math500 bb_easy longmemeval arc_c simpleqa & pids+=($!)
arm paper  8002 math500 bb_easy longmemeval arc_c          & pids+=($!)
arm public 8003 math500 bb_easy longmemeval arc_c          & pids+=($!)
wait "${pids[@]}"

# SimpleQA for the two EffGen systems, together, sharing one search cache.
if [ -n "${TAVILY_API_KEY:-}" ]; then
  pids=()
  arm paper  8002 simpleqa & pids+=($!)
  arm public 8003 simpleqa & pids+=($!)
  wait "${pids[@]}"
else
  echo "TAVILY_API_KEY not set: SimpleQA for paper/public skipped"
fi

.venv-effgen/bin/python rerun/report.py --results "$ROOT" | tee "logs/rerun/report_${ROOT}.txt"
