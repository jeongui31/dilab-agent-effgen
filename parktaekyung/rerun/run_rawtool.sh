#!/usr/bin/env bash
# Raw + tool runs (rerun/rawtool.py). Starts 3B on GPU 1 with standard function calling,
# unless a server already answers on the port. Only user2's own vLLM is touched.
#   (SimpleQA only: read -rs TAVILY_API_KEY && export TAVILY_API_KEY)
#   bash rerun/run_rawtool.sh                                   # 5-item check only
#   FULL=1 nohup bash rerun/run_rawtool.sh > rawtool.log 2>&1 &  # full run
set -u
cd "$(dirname "$0")/.."
PY=.venv-effgen/bin/python
MODEL=${MODEL:-Qwen/Qwen2.5-3B-Instruct}
PORT=${PORT:-8001}
GPU=${GPU:-1}
OUT=${OUT:-results_rawtool3}
BENCH=${BENCH:-math500,bb_easy,gsmhard}
case ",$BENCH," in *,simpleqa,*)
  if [ -z "${TAVILY_API_KEY:-}" ]; then echo "TAVILY_API_KEY is not set (needed for SimpleQA)"; exit 1; fi;; esac

if ! curl -sf "127.0.0.1:$PORT/v1/models" >/dev/null; then
  echo "== start $MODEL on GPU $GPU, port $PORT $(date)"
  pkill -u user2 -f "vllm serve" ; sleep 30
  CUDA_VISIBLE_DEVICES=$GPU VLLM_USE_FLASHINFER_SAMPLER=0 nohup .venv-vllm/bin/vllm serve "$MODEL" \
    --port "$PORT" --max-model-len 32768 --enable-auto-tool-choice --tool-call-parser hermes \
    > logs/vllm_rawtool.log 2>&1 &
  until curl -sf "127.0.0.1:$PORT/v1/models" >/dev/null; do sleep 20; done
fi

if [ -z "${FULL:-}" ]; then
  echo "== check: 5 items per bench $(date)"
  $PY -u rerun/rawtool.py --port "$PORT" --model "$MODEL" --bench "$BENCH" --n 5 --out "${OUT}_check" || exit 1
  exit 0
fi
echo "== full $(date)"
$PY -u rerun/rawtool.py --port "$PORT" --model "$MODEL" --bench "$BENCH" --out "$OUT" || exit 1
echo "== all done $(date)"
