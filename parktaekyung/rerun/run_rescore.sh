#!/usr/bin/env bash
# Re-score saved records (no model re-run): MATH with Math-Verify, SimpleQA with the SimpleQA
# paper's LLM grader on a local judge. Touches only processes this script starts.
#   bash rerun/run_rescore.sh                              # MATH self-test + MATH (no GPU)
#   JUDGE=1 nohup bash rerun/run_rescore.sh > rescore.log 2>&1 &   # also SimpleQA
# Judge: Qwen/Qwen2.5-32B-Instruct on GPUs $JUDGE_GPUS (default 2,3; never 4-7), port 8032.
# If a server already answers on the port it is used and left running.
set -u
cd "$(dirname "$0")/.."
VENV=.venv-score
if [ ! -x $VENV/bin/python ]; then
  echo "== make $VENV with Math-Verify (separate from .venv-effgen, which stays as it is)"
  .venv-effgen/bin/python -m venv $VENV || exit 1
  $VENV/bin/pip install -q "math-verify[antlr4_13_2]" || exit 1
fi
echo "== MATH self-test"
$VENV/bin/python rerun/rescore.py --selftest || exit 1
echo "== MATH rescoring"
$VENV/bin/python rerun/rescore.py --math || exit 1
[ -z "${JUDGE:-}" ] && exit 0

JUDGE_MODEL=${JUDGE_MODEL:-Qwen/Qwen2.5-32B-Instruct}
JUDGE_PORT=${JUDGE_PORT:-8032}
JUDGE_GPUS=${JUDGE_GPUS:-2,3}
case ",$JUDGE_GPUS," in *,4,*|*,5,*|*,6,*|*,7,*) echo "GPUs 4-7 are not ours"; exit 1;; esac
STARTED=""
if ! curl -sf "127.0.0.1:$JUDGE_PORT/v1/models" >/dev/null; then
  # the model must already be on disk (the shared disk is nearly full: no 65 GB download)
  HUB=${HF_HUB_CACHE:-${HF_HOME:-$HOME/.cache/huggingface}/hub}
  if [ ! -d "$HUB/models--${JUDGE_MODEL//\//--}" ] && [ -z "${JUDGE_ALLOW_DOWNLOAD:-}" ]; then
    echo "$JUDGE_MODEL is not in $HUB; not downloading it (set JUDGE_ALLOW_DOWNLOAD=1 to allow)"; exit 1
  fi
  # every judge GPU must be free, so the judge cannot collide with another job
  for g in ${JUDGE_GPUS//,/ }; do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$g" | tr -d ' ')
    if [ "${used:-99999}" -gt 2000 ]; then
      echo "GPU $g is in use (${used} MiB). Free it first; nothing was started."; exit 1
    fi
  done
  TP=$(echo "$JUDGE_GPUS" | tr ',' '\n' | wc -l)
  echo "== start judge $JUDGE_MODEL on GPUs $JUDGE_GPUS (tp $TP), port $JUDGE_PORT $(date)"
  mkdir -p logs
  CUDA_VISIBLE_DEVICES=$JUDGE_GPUS VLLM_USE_FLASHINFER_SAMPLER=0 nohup .venv-vllm/bin/vllm serve "$JUDGE_MODEL" \
    --port "$JUDGE_PORT" --tensor-parallel-size "$TP" --max-model-len 8192 > logs/vllm_judge.log 2>&1 &
  STARTED=$!
  until curl -sf "127.0.0.1:$JUDGE_PORT/v1/models" >/dev/null; do
    sleep 20
    if ! kill -0 "$STARTED" 2>/dev/null; then echo "judge server stopped; see logs/vllm_judge.log"; exit 1; fi
  done
fi
echo "== SimpleQA rescoring $(date)"
$VENV/bin/python rerun/rescore.py --simpleqa --judge-port "$JUDGE_PORT" --judge-model "$JUDGE_MODEL"
if [ -n "$STARTED" ]; then echo "== stop the judge this script started"; kill "$STARTED"; fi
echo "== all done $(date)"
