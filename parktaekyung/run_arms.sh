#!/usr/bin/env bash
# EffGen components switched on (components_on.py), four arms, one per server:
#   :8001 on_sys_react    prompt optimizer on the system prompt, text ReAct
#   :8002 on_sys_native   prompt optimizer on the system prompt, native tool calls
#   :8003 on_q_react      prompt optimizer on the task (Algorithm 1), text ReAct
#   :8004 on_q_native     prompt optimizer on the task (Algorithm 1), native tool calls
# Each arm runs the five sets in turn, at the same sizes as the FULL=1 run, so
# records.py compares like with like. Servers must already be up (run_all.sh).
#   bash run_arms.sh             full
#   N=5 bash run_arms.sh         first 5 samples of each, to check the pipeline
set -euo pipefail
cd "$(dirname "$0")"
unset EFFGEN_BASE_URL OPENAI_BASE_URL OPENAI_API_BASE || true
N_ARG="${N:+--n $N}"
mkdir -p logs

for port in 8001 8002 8003 8004; do
  curl -sf "http://127.0.0.1:$port/v1/models" >/dev/null || { echo "no server on :$port; run run_all.sh first"; exit 1; }
done

run() {  # run <name> <port> <compress> <tool-mode> <bench> [extra args]
  .venv-effgen/bin/python run_cell.py --bench "$5" --port "$2" --full \
    --components on --compress "$3" --tool-mode "$4" --system "$1" $N_ARG "${@:6}" \
    > "logs/$1_$5.log" 2>&1 || echo "$1 $5 failed (see logs/$1_$5.log)"
}
ARMS=("on_sys_react 8001 sys react" "on_sys_native 8002 sys native"
      "on_q_react 8003 query react" "on_q_native 8004 query native")

# Phase 1: the four sets with no web search, the four arms in parallel.
pids=()
for a in "${ARMS[@]}"; do
  ( for b in math500 bb_easy longmemeval arc_c; do run $a "$b"; done ) & pids+=($!)
done
wait "${pids[@]}"

# Phase 2: SimpleQA, one arm at a time with few requests at once, retrying the
# items whose web search failed (retry_search.sh). The free search backend
# refuses many requests, and four arms searching together made it worse.
for a in "${ARMS[@]}"; do
  set -- $a
  bash retry_search.sh results "$1" --bench simpleqa --port "$2" --full \
    --components on --compress "$3" --tool-mode "$4" $N_ARG
done

.venv-effgen/bin/python report.py --system effgen,on_sys_react,on_sys_native,on_q_react,on_q_native \
  | tee logs/report_arms.txt
