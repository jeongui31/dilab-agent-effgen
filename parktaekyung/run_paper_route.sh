#!/usr/bin/env bash
# The paper's routing rule (Algorithm 1: C(q) >= 7 -> decompose, else single),
# with the prompt optimizer on the system prompt and memory on (components_on.py).
#   :8001 paper_q_react      C(q) on the question,       text ReAct     all five sets
#   :8002 paper_q_native     C(q) on the question,       native calls   all five sets
#   :8003 paper_full_react   C(q) on the whole prompt,   text ReAct     LongMemEval only
#   :8004 paper_full_native  C(q) on the whole prompt,   native calls   LongMemEval only
# The two scopes differ only on LongMemEval (history pasted in the prompt); on
# the other sets every item scores below 7 either way, so they are run once.
# Each cell writes routing.jsonl: the score and decision for every item.
#   bash run_paper_route.sh        N=5 bash run_paper_route.sh
set -euo pipefail
cd "$(dirname "$0")"
unset EFFGEN_BASE_URL OPENAI_BASE_URL OPENAI_API_BASE || true
N_ARG="${N:+--n $N}"
mkdir -p logs

run() {  # run <name> <port> <route> <tool-mode> <bench> [extra args]
  .venv-effgen/bin/python run_cell.py --bench "$5" --port "$2" --full \
    --components on --compress sys --route "$3" --tool-mode "$4" --system "$1" $N_ARG "${@:6}" \
    > "logs/$1_$5.log" 2>&1 || echo "$1 $5 failed (see logs/$1_$5.log)"
}

# Phase 1: no web search, all four arms at once.
pids=()
( for b in math500 bb_easy longmemeval arc_c; do run paper_q_react 8001 paper-q react "$b"; done ) & pids+=($!)
( for b in math500 bb_easy longmemeval arc_c; do run paper_q_native 8002 paper-q native "$b"; done ) & pids+=($!)
run paper_full_react  8003 paper-full react  longmemeval & pids+=($!)
run paper_full_native 8004 paper-full native longmemeval & pids+=($!)
wait "${pids[@]}"

# Phase 2: SimpleQA, only once no other job is searching (the free search
# backend refuses requests when many arrive together). Skipped in an N= test.
if [ -z "${N:-}" ]; then
  while pgrep -f "run_arms.sh|retry_search.sh" >/dev/null; do sleep 60; done
  bash retry_search.sh results paper_q_react  --bench simpleqa --port 8001 --full \
    --components on --compress sys --route paper-q --tool-mode react
  bash retry_search.sh results paper_q_native --bench simpleqa --port 8002 --full \
    --components on --compress sys --route paper-q --tool-mode native
fi

# How often each cell decomposed
for f in results/Qwen_Qwen2.5-3B-Instruct/*/paper_*/routing.jsonl; do
  echo "$f: $(grep -c '"sub_agents": true' "$f") of $(wc -l < "$f") decomposed"
done
.venv-effgen/bin/python report.py --system effgen,paper_q_react,paper_q_native,paper_full_react,paper_full_native \
  2>/dev/null | tee logs/report_paper_route.txt
