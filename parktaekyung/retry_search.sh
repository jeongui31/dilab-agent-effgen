#!/usr/bin/env bash
# SimpleQA with retries of the items whose web search failed. Written by us.
#   bash retry_search.sh <results_root> <system> <run_cell.py args...>
# Runs the cell, then up to PASSES times: drop the items with a failed search
# (and the cached failures) and run again; resume re-runs only those items.
# Leaves the cell complete; items still failing after the last pass stay in
# and are counted on the last line.  CONC = requests at once (default 2).
#   bash retry_search.sh results effgen --bench simpleqa --port 8003
#   bash retry_search.sh results_simpleqa500 effgen --bench simpleqa --port 8003 --samples data/samples/simpleqa_500.jsonl
set -euo pipefail
cd "$(dirname "$0")"
root=$1; system=$2; shift 2
log="logs/retry_${system}_$(basename "$root").log"
mkdir -p logs
unset EFFGEN_BASE_URL OPENAI_BASE_URL OPENAI_API_BASE || true

for pass in $(seq 0 "${PASSES:-3}"); do
  .venv-effgen/bin/python run_cell.py "$@" --results "$root" --system "$system" \
    --concurrency "${CONC:-2}" >> "$log" 2>&1
  left=$(.venv-effgen/bin/python drop_failed_searches.py "$root" "$system" count)
  echo "$system ($root) pass $pass: $left"
  [[ $left == 0\ of* ]] && break
  [ "$pass" -lt "${PASSES:-3}" ] || break
  .venv-effgen/bin/python drop_failed_searches.py "$root" "$system" drop
done
