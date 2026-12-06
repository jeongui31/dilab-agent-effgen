#!/usr/bin/env bash
# SimpleQA 500 for the arms with the components on, one arm at a time.
#   bash run_simpleqa500_on.sh
#   ARMS="paper_q_react paper_q_native" bash run_simpleqa500_on.sh
set -euo pipefail
cd "$(dirname "$0")"
unset EFFGEN_BASE_URL OPENAI_BASE_URL OPENAI_API_BASE || true
S=data/samples/simpleqa_500.jsonl
[ -f "$S" ] || { echo "missing $S: run .venv-effgen/bin/python make_simpleqa500.py"; exit 1; }
ROOT=results_simpleqa500
ARMS="${ARMS:-on_sys_react on_sys_native on_q_react on_q_native paper_q_react paper_q_native}"
mkdir -p logs
args_for() {
  case $1 in
    on_sys_react)   echo "--port 8001 --compress sys   --tool-mode react  --route auto" ;;
    on_sys_native)  echo "--port 8002 --compress sys   --tool-mode native --route auto" ;;
    on_q_react)     echo "--port 8003 --compress query --tool-mode react  --route auto" ;;
    on_q_native)    echo "--port 8004 --compress query --tool-mode native --route auto" ;;
    paper_q_react)  echo "--port 8001 --compress sys   --tool-mode react  --route paper-q" ;;
    paper_q_native) echo "--port 8002 --compress sys   --tool-mode native --route paper-q" ;;
    *) echo "unknown arm $1" >&2; return 1 ;;
  esac
}
for arm in $ARMS; do
  bash retry_search.sh "$ROOT" "$arm" --bench simpleqa --samples "$S" \
    --components on $(args_for "$arm") || echo "$arm failed (see logs/retry_${arm}_${ROOT}.log)"
done
systems=$(echo "effgen $ARMS" | tr ' ' ',')
.venv-effgen/bin/python report.py --results "$ROOT" --system "$systems" \
  2>/dev/null | tee logs/report_simpleqa500_on.txt
