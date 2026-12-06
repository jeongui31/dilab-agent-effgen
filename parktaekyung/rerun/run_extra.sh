#!/usr/bin/env bash
# Extra condition: paper EffGen with the public code's tool-call setting (auto).
#   paper      vs paper_auto : only the tool-call format differs
#   paper_auto vs public     : only the system-prompt compression differs
# Same conditions as run_rerun.sh; the three servers share the four benchmarks,
# SimpleQA runs when TAVILY_API_KEY is set (same search cache as before).
# SYS=public_on runs the public code with the four components on instead
# (rerun/run_one.py, public_on).
#   N=5 bash rerun/run_extra.sh        check, into results_rerun_test/
#   bash rerun/run_extra.sh            full run, into results_rerun/ (resumes)
#   SYS=public_on bash rerun/run_extra.sh
#   SYS=paper_med bash rerun/run_extra.sh    paper setting, optimizer at MEDIUM (Definition 3.1)
#   SYS=paper_v2 bash rerun/run_extra.sh     paper_med + Table 28 memory, MATH code tool, child limit = parent/2
#   SYS=team_paper / SYS=team_code             team limits on data/team (make_team_samples.py)
#   SYS=team_raw                                raw model on data/team
#   BENCHES="math500 bb_easy" SYS=paper_v2 bash rerun/run_extra.sh   only those sets;
#     a server whose sets are all left out is neither started nor waited for
set -euo pipefail
SYS=${SYS:-paper_auto}
case "$SYS" in paper_auto|public_on|paper_med|paper_v2|team_paper|team_code|team_raw|team_paper2|team_paper2_stop|team_code_default|team_paper3) ;;
  *) echo "SYS must be paper_auto, public_on, paper_med, paper_v2, team_paper, team_code, team_raw, team_paper2, team_paper2_stop or team_code_default"; exit 1;; esac
cd "$(dirname "$0")/.."
unset EFFGEN_BASE_URL OPENAI_BASE_URL OPENAI_API_BASE || true

if [ -n "${N:-}" ]; then ROOT=results_rerun_test; else ROOT=results_rerun; fi
mkdir -p logs/rerun

if pgrep -f "run_cell.py|rerun/run_one.py" >/dev/null; then
  echo "another benchmark run is using the servers; stop it first"; exit 1
fi

BENCHES=${BENCHES:-math500 longmemeval bb_easy arc_c simpleqa}
for b in $BENCHES; do
  case "$b" in math500|longmemeval|bb_easy|arc_c|simpleqa) ;; *) echo "unknown set in BENCHES: $b"; exit 1;; esac
done
wanted() { case " $BENCHES " in *" $1 "*) return 0;; *) return 1;; esac; }
#: which sets each server runs (the arm lines below)
port_needed() {
  case "$1" in
    8001) wanted math500 ;;
    8002) wanted longmemeval || wanted bb_easy ;;
    8003) wanted arc_c || wanted simpleqa ;;
  esac
}

export PATH="$PWD/.venv-vllm/bin:$PATH" VLLM_USE_FLASHINFER_SAMPLER=0
for i in 0 1 2; do
  port=$((8001 + i))
  port_needed "$port" || continue
  curl -sf "127.0.0.1:$port/v1/models" >/dev/null && continue
  used=$(nvidia-smi -i "$i" --query-gpu=memory.used --format=csv,noheader,nounits)
  if [ "$used" -gt 1000 ]; then
    echo "GPU $i is busy (${used} MiB) and :$port is down; not starting a server"; exit 1
  fi
  CUDA_VISIBLE_DEVICES=$i nohup .venv-vllm/bin/vllm serve Qwen/Qwen2.5-3B-Instruct --port "$port" \
    --enable-auto-tool-choice --tool-call-parser hermes > "logs/vllm_gpu$i.log" 2>&1 &
done
for port in 8001 8002 8003; do
  port_needed "$port" || continue
  tries=0
  until curl -sf "127.0.0.1:$port/v1/models" >/dev/null; do
    tries=$((tries + 1))
    if [ "$tries" -gt 120 ]; then echo "server :$port did not come up in 10 min"; exit 1; fi
    sleep 5
  done
  echo "server :$port ready"
done

.venv-effgen/bin/python rerun/make_samples.py

arm() {  # arm <port> <bench...>
  local port=$1; shift
  local b
  for b in "$@"; do
    wanted "$b" || continue
    if [ "$b" = simpleqa ] && [ -z "${TAVILY_API_KEY:-}" ]; then
      echo "TAVILY_API_KEY not set: SimpleQA for $SYS skipped"; continue
    fi
    .venv-effgen/bin/python rerun/run_one.py --system "$SYS" --bench "$b" --port "$port" \
      --results "$ROOT" ${N:+--n $N} > "logs/rerun/${ROOT}_${SYS}_${b}.log" 2>&1 \
      && echo "done   $SYS $b" \
      || echo "FAILED $SYS $b (logs/rerun/${ROOT}_${SYS}_${b}.log)"
  done
}

pids=()
arm 8001 math500             & pids+=($!)
arm 8002 longmemeval bb_easy & pids+=($!)
arm 8003 arc_c simpleqa      & pids+=($!)
wait "${pids[@]}"

.venv-effgen/bin/python rerun/report.py --results "$ROOT" | tee "logs/rerun/report_${ROOT}.txt"
