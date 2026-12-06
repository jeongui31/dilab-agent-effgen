#!/usr/bin/env bash
cd "$(dirname "$0")"
PYTHON=/home/user27/miniconda3/envs/effgen/bin/python
BENCH=$1

if [ "$BENCH" = "math500" ]; then
  SAMPLES=runs/samples/math500.jsonl
  TOOL_CALLS=10
  TOOL_RETRIES=3      # 논문 Table 50
  DEFAULT_MODE=auto   # MATH-500은 아직 손대지 않음
  SCORER=paper        # 논문 Y.4 LaTeX 정답 추출 (math500_paper_scorer.py)
  PY_TOOL=exec        # MATH-500은 하네스 python_exec (calculator + code)
  CALC=effgen         # effGen Calculator (논문 I.2)
  OUT=runs/eval_math500/math500-paper-alg7
elif [ "$BENCH" = "bb_easy" ]; then
  SAMPLES=runs/samples/bb_easy_500.jsonl
  TOOL_CALLS=15
  TOOL_RETRIES=2      # 논문 Table 50
  DEFAULT_MODE=react  # 논문 Appendix V.4, Table 71
  SCORER=paper        # 논문 T.3.3
  PY_TOOL=repl        # effGen python_repl (논문 I.3)
  CALC=harness        # BB-Easy는 calculator를 쓰지 않는다
  OUT=runs/eval_bb_easy/bb_easy500-paper-alg7
else
  echo "사용법: bash run_paper.sh math500   또는   bash run_paper.sh bb_easy  [auto|react|native|hybrid]"
  exit 1
fi

MODE=${2:-$DEFAULT_MODE}
if [ "$MODE" != "$DEFAULT_MODE" ]; then
  OUT=$OUT-$MODE   # 기본과 다른 호출 형식(ablation)은 다른 폴더에 쓴다
fi

mkdir -p runs/logs
$PYTHON run_harness.py --bench $BENCH --samples $SAMPLES \
  --max-steps 10 --max-retries 3 --concurrency 32 --max-tool-calls $TOOL_CALLS --tool-retries $TOOL_RETRIES \
  --prompt-opt system --prompt-opt-size medium \
  --routing paper --python-tool $PY_TOOL --calculator $CALC --tool-calling-mode $MODE --scorer $SCORER \
  --out $OUT 2>&1 | tee -a runs/logs/$(basename $OUT).log
