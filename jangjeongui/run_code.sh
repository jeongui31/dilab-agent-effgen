#!/usr/bin/env bash
# team_code 조건 평가
# 사용법: bash run_code.sh math500   또는   bash run_code.sh bb_easy
cd "$(dirname "$0")"
PYTHON=/home/user27/miniconda3/envs/effgen/bin/python
BENCH=$1

if [ "$BENCH" = "math500" ]; then
  SAMPLES=runs/samples/math500.jsonl
  TOOL_CALLS=10
  OUT=runs/eval_math500/math500-code
elif [ "$BENCH" = "bb_easy" ]; then
  SAMPLES=runs/samples/bb_easy_500.jsonl
  TOOL_CALLS=15
  OUT=runs/eval_bb_easy/bb_easy500-code
else
  echo "사용법: bash run_code.sh math500   또는   bash run_code.sh bb_easy"
  exit 1
fi

mkdir -p runs/logs
$PYTHON run_harness.py --bench $BENCH --samples $SAMPLES \
  --max-steps 10 --max-retries 3 --concurrency 32 --max-tool-calls $TOOL_CALLS \
  --prompt-opt system --prompt-opt-size small \
  --routing effgen \
  --out $OUT 2>&1 | tee -a runs/logs/$(basename $OUT).log

# BB-Easy: 논문 T.3.3 채점 비교 결과를 남긴다
if [ "$BENCH" = "bb_easy" ]; then
  $PYTHON bb_easy_paper_scorer.py $OUT 2>&1 | tee -a runs/logs/$(basename $OUT).log
fi
