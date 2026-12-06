#!/usr/bin/env bash
# Method B recheck programs for 32B (server on 8032 already up), then 3B/7B/14B.
# Only touches user2's own vLLM processes on GPUs 0-3.
#   nohup bash rf/run_method.sh > rf_method.log 2>&1 &
set -u
cd "$(dirname "$0")/.."
PY=.venv-rf/bin/python
up() { until curl -sf "127.0.0.1:$1/v1/models" >/dev/null; do sleep 20; done; }

echo "== 32B $(date)"
up 8032
$PY -u rf/method.py --port 8032 --models 32B --bench gsmhard,math500

echo "== swap servers $(date)"
pkill -u user2 -f "vllm serve"; sleep 30
CUDA_VISIBLE_DEVICES=1 VLLM_USE_FLASHINFER_SAMPLER=0 nohup .venv-vllm/bin/vllm serve Qwen/Qwen2.5-3B-Instruct --port 8001 > logs/vllm_3b.log 2>&1 &
CUDA_VISIBLE_DEVICES=0 VLLM_USE_FLASHINFER_SAMPLER=0 nohup .venv-vllm/bin/vllm serve Qwen/Qwen2.5-7B-Instruct --port 8011 > logs/vllm_7b.log 2>&1 &
CUDA_VISIBLE_DEVICES=2,3 VLLM_USE_FLASHINFER_SAMPLER=0 nohup .venv-vllm/bin/vllm serve Qwen/Qwen2.5-14B-Instruct --port 8014 --tensor-parallel-size 2 > logs/vllm_14b.log 2>&1 &
up 8001; up 8011; up 8014

echo "== 3B/7B/14B $(date)"
$PY -u rf/method.py --port 8001 --models 3B --bench gsmhard,math500,bb_easy > rf_method_3B.log 2>&1 &
$PY -u rf/method.py --port 8011 --models 7B --bench gsmhard,math500,bb_easy > rf_method_7B.log 2>&1 &
$PY -u rf/method.py --port 8014 --models 14B --bench gsmhard,math500,bb_easy > rf_method_14B.log 2>&1 &
wait
echo "== all done $(date)"
$PY rf/method.py
