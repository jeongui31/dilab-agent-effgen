#!/usr/bin/env bash
# super 서버용 (runs/vllm_serve_8400.sh 와 같은 인자, 경로만 /home/user27). GPU 0, 포트 8400.
#   시작: tmux new-session -d -s vllm "bash /home/user27/effGen_jangjeongui/vllm_serve_8400_super.sh"
#   로그: <이 폴더>/runs/logs/vllm-8400-super.log
#   중단: tmux kill-session -t vllm
export PATH="/usr/local/cuda-12.6/bin:$PATH"
export LD_LIBRARY_PATH="/usr/local/cuda-12.6/lib64:${LD_LIBRARY_PATH:-}"
source /home/user27/miniconda3/bin/activate vllm
export CUDA_VISIBLE_DEVICES=0
LOG_DIR="$(cd "$(dirname "$0")" && pwd)/runs/logs"
mkdir -p "$LOG_DIR"
vllm serve /home/user27/models/Qwen2.5-3B-Instruct \
  --served-model-name Qwen2.5-3B-Instruct \
  --port 8400 \
  --max-model-len 32768 \
  --gpu-memory-utilization 0.85 \
  --enable-auto-tool-choice --tool-call-parser hermes \
  --override-generation-config '{"top_k": 50, "repetition_penalty": 1.0}' \
  2>&1 | tee -a "$LOG_DIR/vllm-8400-super.log"
echo "[vllm exited $(date '+%F %T')] press Enter to close"; read -r
