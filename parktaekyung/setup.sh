#!/usr/bin/env bash
# One-time setup: effGen v1.3.0 from git, two Python envs, and the data the
# repository does not ship. Run from this folder:  bash setup.sh
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python3.11}   # effGen needs Python >= 3.11 with venv/ensurepip.
# No python3.11 on the server?  uv python install 3.11 && PYTHON=$(uv python find 3.11) bash setup.sh

# 1. effGen at the tag that has both the library and the benchmark harness
if [ ! -d effGen ]; then
  git clone https://github.com/ctrl-gaurav/effGen.git
fi
git -C effGen checkout -q v1.3.0
echo "effGen at $(git -C effGen describe --tags)"

# 2. env for the agent + harness (nltk: memory scorer, datasets: loaders)
#    --clear: a half-made env from an earlier attempt with another Python can
#    leave bin/python pointing at that Python while pip installs elsewhere.
"$PY" -m venv --clear .venv-effgen
.venv-effgen/bin/python -c 'import sys; assert sys.version_info >= (3, 11), sys.version'
.venv-effgen/bin/python -m pip install -q --upgrade pip
.venv-effgen/bin/python -m pip install -q -e ./effGen nltk datasets pytest pytest-asyncio pytest-timeout
.venv-effgen/bin/python -c 'import effgen, datasets, nltk'   # fail here, not later

# 3. separate env for the model server, so vLLM's torch pin does not fight effGen's
"$PY" -m venv --clear .venv-vllm
.venv-vllm/bin/python -m pip install -q --upgrade pip
.venv-vllm/bin/python -m pip install -q vllm

# 4. LongMemEval: the harness loader reads data/longmemeval/longmemeval_oracle.json
#    (same file name as the LongMemEval authors' release on Hugging Face)
mkdir -p data/longmemeval
if [ ! -f data/longmemeval/longmemeval_oracle.json ]; then
  curl -fL -o data/longmemeval/longmemeval_oracle.json \
    https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_oracle.json
fi

# 5. ARC-C knowledge_search corpus. The harness loads
#    data/knowledge_db/build_knowledge_db.py, which is not public; ours follows §4.1.
mkdir -p data/knowledge_db
cp knowledge_db/build_knowledge_db.py data/knowledge_db/
if [ ! -f data/knowledge_db/entries.jsonl ]; then
  .venv-effgen/bin/python data/knowledge_db/build_knowledge_db.py
fi

# 6. the harness's own offline tests (stub server, no GPU, ~15 s)
(cd effGen && ../.venv-effgen/bin/python -m pytest tests/benchmarks/agentloop -q -p no:randomly) || \
  echo "WARNING: harness self-tests failed; check before running"

echo "setup done"
