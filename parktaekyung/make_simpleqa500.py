"""SimpleQA 500: written by us, because nothing public builds it.

EffGen Appendix T.3.2 says SimpleQA "uses 500 of 4,326" with "random stratified
sampling" and seed 42, but names neither the strata nor the code, and the git
harness only loads the 50-item smolagents bundle. So:

* source: OpenAI's published SimpleQA test set (4,326 rows);
* draw: random.Random(42).sample over row indices, 500 rows, kept in file order.
  Plain random, not stratified, since the strata are not stated. This is NOT
  the paper's 500;
* ids: simpleqa-<row index in the original file>, so every item traces back.

Prompt, scorer and web_search tool stay the harness's (SimpleQA class).

    .venv-effgen/bin/python make_simpleqa500.py
"""

from __future__ import annotations

import csv
import io
import json
import random
import urllib.request
from pathlib import Path

URL = "https://openaipublic.blob.core.windows.net/simple-evals/simple_qa_test_set.csv"
OUT = Path(__file__).resolve().parent / "data" / "samples" / "simpleqa_500.jsonl"
K, SEED = 500, 42

text = urllib.request.urlopen(URL, timeout=60).read().decode("utf-8")
rows = list(csv.DictReader(io.StringIO(text)))
assert len(rows) == 4326, f"expected 4,326 rows, got {len(rows)}"

picked = sorted(random.Random(SEED).sample(range(len(rows)), K))
OUT.parent.mkdir(parents=True, exist_ok=True)
with open(OUT, "w", encoding="utf-8") as f:
    for i in picked:
        r = rows[i]
        f.write(json.dumps({
            "sample_id": f"simpleqa-{i}",
            "question": r["problem"],
            "answer": r["answer"],
            "context": "",
            "meta": {"source": "openai/simple-evals", "metadata": r.get("metadata")},
        }, ensure_ascii=False) + "\n")
print(f"wrote {K} of {len(rows)} to {OUT}")
