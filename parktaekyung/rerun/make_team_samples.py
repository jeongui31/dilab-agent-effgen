"""Sample files for team_paper / team_code, from the team's benchmark-datasets.zip.

MATH-500  math-500.jsonl, 500 items. Checked to be the same items, order, answers
          and subject/level as data/rerun/math500.jsonl, so ids stay math500-<row>
          and these items pair with every earlier MATH-500 run.
BB-Easy   beyond-easy.json, 500 items (12 tasks, list sizes 8/16/32/64; ids as in
          the file, e.g. t48-42-bb_easy-sorting-8-0). The earlier runs used the
          harness fixture's 240 items; 210 of the questions are shared, under other ids.

Written in the harness's sample format (sample_id, question, answer, context, meta)
so live.load_samples and the harness scorers read them unchanged.

    .venv-effgen/bin/python rerun/make_team_samples.py ~/benchmark-datasets.zip
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import zipfile
from collections import Counter
from pathlib import Path

KIT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("KIT_DATA_DIR", KIT / "data")).resolve()
OUT = DATA / "team"


def math500(z: zipfile.ZipFile) -> list[dict]:
    rows = [json.loads(x) for x in z.read("math-500.jsonl").decode("utf-8").splitlines() if x.strip()]
    assert len(rows) == 500, len(rows)
    out = [{"sample_id": f"math500-{i}", "question": r["problem"], "answer": r["answer"],
            "context": "", "meta": {"subject": r["subject"], "level": r["level"]}}
           for i, r in enumerate(rows)]
    ours = DATA / "rerun" / "math500.jsonl"
    if ours.exists():
        old = [json.loads(x) for x in ours.read_text(encoding="utf-8").splitlines() if x.strip()]
        same = [(a["question"], a["answer"], a["meta"]) == (b["question"], b["answer"], b["meta"])
                for a, b in zip(old, out)]
        if len(old) != len(out) or not all(same):
            sys.exit(f"math-500.jsonl differs from {ours} at {same.index(False) if False in same else 'length'}")
        print("math500      same 500 items as data/rerun/math500.jsonl")
    return out


def bb_easy(z: zipfile.ZipFile) -> list[dict]:
    rows = json.loads(z.read("beyond-easy.json").decode("utf-8"))
    assert len(rows) == 500, len(rows)
    assert len({r["id"] for r in rows}) == 500, "duplicate ids"
    assert all(r["split"] == "test" and not r["context"] for r in rows)
    out = [{"sample_id": r["id"], "question": r["input"], "answer": r["expected"],
            "context": "", "meta": dict(r["metadata"])} for r in rows]
    print("bb_easy      tasks", dict(Counter(r["meta"]["task"] for r in out)))
    return out


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    OUT.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(Path(sys.argv[1]).expanduser()) as z:
        built = {"math500": math500(z), "bb_easy": bb_easy(z)}
    for bench, rows in built.items():
        body = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        path = OUT / f"{bench}.jsonl"
        if path.exists() and path.read_text(encoding="utf-8") != body:
            sys.exit(f"{path} exists and differs; move it away first")
        path.write_text(body, encoding="utf-8")
        ids = hashlib.sha256("\n".join(r["sample_id"] for r in rows).encode()).hexdigest()[:16]
        print(f"{bench:<12} n={len(rows)} ids={ids} -> {path}")


if __name__ == "__main__":
    main()
