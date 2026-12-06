"""Re-score stored MATH-500 records (Raw and EffGen runs) with math-verify. Records only.

Each record's extracted answer (its "prediction" field, what the harness scored) is read
again with math-verify against "ground_truth", so only the equivalence check changes,
not answer extraction. Printed per setting: harness accuracy -> math-verify accuracy,
over all items and over the pilot's 100 items (every 5th of data/team/math500.jsonl).

    .venv-rf/bin/python rf/rescore.py
    .venv-rf/bin/python rf/rescore.py --model Qwen_Qwen2.5-7B-Instruct --sets size
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score import math_gold, math_same, parse  # noqa: E402

KIT = Path(__file__).resolve().parents[1]
RUNS = ("results_team2", "results_team3", "results_team4")
SETS = {
    "3b": [("Raw", [("results_rerun", "raw")]),
           ("EffGen paper setting", [(r, "team_paper2_stop") for r in RUNS]),
           ("EffGen code setting", [(r, "team_code") for r in RUNS]),
           ("EffGen code defaults", [(r, "team_code_default") for r in RUNS])],
    "size": [("Raw", [("results_size", "team_raw")]),
             ("EffGen paper setting", [("results_size", "team_paper2_stop")])],
}


def load(root: str, model: str, system: str) -> dict:
    rows = {}
    for f in glob.glob(str(KIT / root / model / "math500" / system / "*.jsonl")):
        if f.endswith("routing.jsonl"):
            continue
        for line in open(f, encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                rows[r["sample_id"]] = r
    return rows


def new_ok(r: dict) -> bool:
    pred = r.get("prediction")
    if pred in (None, ""):
        return False
    p = parse(f"${pred}$") or parse(str(pred))
    return math_same(math_gold(str(r.get("ground_truth", ""))), p)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen_Qwen2.5-3B-Instruct")
    ap.add_argument("--sets", default="3b", choices=sorted(SETS))
    a = ap.parse_args()
    team = KIT / "data" / "team" / "math500.jsonl"
    pilot = {json.loads(x)["sample_id"] for x in team.read_text().splitlines()[::5] if x.strip()}
    print(f"{'setting':<24}{'runs':>5}{'all: harness -> math-verify':>32}{'pilot 100: harness -> math-verify':>38}")
    for name, sources in SETS[a.sets]:
        res = []
        for root, system in sources:
            rows = load(root, a.model, system)
            if not rows:
                continue
            ids = list(rows)
            pid = [i for i in ids if i in pilot]
            old = sum(bool(rows[i].get("correct")) for i in ids)
            new = {i: new_ok(rows[i]) for i in ids}
            res.append((100 * old / len(ids), 100 * sum(new.values()) / len(ids),
                        sum(bool(rows[i].get("correct")) for i in pid), sum(new[i] for i in pid), len(pid)))
        if not res:
            print(f"{name:<24}  (no records)")
            continue
        k = len(res)
        m = lambda j: sum(x[j] for x in res) / k  # noqa: E731
        print(f"{name:<24}{k:>5}{m(0):>17.1f} -> {m(1):5.1f}{m(2):>25.1f} -> {m(3):5.1f}  (of {res[0][4]})")


if __name__ == "__main__":
    main()
