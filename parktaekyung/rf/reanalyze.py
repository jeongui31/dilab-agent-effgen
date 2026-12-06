"""Re-read the saved programs' printed values with the current rf/score.py. No model calls.

For a results_rf file: re-reads each program's printed value (and the solution's answer)
with the current scorer, prints per task how many program values were wrong before and
after, with a few examples, and prints the policy table again.

The model-decides rows stay as they were run: which items went to the decide step was
fixed by the old reading, and the decide outputs are not re-generated.

    .venv-rf/bin/python rf/reanalyze.py --bench bb_easy
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run import KIT, VARIANTS, summarize  # noqa: E402
from score import Scorer  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", default="bb_easy")
    ap.add_argument("--model", default="Qwen_Qwen2.5-3B-Instruct")
    ap.add_argument("--file", default="exact.jsonl")
    a = ap.parse_args()
    items = {}
    for x in (KIT / "data" / "team" / f"{a.bench}.jsonl").read_text().splitlines():
        if x.strip():
            it = json.loads(x)
            items[it["sample_id"]] = it
    path = KIT / "results_rf" / a.model / a.bench / a.file
    recs = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    sc = Scorer(a.bench)
    task = lambda it: (it.get("meta") or {}).get("task", "all")  # noqa: E731
    before, after, n_task, examples = Counter(), Counter(), Counter(), {}
    for r in recs:
        it = items[r["sample_id"]]
        gold = sc.gold(it)
        a1 = sc.read(it, r["solution"])
        r["raw_correct"] = sc.same(it, gold, a1)
        n_task[task(it)] += 1
        ts = {}
        for v in VARIANTS:
            d = r[v]
            run_failed = not d["value"] or d["value"].startswith("Error")
            t = None if run_failed else sc.read_tool(it, d["value"])
            ok_t = t is not None and t != []
            if not d["tool_correct"]:
                before[task(it), v] += 1
            d["tool_failed"] = run_failed or not ok_t
            d["tool_value"] = sc.show(t) if ok_t else ""
            d["tool_correct"] = ok_t and sc.same(it, gold, t)
            d["agree"] = ok_t and sc.same(it, a1, t)
            if not d["tool_correct"]:
                after[task(it), v] += 1
                if not run_failed and len(examples.setdefault(task(it), [])) < 2:
                    examples[task(it)].append((v, str(it["answer"])[:40], d["value"][:60]))
            ts[v] = t if ok_t else None
        c, s = r["compute"], r["solve"]
        r["programs_agree"] = (not c["tool_failed"] and not s["tool_failed"]
                               and sc.same(it, ts["compute"], ts["solve"]))
    print(f"program value wrong (incl. failed), before -> after re-reading   [{path.name}]")
    print(f"{'task':<16}{'items':>6}{'compute':>16}{'solve':>16}")
    for k in sorted(n_task):
        print(f"{k:<16}{n_task[k]:>6}{before[k, 'compute']:>9} -> {after[k, 'compute']:<4}"
              f"{before[k, 'solve']:>9} -> {after[k, 'solve']:<4}")
    print("\nstill wrong, examples (variant, gold, printed):")
    for k, ex in sorted(examples.items()):
        for v, g, p in ex:
            print(f"  {k:<14} {v:<8} gold={g!r:<42} printed={p!r}")
    print("\n(model-decides rows: as run, not re-generated)")
    summarize(recs)


if __name__ == "__main__":
    main()
