"""Where in the tool loop does the agent go wrong, across benchmarks? Reads records only.

Every agent item-run is put on one path through the tool loop, by what its tool calls did:

  no tool call        the agent never called a tool                       (stage 1: whether to call)
  all calls failed    every call returned an error / "[tool limit]"       (stage 3: run and recover)
  output lacked ans.  a call returned a value, but no output held the     (stage 2: the input it wrote,
                      answer (deep.Judge.tool_had_answer)                  or the tool itself)
  output had ans.     some output held the answer                          (stage 4: using the output)

and, for the wrong ones, how it ended:

  no final answer     stopped at the step limit / no \\boxed (MATH, BB)    (stage 5: finishing)
  followed wrong out  final answer is a value a wrong output printed (MATH, BB only)
  other wrong

Per benchmark and setting: share of item-runs on each path, accuracy there, Raw's accuracy on
the same items, and how many items the agent lost (Raw right, agent wrong) or gained there.
The last table puts the losses of every benchmark side by side: a path that holds most of
the losses everywhere is a common problem.

"Output held the answer" is the harness scorer applied to the tool text (MATH / BB: each
output as a \\boxed answer; SimpleQA / LongMemEval: all tool text as the answer; ARC-C: the
correct option's text in the results). LongMemEval keeps only the last 12,000 characters of
the history (README), so its paths say little about the model.

    .venv-effgen/bin/python rerun/stages.py
    .venv-effgen/bin/python rerun/stages.py --cells "math500:results_size:team_paper2_stop" \\
        --model Qwen_Qwen2.5-7B-Instruct --raw "math500:results_size:team_raw"
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from deep import KIT, calls, no_final  # noqa: E402  (first: deep puts the kit root on sys.path)
import analyze  # noqa: E402
from analyze import load, ok  # noqa: E402
from why_math import make_judge, raw_rows  # noqa: E402

TEAM = "results_team2+results_team3+results_team4"
CELLS = [  # bench : roots (+) : system [: label]
    f"math500:{TEAM}:team_paper2_stop:paper", f"math500:{TEAM}:team_code:code",
    f"bb_easy:{TEAM}:team_paper2_stop:paper", f"bb_easy:{TEAM}:team_code:code",
    "simpleqa:results_rerun:paper", "simpleqa:results_rerun:public",
    "arc_c:results_rerun:paper", "arc_c:results_rerun:public",
    "longmemeval:results_rerun:paper", "longmemeval:results_rerun:public",
]
PATHS = ("no tool call", "all calls failed", "output lacked ans.", "output had ans.")
ENDS = ("no final answer", "followed wrong out", "other wrong")
FAILED = ("Error", "[tool limit]")


def failed(c) -> bool:
    return str(c.get("result", "")).lstrip().startswith(FAILED)


def path_of(r, judge) -> str:
    cs = calls(r)
    if not cs:
        return "no tool call"
    if not [c for c in cs if not failed(c) and str(c.get("result", "")).strip()]:
        return "all calls failed"
    return "output had ans." if judge.tool_had_answer(r) else "output lacked ans."


def end_of(r, bench, judge, path) -> str:
    if no_final(r, bench):
        return "no final answer"
    if path == "output lacked ans." and bench in ("math500", "bb_easy") and judge.follows_tool(r):
        return "followed wrong out"
    return "other wrong"


def pct(k, n) -> str:
    return f"{100 * k / n:5.1f}" if n else "    -"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=analyze.MODEL)
    ap.add_argument("--cells", default=",".join(CELLS), help="bench:root1+root2:system[:label], comma-separated")
    ap.add_argument("--raw", default="", help="bench:root:system overrides for Raw, comma-separated")
    a = ap.parse_args()
    analyze.MODEL = a.model
    raw_over = {}
    for x in filter(None, a.raw.split(",")):
        b, root, system = x.split(":")
        raw_over[b] = (root, system)

    losses = {}  # (bench, label) -> Counter(path -> lost)
    for cell in a.cells.split(","):
        parts = cell.split(":")
        bench, roots, system = parts[0], parts[1].split("+"), parts[2]
        label = parts[3] if len(parts) > 3 else system
        if bench in raw_over:
            raw = load(str(KIT / raw_over[bench][0]), bench, raw_over[bench][1])
        else:
            raw = raw_rows(bench) or load(str(KIT / "results_rerun"), bench, "raw")
        judge = make_judge(bench)
        rows = []
        for root in roots:
            rows += list(load(str(KIT / root), bench, system).values())
        if not rows:
            continue
        by = defaultdict(list)
        for r in rows:
            p = path_of(r, judge)
            by[p].append(r)
        n = len(rows)
        same = [r for r in rows if r["sample_id"] in raw]
        print(f"\n##### {bench} {label} ({system}, {len(roots)} run(s)): {n} item-runs,"
              f" agent {pct(sum(ok(r) for r in rows), n)}, Raw on same items"
              f" {pct(sum(ok(raw[r['sample_id']]) for r in same), len(same))}")
        print(f"   {'path':<20}{'share':>7}{'agent':>7}{'Raw':>7}{'lost':>6}{'gained':>7}   wrong ends: "
              + " / ".join(ENDS))
        lost_c = Counter()
        for p in PATHS:
            rs = by.get(p, [])
            if not rs:
                continue
            rr = [r for r in rs if r["sample_id"] in raw]
            lost = sum(ok(raw[r["sample_id"]]) and not ok(r) for r in rr)
            gained = sum(ok(r) and not ok(raw[r["sample_id"]]) for r in rr)
            lost_c[p] = lost
            ends = Counter(end_of(r, bench, judge, p) for r in rs if not ok(r))
            print(f"   {p:<20}{pct(len(rs), n):>7}{pct(sum(ok(r) for r in rs), len(rs)):>7}"
                  f"{pct(sum(ok(raw[r['sample_id']]) for r in rr), len(rr)):>7}{lost:>6}{gained:>7}   "
                  + " / ".join(str(ends[e]) for e in ENDS))
        losses[(bench, label)] = lost_c

    print("\n##### losses (Raw right, agent wrong): share on each path")
    print(f"   {'bench / setting':<26}{'lost':>6}" + "".join(f"{p:>20}" for p in PATHS))
    for (bench, label), c in losses.items():
        t = sum(c.values())
        print(f"   {bench + ' / ' + label:<26}{t:>6}" + "".join(f"{pct(c[p], t):>20}" for p in PATHS))


if __name__ == "__main__":
    main()
