"""team_code before and after the shared tool cap, item by item. Reads only.

before: results_rerun        (cap counted on the parent only)
after:  results_team2        (cap shared by parent and sub-agents, rerun/run_one.py 2026-11-30)
Also team_paper (results_rerun) against the new team_code, and Raw against it.

    .venv-effgen/bin/python rerun/compare_cap.py [--bench math500]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

KIT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(KIT), str(KIT / "rerun")]

from analyze import MODEL, load, mcnemar, ok  # noqa: E402
from collect_records import decomp  # noqa: E402


def calls(r):
    return (r.get("attempt") or {}).get("tool_calls") or []


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", default="math500")
    ap.add_argument("--before", default=str(KIT / "results_rerun"))
    ap.add_argument("--after", default=str(KIT / "results_team2"))
    ap.add_argument("--system", default="team_code", help="new system in --after")
    ap.add_argument("--old-system", default=None, help="system in --before (default: same name)")
    a = ap.parse_args()
    old_name = a.old_system or a.system
    old = load(a.before, a.bench, old_name)
    new = load(a.after, a.bench, a.system)
    paper = load(a.before, a.bench, "team_paper")
    raw = load(a.before, a.bench, "raw" if a.bench == "math500" else "team_raw")
    print(f"{a.bench}: before n={len(old)}  after n={len(new)}")

    def acc(rows):
        return f"{100 * sum(map(ok, rows.values())) / len(rows):.1f}" if rows else "-"

    print(f"accuracy  {old_name} before {acc(old)}  {a.system} after {acc(new)}  | team_paper {acc(paper)}  raw {acc(raw)}")
    for label, x in ((f"{old_name} before", old), ("team_paper", paper), ("raw", raw)):
        ids = sorted(set(x) & set(new))
        b = sum(ok(x[i]) and not ok(new[i]) for i in ids)
        c = sum(ok(new[i]) and not ok(x[i]) for i in ids)
        print(f"  {label:<17} vs {a.system} after (n={len(ids)}): only {label} {b}, only after {c}, "
              f"McNemar p={mcnemar(b, c):.3g}")
    for label, x in (("before", old), ("after", new)):
        split = [i for i, r in x.items() if decomp(r)]
        empty = sum(not (r.get("output") or "").strip() for r in x.values())
        parent_calls = sum(len(calls(r)) for r in x.values())
        print(f"  {label:<6} decomposed {len(split)}/{len(x)}  accuracy on decomposed "
              f"{acc({i: x[i] for i in split})}  on single {acc({i: r for i, r in x.items() if i not in split})}"
              f"  parent tool calls/item {parent_calls / max(1, len(x)):.2f}  empty {empty}")
    log = Path(a.after) / MODEL / a.bench / a.system / "tool_budget.ndjson"
    if log.exists():
        rows = [json.loads(x) for x in log.read_text().splitlines() if x.strip()]
        hit = [x for x in rows if x["refused"] > 0]
        print(f"  after: tool_budget.ndjson {len(rows)} runs, calls/item {sum(x['calls'] for x in rows) / max(1, len(rows)):.2f}"
              f" (parent + sub-agents), items with a refused call {len(hit)}, refused calls {sum(x['refused'] for x in hit)}"
              f", retries {sum(x.get('retries', 0) for x in rows)}")
    route = Path(a.after) / MODEL / a.bench / a.system / "routing.jsonl"
    if route.exists():
        rows = [json.loads(x) for x in route.read_text().splitlines() if x.strip()]
        sc = [x["score"] for x in rows if x.get("score") is not None]
        print(f"  after: routing {len(rows)} lines, mean C(q) {sum(sc) / max(1, len(sc)):.2f}, max {max(sc, default=0):.2f}, "
              f"split {sum(bool(x.get('sub_agents')) for x in rows)}")
    else:
        print(f"  no {route}")


if __name__ == "__main__":
    main()
