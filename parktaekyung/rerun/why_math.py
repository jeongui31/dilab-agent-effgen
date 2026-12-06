"""Where and why EffGen loses to Raw, on the final team runs (3 runs per EffGen setting).
Reads records only; no model calls. Re-uses deep.py's harness Judge and loss causes.

Settings (each 3 runs: results_team2, results_team3, results_team4):
    paper  team_paper2_stop   (paper setting, final)
    code   team_code          (code setting, generation fixed to the paper's values)
Raw is one run (results_rerun/raw for MATH, results_team2|rerun team_raw for BB).

Per item, an EffGen setting is "right 3/3", "2/3", "1/3" or "0/3". A *stable loss* is an item
Raw got right and the setting got wrong in all 3 runs; a *stable win* the reverse. Stable
items are not run-to-run noise.

  1  overview      accuracy, stable wins / losses, items that flip between runs
  2  where         accuracy by MATH level and subject (Raw vs 3-run mean)
  3  why lost      cause of each stable loss (deep.cause_lost on the first run's record)
  4  tools         tool use, tool errors, and accuracy with / without tools
  5  length        steps, LLM calls, output tokens, stop reasons
  6  split (code)  decomposed vs single items
  7  examples      ids of stable losses per cause, for trajectories.py

    .venv-effgen/bin/python rerun/why_math.py [--bench bb_easy] > logs/rerun/why_math.txt
"""

from __future__ import annotations

import argparse
import statistics as st
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from deep import DATA, KIT, Judge, Sample, calls, cause_lost, meta, no_final  # noqa: E402
from analyze import load, ok  # noqa: E402

ROOTS = ("results_team2", "results_team3", "results_team4")
SETTINGS = {"paper": "team_paper2_stop", "code": "team_code"}


def raw_rows(bench: str) -> dict:
    if bench == "math500":  # the team MATH file is the same 500 items as data/rerun
        return load(str(KIT / "results_rerun"), bench, "raw")
    for root in ("results_team2", "results_rerun"):
        rows = load(str(KIT / root), bench, "team_raw")
        if rows:
            return rows
    return {}


def make_judge(bench: str):
    """deep.Judge reads data/rerun; the team runs' BB-Easy items are data/team's 500."""
    import ast
    import json

    judge = Judge(bench)
    team = DATA / "team" / f"{bench}.jsonl"
    if bench == "bb_easy" and team.exists():
        judge.samples = {}
        for line in open(team, encoding="utf-8"):
            d = json.loads(line)
            m = d.get("meta") or {}
            judge.samples[d["sample_id"]] = Sample(d["sample_id"], d["question"], d["answer"],
                                                   d.get("context", ""),
                                                   ast.literal_eval(m) if isinstance(m, str) else m)
    return judge


def pct(k, n) -> str:
    return f"{100 * k / n:5.1f}" if n else "    -"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", default="math500")
    a = ap.parse_args()
    b = a.bench
    raw = raw_rows(b)
    runs = {k: [load(str(KIT / r), b, s) for r in ROOTS] for k, s in SETTINGS.items()}
    ids = sorted(set(raw).intersection(*[set(x) for rs in runs.values() for x in rs]))
    print(f"{b}: {len(ids)} items in Raw and in all {sum(len(v) for v in runs.values())} EffGen runs")
    hits = {k: {i: sum(ok(x[i]) for x in rs) for i in ids} for k, rs in runs.items()}
    rawok = {i: ok(raw[i]) for i in ids}
    judge = make_judge(b) if b in ("math500", "bb_easy") else None

    # 1 overview
    print("\n=== 1. overview")
    print(f"Raw {pct(sum(rawok.values()), len(ids))}")
    for k in SETTINGS:
        accs = [100 * sum(ok(x[i]) for i in ids) / len(ids) for x in runs[k]]
        h = hits[k]
        loss = [i for i in ids if rawok[i] and h[i] == 0]
        win = [i for i in ids if not rawok[i] and h[i] == 3]
        flip = sum(0 < h[i] < 3 for i in ids)
        print(f"{k:5} runs {[round(x, 1) for x in accs]} mean {st.mean(accs):.1f} | right 3/3 {sum(h[i] == 3 for i in ids)}"
              f" 0/3 {sum(h[i] == 0 for i in ids)} flip(1-2/3) {flip} | stable loss {len(loss)} stable win {len(win)}")

    # 2 where
    print("\n=== 2. accuracy by stratum (Raw | paper 3-run mean | code 3-run mean)")
    keys = (("level", lambda r: str(meta(r).get("level"))), ("subject", lambda r: str(meta(r).get("subject")))) \
        if b == "math500" else (("task", lambda r: str(meta(r).get("task"))),)
    for name, fn in keys:
        groups = defaultdict(list)
        for i in ids:
            groups[fn(raw[i])].append(i)
        print(f"-- by {name}")
        for g in sorted(groups):
            gi = groups[g]
            line = f"  {g:<28} n={len(gi):3}  Raw {pct(sum(rawok[i] for i in gi), len(gi))}"
            for k in SETTINGS:
                line += f"  {k} {pct(sum(hits[k][i] for i in gi) / 3, len(gi))}"
            print(line)

    # 3 why lost
    print("\n=== 3. causes of stable losses (Raw right, setting wrong in 3/3), first run's record")
    examples = defaultdict(list)
    for k in SETTINGS:
        loss = [i for i in ids if rawok[i] and hits[k][i] == 0]
        c = Counter()
        for i in loss:
            why = cause_lost(runs[k][0][i], b, judge) if judge else "n/a"
            c[why] += 1
            if len(examples[(k, why)]) < 4:
                examples[(k, why)].append(i)
        print(f"-- {k}: {len(loss)} stable losses")
        for why, n in c.most_common():
            print(f"  {n:4}  {why}")

    # 4 tools
    print("\n=== 4. tools (first run)")
    for k in SETTINGS:
        rows = runs[k][0]
        used = [i for i in ids if calls(rows[i])]
        errs = sum(str(c.get("result", "")).lstrip().startswith(("Error", "[tool limit]"))
                   for i in ids for c in calls(rows[i]))
        total = sum(len(calls(rows[i])) for i in ids)
        none = [i for i in ids if not calls(rows[i])]
        print(f"{k:5} items using a tool {len(used)}/{len(ids)} | tool calls {total}, errors/refused {errs}"
              f" | acc with tool {pct(sum(ok(rows[i]) for i in used), len(used))} (Raw on same {pct(sum(rawok[i] for i in used), len(used))})"
              f" | acc no tool {pct(sum(ok(rows[i]) for i in none), len(none))} (Raw on same {pct(sum(rawok[i] for i in none), len(none))})")

    # 5 length
    print("\n=== 5. length and stopping (first run; Raw has one call)")
    for k in SETTINGS:
        rows = runs[k][0]
        at = [rows[i].get("attempt") or {} for i in ids]
        def med(key):
            v = [x.get(key) for x in at if isinstance(x.get(key), (int, float))]
            return f"{st.median(v):.0f}" if v else "-"
        stops = Counter(x.get("stop_reason") for x in at)
        nof = sum(no_final(rows[i], b) for i in ids)
        print(f"{k:5} median iterations {med('iterations')}, llm calls {med('llm_calls')}, completion tokens {med('completion_tokens')},"
              f" prompt tokens {med('prompt_tokens')} | no final answer {nof} | stop {dict(stops)}")
    rawc = [(raw[i].get("attempt") or {}).get("completion_tokens") for i in ids]
    rawc = [x for x in rawc if isinstance(x, (int, float))]
    if rawc:
        print(f"raw   median completion tokens {st.median(rawc):.0f}")

    # 6 split
    print("\n=== 6. decomposed vs single (code, first run)")
    from collect_records import decomp  # noqa: E402
    rows = runs["code"][0]
    sp = [i for i in ids if decomp(rows[i])]
    si = [i for i in ids if not decomp(rows[i])]
    for name, g in (("decomposed", sp), ("single", si)):
        print(f"  {name:10} n={len(g):3}  Raw {pct(sum(rawok[i] for i in g), len(g))}  code 3-run mean "
              f"{pct(sum(hits['code'][i] for i in g) / 3, len(g))}  paper 3-run mean {pct(sum(hits['paper'][i] for i in g) / 3, len(g))}")

    # 7 examples
    print("\n=== 7. example ids (stable losses) per cause")
    for (k, why), xs in sorted(examples.items()):
        print(f"  {k:5} {why}: {', '.join(xs)}")


if __name__ == "__main__":
    main()
