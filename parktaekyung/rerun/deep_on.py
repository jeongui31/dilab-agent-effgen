"""deep.py / deep2.py's failure analysis, for public_on (public code, four components on).
Written by us.

A split item's record keeps only the number of tool calls its sub-agents made, not the
calls themselves, so every "what did the tool return" measure is taken on the unsplit
items only; split items are reported as their own group, judged from the final output.

  G  gains      BB-Easy / SimpleQA: did a tool output hold the answer; items only EffGen got right
  M  MATH       calculator errors; items only Raw got right, by cause; accuracy by level;
                answers with no \\boxed
  A  ARC-C      which option the knowledge results cover best; answers changed from Raw;
                split items that end with no option letter read

    .venv-effgen/bin/python rerun/deep_on.py > logs/rerun/deep_on.txt
"""

from __future__ import annotations

import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from deep import (ROOT, Judge, acc, calls, cause_lost, cause_won, load, meta, no_final,  # noqa: E402
                  norm, ok, pct, tool_out)
from deep2 import favoured  # noqa: E402
from analyze import GAVE_UP  # noqa: E402

S = "public_on"
ONLY_SQA = "--simpleqa" in sys.argv  # just the SimpleQA part of G


def split(r) -> bool:
    """The run was decomposed (task_decomposition event in the trace)."""
    return any(isinstance(m, dict) and m.get("type") == "task_decomposition"
               for m in (r.get("attempt") or {}).get("messages") or [])


def cause_split(r, bench) -> str:
    """Why a split item is wrong, from the final output only (its tool calls are not kept)."""
    out = r.get("output") or ""
    if no_final(r, bench):
        return "split: no final answer written"
    if bench == "arc_c" and not str(r.get("prediction") or "").strip():
        return "split: no option letter read from the answer"
    if GAVE_UP.search(out):
        return "split: said the information is not there"
    if bench in ("math500", "simpleqa") and len(norm(r["ground_truth"])) > 1 \
            and norm(r["ground_truth"]) in norm(out):
        return "split: right value in the output, scored wrong"
    return "split: other wrong answer"


def groups(rows, key):
    g = defaultdict(list)
    for r in rows:
        g[key(r)].append(r)
    return g


def show(g, indent="    "):
    for k, v in sorted(g.items(), key=lambda kv: -len(kv[1])):
        print(f"{indent}{k:<52} n={len(v):<4} acc={acc(v).strip()}")


def main() -> None:
    d = {(b, s): load(ROOT, b, s) for b in ("math500", "bb_easy", "simpleqa", "arc_c") for s in ("raw", S)}
    J = {b: Judge(b) for b in ("math500", "bb_easy", "simpleqa", "arc_c")}

    print("== G. gains: did a tool output hold the answer (unsplit items only)")
    for b in (("simpleqa",) if ONLY_SQA else ("bb_easy", "simpleqa")):
        rows = list(d[(b, S)].values())
        raw = d[(b, "raw")]

        def had(r):
            if split(r):
                return "split (tool calls not kept)"
            if not calls(r):
                return "no tool"
            if b == "simpleqa":  # the gold string inside the search text, as deep2.py A (and the paper-setting slide)
                gt = norm(r["ground_truth"])
                h = len(gt) > 1 and gt in norm(tool_out(r))
            else:
                h = J[b].tool_had_answer(r)
            return "no tool" if h is None else "tool output had the answer" if h else "tool output lacked the answer"
        print(f"  {b}: n={len(rows)} acc={acc(rows).strip()}")
        show(groups(rows, had))
        won = [r for r in rows if r["sample_id"] in raw and ok(r) and not ok(raw[r["sample_id"]])]
        lost = [r for r in rows if r["sample_id"] in raw and ok(raw[r["sample_id"]]) and not ok(r)]
        print(f"    only {S} right {len(won)}: {dict(Counter(had(r) for r in won))}")
        print(f"    only raw right {len(lost)}: {dict(Counter(had(r) for r in lost))}")
        if b == "bb_easy":
            c = Counter(cause_won(r, raw[r['sample_id']], b, J[b]).split(' / ')[1] for r in won)
            print(f"    raw on those: {dict(c)}")

    if ONLY_SQA:
        return
    print("\n== M. MATH-500")
    rows = list(d[("math500", S)].values())
    raw = d[("math500", "raw")]
    single = [r for r in rows if not split(r)]
    cs = [c for r in single for c in calls(r)]
    errs = [c for c in cs if str(c.get("result", "")).startswith("Error")]
    kinds = Counter()
    for c in errs:
        a = str(c.get("arguments"))
        kinds["latex" if "\\" in a else "variable/letters" if re.search(
            r"[a-zA-Z]", re.sub(r"sqrt|pi|sin|cos|tan|log|exp|abs|round", "", a)) else "other"] += 1
    print(f"  unsplit items {len(single)}: calculator calls {len(cs)}, errors {len(errs)} ({pct(len(errs), len(cs)).strip()}%)"
          f", failed calls sent: {dict(kinds)}")
    print(f"  split items {len(rows) - len(single)}: tool calls made (count only) "
          f"{sum((r.get('attempt') or {}).get('tool_call_count') or 0 for r in rows if split(r))}")
    lost = [r for r in rows if r["sample_id"] in raw and ok(raw[r["sample_id"]]) and not ok(r)]
    won = [r for r in rows if r["sample_id"] in raw and ok(r) and not ok(raw[r["sample_id"]])]
    print(f"  only raw right {len(lost)}  (split {sum(map(split, lost))}, unsplit {len(lost) - sum(map(split, lost))})")
    c = Counter(cause_split(r, "math500") if split(r) else cause_lost(r, "math500", J["math500"]) for r in lost)
    for k, v in c.most_common():
        print(f"    {v:>4}  {k}")
    print(f"  only {S} right {len(won)}  (split {sum(map(split, won))})")
    c = Counter("split" if split(r) else cause_won(r, raw[r['sample_id']], "math500", J["math500"]) for r in won)
    for k, v in c.most_common():
        print(f"    {v:>4}  {k}")
    print("  accuracy by level (n, raw / public_on)")
    for lv, v in sorted(groups(rows, lambda r: meta(r).get("level")).items(), key=lambda kv: str(kv[0])):
        ids = [r["sample_id"] for r in v if r["sample_id"] in raw]
        print(f"    level {lv}: n={len(ids):<4} {acc([raw[i] for i in ids]).strip()} / {acc(v).strip()}")
    for name, rs in (("raw", list(raw.values())), (S, rows), (S + " unsplit", single),
                     (S + " split", [r for r in rows if split(r)])):
        print(f"  no \\boxed in the answer, {name}: {pct(sum(no_final(r, 'math500') for r in rs), len(rs)).strip()}% of {len(rs)}")

    print("\n== A. ARC-C")
    rows = list(d[("arc_c", S)].values())
    raw = d[("arc_c", "raw")]

    def fav(r):
        if split(r):
            return "split (tool calls not kept)"
        f = favoured(r)
        gold = str(r["ground_truth"]).strip()
        return "no tool" if f is None else "tie / nothing" if f == "?" else "favours gold" if f == gold else "favours a wrong option"
    print(f"  which option the knowledge results cover best (n={len(rows)})")
    show(groups(rows, fav))
    changed = [r for r in rows if r["sample_id"] in raw
               and str(r.get("prediction")).strip() != str(raw[r["sample_id"]].get("prediction")).strip()]
    print(f"  answer differs from Raw on {len(changed)} items (split {sum(map(split, changed))})")
    c = Counter()
    for r in changed:
        rr = raw[r["sample_id"]]
        move = "raw right -> wrong" if ok(rr) and not ok(r) else "raw wrong -> right" if ok(r) and not ok(rr) else "wrong -> wrong"
        where = "split" if split(r) else "unsplit"
        c[(move, where)] += 1
        if not split(r) and move == "raw right -> wrong":
            f = favoured(r)
            c[(move, "unsplit, picked the option the results favour" if f not in (None, "?")
               and str(r.get("prediction")).strip() == f else "unsplit, not the favoured option")] += 1
    for k, v in sorted(c.items()):
        print(f"    {v:>4}  {k[0]:<20} {k[1]}")
    sp = [r for r in rows if split(r)]
    wrong = [r for r in sp if not ok(r)]
    print(f"  split items {len(sp)}, wrong {len(wrong)}:")
    for k, v in Counter(cause_split(r, "arc_c") for r in wrong).most_common():
        print(f"    {v:>4}  {k}")
    print(f"  output chars: split {sum(len(r.get('output') or '') for r in sp) / max(len(sp), 1):.0f}, "
          f"unsplit {sum(len(r.get('output') or '') for r in rows if not split(r)) / max(len(rows) - len(sp), 1):.0f}")


if __name__ == "__main__":
    main()
