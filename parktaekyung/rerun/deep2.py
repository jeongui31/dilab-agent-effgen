"""Follow-up to deep.py: the two measures it got wrong, and three causes to pin down.

  A  SimpleQA   is the gold answer in the search text (plain substring, as analyze.py H1)
  B  ARC-C      do the knowledge results point to the gold option more than to the others
                (word overlap per option), and what happens when EffGen changes Raw's answer
  C  MATH       what the calculator errors are; what the unfinished outputs end with;
                whether the system prompt the model saw asks for \\boxed
  D  LongMemEval  how often each system says the information is not there; score vs correct
  E  BB-Easy    a tool printed the answer but the final answer differs: what was written

    .venv-effgen/bin/python rerun/deep2.py > logs/rerun/deep2.txt
"""

from __future__ import annotations

import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from deep import BENCHES, EFF, ROOT, SYS, acc, calls, load, meta, no_final, norm, ok, pct, tool_out  # noqa: E402
from analyze import GAVE_UP  # noqa: E402

import ast  # noqa: E402

STOP = set("the a an of to in on and or for with is are was were be by as at from that this it its "
           "which what when how into than then them they their more most less can will would".split())


def words(s) -> set:
    return {w for w in norm(s).split() if len(w) > 2 and w not in STOP}


def options(r):
    m = meta(r)
    lab, opt = m.get("labels"), m.get("options")
    lab = ast.literal_eval(lab) if isinstance(lab, str) else lab
    opt = ast.literal_eval(opt) if isinstance(opt, str) else opt
    return dict(zip([str(x) for x in lab], opt))


def favoured(r) -> str | None:
    """Option whose words are covered best by the results; None if no tool, '?' on a tie."""
    if not calls(r):
        return None
    text = words(tool_out(r))
    cover = {}
    for k, o in options(r).items():
        w = words(o)
        cover[k] = len(w & text) / len(w) if w else 0.0
    best = max(cover.values())
    top = [k for k, v in cover.items() if v == best]
    return top[0] if len(top) == 1 and best > 0 else "?"


def main() -> None:
    data = {(b, s): load(ROOT, b, s) for b in BENCHES for s in SYS}

    print("== A. SimpleQA: gold answer (normalised) inside the search text")
    for s in EFF:
        rows = list(data[("simpleqa", s)].values())
        if not rows:
            continue
        g = defaultdict(list)
        for r in rows:
            gt = norm(r["ground_truth"])
            g["gold in results" if len(gt) > 1 and gt in norm(tool_out(r)) else "gold not in results"].append(r)
        print(f"  {s:<7}" + " | ".join(f"{k} n={len(v)} acc={acc(v).strip()}" for k, v in g.items()))
        raw = data[("simpleqa", "raw")]
        lost = [r for r in rows if r["sample_id"] in raw and ok(raw[r["sample_id"]]) and not ok(r)]
        won = [r for r in rows if r["sample_id"] in raw and ok(r) and not ok(raw[r["sample_id"]])]
        for name, ids in (("won", won), ("lost", lost)):
            c = Counter("gold in results" if norm(r["ground_truth"]) in norm(tool_out(r)) else "gold not in results" for r in ids)
            print(f"    {name:<5}{len(ids):>4}  {dict(c)}")
        odd = [r for r in g["gold not in results"] if ok(r)][:5]
        print(f"    right without the gold in the text, e.g. (gold | prediction):")
        for r in odd:
            print(f"      {r['sample_id']}: {str(r['ground_truth'])[:40]!r} | {str(r.get('prediction'))[:60]!r}")
        print(f"    searches per item: {Counter(len(calls(r)) for r in rows)}")
        multi = [r for r in rows if len({str(c.get('arguments')) for c in calls(r)}) > 1]
        one = [r for r in rows if len(calls(r)) == 1]
        print(f"    one search n={len(one)} acc={acc(one).strip()} | reformulated n={len(multi)} acc={acc(multi).strip()}")

    print("\n== B. ARC-C: which option do the knowledge results cover best (word overlap)")
    raw = data[("arc_c", "raw")]
    for s in EFF:
        rows = list(data[("arc_c", s)].values())
        if not rows:
            continue
        g = defaultdict(list)
        for r in rows:
            f = favoured(r)
            gold = str(r["ground_truth"]).strip()
            g["no tool" if f is None else "tie / nothing" if f == "?" else "favours gold" if f == gold else "favours a wrong option"].append(r)
        print(f"  {s:<7}" + " | ".join(f"{k} n={len(v)} acc={acc(v).strip()}" for k, v in g.items()))
        changed = [r for r in rows if r["sample_id"] in raw
                   and str(r.get("prediction")).strip() != str(raw[r["sample_id"]].get("prediction")).strip()]
        c = Counter()
        for r in changed:
            rr = raw[r["sample_id"]]
            f = favoured(r)
            fav = "no tool" if f is None else "tie" if f == "?" else "results favour gold" if f == str(r["ground_truth"]).strip() else "results favour wrong"
            move = "raw right -> wrong" if ok(rr) and not ok(r) else "raw wrong -> right" if ok(r) and not ok(rr) else "wrong -> wrong"
            c[(move, fav)] += 1
            if f not in (None, "?") and move != "wrong -> wrong":
                c[(move, "follows favoured" if str(r.get("prediction")).strip() == f else "not favoured")] += 1
        print(f"    answer changed from Raw on {len(changed)} of {len(rows)} items")
        for k, v in sorted(c.items()):
            print(f"      {v:>4}  {k[0]:<20} {k[1]}")

    print("\n== C. MATH-500")
    for s in EFF:
        rows = list(data[("math500", s)].values())
        if not rows:
            continue
        errs = Counter()
        for r in rows:
            for c in calls(r):
                res = str(c.get("result", ""))
                if res.startswith("Error"):
                    errs[re.sub(r"\d+", "#", res[:70])] += 1
        print(f"  {s}: calculator errors {sum(errs.values())}; most common:")
        for k, v in errs.most_common(6):
            print(f"    {v:>5}  {k}")
        bad_args = Counter()
        for r in rows:
            for c in calls(r):
                if str(c.get("result", "")).startswith("Error"):
                    a = str(c.get("arguments"))
                    kind = ("latex" if "\\" in a else "variable/letters" if re.search(r"[a-zA-Z]{1,}", re.sub(r"sqrt|pi|sin|cos|tan|log|exp|abs|round", "", a)) else "other")
                    bad_args[kind] += 1
        print(f"    failed calls, what was sent: {dict(bad_args)}")
        nf = [r for r in rows if no_final(r, "math500")]
        ends = Counter()
        for r in nf:
            o = r.get("output") or ""
            ends["empty" if not o.strip() else "has 'Final Answer' but no \\boxed" if re.search(r"final answer", o, re.I)
                 else "ends on a tool call / thought" if re.search(r"(Action|Thought|tool_call)", o[-300:]) else "text without \\boxed"] += 1
        print(f"    no \\boxed in the answer: {len(nf)}  {dict(ends)}")
        for r in nf[:3]:
            print(f"      {r['sample_id']}: ...{(r.get('output') or '')[-160:]!r}")
        sysmsg = Counter()
        for r in rows:
            ms = (r.get("attempt") or {}).get("messages") or []
            first = next((m for m in ms if isinstance(m, dict) and m.get("role") in ("system", "user")), None)
            text = str(first.get("content")) if first else ""
            sysmsg["first prompt asks for \\boxed" if "boxed" in text else "first prompt has no \\boxed" if text else "no prompt captured"] += 1
        print(f"    {dict(sysmsg)}")

    print("\n== D. LongMemEval: 'not in the history' answers and scoring")
    for s in SYS:
        rows = list(data[("longmemeval", s)].values())
        if not rows:
            continue
        by = defaultdict(list)
        for r in rows:
            by[meta(r).get("evidence", "?")].append(r)
        says = lambda rs: pct(sum(bool(GAVE_UP.search(r.get("output") or "")) for r in rs), len(rs))
        mean_score = sum(float(r.get("score") or 0) for r in rows) / len(rows) * 100
        print(f"  {s:<7} says-not-there {says(rows)}%  ({', '.join(f'{k} {says(v).strip()}%' for k, v in sorted(by.items()))})"
              f"  | correct {acc(rows).strip()}%  mean score {mean_score:.2f}  output chars {sum(len(r.get('output') or '') for r in rows) / len(rows):.0f}")

    print("\n== E. BB-Easy: a tool printed the answer, final answer differs")
    for s in EFF:
        for r in data[("bb_easy", s)].values():
            if ok(r) or no_final(r, "bb_easy"):
                continue
            outs = [str(c.get("result", "")).strip().splitlines()[-1:] for c in calls(r)]
            last = [o[0] for o in outs if o]
            gt = str(r["ground_truth"])
            if any(norm(x) == norm(gt) for x in last):
                print(f"  {s:<7}{r['sample_id']:<28} gold {gt[:40]!r} | wrote {str(r.get('prediction'))[:50]!r}")


if __name__ == "__main__":
    main()
