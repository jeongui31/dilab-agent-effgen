"""One real trajectory per finding, for the case slides. Written by us.

Picks, by fixed rules, the item with the shortest question in each group:

  bb_gain     BB-Easy  Raw wrong, paper EffGen right, python printed the answer
  sqa_gain    SimpleQA Raw wrong, paper EffGen right, gold in the search results
  math_err    MATH     Raw right, paper EffGen wrong, calculator error, no \\boxed
  math_tool   MATH     Raw right, an EffGen wrong, answered with a wrong calculator value
  arc_shake   ARC-C    Raw right, public EffGen wrong, results did not favour the chosen option
  lme_answer  LongMem  Raw says "not in the history", paper EffGen answers anyway, wrong

and checks the MATH claim "no \\boxed made the answer wrong": the public scorer falls
back to the last "Final Answer:" / "Answer:" line / last line, so it prints what the
scorer read from those outputs and whether the gold value is in them at all.

    .venv-effgen/bin/python rerun/cases.py > logs/rerun/cases.txt
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from deep import ROOT, Judge, calls, load, meta, no_final, norm, ok, tool_out  # noqa: E402
from deep2 import favoured  # noqa: E402
from analyze import GAVE_UP  # noqa: E402


def cut(s, n: int, tail: bool = False) -> str:
    s = str(s if s is not None else "").strip()
    if len(s) <= n:
        return s
    return "…" + s[-n:] if tail else s[:n] + "…"


def show(tag: str, r: dict, raw: dict | None, label: str) -> None:
    print(f"\n######## {tag}  {r['sample_id']}")
    print("Q:", cut(r["question"], 700))
    m = meta(r)
    if m.get("options"):
        print("OPTIONS:", " | ".join(f"{l}) {o}" for l, o in zip(m.get("labels") or "ABCDE", m["options"])))
    print("GOLD:", cut(r["ground_truth"], 200))
    if raw is not None:
        print(f"-- Raw  correct={ok(raw)}  pred={cut(raw.get('prediction'), 120)!r}")
        print("   output tail:", cut(raw.get("output"), 350, tail=True).replace("\n", " ⏎ "))
    a = r.get("attempt") or {}
    print(f"-- {label}  correct={ok(r)}  pred={cut(r.get('prediction'), 120)!r}  "
          f"steps={a.get('iterations')}  stop={a.get('stop_reason')}")
    for i, c in enumerate(calls(r), 1):
        print(f"   [{i}] {c.get('name')}({cut(c.get('arguments'), 220)})")
        print(f"       → {cut(c.get('result'), 320).replace(chr(10), ' ⏎ ')}")
    print("   final output:", cut(r.get("output"), 600, tail=True).replace("\n", " ⏎ "))


def pick(rows, cond):
    hits = [r for r in rows if cond(r)]
    return sorted(hits, key=lambda r: (len(r["question"]), r["sample_id"]))


def main() -> None:
    d = {(b, s): load(ROOT, b, s) for b in ("bb_easy", "simpleqa", "math500", "arc_c", "longmemeval")
         for s in ("raw", "paper", "public")}
    J = {b: Judge(b) for b in ("bb_easy", "math500")}

    def pair(b, s, cond, n=1):
        raw, eff = d[(b, "raw")], d[(b, s)]
        out = pick([r for k, r in eff.items() if k in raw], lambda r: cond(r, raw[r["sample_id"]]))
        print(f"\n== {b}/{s}: {len(out)} candidates")
        return [(r, raw[r["sample_id"]]) for r in out[:n]]

    for r, raw in pair("bb_easy", "paper", lambda r, w: ok(r) and not ok(w) and J["bb_easy"].tool_had_answer(r)):
        show("bb_gain", r, raw, "paper")
    for r, raw in pair("simpleqa", "paper", lambda r, w: ok(r) and not ok(w)
                       and len(norm(r["ground_truth"])) > 1 and norm(r["ground_truth"]) in norm(tool_out(r))):
        show("sqa_gain", r, raw, "paper")
    for r, raw in pair("math500", "paper", lambda r, w: ok(w) and not ok(r) and no_final(r, "math500")
                       and any(str(c.get("result", "")).startswith("Error") for c in calls(r)), n=2):
        show("math_err", r, raw, "paper")
    for s in ("paper", "public"):
        for r, raw in pair("math500", s, lambda r, w: ok(w) and not ok(r) and not no_final(r, "math500")
                           and calls(r) and J["math500"].follows_tool(r)):
            show("math_tool", r, raw, s)
    for r, raw in pair("arc_c", "public", lambda r, w: ok(w) and not ok(r)
                       and favoured(r) not in (None, str(r.get("prediction")).strip())):
        show("arc_shake", r, raw, "public")
    for r, raw in pair("longmemeval", "paper", lambda r, w: ok(w) is False and GAVE_UP.search(w.get("output") or "")
                       and not GAVE_UP.search(r.get("output") or "")
                       and "not in the history" in (w.get("output") or "").lower()
                       and "not in the history" not in (r.get("output") or "").lower()):
        show("lme_answer", r, raw, "paper")

    print("\n== MATH check: EffGen wrong, Raw right, no \\boxed in the EffGen output")
    for s in ("paper", "public"):
        raw, eff = d[("math500", "raw")], d[("math500", s)]
        rows = [r for k, r in eff.items() if k in raw and ok(raw[k]) and not ok(r) and no_final(r, "math500")]
        fa = [r for r in rows if "final answer" in (r.get("output") or "").lower()]
        gold_in = [r for r in rows if len(norm(r["ground_truth"])) > 0
                   and norm(r["ground_truth"]) in norm(r.get("output") or "")]
        step = [r for r in rows if (r.get("attempt") or {}).get("stop_reason") not in (None, "final_answer")]
        print(f"  {s}: {len(rows)} items | 'Final Answer' written {len(fa)} | gold text in output {len(gold_in)}"
              f" | stopped at step limit {len(step)}")
        for r in sorted(rows, key=lambda r: r["sample_id"])[:8]:
            print(f"    {r['sample_id']:<14} gold={cut(r['ground_truth'], 30)!r:<34} "
                  f"scorer read={cut(r.get('prediction'), 60)!r}")


if __name__ == "__main__":
    main()
