"""Why the three systems differ, item by item. Written by us (no such script in the repository).

Reads results_rerun/ and the samples, and re-uses the harness's own scorers to ask
"would this tool output, given as the answer, have been scored right?".

  1  overview       accuracy, tool use, answers never written, tokens
  2  where          accuracy by level / task / grade / answer type / question type
  3  tool vs answer did a tool output hold the answer, and did the final answer follow it
  4  flips          items only Raw got right, and items only EffGen got right, by cause
  5  paper/public   the two EffGen systems differ in tool-call format (text ReAct vs
                    native) and system-prompt compression; where that shows
  6  examples       ids per cause, for trajectories.py

    .venv-effgen/bin/python rerun/deep.py > logs/rerun/deep.txt
"""

from __future__ import annotations

import ast
import json
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

KIT = Path(__file__).resolve().parents[1]
REPO = Path(os.environ.get("EFFGEN_REPO", KIT / "effGen")).resolve()
DATA = Path(os.environ.get("KIT_DATA_DIR", KIT / "data")).resolve()
os.environ["AGENTLOOP_DATA_DIR"] = str(DATA)
sys.path[:0] = [str(REPO), str(KIT)]

from analyze import GAVE_UP, TOOL_LEFT, load, mcnemar, norm, ok  # noqa: E402
from tests.benchmarks.agentloop.harness.benchmarks import load_benchmark  # noqa: E402
from tests.benchmarks.agentloop.harness.types import Sample  # noqa: E402

ROOT = os.environ.get("RESULTS", str(KIT / "results_rerun"))
BENCHES = {"math500": "MATH-500", "bb_easy": "BB-Easy", "simpleqa": "SimpleQA",
           "longmemeval": "LongMemEval", "arc_c": "ARC-C"}
SYS = ("raw", "paper", "public", "paper_auto")
EFF = ("paper", "public", "paper_auto")
#: (first, second, what differs between them)
PAIRS2 = (("paper", "public", "call format + prompt compression"),
          ("paper", "paper_auto", "call format only (ReAct text vs auto)"),
          ("paper_auto", "public", "system-prompt compression only"))
NUM = re.compile(r"-?\d+(?:\.\d+)?(?:/\d+)?")


# ------------------------------------------------------------------ helpers
def meta(r) -> dict:
    m = r.get("meta") or {}
    return ast.literal_eval(m) if isinstance(m, str) else m


def calls(r) -> list:
    return (r.get("attempt") or {}).get("tool_calls") or []


def tool_out(r) -> str:
    return "\n".join(str(c.get("result", "")) for c in calls(r))


def no_final(r, bench) -> bool:
    a = r.get("attempt") or {}
    if a.get("stop_reason") not in (None, "final_answer"):
        return True
    return bench in ("math500", "bb_easy") and "\\boxed" not in (r.get("output") or "")


def pct(k, n) -> str:
    return f"{100 * k / n:5.1f}" if n else "   — "


def acc(rows) -> str:
    rows = list(rows)
    return pct(sum(ok(r) for r in rows), len(rows))


def numbers(s) -> set:
    out = set()
    for x in NUM.findall(str(s)):
        try:
            a, _, b = x.partition("/")
            out.add(round(float(a) / float(b) if b else float(a), 6))
        except (ValueError, ZeroDivisionError):
            pass
    return out


class Judge:
    """The harness scorer, applied to text the model did not give as its answer."""

    def __init__(self, bench: str):
        self.bench = bench
        self.scorer = load_benchmark(bench)
        self.samples = {}
        for line in open(DATA / "rerun" / f"{bench}.jsonl", encoding="utf-8"):
            d = json.loads(line)
            m = d.get("meta") or {}
            self.samples[d["sample_id"]] = Sample(d["sample_id"], d["question"], d["answer"],
                                                  d.get("context", ""),
                                                  ast.literal_eval(m) if isinstance(m, str) else m)

    def right(self, sid: str, text: str) -> bool:
        try:
            got = self.scorer.score(self.samples[sid], text)[0]
            return bool(got) and float(got) > 0
        except Exception:
            return False

    def tool_had_answer(self, r) -> bool | None:
        """None when no tool ran. ARC: the correct option's text is in the results."""
        cs = [c for c in calls(r) if str(c.get("result", "")).strip()]
        if not cs:
            return None
        if self.bench == "arc_c":
            m = meta(r)
            labels = m.get("labels")
            options = m.get("options")
            labels = ast.literal_eval(labels) if isinstance(labels, str) else labels
            options = ast.literal_eval(options) if isinstance(options, str) else options
            try:
                gold = norm(options[labels.index(str(r["ground_truth"]).strip())])
            except Exception:
                return None
            return len(gold) > 2 and gold in norm(tool_out(r))
        if self.bench == "simpleqa":
            return self.right(r["sample_id"], tool_out(r))
        for c in cs:  # math / bb: the output itself, as the boxed answer
            res = str(c["result"]).strip()
            if res.startswith("Error"):
                continue
            if self.right(r["sample_id"], f"\\boxed{{{res}}}"):
                return True
            last = res.splitlines()[-1].strip() if res else ""
            if last and self.right(r["sample_id"], f"\\boxed{{{last}}}"):
                return True
        return False

    def follows_tool(self, r) -> bool:
        """The final answer is a value a tool printed (math / bb)."""
        p = numbers(r.get("prediction"))
        if len(p) != 1:
            return False
        return bool(p & set().union(*[numbers(c.get("result")) for c in calls(r)] or [set()]))


def cause_lost(r, bench, judge) -> str:
    """Why EffGen got wrong an item Raw got right."""
    out = r.get("output") or ""
    if no_final(r, bench):
        return "no final answer written" + (" (step limit)" if (r.get("attempt") or {}).get("stop_reason") not in (None, "final_answer") else "")
    had = judge.tool_had_answer(r)
    if had:
        return "a tool output had the answer, final answer differs"
    if bench in ("math500", "bb_easy") and calls(r) and judge.follows_tool(r):
        return "answered with a wrong tool output"
    if bench in ("simpleqa", "arc_c") and had is False:
        return "retrieval did not hold the answer"
    if TOOL_LEFT.search(out):
        return "tool call left in the answer text"
    if GAVE_UP.search(out):
        return "said the information is not there"
    if bench in ("math500", "bb_easy", "simpleqa") and len(norm(r["ground_truth"])) > 1 \
            and norm(r["ground_truth"]) in norm(out):
        return "right value in the output, scored wrong"
    if not calls(r):
        return "no tool used, different answer"
    return "tool used, other wrong answer"


def cause_won(r, raw, bench, judge) -> str:
    """Why EffGen got right an item Raw got wrong."""
    had = judge.tool_had_answer(r)
    if had is None:
        why = "no tool used"
    elif had:
        why = "a tool output had the answer"
    else:
        why = "tool used, output lacked the answer"
    rawwhy = "raw wrote no answer" if no_final(raw, bench) else "raw answered wrong"
    return f"{why} / {rawwhy}"


def stratum(r, bench) -> str:
    m = meta(r)
    return {"math500": lambda: f"level {m.get('level')}",
            "bb_easy": lambda: str(m.get("task")),
            "arc_c": lambda: f"grade {m.get('grade')}",
            "simpleqa": lambda: str(m.get("answer_type")),
            "longmemeval": lambda: str(m.get("question_type"))}[bench]()


# ------------------------------------------------------------------ main
def main() -> None:
    data = {(b, s): load(ROOT, b, s) for b in BENCHES for s in SYS}
    missing = [k for k, v in data.items() if not v]
    if missing:
        print("missing cells:", missing)
    judges = {b: Judge(b) for b in BENCHES}
    examples = defaultdict(list)

    print("== 1. overview  (tool% = items with at least one tool call; nofinal = no final answer written)")
    print(f"  {'bench':<12}{'system':<8}{'acc':>6}{'tool%':>7}{'calls':>7}{'toolerr%':>9}{'nofinal%':>9}{'tokens':>8}  tools used")
    for b in BENCHES:
        for s in SYS:
            rows = list(data[(b, s)].values())
            if not rows:
                continue
            n = len(rows)
            used = sum(bool(calls(r)) for r in rows)
            ncalls = sum(len(calls(r)) for r in rows)
            errs = sum(str(c.get("result", "")).startswith("Error") for r in rows for c in calls(r))
            names = Counter(c.get("name") for r in rows for c in calls(r))
            tok = sum((r.get("attempt") or {}).get("total_tokens") or 0 for r in rows) / n
            print(f"  {BENCHES[b]:<12}{s:<8}{acc(rows):>6}{pct(used, n):>7}{ncalls / n:7.2f}"
                  f"{pct(errs, ncalls):>9}{pct(sum(no_final(r, b) for r in rows), n):>9}{tok:8.0f}  {dict(names)}")

    print("\n== 2. accuracy by stratum  (n, raw / paper / public)")
    for b in BENCHES:
        groups = defaultdict(lambda: defaultdict(list))
        for s in SYS:
            for r in data[(b, s)].values():
                groups[stratum(r, b)][s].append(r)
        print(f"  {BENCHES[b]}")
        for g in sorted(groups):
            n = len(groups[g]["raw"])
            print(f"    {g:<28} n={n:<4}" + " / ".join(acc(groups[g][s]) for s in SYS))
        if b == "longmemeval":
            ev = defaultdict(lambda: defaultdict(list))
            for s in SYS:
                for r in data[(b, s)].values():
                    ev[meta(r).get("evidence", "?")][s].append(r)
            for g in sorted(ev):
                print(f"    evidence {g:<19} n={len(ev[g]['raw']):<4}" + " / ".join(acc(ev[g][s]) for s in SYS))

    print("\n== 3. did a tool output hold the answer, and did the final answer follow it?")
    print("     (MATH/BB: a tool output scored right as the boxed answer; SimpleQA: scorer finds the")
    print("      answer in the search text; ARC: correct option text in the knowledge results)")
    for b in ("math500", "bb_easy", "simpleqa", "arc_c"):
        for s in EFF:
            rows = list(data[(b, s)].values())
            if not rows:
                continue
            cell = defaultdict(list)
            for r in rows:
                had = judges[b].tool_had_answer(r)
                cell["no tool" if had is None else ("tool had it" if had else "tool lacked it")].append(r)
            parts = [f"{k} n={len(v)} acc={acc(v).strip()}" for k, v in cell.items()]
            print(f"  {BENCHES[b]:<12}{s:<7} " + " | ".join(parts))
            if b in ("math500", "bb_easy"):
                wrong = [r for r in rows if not ok(r) and calls(r) and not no_final(r, b)]
                f = sum(judges[b].follows_tool(r) for r in wrong)
                print(f"  {'':<19} wrong answers with a tool call: {len(wrong)}, answer = a tool output value: {f}")

    print("\n== 4. flips against Raw  (lost = only Raw right; won = only EffGen right)")
    for b in BENCHES:
        raw = data[(b, "raw")]
        for s in EFF:
            e = data[(b, s)]
            both = [i for i in raw if i in e]
            lost = [i for i in both if ok(raw[i]) and not ok(e[i])]
            won = [i for i in both if ok(e[i]) and not ok(raw[i])]
            print(f"  {BENCHES[b]} {s}: lost {len(lost)}, won {len(won)}, p={mcnemar(len(lost), len(won)):.3g}")
            for title, ids, fn in (("lost", lost, lambda i: cause_lost(e[i], b, judges[b])),
                                   ("won ", won, lambda i: cause_won(e[i], raw[i], b, judges[b]))):
                c = Counter()
                for i in ids:
                    k = fn(i)
                    c[k] += 1
                    if len(examples[(b, s, title.strip(), k)]) < 3:
                        examples[(b, s, title.strip(), k)].append(i)
                for k, v in c.most_common():
                    print(f"    {title} {v:>4}  {k}")

    print("\n== 5. between the EffGen systems")
    for sa, sb, what in PAIRS2:
      print(f"  -- {sa} vs {sb}: {what}")
      for b in BENCHES:
        p, q = data[(b, sa)], data[(b, sb)]
        both = [i for i in p if i in q]
        if not both:
            continue
        left = lambda rows: pct(sum(bool(TOOL_LEFT.search(r.get("output") or "")) for r in rows), len(rows))
        gave = lambda rows: pct(sum(bool(GAVE_UP.search(r.get("output") or "")) for r in rows), len(rows))
        stops = lambda rows: dict(Counter((r.get("attempt") or {}).get("stop_reason") for r in rows))
        for s, rows in ((sa, [p[i] for i in both]), (sb, [q[i] for i in both])):
            print(f"  {BENCHES[b]:<12}{s:<7} tool-left-in-text {left(rows)}%  says-not-there {gave(rows)}%  "
                  f"steps {sum((r.get('attempt') or {}).get('iterations') or 0 for r in rows) / len(rows):.2f}  stops {stops(rows)}")
        pl = [i for i in both if ok(q[i]) and not ok(p[i])]
        ql = [i for i in both if ok(p[i]) and not ok(q[i])]
        c1 = Counter(cause_lost(p[i], b, judges[b]) for i in pl)
        c2 = Counter(cause_lost(q[i], b, judges[b]) for i in ql)
        print(f"    acc {acc([p[i] for i in both]).strip()} vs {acc([q[i] for i in both]).strip()}, p={mcnemar(len(pl), len(ql)):.3g}")
        print(f"    only {sb} right {len(pl)}: {sa} failed as {dict(c1.most_common())}")
        print(f"    only {sa} right {len(ql)}: {sb} failed as {dict(c2.most_common())}")
        for i in pl[:3]:
            examples[(b, sa, f"vs {sb}", cause_lost(p[i], b, judges[b]))].append(i)

    print("\n== 6. example ids  (python trajectories.py ... to read them)")
    for k, ids in examples.items():
        print(f"  {'/'.join(k[:3])}: {k[3]}: {' '.join(ids[:3])}")


if __name__ == "__main__":
    main()
