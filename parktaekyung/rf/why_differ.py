"""Why do the model's answer and the program's answer differ, and how does the model judge
between them? Records only (nothing is re-run).

Reads rf/run.py records (solve program, several decide wordings) for each model and bench.
Only items where the program ran and its value differed from the model's own answer.

Two kinds of difference:
  calc slip    the model's written solution has a calculation step that is wrong
               (an "a op b = c" line whose left side does not give c)
  other        no wrong step found: the model set the problem up differently
               (or the step is not in a form we can check, e.g. words, sqrt)

How the model judged (decide output, one wording):
  recalculated   the judging text contains "a op b = c" steps
  recalc wrong   at least one of those steps is wrong
  then: how often it took the program's value in each case

The step check reads +, -, *, /, x, \\times, \\cdot, \\div, \\frac{}{} and parentheses over
plain numbers (commas and $ removed). A result written with d decimals is allowed the
rounding of d decimals; a whole-number result of a non-whole left side is allowed rounding
to the nearest whole. Steps with words, powers or roots are skipped, so "no wrong step" means
"none found", not "none there".

    .venv-rf/bin/python rf/why_differ.py
    .venv-rf/bin/python rf/why_differ.py --models 7B --bench gsmhard --examples 4
"""

from __future__ import annotations

import argparse
import ast
import json
import re
from fractions import Fraction
from pathlib import Path

KIT = Path(__file__).resolve().parents[1]
NUM = r"\d+(?:\.\d+)?"
STEP = re.compile(rf"((?:\(\s*)*-?{NUM}(?:\s*\)|\s*[-+*/]\s*(?:\(\s*)*-?{NUM})+(?:\s*\))*)\s*=\s*(-?{NUM})(?![\d.]*\s*[-+*/(])")


def clean(t: str) -> str:
    t = t.replace("\u2212", "-").replace("\u00d7", "*").replace("\u00f7", "/")
    t = re.sub(r"\\(?:d|t)?frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1)/(\2)", t)
    t = re.sub(r"\\times|\\cdot|\\ast", "*", t)
    t = re.sub(r"\\div", "/", t)
    t = re.sub(r"(?<=\d)\s+x\s+(?=\d)", " * ", t)
    t = re.sub(r"\\[,!; ]|\\left|\\right|\\\(|\\\)|\\\[|\\\]", " ", t)
    t = re.sub(r"(?<=\d),(?=\d{3}\b)", "", t)
    return t.replace("$", " ").replace("{", "(").replace("}", ")")


def _ev(n):
    if isinstance(n, ast.Expression):
        return _ev(n.body)
    if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
        return Fraction(str(n.value))
    if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.USub, ast.UAdd)):
        v = _ev(n.operand)
        return -v if isinstance(n.op, ast.USub) else v
    if isinstance(n, ast.BinOp) and isinstance(n.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
        a, b = _ev(n.left), _ev(n.right)
        if isinstance(n.op, ast.Add):
            return a + b
        if isinstance(n.op, ast.Sub):
            return a - b
        if isinstance(n.op, ast.Mult):
            return a * b
        return a / b
    raise ValueError


def steps(text: str) -> list[tuple[str, bool, bool]]:
    """(step, right, big) for each checkable "a op b = c"; big: a number >= 1000 in it."""
    out = []
    t = clean(str(text or ""))
    for m in STEP.finditer(t):
        prev = t[m.start() - 1:m.start()]           # touching char: 2x, a^2, f(3)
        before = t[:m.start()].rstrip()[-1:]         # last non-space char: an operator
        after = t[m.end():m.end() + 1]
        if ((prev and (prev.isalnum() or prev in "._^)")) or (before and before in "*/+-^")
                or (after and (after.isalpha() or after in "^_"))):
            continue  # part of a longer expression with variables or powers: not a plain step
        lhs, rhs = m.group(1).strip(), m.group(2)
        if lhs.count("(") != lhs.count(")"):
            lhs = lhs.lstrip("( ") if lhs.count("(") > lhs.count(")") else lhs.rstrip(") ")
        try:
            left = _ev(ast.parse(lhs.replace(" ", ""), mode="eval"))
        except (ValueError, SyntaxError, ZeroDivisionError, RecursionError):
            continue
        right = Fraction(rhs)
        dec = len(rhs.split(".")[1]) if "." in rhs else 0
        # rounded or cut off to the decimals shown (622952.2777 for 622952.27777...)
        tol = Fraction(1, 10**dec) if (dec or left.denominator != 1) else Fraction(0)
        ok = abs(left - right) <= tol + Fraction(1, 10**9)
        big = any(abs(float(x)) >= 1000 for x in re.findall(NUM, lhs + " " + rhs))
        out.append((f"{lhs} = {rhs}", ok, big))
    return out


RERUN = re.compile(r"\bre-?run|re-?running|running the (?:program|code) again|upon running|"
                   r"(?:when|if) (?:we|I) run (?:the|this) (?:program|code)", re.IGNORECASE)


def _num(s):
    try:
        return float(str(s).replace(",", "").strip())
    except ValueError:
        return None


def load(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def find_file(root: Path, model: str, bench: str) -> Path | None:
    d = root / model / bench
    files = sorted(d.glob("*_solve_dp-*.jsonl")) if d.exists() else []
    return files[-1] if files else None


def pct(a: int, b: int) -> str:
    return f"{a}/{b} ({100 * a / b:.0f}%)" if b else "0/0"


def report(recs: list[dict], wording: str) -> None:
    dec = [r for r in recs if not r["solve"]["tool_failed"] and not r["solve"]["agree"]]
    tr = [r for r in dec if r["solve"]["tool_correct"] and not r["raw_correct"]]
    orr = [r for r in dec if r["raw_correct"] and not r["solve"]["tool_correct"]]
    print(f"   items where the two answers differ: {len(dec)}  (tool right only {len(tr)}, own right only {len(orr)})")

    # 1 why they differ: tool right, own wrong
    slip = [r for r in tr if any(not ok for _, ok, _ in steps(r["solution"]))]
    slip_big = [r for r in slip if any(not ok and big for _, ok, big in steps(r["solution"]))]
    print(f"   [1] tool right, own wrong: own solution has a wrong calc step {pct(len(slip), len(tr))}"
          f"  (with a number >= 1000: {len(slip_big)})")
    num = [(r, _num(r["a1"]), _num(r["solve"]["tool_value"])) for r in tr]
    num = [(r, x, y) for r, x, y in num if x is not None and y is not None and y != 0]
    near = [r for r, x, y in num if abs(x - y) <= 0.01 * abs(y)]
    print(f"       own answer within 1% of the program's (same set-up, small slip) {pct(len(near), len(num))}"
          f"; of those, wrong step found {sum(r in slip for r in near)}")

    # 2 how it judged
    for name, part in (("tool right only", tr), ("own right only", orr)):
        rows = [(r, r["solve"]["decide"][wording]) for r in part if wording in (r["solve"].get("decide") or {})]
        if not rows:
            continue
        rec = [(r, d) for r, d in rows if steps(d["output"])]
        bad = [(r, d) for r, d in rec if any(not ok for _, ok, _ in steps(d["output"]))]
        good = [(r, d) for r, d in rec if (r, d) not in bad]
        none = [(r, d) for r, d in rows if not steps(d["output"])]
        took = lambda xs: pct(sum(d["took_tool"] for _, d in xs), len(xs))  # noqa: E731
        print(f"   [2] {name:<16} n={len(rows):3}  recalculated {pct(len(rec), len(rows))},"
              f" recalc had a wrong step {pct(len(bad), len(rec))}")
        print(f"       took program value:  recalc wrong {took(bad):<12} recalc right {took(good):<12}"
              f" no recalc {took(none)}")
        own_bad = lambda r: {s for s, ok, _ in steps(r["solution"]) if not ok}  # noqa: E731
        slipped = [(r, d) for r, d in rows if own_bad(r)]
        copied = [(r, d) for r, d in slipped if own_bad(r) & {s for s, ok, _ in steps(d["output"]) if not ok}]
        rerun = [(r, d) for r, d in rows if RERUN.search(d["output"])]
        print(f"       own solution had a wrong step: {len(slipped)}; judging text repeats that same wrong step"
              f" {pct(len(copied), len(slipped))}, took program then {took(copied)}")
        print(f"       says it re-ran / ran the program {pct(len(rerun), len(rows))}, took program then {took(rerun)}")


def examples(recs: list[dict], wording: str, k: int, questions: dict) -> None:
    dec = [r for r in recs if not r["solve"]["tool_failed"] and not r["solve"]["agree"]
           and wording in (r["solve"].get("decide") or {})]
    groups = (("tool right, model kept its own wrong answer",
               [r for r in dec if r["solve"]["tool_correct"] and not r["raw_correct"]
                and not r["solve"]["decide"][wording]["took_tool"]]),
              ("own right, model kept it (judged right)",
               [r for r in dec if r["raw_correct"] and not r["solve"]["tool_correct"]
                and not r["solve"]["decide"][wording]["took_tool"]]))
    for title, rs in groups:
        rs = sorted(rs, key=lambda r: -sum(not ok for _, ok, _ in steps(r["solve"]["decide"][wording]["output"])))
        print(f"\n   == e.g. {title} ({len(rs)} items)")
        for r in rs[:k]:
            d = r["solve"]["decide"][wording]
            q = questions.get(r["sample_id"], "")
            print(f"   -- {r['sample_id']}  gold {r['gold']}  own {r['a1']}  program {r['solve']['tool_value']}  final {d['final']}")
            print(f"      Q: {q[:300]}")
            print("      wrong steps in own solution: "
                  + ("; ".join(s for s, ok, _ in steps(r["solution"]) if not ok)[:200] or "none found"))
            print("      wrong steps in judging text: "
                  + ("; ".join(s for s, ok, _ in steps(d["output"]) if not ok)[:200] or "none found"))
            tail = re.sub(r"\s+", " ", d["output"])[-500:]
            print(f"      judging text (end): ...{tail}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results_rf_full")
    ap.add_argument("--models", default="3B,7B,14B,32B")
    ap.add_argument("--bench", default="gsmhard,math500")
    ap.add_argument("--wording", default="orig")
    ap.add_argument("--examples", type=int, default=2, help="examples per kind (7B only, or --ex-model)")
    ap.add_argument("--ex-model", default="7B")
    a = ap.parse_args()
    root = KIT / a.root
    for bench in a.bench.split(","):
        qs = {}
        data = KIT / "data" / "team" / f"{bench}.jsonl"
        if data.exists():
            qs = {it["sample_id"]: it["question"] for it in load(data)}
        for size in a.models.split(","):
            model = f"Qwen_Qwen2.5-{size}-Instruct"
            f = find_file(root, model, bench)
            if f is None:
                continue
            recs = load(f)
            if bench == "gsmhard":
                recs = [r for r in recs if r.get("group") == "clean"]
            print(f"\n##### {bench} {size}  ({len(recs)} items, {f.name}, wording {a.wording})")
            report(recs, a.wording)
            if size == a.ex_model and a.examples:
                examples(recs, a.wording, a.examples, qs)


if __name__ == "__main__":
    main()
