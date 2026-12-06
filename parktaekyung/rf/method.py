"""Two ways to settle "own answer vs program answer" without letting the model re-solve.

Works on rf/run.py records (solve program, decide wordings). Only items where the program
ran and its value t differs from the model's answer a1 are touched; everywhere else a1
stands, exactly as in run.py.

  A  near     t and a1 are numbers within 1% of each other: the same set-up with a slipped
              calculation, so take t; otherwise the model decides (stored decide output).
              Needs no model calls.
  B  recheck  the model turns ITS OWN written solution into a program, step by step as
              written (run.py's compute prompt; the solve program is not shown), which is
              run. If that gives t, the solution's own calculation was what went wrong, so
              take t; otherwise the model decides.
  A+B         take t if either says so.

Rows per policy, columns per decide wording (the stored decide outputs; nothing re-asked).

    # A only, no server needed
    .venv-rf/bin/python rf/method.py --models 3B,7B,14B,32B --bench gsmhard,math500,bb_easy
    # add B for one model (server up), then report
    .venv-rf/bin/python rf/method.py --port 8032 --models 32B --bench gsmhard,math500
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run import CODE, COMPUTE_PROMPT, EXACT, RETRY_PROMPT, Client, question, run_python  # noqa: E402
from score import Scorer  # noqa: E402

KIT = Path(__file__).resolve().parents[1]
WORDINGS = ("orig", "neutral", "tool", "pick")


def num(s) -> Fraction | None:
    """A plain number or fraction written as the whole answer, else None."""
    t = str(s or "").strip().replace(",", "").replace("$", "").replace(" ", "")
    m = re.fullmatch(r"\\(?:d|t)?frac\{(-?\d+)\}\{(-?\d+)\}", t) or re.fullmatch(r"(-?\d+)/(-?\d+)", t)
    if m:
        return Fraction(int(m.group(1)), int(m.group(2))) if int(m.group(2)) else None
    if re.fullmatch(r"-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?", t):
        return Fraction(t)
    return None


def near(r: dict, rel: float) -> bool:
    x, y = num(r["a1"]), num(r["solve"]["tool_value"])
    if x is None or y is None:
        return False
    return abs(x - y) <= Fraction(rel) * abs(y) if y else x == 0


def differs(r: dict) -> bool:
    s = r["solve"]
    return not s["tool_failed"] and not s["agree"]


def load(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def paths(root: Path, model: str, bench: str) -> tuple[Path | None, Path | None]:
    d = root / model / bench
    base = [p for p in sorted(d.glob("*_solve_dp-*.jsonl")) if not p.stem.endswith("_recheck")] if d.exists() else []
    if not base:
        return None, None
    return base[-1], base[-1].with_name(base[-1].stem + "_recheck.jsonl")


def add_recheck(recs: list[dict], bench: str, port: int, model: str, conc: int) -> None:
    items = {}
    p = KIT / "data" / "team" / f"{bench}.jsonl"
    for it in load(p):
        items[it["sample_id"]] = it
    sc, cli = Scorer(bench), Client(port, model)
    todo = [r for r in recs if differs(r) and "recheck" not in r]

    def job(r):
        it = items[r["sample_id"]]
        msgs = [{"role": "user", "content": COMPUTE_PROMPT.format(q=question(it), sol=r["solution"], exact=EXACT)}]
        reply, tok = cli.chat(msgs)
        m = CODE.search(reply)
        code = m.group(1) if m else reply
        value, failed = run_python(code)
        if failed:  # one fix, as in run.py
            msgs += [{"role": "assistant", "content": reply},
                     {"role": "user", "content": RETRY_PROMPT.format(err=value or "the program printed nothing")}]
            reply, t2 = cli.chat(msgs)
            tok += t2
            m = CODE.search(reply)
            code = m.group(1) if m else reply
            value, failed = run_python(code)
        return code, value, failed, tok, (None if failed else sc.prepare_tool(value))

    with ThreadPoolExecutor(conc) as pool:
        outs = list(pool.map(job, todo))
    for r, (code, value, failed, tok, tex) in zip(todo, outs):  # scoring in the main thread
        it = items[r["sample_id"]]
        c = None if failed else sc.read_tool(it, value, tex)
        ok = c is not None and c != []
        t = sc.read_tool(it, r["solve"]["value"], sc.prepare_tool(r["solve"]["value"]))
        a1 = sc.read(it, r["solution"])
        r["recheck"] = {"code": code, "value": value, "tok": tok, "failed": not ok,
                        "shown": sc.show(c) if ok else "",
                        "same_as_tool": ok and sc.same(it, c, t), "same_as_own": ok and sc.same(it, c, a1)}


def report(recs: list[dict], title: str) -> None:
    n = len(recs)
    dif = [r for r in recs if differs(r)]
    ws = [w for w in WORDINGS if any(w in (r["solve"].get("decide") or {}) for r in dif)]
    has_b = any("recheck" in r for r in dif)

    def final(r, w, take_tool) -> bool:
        if not differs(r):
            return r["raw_correct"]
        if take_tool(r):
            return r["solve"]["tool_correct"]
        dd = r["solve"].get("decide") or {}
        return dd[w]["correct"] if w in dd else r["raw_correct"]

    b = lambda r: r.get("recheck", {}).get("same_as_tool", False)  # noqa: E731
    rules = [("model decides", lambda r: False),
             ("A near 1%", lambda r: near(r, 0.01)),
             ("  (A near 0.1%)", lambda r: near(r, 0.001)),
             ("  (A near 10%)", lambda r: near(r, 0.1))]
    if has_b:
        rules += [("B recheck", b), ("A+B", lambda r: near(r, 0.01) or b(r))]
    print(f"\n##### {title}  ({n} items, answers differ on {len(dif)})")
    print(f"   {'policy':<18}" + "".join(f"{w:>9}" for w in ws))
    print(f"   {'Raw':<18}" + "".join(f"{100 * sum(r['raw_correct'] for r in recs) / n:>9.1f}" for _ in ws))
    for name, rule in rules:
        print(f"   {name:<18}" + "".join(f"{100 * sum(final(r, w, rule) for r in recs) / n:>9.1f}" for w in ws))
    tt = sum(r["solve"]["tool_correct"] if differs(r) else r["raw_correct"] for r in recs)
    ceil = sum(r["raw_correct"] or (not r["solve"]["tool_failed"] and r["solve"]["tool_correct"]) for r in recs)
    print(f"   {'trust tool':<18}{100 * tt / n:>9.1f}     ceiling (either right) {100 * ceil / n:.1f}")

    # how good each signal is when it fires
    def fired(rule, label):
        f = [r for r in dif if rule(r)]
        print(f"   {label:<26} fires on {len(f):4} of {len(dif)}; program right there {sum(r['solve']['tool_correct'] for r in f)},"
              f" own right there {sum(r['raw_correct'] for r in f)}")
    fired(lambda r: near(r, 0.01), "A near 1%")
    if has_b:
        fired(b, "B recheck = program")
        rc = [r for r in dif if "recheck" in r]
        own = [r for r in rc if r["recheck"]["same_as_own"] and not b(r)]
        oth = [r for r in rc if not r["recheck"]["same_as_own"] and not b(r)]
        print(f"   B recheck = own answer      {len(own):4} (program right {sum(r['solve']['tool_correct'] for r in own)},"
              f" own right {sum(r['raw_correct'] for r in own)});  neither / failed {len(oth)}")
        print(f"   B extra tokens per item     {sum(r['recheck']['tok'] for r in rc) / n:.0f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results_rf_full")
    ap.add_argument("--models", default="3B,7B,14B,32B")
    ap.add_argument("--bench", default="gsmhard,math500,bb_easy")
    ap.add_argument("--port", type=int, default=None, help="vLLM port: run B's recheck programs first")
    ap.add_argument("--concurrency", type=int, default=16)
    a = ap.parse_args()
    root = KIT / a.root
    for bench in a.bench.split(","):
        for size in a.models.split(","):
            model = f"Qwen_Qwen2.5-{size}-Instruct"
            base, rec = paths(root, model, bench)
            if base is None:
                continue
            recs = load(rec) if rec.exists() else load(base)
            if a.port:
                add_recheck(recs, bench, a.port, model.replace("_", "/", 1), a.concurrency)
                with rec.open("w") as f:
                    for r in recs:
                        f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
            if bench == "gsmhard":
                recs = [r for r in recs if r.get("group") == "clean"]
            report(recs, f"{bench} {size}")


if __name__ == "__main__":
    main()
