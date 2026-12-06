"""Reason first, then a tool check: straight on the raw model, no effGen.

Talks to a vLLM OpenAI server. Only the item files (data/team/<bench>.jsonl) and the Raw
prompt wording come from the earlier runs, so Raw here is the same Raw as before; scoring
is rf/score.py (math-verify for MATH).

Per item, in stages (scoring runs in the main thread between stages):
  1 solve     Raw prompt -> written solution, answer a1                         (= Raw)
  2 programs  from that same solution, two programs, each run once:
                compute  re-does the solution's own calculations as written
                solve    solves the problem independently
              with --exact (default) both are told to print exact values (fractions,
              sympy) instead of decimals.
  3 decide    per variant, only when the program's value t differs from a1: the model
              sees solution, program and t, and writes the final \\boxed{} answer.

Reported (all from the same items and the same solutions):
  Raw                    step 1 alone
  <v> model decides      the decide step's answer where it ran, else a1
  <v> trust tool         t wherever t differs from a1, else a1
  either right           a1 or any program value right: ceiling of picking per item
  gate (+keep / +decide) both programs give the same value and it differs from a1
                         -> t; otherwise a1 (keep) or the solve variant's decided answer
  tokens/item            prompt + completion, per variant (solve + its program + decide)

Since the GSM-Hard round the defaults are: the solve program only (--variants), and four
decide wordings run on the same disagreements (--decide orig,neutral,tool,pick; see DECIDE).
The summary then shows, per wording, how often the model took the tool value / kept its own
/ wrote something else, split by who was right (tool / own / neither). The earlier runs
are --variants compute,solve --decide orig.

    .venv-rf/bin/python rf/run.py --port 8001 --bench gsmhard --every 1
    .venv-rf/bin/python rf/run.py --port 8001 --bench math500 --every 5 --variants compute,solve --decide orig
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import textwrap
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score import Scorer  # noqa: E402

KIT = Path(__file__).resolve().parents[1]
GEN = {"temperature": 0.0, "top_p": 0.9, "top_k": 50, "repetition_penalty": 1.0,
       "max_tokens": 2048, "seed": 42}

# Raw prompts: the same wording as the earlier Raw runs.
RAW = {
    "math500": ("You are a mathematics expert. Solve the problem step by step and put the "
                "final answer in \\boxed{answer}.",
                "Problem: {q}\n\nSolve it step by step and put the final answer in \\boxed{answer}."),
    "bb_easy": ("You are a helpful assistant. Solve the problem step by step.", "{q}"),
    # new for this runner (no earlier Raw run to match)
    "gsmhard": ("You are a helpful assistant. Solve the problem step by step and put the final "
                "answer in \\boxed{}.", "{q}"),
}

EXACT = (" If the value is not a whole number, keep it exact: use fractions or sympy (Rational, "
         "sqrt, pi, I) and print the exact value, not a decimal, unless the problem asks for a "
         "decimal.")
COMPUTE_PROMPT = (
    "Below is a problem and a solution written for it.\n\n"
    "PROBLEM:\n{q}\n\nSOLUTION:\n{sol}\n\n"
    "Write one short Python program that re-does the calculations of THIS solution exactly "
    "as the solution sets them up (same numbers, same formulas, same steps; do not look for "
    "a different method and do not change the setup). The program must print only the final "
    "value the solution's steps lead to.{exact} Reply with the program in one ```python block."
)
SOLVE_PROMPT = (
    "PROBLEM:\n{q}\n\n"
    "Write one short Python program that solves this problem and prints only the final "
    "answer.{exact} Reply with the program in one ```python block."
)
DECIDE_PROMPT = (
    "PROBLEM:\n{q}\n\nYOUR SOLUTION:\n{sol}\n\n"
    "A program re-checking the calculations was run:\n```python\n{code}\n```\nIt printed: {t}\n\n"
    "Your solution's answer and the program's output differ. Check where the difference comes "
    "from. If an arithmetic or counting step in your solution is wrong, correct it; if the "
    "program set the problem up wrongly, keep your reasoning. Then give the final answer in "
    "\\boxed{{}}."
)
# Decide-step wordings, all run on the same disagreements (--decide picks which).
#   orig     the wording of the earlier runs; its "keep your reasoning" clause may lean
#            the model towards its own answer
#   neutral  no lean either way
#   tool     leans towards the program
#   pick     choose A (own answer) or B (program value) only: the final answer is then
#            copied by the code, so no miscopying is possible
_DECIDE_HEAD = ("PROBLEM:\n{q}\n\nYOUR SOLUTION:\n{sol}\n\n"
                "A Python program written for this problem:\n```python\n{code}\n```\nIt printed: {t}\n\n")
DECIDE = {
    "orig": DECIDE_PROMPT,
    "neutral": _DECIDE_HEAD + (
        "Your solution's answer and the program's output differ. Work out which one is "
        "correct, then give the final answer in \\boxed{{}}."),
    "tool": _DECIDE_HEAD + (
        "Your solution's answer and the program's output differ. Programs do arithmetic "
        "exactly, while calculations written by hand often slip. Use the program's output as "
        "the final answer unless you find a specific mistake in how the program reads the "
        "problem. Give the final answer in \\boxed{{}}."),
    "pick": _DECIDE_HEAD + (
        "Two answers differ:\nA (your solution): {a1}\nB (the program): {t}\n"
        "Which one is correct? Think briefly, then reply with \\boxed{{A}} or \\boxed{{B}}."),
}
PICK = re.compile(r"\\boxed\{\s*(?:\\text\{)?\s*([AB])\b")
RETRY_PROMPT = (
    "Running that program failed:\n{err}\n\nFix the program. Reply with the corrected program "
    "in one ```python block; it must print only the final value."
)
VARIANTS = ("compute", "solve")
CODE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.S)

# Runs the program like a notebook cell: a trailing bare expression is printed.
DRIVER = """\
import ast, sys
source = sys.stdin.read()
tree = ast.parse(source)
tail = None
if tree.body and isinstance(tree.body[-1], ast.Expr):
    tail = tree.body.pop()
scope = {"__name__": "__main__"}
exec(compile(tree, "<code>", "exec"), scope)
if tail is not None:
    value = eval(compile(ast.Expression(tail.value), "<code>", "eval"), scope)
    if value is not None:
        print(repr(value) if isinstance(value, str) else value)
"""


def run_python(code: str, timeout: int = 30) -> tuple[str, bool]:
    """(last printed line, failed)."""
    src = textwrap.dedent(str(code)).strip()
    if not src:
        return "", True
    try:
        p = subprocess.run([sys.executable, "-I", "-c", DRIVER], input=src, capture_output=True,
                           text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return f"Error: timeout {timeout}s", True
    if p.returncode != 0:
        return "Error: " + (p.stderr.strip().splitlines() or ["?"])[-1][:300], True
    # A program that prints "\frac{1}{2}" or "\boxed{x}" without a raw string prints a form
    # feed or backspace instead of the backslash. str.splitlines() also splits on form feeds
    # and carriage returns, so "\frac..." used to lose everything before "rac". Split on
    # newlines only, then put the backslash letters back.
    lines = [_unescape(x).strip() for x in p.stdout.split("\n") if x.strip()]
    return (lines[-1][:300], False) if lines else ("", True)


_CTRL = {"\x07": "\\a", "\x08": "\\b", "\x0c": "\\f", "\x0b": "\\v", "\r": "\\r", "\t": "\\t"}


def _unescape(s: str) -> str:
    return "".join(_CTRL.get(ch, ch) for ch in s)


class Client:
    def __init__(self, port: int, model: str) -> None:
        self.url = f"http://127.0.0.1:{port}/v1/chat/completions"
        self.model = model
        self.http = httpx.Client(timeout=600)

    def chat(self, messages) -> tuple[str, int]:
        body = {"model": self.model, "messages": messages, **GEN}
        for attempt in range(3):
            try:
                r = self.http.post(self.url, json=body)
                r.raise_for_status()
                break
            except httpx.HTTPError:
                if attempt == 2:
                    raise
        d = r.json()
        u = d.get("usage") or {}
        return d["choices"][0]["message"].get("content") or "", int(u.get("total_tokens") or 0)


def question(item: dict) -> str:
    return item["question"] if not item.get("context") else f"{item['context']}\n\n{item['question']}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--bench", default="math500", choices=sorted(RAW))
    ap.add_argument("--data", default=None, help="default: data/team/<bench>.jsonl")
    ap.add_argument("--every", type=int, default=5, help="take every k-th item (1 = all)")
    ap.add_argument("--no-exact", action="store_true", help="drop the exact-value instruction")
    ap.add_argument("--retries", type=int, default=1,
                    help="when a program errors or prints nothing, show the error and ask for a fix (times)")
    ap.add_argument("--variants", default="solve", help="programs to write: solve, compute or both (comma)")
    ap.add_argument("--decide", default="orig,neutral,tool,pick",
                    help="decide-step wordings to run on the same disagreements (comma); see DECIDE")
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--out", default=str(KIT / "results_rf"))
    a = ap.parse_args()
    variants = tuple(v for v in VARIANTS if v in a.variants.split(","))
    prompts = [p for p in a.decide.split(",") if p]
    assert variants and all(p in DECIDE for p in prompts), (a.variants, a.decide)

    data = Path(a.data) if a.data else KIT / "data" / "team" / f"{a.bench}.jsonl"
    items = [json.loads(x) for x in data.read_text().splitlines() if x.strip()][::a.every]
    sc = Scorer(a.bench)
    cli = Client(a.port, a.model)
    exact = "" if a.no_exact else EXACT
    sys_p, user_p = RAW[a.bench]
    pool = ThreadPoolExecutor(a.concurrency)
    tag = (("exact" if exact else "plain") + (f"_retry{a.retries}" if a.retries else "")
           + ("" if variants == VARIANTS else "_" + "+".join(variants))
           + ("" if prompts == ["orig"] else "_dp-" + "+".join(prompts)))
    out = Path(a.out) / a.model.replace("/", "_") / a.bench / f"{tag}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    print(f"{a.bench}: {len(items)} items (every {a.every}th of {data.name}), model {a.model}, programs {tag}")

    # 1 solve
    sols = list(pool.map(lambda it: cli.chat([{"role": "system", "content": sys_p},
                                              {"role": "user", "content": user_p.replace("{q}", it["question"])}]),
                         items))
    recs = []
    for it, (sol, tok) in zip(items, sols):
        gold = sc.gold(it)
        a1 = sc.read(it, sol)
        recs.append({"sample_id": it["sample_id"], "group": (it.get("meta") or {}).get("task", ""),
                     "gold": str(it["answer"]), "solution": sol,
                     "a1": sc.show(a1), "raw_correct": sc.same(it, gold, a1), "tok_solve": tok,
                     "_a1": a1, "_gold": gold})
    print(f"  1 solve done: Raw {sum(r['raw_correct'] for r in recs)}/{len(recs)}")

    # 2 programs
    def program(job):
        it, r, v = job
        q = question(it)
        prompt = (COMPUTE_PROMPT.format(q=q, sol=r["solution"], exact=exact) if v == "compute"
                  else SOLVE_PROMPT.format(q=q, exact=exact))
        msgs = [{"role": "user", "content": prompt}]
        reply, tok = cli.chat(msgs)
        m = CODE.search(reply)
        code = m.group(1) if m else reply
        value, failed = run_python(code)
        first_error, tries = (value or "printed nothing") if failed else "", 0
        while failed and tries < a.retries:
            tries += 1
            msgs += [{"role": "assistant", "content": reply},
                     {"role": "user", "content": RETRY_PROMPT.format(err=value or "the program printed nothing")}]
            reply, t2 = cli.chat(msgs)
            tok += t2
            m = CODE.search(reply)
            code = m.group(1) if m else reply
            value, failed = run_python(code)
        extra = {"retries": tries, "first_error": first_error}
        return code, value, failed, tok, (None if failed else sc.prepare_tool(value)), extra

    jobs = [(it, r, v) for it, r in zip(items, recs) for v in variants]
    for (it, r, v), (code, value, failed, tok, tex, extra) in zip(jobs, pool.map(program, jobs)):
        t = None if failed else sc.read_tool(it, value, tex)
        ok_t = t is not None and t != []
        r[v] = {"code": code, "value": value, "tool_failed": failed or not ok_t, "tok_program": tok, **extra,
                "tool_value": sc.show(t) if ok_t else "",
                "tool_correct": ok_t and sc.same(it, r["_gold"], t),
                "agree": ok_t and sc.same(it, r["_a1"], t)}
        r[v]["_t"] = t
    print("  2 programs done")

    # 3 decide where the program's value differs from a1, once per wording
    def decide(job):
        it, r, v, name = job
        d = r[v]
        return cli.chat([{"role": "user", "content": DECIDE[name].format(
            q=question(it), sol=r["solution"], code=d["code"], t=d["value"], a1=r["a1"] or "(none)")}])

    djobs = [(it, r, v, name) for it, r in zip(items, recs) for v in variants
             if not r[v]["tool_failed"] and not r[v]["agree"] for name in prompts]
    for (it, r, v, name), (text, tok) in zip(djobs, pool.map(decide, djobs)):
        d = r[v]
        if name == "pick":
            m = PICK.findall(text)
            choice = m[-1] if m else ""
            p = d["_t"] if choice == "B" else r["_a1"]  # no clear choice: own answer stands
            extra = {"choice": choice or "none"}
        else:
            p, extra = sc.read(it, text), {}
        d.setdefault("decide", {})[name] = {
            "output": text, "tok": tok, "final": sc.show(p), **extra,
            "correct": sc.same(it, r["_gold"], p),
            "took_tool": sc.same(it, d["_t"], p), "kept_own": sc.same(it, r["_a1"], p)}
    for it, r in zip(items, recs):
        for v in variants:
            d = r[v]
            if d.get("decide"):  # top-level fields as in earlier records: the first wording
                first = d["decide"][prompts[0]]
                d.update(decided=True, decide_output=first["output"], tok_decide=first["tok"],
                         final=first["final"], correct=first["correct"])
            else:
                d.update(decided=False, tok_decide=0, final=r["a1"], correct=r["raw_correct"])
        if len(variants) == 2:
            c, s = r["compute"], r["solve"]
            r["programs_agree"] = (not c["tool_failed"] and not s["tool_failed"]
                                   and sc.same(it, c["_t"], s["_t"]))
    pool.shutdown()

    with out.open("w") as f:
        for r in recs:
            row = {k: v for k, v in r.items() if not k.startswith("_")}
            for v in variants:
                row[v] = {k: x for k, x in r[v].items() if not k.startswith("_")}
            f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
    summarize_groups(recs)
    print(f"\nsaved {out}")


def summarize(recs: list[dict], brief: bool = False) -> None:
    """Policy table (and, unless brief, program / decide / retry details).
    Works on old records (one decide wording, both programs) and new ones."""
    n = len(recs)
    if not n:
        return
    raw = sum(r["raw_correct"] for r in recs)
    variants = [v for v in VARIANTS if v in recs[0]]
    names = sorted({k for r in recs for v in variants for k in (r[v].get("decide") or {})},
                   key=lambda k: list(DECIDE).index(k))

    def trust(r, v):
        d = r[v]
        return d["tool_correct"] if not d["tool_failed"] and not d["agree"] else r["raw_correct"]

    def decided(r, v, name):
        dd = r[v].get("decide") or {}
        if name is None:
            return r[v]["correct"]
        return dd[name]["correct"] if name in dd else r["raw_correct"]

    def gate(r, fallback):
        s = r["solve"]
        if r["programs_agree"] and not s["agree"]:
            return s["tool_correct"]
        return fallback

    rows = [("Raw (solution only)", raw)]
    for v in variants:
        for name in names or [None]:
            rows.append((f"{v}: decides" + (f" ({name})" if name else ""), sum(decided(r, v, name) for r in recs)))
        rows.append((f"{v}: trust tool", sum(trust(r, v) for r in recs)))
    rows.append(("either right (ceiling)", sum(r["raw_correct"] or any(r[v]["tool_correct"] for v in variants)
                                               for r in recs)))
    if len(variants) == 2:
        rows.append(("gate + keep own", sum(gate(r, r["raw_correct"]) for r in recs)))
        rows.append(("gate + solve decides", sum(gate(r, r["solve"]["correct"]) for r in recs)))
    print(f"\n{'policy':<30}{'correct':>8}{'%':>7}")
    for name, k in rows:
        print(f"{name:<30}{k:>8}{100 * k / n:>7.1f}")
    if brief:
        return
    for v in variants:
        dec = [r for r in recs if r[v]["decided"]]
        fail = sum(r[v]["tool_failed"] for r in recs)
        ag = [r for r in recs if r[v]["agree"]]
        print(f"-- {v}: program failed {fail}, agreed with own {len(ag)} (right {sum(r['raw_correct'] for r in ag)}),"
              f" differed {len(dec)} (own right {sum(r['raw_correct'] for r in dec)},"
              f" tool right {sum(r[v]['tool_correct'] for r in dec)}), tool right overall"
              f" {sum(r[v]['tool_correct'] for r in recs)}/{n}")
        if not names:
            continue
        # what each wording did where the two answers differed, split by who was right
        print(f"   decide on the {len(dec)} differing items: % that took the tool value / kept own / other;"
              f" final right")
        parts = (("tool right", [r for r in dec if r[v]["tool_correct"]]),
                 ("own right", [r for r in dec if r["raw_correct"]]),
                 ("both wrong", [r for r in dec if not r[v]["tool_correct"] and not r["raw_correct"]]))
        print(f"   {'wording':<9}" + "".join(f"{f'{p} (n={len(rs)})':>34}" for p, rs in parts)
              + f"{'tokens/item':>13}")
        for name in names:
            cells = []
            for _, rs in parts:
                ds = [r[v]["decide"][name] for r in rs if name in (r[v].get("decide") or {})]
                k = len(ds) or 1
                took = sum(d["took_tool"] for d in ds)
                kept = sum(d["kept_own"] and not d["took_tool"] for d in ds)
                cells.append(f"{100 * took / k:5.0f}/{100 * kept / k:3.0f}/{100 * (len(ds) - took - kept) / k:3.0f};"
                             f" right {sum(d['correct'] for d in ds):3}")
            tok = sum(r["tok_solve"] + r[v]["tok_program"]
                      + (r[v].get("decide") or {}).get(name, {}).get("tok", 0) for r in recs) / n
            print(f"   {name:<9}" + "".join(f"{c:>34}" for c in cells) + f"{tok:>13.0f}")
        if "pick" in names:
            ch = [r[v]["decide"]["pick"].get("choice") for r in dec if "pick" in (r[v].get("decide") or {})]
            print(f"   pick: chose A {ch.count('A')}, B {ch.count('B')}, no clear choice {ch.count('none')}")
    for v in variants:
        tried = [r for r in recs if r[v].get("retries")]
        if tried:
            print(f"-- {v} retry: {len(tried)} programs failed first, {sum(not r[v]['tool_failed'] for r in tried)} ran after"
                  f" retry, {sum(r[v]['tool_correct'] for r in tried)} of those right")
    if len(variants) == 2:
        fired = [r for r in recs if r["programs_agree"] and not r["solve"]["agree"]]
        print(f"-- gate: programs agree {sum(r['programs_agree'] for r in recs)}, fired {len(fired)},"
              f" tool right when fired {sum(r['solve']['tool_correct'] for r in fired)}/{len(fired)}")


def summarize_groups(recs: list[dict]) -> None:
    """All items, then each group (meta.task) if the items come in a few groups (GSM-Hard)."""
    summarize(recs)
    groups = sorted({r.get("group", "") for r in recs})
    if 1 < len(groups) <= 4:
        for g in groups:
            part = [r for r in recs if r.get("group", "") == g]
            print(f"\n==== group {g}: {len(part)} items")
            summarize(part, brief=g != "clean")


if __name__ == "__main__":
    main()
