"""Item-level analysis of the finished runs. Written by us (no such script in the repository).

Reads the per-item records the harness wrote (results/<model>/<bench>/<system>/*.jsonl)
and prints, for the presentation:

  0  sanity: accuracy per cell, to check against report.py
  H1 does the tool bring the answer?  (SimpleQA: gold in search results;
     ARC-C: correct option in knowledge_search results; BB-Easy / MATH: tool used or not)
  H2 how the wrong answers fail       (no final format, gave up, tool call left in text,
     answer in output but scored wrong, plain wrong answer)
  H3 where it breaks                  (MATH level / subject, BB-Easy task / size,
     LongMemEval question type and context length)
  H4 what decomposition does to the same items  (on_sys_X vs paper_q_X: the two
     differ only in routing; paper_q never decomposed)
  H5 cost vs accuracy per cell        (CSV lines)
  H6 which differences are real       (95% Wilson interval; paired McNemar test)

Correctness is the record's own score/correct field as the harness wrote it.
"Decomposed" is detected from the output text (sub-agent / subtask markers,
stop reason sub_agent_failed; LongMemEval also >= 3 LLM calls), so it is approximate.

    .venv-effgen/bin/python analyze.py > logs/analysis.txt
"""

from __future__ import annotations

import ast
import glob
import json
import math
import re
from collections import Counter, defaultdict

MODEL = "Qwen_Qwen2.5-3B-Instruct"
BENCHES = ["math500", "bb_easy", "simpleqa", "longmemeval", "arc_c"]
SYSTEMS = ["effgen", "on_sys_react", "on_sys_native", "on_q_react", "on_q_native",
           "paper_q_react", "paper_q_native", "paper_full_react", "paper_full_native"]
SHOW = ["effgen", "on_sys_react", "on_sys_native", "paper_q_react", "paper_q_native"]
SHORT = {"effgen": "off", "on_sys_react": "onS_re", "on_sys_native": "onS_na",
         "on_q_react": "onQ_re", "on_q_native": "onQ_na", "paper_q_react": "pQ_re",
         "paper_q_native": "pQ_na", "paper_full_react": "pF_re", "paper_full_native": "pF_na"}


# ---------------------------------------------------------------- loading
def load(root: str, bench: str, system: str) -> dict:
    rows = {}
    for f in glob.glob(f"{root}/{MODEL}/{bench}/{system}/*.jsonl"):
        if f.endswith("routing.jsonl"):
            continue
        for line in open(f, encoding="utf-8"):
            line = line.strip()
            if line:
                r = json.loads(line)
                rows[r["sample_id"]] = r  # last one wins (a re-run replaces)
    return rows


def att(r):
    return r.get("attempt") or {}


def score(r) -> float:
    s = r.get("score")
    return float(s) if s is not None else float(bool(r.get("correct")))


def ok(r) -> bool:
    return bool(r.get("correct"))


def out_text(r) -> str:
    return (r.get("output") or "") + "\n" + (att(r).get("output") or "")


def tool_text(r) -> str:
    return "\n".join(str(c.get("result", "")) for c in (att(r).get("tool_calls") or []))


def tools_used(r) -> list:
    return [c.get("name") for c in (att(r).get("tool_calls") or [])]


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", str(s).lower())).strip()


def acc(rows) -> float:
    rows = list(rows)
    return 100 * sum(score(r) for r in rows) / len(rows) if rows else float("nan")


def decomposed(r, bench) -> bool:
    if att(r).get("stop_reason") == "sub_agent_failed":
        return True
    if re.search(r"sub-?agent|subtask", out_text(r), re.I):
        return True
    return bench == "longmemeval" and (att(r).get("llm_calls") or 0) >= 3


# ---------------------------------------------------------------- stats
def wilson(k: float, n: int, z: float = 1.96):
    if n == 0:
        return (float("nan"),) * 2
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (c - h), 100 * (c + h)


def mcnemar(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def fmt(x) -> str:
    return "  —  " if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:5.1f}"


# ---------------------------------------------------------------- failure types
GAVE_UP = re.compile(r"(not (found|available|specified|mentioned|provided|stated)|no (information|results|mention)"
                     r"|unable to|cannot (find|determine|be determined)|could not (find|determine)"
                     r"|do(es)? not (contain|provide|mention|specify)|insufficient)", re.I)
TOOL_LEFT = re.compile(r"(<tool_call>|\"arguments\"\s*:|^\s*Action\s*:|```(json)?\s*\{\s*\"name\")", re.I | re.M)


def failure_type(r, bench) -> str:
    a = att(r)
    if a.get("error"):
        return "error"
    if a.get("stop_reason") not in (None, "final_answer"):
        return f"stop:{a.get('stop_reason')}"
    out = out_text(r)
    gt = norm(r.get("ground_truth", ""))
    if bench == "math500" and "\\boxed" not in out:
        return "no_boxed (ended mid-way)"
    if TOOL_LEFT.search(out):
        return "tool call left in text"
    if GAVE_UP.search(out):
        return "gave up / says not found"
    if bench != "arc_c" and len(gt) >= 2 and gt in norm(out):
        return "gold in output, scored wrong"
    return "wrong answer"


# ---------------------------------------------------------------- main
def main() -> None:
    data = {(b, s): load("results", b, s) for b in BENCHES for s in SYSTEMS}
    data[("simpleqa500", "effgen")] = load("results_simpleqa500", "simpleqa", "effgen")
    have = {k: v for k, v in data.items() if v}

    # 0 sanity ------------------------------------------------------------
    print("== 0. cells: n / accuracy (check against report.py) / 95% CI")
    for (b, s), rows in sorted(have.items()):
        n = len(rows)
        lo, hi = wilson(sum(score(r) for r in rows.values()), n)
        print(f"  {b:<12}{s:<19}n={n:<5} acc={acc(rows.values()):6.2f}  CI [{lo:5.1f}, {hi:5.1f}]")

    # H1 ----------------------------------------------------------------
    print("\n== H1. does the tool bring the answer?")
    for key in [("simpleqa", "effgen"), ("simpleqa500", "effgen"), ("simpleqa", "paper_q_react"), ("simpleqa", "paper_q_native")]:
        rows = list(have.get(key, {}).values())
        if not rows:
            continue
        groups = defaultdict(list)
        for r in rows:
            t = tool_text(r)
            if not tools_used(r):
                g = "no search call"
            elif "search failed" in t and norm(r["ground_truth"]) not in norm(t):
                g = "search failed"
            elif norm(r["ground_truth"]) in norm(t):
                g = "gold in results"
            else:
                g = "gold NOT in results"
            groups[g].append(r)
        print(f"  SimpleQA {key[0]}/{key[1]} (n={len(rows)}):")
        for g in ["gold in results", "gold NOT in results", "search failed", "no search call"]:
            if groups[g]:
                print(f"    {g:<22} n={len(groups[g]):<4} acc={acc(groups[g]):5.1f}")
    for s in ["effgen", "paper_q_react", "paper_q_native"]:
        rows = list(have.get(("arc_c", s), {}).values())
        if not rows:
            continue
        groups = defaultdict(list)
        for r in rows:
            meta = r.get("meta") or {}
            try:
                labels = ast.literal_eval(meta.get("labels", "[]"))
                options = ast.literal_eval(meta.get("options", "[]"))
                gold_opt = options[labels.index(str(r["ground_truth"]).strip())]
            except Exception:
                gold_opt = ""
            if "knowledge_search" not in tools_used(r):
                g = "no knowledge_search"
            elif len(norm(gold_opt)) >= 4 and norm(gold_opt) in norm(tool_text(r)):
                g = "correct option in results"
            else:
                g = "correct option NOT in results"
            groups[g].append(r)
        print(f"  ARC-C {s} (n={len(rows)}):")
        for g in ["correct option in results", "correct option NOT in results", "no knowledge_search"]:
            if groups[g]:
                print(f"    {g:<30} n={len(groups[g]):<5} acc={acc(groups[g]):5.1f}")
    for b in ["bb_easy", "math500"]:
        for s in ["effgen", "paper_q_native"]:
            rows = list(have.get((b, s), {}).values())
            if not rows:
                continue
            groups = defaultdict(list)
            for r in rows:
                k = len(tools_used(r))
                groups["0 tool calls" if k == 0 else "1-2 tool calls" if k <= 2 else "3+ tool calls"].append(r)
            print(f"  {b} {s}: " + " | ".join(f"{g} n={len(groups[g])} acc={acc(groups[g]):.1f}"
                                            for g in ["0 tool calls", "1-2 tool calls", "3+ tool calls"] if groups[g]))

    # H2 ----------------------------------------------------------------
    print("\n== H2. how the wrong answers fail (share of wrong answers)")
    for s in ["effgen", "paper_q_react", "paper_q_native"]:
        for b in BENCHES:
            rows = [r for r in have.get((b, s), {}).values() if not ok(r)]
            if not rows:
                continue
            c = Counter(failure_type(r, b) for r in rows)
            print(f"  {b:<12}{s:<16}wrong={len(rows):<4} " +
                  ", ".join(f"{k} {100 * v / len(rows):.0f}%" for k, v in c.most_common()))
    print("  examples (effgen):")
    for b in BENCHES:
        rows = [r for r in have.get((b, "effgen"), {}).values() if not ok(r)]
        seen = set()
        for r in rows:
            t = failure_type(r, b)
            if t in seen or len(seen) >= 3:
                continue
            seen.add(t)
            print(f"    [{b} / {t}] gold={str(r.get('ground_truth'))[:40]!r} pred={str(r.get('prediction'))[:70]!r}")

    # H3 ----------------------------------------------------------------
    print("\n== H3. where it breaks (accuracy; columns = " + " ".join(SHORT[s] for s in SHOW) + ")")

    def table(bench, keyfn, title, order=None):
        cols = {s: have.get((bench, s), {}) for s in SHOW}
        keys = set()
        for rows in cols.values():
            keys |= {keyfn(r) for r in rows.values()}
        keys = order(keys) if order else sorted(keys)
        print(f"  {title:<28}" + "".join(f"{SHORT[s]:>8}" for s in SHOW) + "      n")
        for k in keys:
            line = f"    {str(k):<26}"
            n = 0
            for s in SHOW:
                sel = [r for r in cols[s].values() if keyfn(r) == k]
                n = max(n, len(sel))
                line += f"{fmt(acc(sel) if sel else None):>8}"
            print(line + f"{n:>7}")

    table("math500", lambda r: f"level {(r.get('meta') or {}).get('level')}", "MATH-500 by level")
    table("math500", lambda r: (r.get("meta") or {}).get("subject"), "MATH-500 by subject")
    table("bb_easy", lambda r: (r.get("meta") or {}).get("task"), "BB-Easy by task")
    table("bb_easy", lambda r: int((r.get("meta") or {}).get("list_size") or 0), "BB-Easy by size")
    table("longmemeval", lambda r: (r.get("meta") or {}).get("question_type"), "LongMemEval by type")
    lme = list(have.get(("longmemeval", "effgen"), {}).values())
    if lme:
        toks = sorted((att(r).get("prompt_tokens") or 0) for r in lme)
        q = [toks[len(toks) * i // 4] for i in (1, 2, 3)]

        def qbin(r):
            t = att(r).get("prompt_tokens") or 0
            i = sum(t >= x for x in q)
            return f"Q{i + 1} prompt tokens"
        print(f"  LongMemEval prompt-token quartile cut points (effgen): {q}")
        table("longmemeval", qbin, "LongMemEval by context length")

    # H4 ----------------------------------------------------------------
    print("\n== H4. decomposition on the same items (on_sys_X = AUTO, paper_q_X = never decomposed)")
    for mode in ["react", "native"]:
        a_s, b_s = f"on_sys_{mode}", f"paper_q_{mode}"
        for b in BENCHES:
            A, B = have.get((b, a_s), {}), have.get((b, b_s), {})
            ids = [i for i in A if i in B]
            if not ids:
                continue
            dec = [i for i in ids if decomposed(A[i], b)]
            rest = [i for i in ids if i not in set(dec)]
            lost = sum(ok(B[i]) and not ok(A[i]) for i in ids)
            gain = sum(ok(A[i]) and not ok(B[i]) for i in ids)
            line = (f"  {mode:<7}{b:<12}n={len(ids):<5} AUTO {acc(A[i] for i in ids):5.1f} vs none {acc(B[i] for i in ids):5.1f}"
                    f" | decomposed {len(dec):<4}")
            if dec:
                line += f"(AUTO {acc(A[i] for i in dec):5.1f} vs same items undecomposed {acc(B[i] for i in dec):5.1f})"
            if rest:
                line += f" rest AUTO {acc(A[i] for i in rest):5.1f} vs {acc(B[i] for i in rest):5.1f}"
            line += f" | flips: lost {lost} gained {gain} p={mcnemar(lost, gain):.3g}"
            print(line)

    # H5 ----------------------------------------------------------------
    print("\n== H5. cost vs accuracy (csv: bench,system,n,acc,llm_calls,total_tokens,latency_s)")
    for (b, s), rows in sorted(have.items()):
        rs = list(rows.values())
        m = lambda k: sum((att(r).get(k) or 0) for r in rs) / len(rs)
        print(f"  {b},{s},{len(rs)},{acc(rs):.2f},{m('llm_calls'):.2f},{m('total_tokens'):.0f},{m('latency_s'):.2f}")

    # H6 ----------------------------------------------------------------
    print("\n== H6. paired comparisons (same items). b = A right & B wrong, c = A wrong & B right")
    pairs = [("effgen", "paper_q_native"), ("effgen", "paper_q_react"), ("paper_q_react", "paper_q_native"),
             ("on_sys_react", "on_sys_native"), ("effgen", "on_sys_native"),
             ("paper_q_react", "paper_full_react"), ("paper_q_native", "paper_full_native")]
    for a_s, b_s in pairs:
        for b in BENCHES:
            A, B = have.get((b, a_s), {}), have.get((b, b_s), {})
            ids = [i for i in A if i in B]
            if not ids:
                continue
            x = sum(ok(A[i]) and not ok(B[i]) for i in ids)
            y = sum(ok(B[i]) and not ok(A[i]) for i in ids)
            p = mcnemar(x, y)
            star = "  *" if p < 0.05 else ""
            print(f"  {SHORT[a_s]:>6} vs {SHORT[b_s]:<6} {b:<12}n={len(ids):<5}"
                  f"{acc(A[i] for i in ids):6.1f} vs {acc(B[i] for i in ids):5.1f}  b={x:<4} c={y:<4} p={p:.3g}{star}")


if __name__ == "__main__":
    main()
