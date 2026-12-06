"""Is agreement between two programs worth less when the programs are alike? Records only.

Hypothesis: the model writes both programs, so when it misreads a problem both programs
carry the same misreading and agree on the same wrong value. Agreement between programs
that set the problem up differently should then be more reliable than agreement between
near-copies.

For every item where the two programs (compute, solve) printed the same value:
  similarity   how alike the two programs are, three ways
                 text     difflib ratio over code tokens, comments and blank lines removed
                 numbers  Jaccard overlap of the numeric literals (the problem's set-up)
                 calls    Jaccard overlap of the called functions / methods
  outcome      the shared value is right or wrong

Printed: accuracy of the shared value by similarity tercile, the AUC of "low similarity"
for predicting a right value (0.5 = no signal, >0.5 = alike programs are wrong more often),
the same split within each MATH difficulty level (to rule out "hard problems give similar
programs"), and the most alike wrong pairs.

    .venv-rf/bin/python rf/independence.py
    .venv-rf/bin/python rf/independence.py --root results_rf_full --bench math500,bb_easy
"""

from __future__ import annotations

import argparse
import difflib
import io
import json
import re
import tokenize
from collections import defaultdict
from pathlib import Path

KIT = Path(__file__).resolve().parents[1]
NUM = re.compile(r"(?<![\w.])\d+(?:\.\d+)?")
CALL = re.compile(r"([A-Za-z_][\w.]*)\s*\(")


def tokens(code: str) -> list[str]:
    out = []
    try:
        for t in tokenize.generate_tokens(io.StringIO(code).readline):
            if t.type in (tokenize.COMMENT, tokenize.NL, tokenize.NEWLINE, tokenize.INDENT,
                          tokenize.DEDENT, tokenize.ENDMARKER):
                continue
            if t.type == tokenize.STRING and t.string.lstrip("rbuRBU").startswith(('"""', "'''")):
                continue  # docstrings
            out.append(t.string)
    except (tokenize.TokenError, IndentationError, SyntaxError):
        out = re.findall(r"\w+|[^\s\w]", re.sub(r"#.*", "", code))
    return out


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a | b else 1.0


def sims(c1: str, c2: str) -> dict:
    t1, t2 = tokens(c1), tokens(c2)
    code1, code2 = " ".join(t1), " ".join(t2)
    return {"text": difflib.SequenceMatcher(None, t1, t2, autojunk=False).ratio(),
            "numbers": jaccard(set(NUM.findall(code1)), set(NUM.findall(code2))),
            "calls": jaccard(set(CALL.findall(code1)), set(CALL.findall(code2)))}


def auc(low_is_good: list[tuple[float, bool]]) -> float:
    """P(sim of a right pair < sim of a wrong pair); ties count half."""
    right = [s for s, ok in low_is_good if ok]
    wrong = [s for s, ok in low_is_good if not ok]
    if not right or not wrong:
        return float("nan")
    win = sum((r < w) + 0.5 * (r == w) for r in right for w in wrong)
    return win / (len(right) * len(wrong))


def terciles(rows: list[tuple[float, bool]]) -> list[tuple[str, int, float]]:
    rows = sorted(rows)
    n = len(rows)
    out = []
    for k, name in enumerate(("least alike", "middle", "most alike")):
        part = rows[k * n // 3:(k + 1) * n // 3]
        if part:
            out.append((f"{name} ({part[0][0]:.2f}-{part[-1][0]:.2f})", len(part),
                        100 * sum(ok for _, ok in part) / len(part)))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results_rf_full")
    ap.add_argument("--model", default="Qwen_Qwen2.5-3B-Instruct")
    ap.add_argument("--bench", default="math500,bb_easy")
    ap.add_argument("--file", default="exact_retry1.jsonl")
    a = ap.parse_args()
    for bench in a.bench.split(","):
        path = KIT / a.root / a.model / bench / a.file
        recs = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
        meta = {}
        data = KIT / "data" / "team" / f"{bench}.jsonl"
        if data.exists():
            for x in data.read_text().splitlines():
                if x.strip():
                    it = json.loads(x)
                    m = it.get("meta") or {}
                    meta[it["sample_id"]] = str(m.get("level") or m.get("task") or "")
        rows = []
        for r in recs:
            c, s = r["compute"], r["solve"]
            if not r.get("programs_agree"):
                continue
            ok = bool(c["tool_correct"])  # same value, so right or wrong together
            rows.append({"id": r["sample_id"], "ok": ok, "own_ok": r["raw_correct"],
                         "own_agrees": bool(c["agree"]), "group": meta.get(r["sample_id"], ""),
                         **sims(c["code"], s["code"])})
        n = len(rows)
        if not n:
            print(f"\n##### {bench}: no agreeing pairs")
            continue
        right = sum(x["ok"] for x in rows)
        print(f"\n##### {bench}: {n} items where the two programs agree; shared value right {right}"
              f" ({100 * right / n:.1f}%), wrong {n - right}")
        both3 = [x for x in rows if x["own_agrees"]]
        only2 = [x for x in rows if not x["own_agrees"]]
        for name, part in (("programs agree with own answer too", both3),
                           ("programs agree, own answer differs", only2)):
            if part:
                print(f"   {name:<38} n={len(part):4}  value right {100 * sum(x['ok'] for x in part) / len(part):5.1f}%")
        for key in ("text", "numbers", "calls"):
            pairs = [(x[key], x["ok"]) for x in rows]
            print(f"\n-- similarity by {key}: AUC(low similarity -> right) = {auc(pairs):.3f}")
            for label, k, acc in terciles(pairs):
                print(f"   {label:<30} n={k:4}  value right {acc:5.1f}%")
        groups = defaultdict(list)
        for x in rows:
            groups[x["group"]].append(x)
        if len(groups) > 1:
            print("\n-- within each level/task (text similarity, median split): value right, low vs high similarity")
            tot_w = diff_w = 0.0
            for g in sorted(groups):
                xs = sorted(groups[g], key=lambda x: x["text"])
                if len(xs) < 6 or len({x["ok"] for x in xs}) < 2:
                    continue
                half = len(xs) // 2
                lo, hi = xs[:half], xs[half:]
                a_lo = 100 * sum(x["ok"] for x in lo) / len(lo)
                a_hi = 100 * sum(x["ok"] for x in hi) / len(hi)
                print(f"   {g or '?':<16} n={len(xs):4}  low {a_lo:5.1f}%  high {a_hi:5.1f}%  diff {a_lo - a_hi:+6.1f}")
                tot_w += len(xs)
                diff_w += len(xs) * (a_lo - a_hi)
            if tot_w:
                print(f"   weighted mean diff (low - high): {diff_w / tot_w:+.1f} points")
        wrong = sorted((x for x in rows if not x["ok"]), key=lambda x: -x["text"])[:6]
        if wrong:
            print("\n-- most alike pairs that share a wrong value:")
            for x in wrong:
                print(f"   {x['id']:<26} text {x['text']:.2f}  numbers {x['numbers']:.2f}  calls {x['calls']:.2f}"
                      f"  own answer right={x['own_ok']}")


if __name__ == "__main__":
    main()
