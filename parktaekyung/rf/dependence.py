"""Whose errors does the tool carry, and where does the model's judgement fail? Records only
(plus re-running stored programs with --rerun).

Reads rf/run.py results (results_rf_full/<model>/<bench>/exact_retry1.jsonl) for a base
model (default 3B) and, if present, another model (default 7B) on the same items.

A  Error overlap with the base model's own written answer (NL = natural-language solution)
   For each source B (base compute program, base solve program, other model's programs,
   other model's NL answer), on items where B produced a value:
     acc B                 how often B is right
     B right | NL right    vs   B right | NL wrong
     lift                  P(B wrong | NL wrong) / P(B wrong): 1 = independent errors
     phi                   correlation of the two right/wrong outcomes
     OR (strata)           Mantel-Haenszel odds ratio of "both wrong" within MATH level /
                           BB task, so plain item difficulty across strata is held fixed
   If the base model's own programs overlap with its NL errors more than the other model's
   programs do (at similar accuracy), the extra overlap comes from the base model writing
   the tool input itself.

B  Is the tool able to answer when given a right input?
   Items where the base model's program ran but printed a wrong value, and the other
   model's program for the same item printed the right one (same Python tool).
   With --rerun: re-execute the base model's wrong programs and check they print the same
   value again (the tool runs the code it is given, deterministically).

C  When the program was right and differed from the base model's answer, what did the
   model do in the decide step?
     adopted       final answer right
     kept own      final answer = its first answer
     miscopied     final answer wrong, changed, and close to the program's value
                   (string similarity >= 0.8): it took the value but wrote it down wrong
     other wrong   changed to some other wrong answer

    .venv-rf/bin/python rf/dependence.py
    .venv-rf/bin/python rf/dependence.py --rerun
"""

from __future__ import annotations

import argparse
import difflib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
KIT = Path(__file__).resolve().parents[1]
VARIANTS = ("compute", "solve")


def load(root: str, model: str, bench: str, file: str) -> dict:
    p = KIT / root / model / bench / file
    if not p.exists():
        return {}
    rows = [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
    return {r["sample_id"]: r for r in rows}


def strata(bench: str) -> dict:
    out = {}
    p = KIT / "data" / "team" / f"{bench}.jsonl"
    if p.exists():
        for x in p.read_text().splitlines():
            if x.strip():
                it = json.loads(x)
                m = it.get("meta") or {}
                out[it["sample_id"]] = str(m.get("level") or m.get("task") or "")
    return out


def overlap(pairs: list[tuple[bool, bool, str]]) -> dict:
    """pairs: (NL right, B right, stratum)."""
    n = len(pairs)
    a = sum(not x and not y for x, y, _ in pairs)  # both wrong
    b = sum(not x and y for x, y, _ in pairs)      # NL wrong, B right
    c = sum(x and not y for x, y, _ in pairs)      # NL right, B wrong
    d = sum(x and y for x, y, _ in pairs)          # both right
    den = math.sqrt((a + b) * (c + d) * (a + c) * (b + d)) or float("nan")
    by = defaultdict(lambda: [0, 0, 0, 0])
    for x, y, s in pairs:
        by[s][(0 if not y else 1) if not x else (2 if not y else 3)] += 1  # a, b, c, d as above
    num = sum(t[0] * t[3] / sum(t) for t in by.values() if sum(t))
    dnm = sum(t[1] * t[2] / sum(t) for t in by.values() if sum(t))
    p_bw = (a + c) / n if n else float("nan")
    return {"n": n, "acc": 100 * (b + d) / n if n else float("nan"),
            "r_nlr": 100 * d / (c + d) if c + d else float("nan"),
            "r_nlw": 100 * b / (a + b) if a + b else float("nan"),
            "lift": (a / (a + b)) / p_bw if a + b and p_bw else float("nan"),
            "phi": (a * d - b * c) / den, "or_mh": num / dnm if dnm else float("inf")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results_rf_full")
    ap.add_argument("--base", default="Qwen_Qwen2.5-3B-Instruct")
    ap.add_argument("--other", default="Qwen_Qwen2.5-7B-Instruct")
    ap.add_argument("--bench", default="math500,bb_easy")
    ap.add_argument("--file", default="exact_retry1.jsonl")
    ap.add_argument("--rerun", action="store_true", help="re-execute the base model's wrong programs")
    a = ap.parse_args()
    short = lambda m: m.split("_")[-1].replace("-Instruct", "")  # noqa: E731
    for bench in a.bench.split(","):
        base = load(a.root, a.base, bench, a.file)
        other = load(a.root, a.other, bench, a.file)
        if not base:
            print(f"\n##### {bench}: no records for {a.base}")
            continue
        st = strata(bench)
        bn, on = short(a.base), short(a.other)
        print(f"\n##### {bench}: {len(base)} items, base {bn} (NL right {sum(r['raw_correct'] for r in base.values())})"
              + (f", other {on} on {len(set(base) & set(other))} shared items" if other else ", no other-model records yet"))

        # A
        sources = [(f"{bn} {v} program", base, v) for v in VARIANTS]
        if other:
            sources += [(f"{on} {v} program", other, v) for v in VARIANTS] + [(f"{on} NL answer", other, None)]
        print(f"\n-- A  error overlap with {bn}'s own NL answer (items where the source gave a value)")
        print(f"   {'source':<24}{'n':>5}{'acc':>7}{'right|NL right':>16}{'right|NL wrong':>16}{'lift':>7}{'phi':>7}{'OR(strata)':>12}")
        for name, recs, v in sources:
            pairs = []
            for i, r in base.items():
                o = recs.get(i)
                if o is None:
                    continue
                if v is None:
                    ok = o["raw_correct"]
                else:
                    if o[v]["tool_failed"]:
                        continue
                    ok = o[v]["tool_correct"]
                pairs.append((bool(r["raw_correct"]), bool(ok), st.get(i, "")))
            s = overlap(pairs)
            print(f"   {name:<24}{s['n']:>5}{s['acc']:>7.1f}{s['r_nlr']:>16.1f}{s['r_nlw']:>16.1f}"
                  f"{s['lift']:>7.2f}{s['phi']:>7.2f}{s['or_mh']:>12.2f}")

        # B
        print(f"\n-- B  {bn} program printed a wrong value: could the same tool answer with another input?")
        for v in VARIANTS:
            wrong = [i for i, r in base.items() if not r[v]["tool_failed"] and not r[v]["tool_correct"]]
            line = f"   {v:<8} {bn} wrong values {len(wrong)}"
            if other:
                both = [i for i in wrong if i in other]
                fixed = [i for i in both if not other[i][v]["tool_failed"] and other[i][v]["tool_correct"]]
                line += f"; of the {len(both)} with {on} records, {on}'s {v} program right on {len(fixed)}"
            print(line)
            if a.rerun and wrong:
                from run import run_python
                same = 0
                for i in wrong[:60]:
                    val, failed = run_python(base[i][v]["code"])
                    same += (not failed) and val == base[i][v]["value"]
                print(f"            re-run {min(len(wrong), 60)} of them: same printed value {same}")

        # C
        print(f"\n-- C  decide step, {bn}: program value right and different from the first answer")
        for v in VARIANTS:
            rows = [r for r in base.values() if r[v]["decided"] and r[v]["tool_correct"]]
            k = {"adopted": 0, "kept own": 0, "miscopied": 0, "other wrong": 0}
            ex = []
            for r in rows:
                d = r[v]
                if d["correct"]:
                    k["adopted"] += 1
                elif str(d["final"]).strip() == str(r["a1"]).strip():
                    k["kept own"] += 1
                elif difflib.SequenceMatcher(None, str(d["final"]), str(d["tool_value"])).ratio() >= 0.8:
                    k["miscopied"] += 1
                    if len(ex) < 3:
                        ex.append((r["sample_id"], str(d["tool_value"])[:50], str(d["final"])[:50]))
                else:
                    k["other wrong"] += 1
            n = len(rows) or 1
            print(f"   {v:<8} n={len(rows):4}  " + "  ".join(f"{x} {c} ({100 * c / n:.0f}%)" for x, c in k.items()))
            for i, t, f in ex:
                print(f"            miscopied e.g. {i}: program {t!r} -> wrote {f!r}")


if __name__ == "__main__":
    main()
