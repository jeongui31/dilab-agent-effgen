"""Re-scores saved runs with the paper's answer matching (Appendix T.3.3), beside the
harness scorer the runs were scored with. Reads records only; no model calls.

T.3.3, "Numerical Answers (GSM8K, GSMPLUS, MATH-500, BeyondBench-Easy): We extract the
final numeric value using regex pattern \\d+(\\.\\d+)? from the last 'Final Answer'
section. Answers are normalized to remove commas, handle scientific notation, and round
to 2 decimal places. An answer is correct if |predicted - gold| < 10^-2."

What the paper leaves open, and what is done here:
  - gold: the paper does not say how a non-numeric gold (\\frac{14}{3}, p - q) becomes a
    number. The gold goes through the same extraction (last number in the string). A
    gold with no number is never matched; a wrong answer whose last number equals the
    gold's is counted correct (\\frac{1}{3} for \\frac{14}{3}, -50 for 50, (1, 2) for
    (3, 2)), as T.3.3 read literally would. A perfect \\boxed{gold} output scores 97.8.
  - "the last 'Final Answer' section": the text after the last "Final Answer" in the
    output. strict: an output without one has no answer. lenient: such an output is
    read whole (the harness prompt asks for \\boxed{}, not "Final Answer:").
  - the regex has no minus sign, so -50 is read as 50 on both sides, as printed.
  - scientific notation: a number followed by e+NN / e-NN is read as one value.

    .venv-effgen/bin/python rerun/rescore_t33.py                 # MATH-500, every cell found
    .venv-effgen/bin/python rerun/rescore_t33.py --bench bb_easy
"""

from __future__ import annotations

import argparse
import glob
import json
import re
from pathlib import Path

KIT = Path(__file__).resolve().parents[1]
MODEL_DIR = "Qwen_Qwen2.5-3B-Instruct"
NUMBER = re.compile(r"\d+(?:\.\d+)?(?:[eE][+-]?\d+)?")  # T.3.3's \d+(\.\d+)? plus the exponent
FINAL = re.compile(r"final answer", re.I)


def last_number(text: str) -> float | None:
    found = NUMBER.findall(str(text).replace(",", ""))
    if not found:
        return None
    try:
        return round(float(found[-1]), 2)
    except ValueError:
        return None


def final_section(output: str) -> str | None:
    hits = list(FINAL.finditer(output or ""))
    return output[hits[-1].end():] if hits else None


def t33(output: str, gold: str, lenient: bool) -> bool:
    section = final_section(output)
    if section is None:
        if not lenient:
            return False
        section = output or ""
    pred, ref = last_number(section), last_number(gold)
    return pred is not None and ref is not None and abs(pred - ref) < 1e-2


def cells(bench: str):
    for path in sorted(glob.glob(str(KIT / "results_*" / MODEL_DIR / bench / "*" / "records.jsonl"))):
        p = Path(path)
        yield p.parents[3].name, p.parent.name, p


def load(path: Path) -> dict:
    rows = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            rows[r["sample_id"]] = r  # a re-run replaces
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", default="math500")
    ap.add_argument("--out", default=None, help="also write the table as JSON here")
    a = ap.parse_args()
    table = []
    golds_checked = False
    for root, system, path in cells(a.bench):
        rows = load(path)
        if len(rows) < 100:  # test cells (--n 5 and the like)
            continue
        if not golds_checked:
            no_num = sum(last_number(r["ground_truth"]) is None for r in rows.values())
            print(f"{a.bench}: {len(rows)} golds, {no_num} with no number in them "
                  "(never matched by T.3.3)")
            golds_checked = True
        n = len(rows)
        harness = sum(bool(r.get("correct")) for r in rows.values())
        strict = sum(t33(r.get("output") or "", r["ground_truth"], False) for r in rows.values())
        lenient = sum(t33(r.get("output") or "", r["ground_truth"], True) for r in rows.values())
        with_final = sum(final_section(r.get("output") or "") is not None for r in rows.values())
        table.append({"results": root, "system": system, "n": n,
                      "harness": round(100 * harness / n, 1),
                      "t33_strict": round(100 * strict / n, 1),
                      "t33_lenient": round(100 * lenient / n, 1),
                      "outputs_with_final_answer": with_final})
    print(f"{'results':<15}{'system':<20}{'n':>5}{'harness':>9}{'T.3.3 strict':>14}"
          f"{'T.3.3 lenient':>15}{'has Final Answer':>18}")
    for t in table:
        print(f"{t['results']:<15}{t['system']:<20}{t['n']:>5}{t['harness']:>9}{t['t33_strict']:>14}"
              f"{t['t33_lenient']:>15}{t['outputs_with_final_answer']:>18}")
    if a.out:
        Path(a.out).write_text(json.dumps(table, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
