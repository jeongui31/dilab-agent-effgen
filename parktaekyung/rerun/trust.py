"""Does the small model follow tool outputs that are wrong? Reads records only; no model calls.

For every item where the agent ran at least one tool call that returned a value (not an
"Error..." / "[tool limit]" text), over the 3 runs of each final setting:

  tool right       some tool output, given as the answer, scores right (deep.Judge.tool_had_answer)
  adopted          the final answer is a number a tool printed (deep.Judge.follows_tool:
                   the prediction has one number and a tool output contains it)

  A  tool right, final right
  B  tool right, final wrong              (had the answer from a tool, did not use it)
  C  tool wrong, adopted, final wrong     (followed a wrong tool output)
  D  tool wrong, not adopted, final right (overrode a wrong tool output)
  E  tool wrong, not adopted, final wrong

  follow-wrong rate = C / (C + D + E): when no tool output held the answer, how often the
  final answer was a tool's (wrong) number. C is also split by Raw: "Raw right" means the
  model alone got the item right, so the wrong tool output led it away from a known answer.

Also: items with a failed tool call (error text), and accuracy there against Raw.

    .venv-effgen/bin/python rerun/trust.py
    .venv-effgen/bin/python rerun/trust.py --model Qwen_Qwen2.5-7B-Instruct --roots results_size \
        --raw-root results_size --raw-system team_raw --bench math500
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from deep import KIT, calls  # noqa: E402
from analyze import load, ok  # noqa: E402
from why_math import ROOTS, SETTINGS, make_judge, raw_rows  # noqa: E402

FAILED = ("Error", "[tool limit]")


def failed(c) -> bool:
    return str(c.get("result", "")).lstrip().startswith(FAILED)


def main() -> None:
    import analyze

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=analyze.MODEL, help="model folder under each results root")
    ap.add_argument("--roots", default=",".join(ROOTS))
    ap.add_argument("--raw-root", default=None, help="default: the 3B Raw runs")
    ap.add_argument("--raw-system", default="team_raw")
    ap.add_argument("--bench", default="math500,bb_easy")
    ap.add_argument("--settings", default="paper,code")
    a = ap.parse_args()
    analyze.MODEL = a.model  # load() reads <root>/<MODEL>/<bench>/<system>
    roots = a.roots.split(",")
    settings = {k: SETTINGS[k] for k in a.settings.split(",")}
    for bench in a.bench.split(","):
        raw = (load(str(KIT / a.raw_root), bench, a.raw_system) if a.raw_root else raw_rows(bench))
        if not raw:
            print(f"no Raw records for {bench}")
            continue
        judge = make_judge(bench)
        print(f"\n##### {bench}  (Raw {100 * sum(ok(r) for r in raw.values()) / len(raw):.1f})")
        for k, system in settings.items():
            c = Counter()
            c_raw_right = 0
            examples = []
            err_items = err_right = err_raw_right = 0
            for root in roots:
                rows = load(str(KIT / root), bench, system)
                if not rows:
                    continue
                for i, r in rows.items():
                    cs = calls(r)
                    if any(failed(x) for x in cs):
                        err_items += 1
                        err_right += ok(r)
                        err_raw_right += ok(raw[i]) if i in raw else 0
                    good = [x for x in cs if not failed(x) and str(x.get("result", "")).strip()]
                    if not good:
                        continue
                    right = bool(judge.tool_had_answer(r))
                    adopted = judge.follows_tool(r)
                    final = ok(r)
                    if right:
                        key = "A" if final else "B"
                    elif adopted and not final:
                        key = "C"
                        if i in raw and ok(raw[i]):
                            c_raw_right += 1
                            if len(examples) < 6:
                                examples.append(i)
                    elif final:
                        key = "D"
                    else:
                        key = "E"
                    c[key] += 1
            wrong_tool = c["C"] + c["D"] + c["E"]
            n = sum(c.values())
            print(f"-- {k} ({system}), {len(roots)} run(s): {n} item-runs with a tool value")
            print(f"   A tool right, final right    {c['A']:5}")
            print(f"   B tool right, final wrong    {c['B']:5}")
            print(f"   C followed a wrong tool      {c['C']:5}   (Raw right on {c_raw_right} of them)")
            print(f"   D overrode a wrong tool      {c['D']:5}")
            print(f"   E wrong tool, other wrong    {c['E']:5}")
            if wrong_tool:
                print(f"   follow-wrong rate C/(C+D+E) = {100 * c['C'] / wrong_tool:.1f}%"
                      f"   | overrode-and-right D/(C+D+E) = {100 * c['D'] / wrong_tool:.1f}%")
            if c["A"] + c["B"]:
                print(f"   used a right tool output A/(A+B) = {100 * c['A'] / (c['A'] + c['B']):.1f}%")
            if err_items:
                print(f"   item-runs with a failed call: {err_items}, accuracy {100 * err_right / err_items:.1f}"
                      f" (Raw on same items {100 * err_raw_right / err_items:.1f})")
            if examples:
                print(f"   examples (followed wrong tool, Raw right): {', '.join(examples)}")


if __name__ == "__main__":
    main()
