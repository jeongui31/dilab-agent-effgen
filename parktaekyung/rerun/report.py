"""Raw Model / paper EffGen / public-code EffGen, side by side.

Accuracy comes from the repository's RecordTree, which re-scores every record
and refuses an unfinished cell. Pairs are compared on the same items (McNemar).

    .venv-effgen/bin/python rerun/report.py [--results results_rerun] [--allow-partial]
"""

from __future__ import annotations

import argparse
import os
import sys
from collections import defaultdict
from pathlib import Path

KIT = Path(__file__).resolve().parents[1]
REPO = Path(os.environ.get("EFFGEN_REPO", KIT / "effGen")).resolve()
os.environ["AGENTLOOP_DATA_DIR"] = str(Path(os.environ.get("KIT_DATA_DIR", KIT / "data")).resolve())
sys.path[:0] = [str(REPO), str(KIT)]

from analyze import acc, load, mcnemar, ok  # noqa: E402
from tests.benchmarks.agentloop.records import RecordTree  # noqa: E402

SYSTEMS = {"raw": "Raw Model", "paper": "Paper EffGen", "public": "Public EffGen",
           "paper_auto": "Paper(auto)", "public_on": "Public(all on)", "paper_med": "Paper(MEDIUM)",
           "paper_v2": "Paper v2", "team_paper": "Team paper", "team_code": "Team code",
           "team_raw": "Team raw"}
#: team_* run on data/team, where BB-Easy has 500 items (make_team_samples.py)
FULL = {("bb_easy", "team_paper"): 500, ("bb_easy", "team_code"): 500, ("bb_easy", "team_raw"): 500}
EXTRA = ("paper_auto", "public_on", "paper_med", "paper_v2", "team_paper", "team_code", "team_raw")
#: label, full size here, paper Table 2 (3B) Raw and EffGen
BENCHES = {"math500": ("MATH-500", 500, 55.00, 59.20), "bb_easy": ("BB-Easy", 240, 42.05, 81.71),
           "simpleqa": ("SimpleQA", 500, 2.00, 58.00),
           "longmemeval": ("LongMemEval", 500, 29.25, 32.29),
           "arc_c": ("ARC-C", 300, 79.28, 86.10)}
PAIRS = (("raw", "paper"), ("raw", "public"), ("public", "paper"),
         ("paper", "paper_auto"),   # differs only in the tool-call format
         ("paper_auto", "public"),  # differs only in the system-prompt compression
         ("raw", "public_on"),
         ("public", "public_on"),   # the four components off vs on, public code
         ("paper_auto", "public_on"),  # differs only in the routing rule (tau = 7 vs v1.3.0 AUTO)
         ("raw", "paper_med"),
         ("paper_med", "paper"),     # differs only in the optimizer size (MEDIUM vs SMALL)
         ("raw", "paper_v2"),
         ("paper_med", "paper_v2"),  # memory (Table 28), MATH code tool, child limit
         ("paper_v2", "team_paper"),   # team limits (MATH only: BB-Easy ids differ)
         ("public_on", "team_code"),   # team limits (MATH only: BB-Easy ids differ)
         ("team_code", "team_paper"),
         ("raw", "team_paper"),        # MATH only
         ("raw", "team_code"),         # MATH only
         ("team_raw", "team_paper"),   # team data (BB-Easy 500)
         ("team_raw", "team_code"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(KIT / "results_rerun"))
    ap.add_argument("--allow-partial", action="store_true")
    args = ap.parse_args()
    root = str(Path(args.results).resolve())
    tree = RecordTree(root)

    print(f"{'bench':<13}{'n':>5}" + "".join(f"{v:>15}" for v in SYSTEMS.values())
          + f"{'[Table 2 Raw':>14}{'EffGen]':>9}")
    notes, cost = [], []
    for bench, (label, full, t_raw, t_eff) in BENCHES.items():
        cells, n = "", 0
        for system in SYSTEMS:
            try:
                # BB-Easy holds the 240-item fixture and the 500-item team set side by side,
                # so the harness's "same count as the other systems" check cannot hold
                # there; the per-system size check below (FULL, "*") stands in for it.
                st = tree.load("3B", bench, system, allow_partial=args.allow_partial,
                               check_siblings=bench != "bb_easy").stats()
            except Exception as exc:
                cells += f"{'-':>15}"
                if system in EXTRA and not os.path.isdir(os.path.join(root, "Qwen_Qwen2.5-3B-Instruct", bench, system)):
                    continue  # the extra condition, not run (yet)
                notes.append(f"  {label}/{system}: {type(exc).__name__}: {str(exc)[:90]}")
                continue
            partial = "" if st.n == FULL.get((bench, system), full) else "*"
            cells += f"{f'{st.accuracy:.2f}{partial}':>15}"
            n = max(n, st.n)
            cost.append(f"  {label:<13}{system:<8}llm={st.mean_llm_calls:5.2f} tools={st.mean_tool_calls:5.2f} "
                        f"tokens={st.mean_total_tokens:7.0f} err={st.errors} empty={st.empty_outputs}")
        print(f"{label:<13}{n:>5}{cells}{t_raw:>14.2f}{t_eff:>9.2f}")
    print("* = not the full sample; Team columns: BB-Easy is the 500-item team set, not the 240 fixture")

    print("\npaired on the same items (b: only first right, c: only second right)")
    for bench, (label, *_rest) in BENCHES.items():
        for a, b in PAIRS:
            A, B = load(root, bench, a), load(root, bench, b)
            # identity/manifest/wire are .json; only records.jsonl and routing.jsonl are .jsonl
            ids = [i for i in A if i in B]
            if not ids:
                continue
            x = sum(ok(A[i]) and not ok(B[i]) for i in ids)
            y = sum(ok(B[i]) and not ok(A[i]) for i in ids)
            p = mcnemar(x, y)
            print(f"  {label:<13}{a:>10} vs {b:<10} n={len(ids):<4} b={x:<4} c={y:<4} "
                  f"p={p:.3g}{'  *' if p < 0.05 else ''}")

    print("\nLongMemEval, by whether the 12,000-character cut left the evidence in the prompt")
    for system in SYSTEMS:
        groups = defaultdict(list)
        for r in load(root, "longmemeval", system).values():
            groups[(r.get("meta") or {}).get("evidence", "?")].append(r)
        if groups:
            print(f"  {system:<8}" + "  ".join(f"{k} n={len(v)} acc={acc(v):.1f}"
                                               for k, v in sorted(groups.items())))
    print("\ncost per item")
    print("\n".join(cost))
    if notes:
        print("\nmissing or refused")
        print("\n".join(notes))


if __name__ == "__main__":
    main()
