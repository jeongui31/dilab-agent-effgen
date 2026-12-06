"""Print the results next to the paper, read with the repository's own reader.

`RecordTree` (tests/benchmarks/agentloop/records.py) re-scores every record with
the copied scorer and refuses a cell that did not finish, so a number printed
here is one the harness itself stands behind.

    python report.py
    python report.py --allow-partial     # look at a run still in progress
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

KIT = Path(__file__).resolve().parent
REPO = Path(os.environ.get("EFFGEN_REPO", KIT / "effGen")).resolve()
os.environ.setdefault("AGENTLOOP_DATA_DIR", str(Path(os.environ.get("KIT_DATA_DIR", KIT / "data")).resolve()))
sys.path.insert(0, str(REPO))

from tests.benchmarks.agentloop.records import RecordTree  # noqa: E402

#: EffGen Table 2 (p.7), Qwen2.5-3B: Raw Model and EffGen columns.
PAPER_3B = {
    "math500": ("MATH-500", 55.00, 59.20),
    "bb_easy": ("BB-Easy", 42.05, 81.71),
    "simpleqa": ("SimpleQA", 2.00, 58.00),
    "longmemeval": ("LongMemEval", 29.25, 32.29),
    "arc_c": ("ARC-C", 79.28, 86.10),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(KIT / "results"))
    ap.add_argument("--system", default="effgen",
                    help="one arm, or several separated by commas (effgen,on_sys_react,...)")
    ap.add_argument("--allow-partial", action="store_true")
    args = ap.parse_args()

    tree = RecordTree(args.results)
    for system in [s.strip() for s in args.system.split(",") if s.strip()]:
        report(tree, system, args.allow_partial)


def report(tree, system: str, allow_partial: bool) -> None:
    print(f"\n== {system} ==")
    head = (f"{'bench':<12}{'n':>5}{'ours':>8}{'paper':>8}{'diff':>8}{'paper raw':>11}"
            f"{'strict':>8}{'llm':>6}{'tools':>7}{'tokens':>8}{'err':>5}{'empty':>6}")
    print(head)
    print("-" * len(head))
    notes = []
    for bench, (label, raw, eff) in PAPER_3B.items():
        try:
            cell = tree.load("3B", bench, system, allow_partial=allow_partial)
            st = cell.stats()
        except Exception as exc:  # missing, unfinished or drifted cell
            print(f"{label:<12}{'—':>5}  ({type(exc).__name__}: {str(exc)[:70]})")
            continue
        strict = "—" if st.accuracy_strict is None else f"{st.accuracy_strict:.2f}"
        print(f"{label:<12}{st.n:>5}{st.accuracy:>8.2f}{eff:>8.2f}{st.accuracy - eff:>+8.2f}"
              f"{raw:>11.2f}{strict:>8}{st.mean_llm_calls:>6.1f}{st.mean_tool_calls:>7.2f}"
              f"{st.mean_total_tokens:>8.0f}{st.errors:>5}{st.empty_outputs:>6}")
        stops = ", ".join(f"{r.reason} {r.n} (acc {r.accuracy:.0f}%)" for r in st.stop_reasons[:4])
        notes.append(f"  {label}: stop reasons — {stops}")
    print()
    print("\n".join(notes))
    print("strict = accuracy counting only runs that answered (records.py).")


if __name__ == "__main__":
    main()
