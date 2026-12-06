"""Raw's answer next to the agent's trajectory, for a few items. Reads records only.

For each id: the question and gold answer, the end of Raw's output, then every tool call
of the agent run (input and output) and the end of its final output.

    .venv-effgen/bin/python rerun/compare_items.py math500-1 math500-10
    .venv-effgen/bin/python rerun/compare_items.py --system team_code --root results_team3 math500-115
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analyze import att, load, ok  # noqa: E402

KIT = Path(__file__).resolve().parents[1]


def short(text, n: int, tail: bool = False) -> str:
    text = str(text or "")
    if len(text) <= n:
        return text
    return f"…[{len(text) - n} chars]… " + text[-n:] if tail else text[:n] + f" …[+{len(text) - n} chars]"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ids", nargs="+")
    ap.add_argument("--bench", default="math500")
    ap.add_argument("--system", default="team_paper2_stop")
    ap.add_argument("--root", default="results_team2")
    ap.add_argument("--raw-root", default="results_rerun")
    ap.add_argument("--raw-system", default="raw")
    a = ap.parse_args()
    agent = load(str(KIT / a.root), a.bench, a.system)
    raw = load(str(KIT / a.raw_root), a.bench, a.raw_system)
    for i in a.ids:
        r, w = agent.get(i), raw.get(i)
        if r is None:
            print(f"{i}: not in {a.root}/{a.system}")
            continue
        print("=" * 100)
        print(f"[{i}] meta={r.get('meta')}")
        print(f"Q: {short(r.get('question'), 700)}")
        print(f"GOLD: {r.get('ground_truth')}")
        if w is not None:
            print(f"\n--- RAW  correct={ok(w)}  prediction={w.get('prediction')}")
            print(short(w.get("output"), 900, tail=True))
        at = att(r)
        print(f"\n--- AGENT ({a.system})  correct={ok(r)}  prediction={r.get('prediction')}  "
              f"stop={at.get('stop_reason')}  tool calls={len(at.get('tool_calls') or [])}")
        for k, c in enumerate(at.get("tool_calls") or [], 1):
            print(f"  step {k}: {c.get('name')}")
            print(f"    input : {short(c.get('arguments'), 400)}")
            print(f"    output: {short(c.get('result'), 300)}")
        print("  final output:")
        print("  " + short(r.get("output"), 900, tail=True).replace("\n", "\n  "))


if __name__ == "__main__":
    main()
