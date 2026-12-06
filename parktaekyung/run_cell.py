"""Run one benchmark with effGen's own harness (tests/benchmarks/agentloop/live.py).

This file only calls the repository's code. It does what the harness README's
"Live" example does, plus one thing the repository leaves to the caller:
LongMemEval has no vendored sample file, so it is written once with the
repository's own LongMemEval loader.

    python run_cell.py --bench math500 --port 8001
    python run_cell.py --bench arc_c --port 8003 --n 5      # quick check
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

KIT = Path(__file__).resolve().parent
REPO = Path(os.environ.get("EFFGEN_REPO", KIT / "effGen")).resolve()
DATA = Path(os.environ.get("KIT_DATA_DIR", KIT / "data")).resolve()
# The copied harness reads this at import time (harness/config.py).
os.environ["AGENTLOOP_DATA_DIR"] = str(DATA)
sys.path.insert(0, str(REPO))

from tests.benchmarks.agentloop.harness.benchmarks import load_benchmark  # noqa: E402
from tests.benchmarks.agentloop.live import (  # noqa: E402
    LiveRun,
    default_samples_path,
    run_cell,
)

BENCHES = ("math500", "bb_easy", "simpleqa", "longmemeval", "arc_c")
MODEL = "Qwen/Qwen2.5-3B-Instruct"


#: Sets whose vendored fixture is a prefix of the full split, and whose harness
#: loader reads the full split from Hugging Face with the same ids
#: (math500-<i>, arc_c-<i>). With --full the loader is used, and a run that
#: already did the fixture's 200 resumes from there.
FULL_FROM_LOADER = ("math500", "arc_c")


def samples_for(bench: str, full: bool = False) -> Path:
    vendored = default_samples_path(bench)
    if full and bench in FULL_FROM_LOADER:
        path = DATA / "samples" / f"{bench}_full.jsonl"
    elif vendored.exists():
        return vendored
    else:
        # LongMemEval: no fixture in the repository. Use its own loader over
        # data/longmemeval/longmemeval_oracle.json and keep the result.
        path = DATA / "samples" / f"{bench}.jsonl"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            for s in load_benchmark(bench).load():
                f.write(json.dumps(s.to_dict(), ensure_ascii=False, default=str) + "\n")
    return path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True, choices=BENCHES)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--n", type=int, default=None, help="first n samples only")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--results", default=str(KIT / "results"))
    ap.add_argument("--system", default="effgen", help="folder name for this arm")
    ap.add_argument("--samples", default=None,
                    help="use this sample file instead (e.g. data/samples/simpleqa_500.jsonl)")
    ap.add_argument("--full", action="store_true",
                    help="MATH-500 / ARC-C: whole split via the harness loader "
                         "(500 / 1,172) instead of the vendored first 200")
    ap.add_argument("--components", choices=["off", "on"], default="off",
                    help="on: AUTO mode + memory + prompt optimizer (components_on.py)")
    ap.add_argument("--compress", choices=["sys", "query"], default="sys",
                    help="with --components on: where the prompt optimizer is applied")
    ap.add_argument("--tool-mode", choices=["react", "native"], default="react",
                    help="with --components on: effGen tool_calling_mode")
    ap.add_argument("--route", choices=["auto", "paper-q", "paper-full"], default="auto",
                    help="with --components on: v1.3.0 AUTO router, or the paper's "
                         "C(q)>=7 rule scored on the question / the whole prompt")
    args = ap.parse_args()

    factory = None
    if args.components == "on":
        from components_on import make_factory

        factory = make_factory(args.compress, args.tool_mode, args.route)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    model_dir = args.model.replace("/", "_")
    out = Path(args.results) / model_dir / args.bench / args.system

    outcome = run_cell(LiveRun(
        bench=args.bench,
        model=args.model,
        base_url=f"http://{args.host}:{args.port}/v1",
        out_dir=out,
        n=args.n,
        concurrency=args.concurrency,
        samples_path=Path(args.samples).resolve() if args.samples else samples_for(args.bench, args.full),
        # live.py caches only web_search, so both arms of a comparison see
        # the same search results.
        tool_cache_dir=Path(args.results) / "_tool_cache",
        label=args.system,
        agent_factory=factory,
    ))
    s = outcome.summary
    print(f"{args.bench}: {s['accuracy']:.2f}% on {s['completed']} samples "
          f"(state={s['state']}, errors={s['errors']}) -> {out}")


if __name__ == "__main__":
    main()
