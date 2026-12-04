"""Create the original comparison inputs for MATH-500 and BB-Easy."""

import argparse
import hashlib
import importlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from effgen_harness import load_harness
from paper_full.profiles import BENCHMARKS_ROOT, DATA_DIR, PROFILES_DIR
from run_benchmark import load_cases

MATH500_REVISION = "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be"
DATASETS = ("math500", "bb_easy")


def prepare(name, directory, expected):
    raw = directory / f"{name}.jsonl"
    command = [sys.executable, str(BENCHMARKS_ROOT / f"prepare_{name}.py"), "--out", str(raw)]
    if name == "math500":
        command.extend(["--revision", MATH500_REVISION])
    subprocess.run(command, check=True)

    cases = load_cases(raw)
    package = load_harness()
    bb_easy = importlib.import_module(f"{package}.harness.benchmarks.beyondbench")
    for case in cases:
        case["paper_benchmark"] = name
        if name == "math500":
            question = case["problem"]
            case["task"] = f"Problem: {question}\n\nSolve step by step. Put your final answer in \\boxed{{answer}}."
            case["system_prompt"] = (
                "You are a mathematics expert. Use calculator for arithmetic and python_exec for "
                "programs that compute complex results. Put the final answer in \\boxed{answer}."
            )
        else:
            question = case["sample"]["question"]
            case["system_prompt"] = bb_easy.TOOL_SYSTEM
        case["routing_task"] = question

    prepared = directory / f"{name}.prepared.jsonl"
    prepared.write_text(
        "".join(json.dumps(case, ensure_ascii=False) + "\n" for case in cases), encoding="utf-8"
    )
    digest = hashlib.sha256(prepared.read_bytes()).hexdigest()
    if len(cases) != expected["count"] or digest != expected["sha256"]:
        raise ValueError(f"{name}: generated cases differ from the frozen comparison (SHA-256 {digest})")
    prepared.replace(DATA_DIR / raw.name)
    print(f"{name}: prepared {len(cases)} verified cases", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", choices=("all", *DATASETS), default="all")
    args = parser.parse_args()
    manifest = json.loads((PROFILES_DIR / "datasets.json").read_text(encoding="utf-8"))
    DATA_DIR.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=DATA_DIR) as directory:
        for name in DATASETS if args.benchmark == "all" else (args.benchmark,):
            prepare(name, Path(directory), manifest[name])


if __name__ == "__main__":
    main()
