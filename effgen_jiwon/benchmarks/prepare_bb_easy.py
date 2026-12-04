#!/usr/bin/env python3
"""Generate all 240 BB-Easy cases using the effGen repository generator."""
import argparse
import hashlib
import json
from pathlib import Path
from effgen_harness import DEFAULT_ROOT, load_bb_easy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "bb_easy.jsonl")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--harness-root", type=Path, default=DEFAULT_ROOT)
    args = parser.parse_args()
    benchmark, _ = load_bb_easy(args.harness_root)
    samples = benchmark.load(seed=args.seed)
    if len(samples) != 240:
        raise ValueError(f"Expected 240 BB-Easy cases, got {len(samples)}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_suffix(args.out.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for index, sample in enumerate(samples):
            handle.write(json.dumps({
                "id": sample.sample_id, "task": benchmark.user_prompt(sample, with_tools=True),
                "system_prompt": benchmark.system_prompt(with_tools=True),
                "expected": str(sample.answer), "benchmark": "bb_easy",
                "dataset_index": index, "sample": sample.to_dict(),
            }, ensure_ascii=False) + "\n")
    temporary.replace(args.out)
    source = args.harness_root / "harness/benchmarks/beyondbench.py"
    args.out.with_suffix(".dataset.json").write_text(json.dumps({
        "dataset": "bb_easy", "seed": args.seed, "total_rows": len(samples),
        "generator": str(source.resolve()), "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "tools": list(benchmark.tools), "system_prompt": benchmark.system_prompt(with_tools=True),
    }, indent=2), encoding="utf-8")
    print(f"BB-Easy: generated {len(samples)} cases, seed={args.seed}: {args.out.resolve()}")


if __name__ == "__main__":
    main()
