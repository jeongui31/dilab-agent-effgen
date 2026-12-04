#!/usr/bin/env python3
"""Download the MATH-500 test split and export all questions for run_benchmark.py."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "math500.jsonl")
    parser.add_argument("--limit", type=int, default=500)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--revision", default="main")
    args = parser.parse_args()
    if args.limit < 1 or args.offset < 0:
        parser.error("limit must be positive; offset must be nonnegative")
    from datasets import load_dataset
    math500 = load_dataset("HuggingFaceH4/MATH-500", split="test", revision=args.revision)
    if len(math500) != 500:
        raise ValueError(f"Expected 500 test rows, got {len(math500)}")
    if args.offset >= len(math500):
        parser.error("offset is outside dataset")
    stop = min(args.offset + args.limit, len(math500))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_suffix(args.out.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for index in range(args.offset, stop):
            item = math500[index]
            case = {"id": item.get("unique_id", f"math500-{index}"),
                    "task": item["problem"] + "\n\nSolve the problem and put your final answer in \\boxed{...}.",
                    "expected": item["answer"], "problem": item["problem"],
                    "subject": item.get("subject"), "level": item.get("level"),
                    "dataset_index": index}
            handle.write(json.dumps(case, ensure_ascii=False) + "\n")
    temporary.replace(args.out)
    args.out.with_suffix(".dataset.json").write_text(json.dumps({
        "dataset": "HuggingFaceH4/MATH-500", "split": "test", "revision": args.revision,
        "fingerprint": math500._fingerprint, "total_rows": len(math500),
        "offset": args.offset, "exported_rows": stop - args.offset,
        "prompt_suffix": "Solve the problem and put your final answer in \\boxed{...}.",
    }, indent=2), encoding="utf-8")
    print(f"Dataset: {len(math500)} rows; exported {stop - args.offset}: {args.out.resolve()}")


if __name__ == "__main__":
    main()
