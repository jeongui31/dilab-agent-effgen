"""Inspect one condition or evaluate it against an OpenAI-compatible model server."""
import argparse
from contextlib import ExitStack
import importlib
from itertools import chain
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

from .experiment_setup.source import author_source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("paper", "code"), required=True)
    parser.add_argument("--model", choices=("1.5B", "3B"), required=True)
    parser.add_argument("--benchmark", choices=("math500", "bb_easy"), required=True)
    parser.add_argument("--effgen-repo", required=True, type=Path, help="Git checkout of ctrl-gaurav/effGen")
    parser.add_argument("--data-dir", required=True, type=Path, help="Directory with the frozen team JSONL files")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--inspect", action="store_true", help="Print effective inputs without inference")
    mode.add_argument("--base-url", help="OpenAI-compatible model server")
    parser.add_argument("--output", type=Path, help="Write JSONL to a new file")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.offset < 0 or (args.limit is not None and args.limit < 1):
        parser.error("offset must be nonnegative and limit must be positive")
    if not args.inspect and args.output is None:
        parser.error("pass --output for a scored run")

    with ExitStack() as stack:
        root = stack.enter_context(author_source(args.effgen_repo))
        from .experiment_setup.benchmark import cases, load_harness
        module = importlib.import_module(f".{args.arm}.experiment", __package__)
        condition = module.Condition(args.benchmark, root, args.model)
        rows = cases(args.data_dir, args.benchmark, args.offset, args.limit)
        first = next(rows, None)
        if first is None:
            parser.error("no questions at the requested offset")

        model = None
        if not args.inspect:
            from effgen import load_model
            package = load_harness(root / "tests/benchmarks/agentloop")
            builtin = importlib.import_module(package + ".harness.tools.builtin")
            os.environ["EFFGEN_TOOL_VENV"] = sys.prefix
            launcher = Path(__file__).resolve().parent / "experiment_setup/python-tool"
            builtin.sys = SimpleNamespace(executable=str(launcher))
            if any(spec.name == "python_exec" for spec in condition.specs):
                probe = builtin.python_exec("print(3 + 4)")
                if probe != "7":
                    raise RuntimeError(f"Could not start the isolated Python tool: {probe}")
            model = load_model(condition.model_name, provider="openai_compatible",
                               base_url=args.base_url, api_key="EMPTY")
        stream = sys.stdout
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            stream = stack.enter_context(args.output.open("x", encoding="utf-8"))
        for row in chain((first,), rows):
            sample = condition.sample(row)
            record = condition.describe(sample) if args.inspect else condition.run(sample, model)
            print(json.dumps(record, ensure_ascii=False), file=stream, flush=True)


if __name__ == "__main__":
    main()
