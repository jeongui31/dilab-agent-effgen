#!/usr/bin/env python3
"""Compare paper and public-code settings on identical benchmark cases."""
import argparse
from importlib.util import find_spec
import json
from pathlib import Path
import subprocess
import sys
import hashlib
import time
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from profiles import BENCHMARKS, BENCHMARKS_ROOT, DATA_DIR, FRAMEWORK_ROOT, PROFILES_DIR, load_profile

HERE = Path(__file__).resolve().parent


def requires_search(profile, benchmark="all"):
    return any("web_search" in spec.get("tools", [])
               for name, spec in profile["benchmarks"].items()
               if benchmark in ("all", name))


def preflight(profile, benchmarks, search=False):
    sys.path.insert(0, profile["framework_root"])
    import effgen
    if Path(effgen.__file__).resolve().parent != Path(profile["framework_root"]).resolve() / "effgen":
        raise RuntimeError("effGen is not imported from the requested clone")
    if "math500" in benchmarks and find_spec("math_verify") is None:
        raise RuntimeError("Install the evaluation dependencies from benchmarks/paper_full/requirements-client.txt")
    with urlopen(profile["base_url"].rstrip("/") + "/models", timeout=10) as response:
        models = json.load(response)
    if profile["model"] not in {entry["id"] for entry in models["data"]}:
        raise RuntimeError("Requested Qwen model is not served at the configured endpoint")
    manifest_path = HERE / "server_manifest.json"
    if not manifest_path.exists():
        raise RuntimeError("Start the server with paper_full/serve_model.py so FP16/seed provenance is recorded")
    manifest = json.loads(manifest_path.read_text())
    if manifest["server"] != profile["server"] or manifest["model"] != profile["model"]:
        raise RuntimeError("Server launch manifest does not match this profile")
    command_path = Path(f"/proc/{manifest['pid']}/cmdline")
    if not command_path.exists():
        raise RuntimeError("Recorded vLLM launcher is no longer running; restart serve_model.py")
    running_command = command_path.read_bytes().rstrip(b"\0").decode().split("\0")
    if running_command != manifest["command"]:
        raise RuntimeError("Recorded server PID belongs to a different command; restart serve_model.py")
    if search:
        from importlib.metadata import version
        expected = profile["search"]["version"]
        if version("ddgs") != expected:
            raise RuntimeError(f"Install the locked search version: python -m pip install ddgs=={expected}")
        from components import ToolBudget
        attempts = max(spec.get("tool_attempts", 1) for spec in profile["benchmarks"].values()
                       if "web_search" in spec.get("tools", []))
        test = ToolBudget(1, attempts, HERE / "search_cache", [])
        try:
            response = test.call("web_search", test.search, {"query": "What is the capital city of France?"})
        except Exception as exc:
            raise RuntimeError(
                "Web-search preflight failed after retries; no benchmark was started. "
                "The public harness's default DDGS search could not return results. "
                "Retry later, or use --benchmark math500, bb_easy, or longmemeval "
                "to evaluate a set that does not require web search. "
                f"Original error: {exc}"
            ) from exc
        if "paris" not in response.lower():
            raise RuntimeError("Search sanity check failed: France-capital query did not return Paris. Evaluation not started.")
    print("Preflight passed: clone path, dependencies, server/model" + (", search sanity" if search else ""))
    return {"framework_path": effgen.__file__, "server_models": models, "server_manifest": manifest,
            "search_check_performed": search, "profile_sha256": hashlib.sha256(json.dumps(profile, sort_keys=True).encode()).hexdigest(),
            "timestamp": time.time()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=("both", "paper", "code"), default="both")
    parser.add_argument("--benchmark", choices=("all", *BENCHMARKS), required=True)
    parser.add_argument("--model-size", choices=("3b", "7b"), default="3b")
    parser.add_argument("--tool-budget", action="store_true",
                        help="Apply the updated MATH-500 and BB-Easy tool limits")
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.workers < 1 or (args.limit is not None and args.limit < 1):
        parser.error("--workers and --limit must be positive")

    available = BENCHMARKS[:2] if args.tool_budget else BENCHMARKS
    if args.benchmark != "all" and args.benchmark not in available:
        parser.error("--tool-budget supports math500 and bb_easy")
    benchmarks = available if args.benchmark == "all" else (args.benchmark,)
    variants = ("paper", "code") if args.variant == "both" else (args.variant,)
    run_name = f"qwen2.5-{args.model_size}" + ("-tool-budget" if args.tool_budget else "")
    out = args.out or BENCHMARKS_ROOT / "results" / run_name

    manifest = json.loads((PROFILES_DIR / "datasets.json").read_text(encoding="utf-8"))
    for name in benchmarks:
        path = DATA_DIR / f"{name}.jsonl"
        if not path.is_file():
            hint = f"Run python benchmarks/prepare.py --benchmark {name}." if name in BENCHMARKS[:2] else "See README for the frozen inputs."
            parser.error(f"Missing {path}. {hint}")
        if hashlib.sha256(path.read_bytes()).hexdigest() != manifest[name]["sha256"]:
            parser.error(f"Frozen comparison dataset changed: {path}")

    implementation_paths = [
        *BENCHMARKS_ROOT.glob("*.py"), *HERE.glob("*.py"),
        *FRAMEWORK_ROOT.glob("effgen/**/*.py"),
        *FRAMEWORK_ROOT.glob("tests/benchmarks/agentloop/harness/**/*.py"),
    ]
    implementation_hashes = {
        path.relative_to(FRAMEWORK_ROOT).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(implementation_paths)
    }

    with TemporaryDirectory(prefix="effgen-comparison-") as directory:
        for variant in variants:
            profile = load_profile(variant, args.model_size, args.tool_budget)
            profile["implementation_files_sha256"] = implementation_hashes
            if not args.dry_run:
                try:
                    search = any(requires_search(profile, name) for name in benchmarks)
                    evidence = preflight(profile, benchmarks, search)
                    (out / variant).mkdir(parents=True, exist_ok=True)
                    (out / variant / f"preflight_{time.time_ns()}.json").write_text(
                        json.dumps(evidence, indent=2), encoding="utf-8"
                    )
                except Exception as exc:
                    parser.error(str(exc))

            profile_path = Path(directory) / f"{variant}.json"
            profile_path.write_text(json.dumps(profile, indent=2), encoding="utf-8")
            for name in benchmarks:
                spec = profile["benchmarks"][name]
                command = [
                    sys.executable, str(BENCHMARKS_ROOT / "run_benchmark.py"),
                    str(DATA_DIR / f"{name}.jsonl"), "--scorer", spec["scorer"],
                    "--model", profile["model"], "--execution-profile", str(profile_path),
                    "--out", str(out / variant / f"{name}_results"), "--workers", str(args.workers),
                    "--max-tokens", str(profile["generation"]["max_tokens"]),
                    "--max-iterations", str(profile["max_iterations"]),
                    "--timeout", str(profile["query_timeout_seconds"] + profile["startup_timeout_seconds"]),
                ]
                if args.limit is not None:
                    command.extend(["--limit", str(args.limit)])
                if args.resume:
                    command.append("--resume")
                if args.dry_run:
                    command.append("--dry-run")
                print(f"\n[{variant}] {name}: {spec['count']} cases, tools: {spec['tools']}", flush=True)
                status = subprocess.call(command)
                if status:
                    return status
    return 0


if __name__ == "__main__":
    sys.exit(main())
