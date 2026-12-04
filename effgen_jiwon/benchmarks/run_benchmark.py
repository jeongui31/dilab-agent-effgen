#!/usr/bin/env python3
"""Run JSONL questions through effgen with a full trace for every case.

Each case uses a fresh process: wall_seconds includes model loading.
Scoring supports exact match, mathematical equivalence and effGen short answers.
"""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor
import queue
import hashlib
import importlib.util
from result_scoring import attach_grade
from checkpoint import atomic_json, cases_digest, open_run
import shutil

BOOTSTRAP = '''
import logging
import os
import sys
if os.environ.get("EFFGEN_BENCH_HARNESS_ROOT"):
    sys.path.insert(0, os.environ["EFFGEN_BENCH_SCRIPT_DIR"])
    from effgen_harness import register_python_exec
    register_python_exec(os.environ["EFFGEN_BENCH_HARNESS_ROOT"])
from effgen.cli import main
class QuietCast(logging.Filter):
    def filter(self, record):
        return not record.getMessage().startswith("MatMul8bitLt: inputs will be cast")
logging.getLogger("bitsandbytes.autograd._functions").addFilter(QuietCast())
main()
'''


def normalize(value):
    return " ".join(str(value).casefold().split())


def load_effgen_short_answer_scorer(path):
    """Use the repository's actual functions rather than a duplicate implementation."""
    spec = importlib.util.spec_from_file_location("effgen_benchmark_short_answer_scoring", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load scoring functions: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.extract_short_answer, module.short_answers_match


def duration(seconds):
    if seconds is None:
        return "estimating"
    seconds = max(0, int(seconds))
    hours, rest = divmod(seconds, 3600)
    minutes, seconds = divmod(rest, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def load_cases(path):
    cases = []
    # JSONL records end at physical newlines. str.splitlines() also splits
    # valid JSON string contents at U+2028/U+2029 and corrupts those records.
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                case = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}: line {line_no}: {exc.msg} (column {exc.colno})") from exc
            if not isinstance(case, dict) or not isinstance(case.get("task"), str) or not case["task"].strip():
                raise ValueError(f"line {line_no}: nonempty task string required")
            if "expected" in case and not isinstance(case["expected"], str):
                raise ValueError(f"line {line_no}: expected must be a string")
            cases.append(case)
    if not cases:
        raise ValueError("No cases in input")
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path, help="JSONL: id, task, optional expected")
    parser.add_argument("--limit", type=int, help="Run only this many cases after offset")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--model", default="transformers:Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--gpu", help="CUDA_VISIBLE_DEVICES shared by all workers, e.g. 2")
    parser.add_argument("--gpus", help="Assign one GPU per worker, e.g. 0,1,2,3; overrides --gpu")
    parser.add_argument("--workers", type=int, default=1, help="Concurrent cases (each loads its own model)")
    parser.add_argument("--progress-interval", type=float, default=30, help="Seconds between progress/ETA updates")
    parser.add_argument("--out", type=Path, default=Path("benchmark_results"))
    parser.add_argument("--resume", nargs="?", const="latest", metavar="RUN_DIR",
                        help="Resume RUN_DIR, or the latest run under --out when no directory is given")
    parser.add_argument("--timeout", type=float, default=600, help="seconds per case, including loading")
    parser.add_argument("--max-iterations", type=int, default=10)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--tools", nargs="+", help="omit to retain effgen default tools")
    parser.add_argument("--no-tools", action="store_true", help="Use effGen minimal preset with no tools")
    parser.add_argument("--execution-profile", type=Path, help="Explicit paper_full profile (uses direct Agent API)")
    parser.add_argument("--verbose", action="store_true", help="also keep debug logs")
    parser.add_argument("--scorer", choices=["exact", "math", "effgen-short-answer", "effgen-bb-easy", "effgen-longmemeval", "effgen-arc-c"], default="exact")
    parser.add_argument("--harness-root", type=Path,
                        default=Path(__file__).resolve().parent.parent / "tests/benchmarks/agentloop")
    parser.add_argument("--effgen-scoring-path", type=Path,
                        default=Path(__file__).resolve().parent.parent / "tests/benchmarks/agentloop/harness/benchmarks/scoring.py",
                        help="effGen repository scoring.py used by effgen-short-answer")
    parser.add_argument("--dry-run", action="store_true", help="validate input and print commands without loading a model")
    args = parser.parse_args()
    args.execution_profile_sha256 = None
    if args.execution_profile:
        args.execution_profile_sha256 = hashlib.sha256(args.execution_profile.read_bytes()).hexdigest()
    scorer_source = None
    if args.no_tools and args.tools:
        parser.error("--no-tools cannot be combined with --tools")
    if args.scorer == "effgen-arc-c":
        from effgen_harness import load_arc_c
        try:
            arc_c, sample_type = load_arc_c(args.harness_root)
            sources = [args.harness_root / "harness/benchmarks" / name for name in ["retrieval.py", "scoring.py"]]
            scorer_source = {"files": [{"path": str(path.resolve()), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()} for path in sources]}
        except (OSError, ImportError, AttributeError) as exc:
            parser.error(f"Cannot load ARC-C scorer: {exc}")
    if args.scorer == "effgen-longmemeval":
        from effgen_harness import load_longmemeval
        try:
            longmemeval, sample_type, _ = load_longmemeval(args.harness_root)
            source = args.harness_root / "harness/benchmarks/memory.py"
            scorer_source = {"path": str(source.resolve()), "sha256": hashlib.sha256(source.read_bytes()).hexdigest()}
        except (OSError, ImportError, AttributeError) as exc:
            parser.error(f"Cannot load LongMemEval scorer: {exc}")
    if args.scorer == "effgen-bb-easy":
        from effgen_harness import load_bb_easy
        try:
            bb_easy, sample_type = load_bb_easy(args.harness_root)
            source = args.harness_root / "harness/benchmarks/beyondbench.py"
            scorer_source = {"path": str(source.resolve()),
                             "sha256": hashlib.sha256(source.read_bytes()).hexdigest()}
        except (OSError, ImportError, AttributeError) as exc:
            parser.error(f"Cannot load BB-Easy harness: {exc}")
    if args.scorer == "effgen-short-answer":
        try:
            extract_short_answer, short_answers_match = load_effgen_short_answer_scorer(args.effgen_scoring_path)
            scorer_source = {"path": str(args.effgen_scoring_path.resolve()),
                             "sha256": hashlib.sha256(args.effgen_scoring_path.read_bytes()).hexdigest()}
        except (OSError, ImportError, AttributeError) as exc:
            parser.error(f"Cannot load effGen short-answer scorer: {exc}")
    if args.scorer == "math":
        try:
            from math_verify import parse, verify, LatexExtractionConfig, ExprExtractionConfig
        except ImportError:
            parser.error("Install math scoring: python -m pip install 'math-verify[antlr4_13_2]'")
    if args.workers < 1:
        parser.error("workers must be positive")
    if args.progress_interval <= 0:
        parser.error("progress-interval must be positive")
    gpu_pool = [x.strip() for x in args.gpus.split(",")] if args.gpus else None
    if gpu_pool and (not all(gpu_pool) or len(set(gpu_pool)) != len(gpu_pool) or args.workers > len(gpu_pool)):
        parser.error("--gpus needs unique GPU IDs and at least one GPU per worker")
    if args.timeout <= 0 or args.max_iterations <= 0 or args.max_tokens <= 0:
        parser.error("timeout, max-iterations and max-tokens must be positive")
    try:
        cases = load_cases(args.cases)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    if args.offset < 0 or (args.limit is not None and args.limit <= 0):
        parser.error("offset must be nonnegative; limit must be positive")
    cases = cases[args.offset:args.offset + args.limit if args.limit is not None else None]
    if not cases:
        parser.error("No cases selected")
    if args.scorer == "effgen-bb-easy":
        for case in cases:
            if case.get("benchmark") != "bb_easy" or not isinstance(case.get("sample"), dict):
                parser.error("effgen-bb-easy requires cases exported by prepare_bb_easy.py")
    if args.scorer == "effgen-longmemeval":
        for case in cases:
            if case.get("benchmark") != "longmemeval" or not isinstance(case.get("sample"), dict):
                parser.error("effgen-longmemeval requires cases exported by prepare_longmemeval.py")
    if args.scorer == "effgen-arc-c":
        for case in cases:
            if case.get("benchmark") != "arc_c" or not isinstance(case.get("sample"), dict):
                parser.error("effgen-arc-c requires cases exported by prepare_arc_c.py")
    notices = sorted({case["scoring_notice"] for case in cases if case.get("scoring_notice")})
    if args.scorer == "effgen-short-answer":
        notices = ["Uses effGen repository short-answer extraction and loose matching; not the official SimpleQA LLM judge."]
    for notice in notices:
        print(f"[SCORING NOTICE] {notice}", flush=True)
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    # Only BB-Easy requests the harness tool; do not inherit this mode accidentally.
    env.pop("EFFGEN_BENCH_HARNESS_ROOT", None)
    env.pop("EFFGEN_BENCH_SCRIPT_DIR", None)
    if args.scorer == "effgen-bb-easy":
        env["EFFGEN_BENCH_HARNESS_ROOT"] = str(args.harness_root.resolve())
        env["EFFGEN_BENCH_SCRIPT_DIR"] = str(Path(__file__).resolve().parent)
    if args.gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = args.gpu
    new_root = (args.out / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")).resolve()
    try:
        root, run_lock, rows, resuming = open_run(args, cases, scorer_source, new_root)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    if not args.dry_run and not resuming:
        atomic_json(root / "config.json", {
            **{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            "python": sys.executable, "cuda_visible_devices": env.get("CUDA_VISIBLE_DEVICES"),
            "timing": "fresh process per case; wall_seconds includes model loading",
            "scorer_source": scorer_source,
            "cases_sha256": cases_digest(cases), "total_cases": len(cases),
        })
    if args.execution_profile and not args.dry_run and not (root / "execution_profile.json").exists():
        atomic_json(root / "execution_profile.json", json.loads(args.execution_profile.read_text()))
    completed_indices = {row["case_index"] for row in rows}
    restored_count = len(rows)
    print(f"[CHECKPOINT] {root} | restored={restored_count} pending={len(cases) - restored_count}", flush=True)
    output_lock = threading.Lock()
    active_lock = threading.Lock()
    active = set()
    stopped = threading.Event()
    completed = queue.Queue()
    pending = queue.Queue()
    for index, case in enumerate(cases, 1):
        if index not in completed_indices:
            pending.put((index, case))
    pending_count = pending.qsize()

    def emit(text, end="\n"):
        with output_lock:
            print(text, end=end, flush=True)

    benchmark_started = time.monotonic()

    def show_progress():
        elapsed = time.monotonic() - benchmark_started
        count = len(rows)
        remaining = len(cases) - count
        newly_completed = count - restored_count
        eta = 0 if remaining == 0 else (elapsed / newly_completed * remaining if newly_completed else None)
        scored = [row for row in rows if row["correct"] is not None]
        accuracy = sum(row["score"] for row in scored) / len(scored) if scored else None
        progress = {
            "completed": count, "total": len(cases), "remaining": remaining,
            "elapsed_seconds": round(elapsed, 2),
            "eta_seconds": round(eta, 2) if eta is not None else None,
            "estimated_finish_utc": datetime.fromtimestamp(time.time() + eta, timezone.utc).isoformat() if eta is not None else None,
            "accuracy": accuracy, "scored_cases": len(scored),
            "restored_cases": restored_count, "session_completed": newly_completed,
            "eta_method": "session elapsed / session completed * remaining; includes loading and parallel throughput",
        }
        temporary = root / "progress.json.tmp"
        temporary.write_text(json.dumps(progress, indent=2), encoding="utf-8")
        temporary.replace(root / "progress.json")
        acc = f"{accuracy:.1%}" if accuracy is not None else "n/a"
        emit(f"[PROGRESS] {count}/{len(cases)} ({count / len(cases):.1%}) | "
             f"elapsed={duration(elapsed)} | ETA~{duration(eta)} | acc={acc}")

    def run_case(index, case, case_env):
        prefix = root / f"{index:04d}"
        result_path = prefix.with_suffix(".result.json")
        command = [sys.executable, "-u", "-c", BOOTSTRAP, "run", case["task"],
                   "-m", args.model, "--show-thread", "--trace", "--explain",
                   "--no-animation", "--max-iterations", str(args.max_iterations),
                   "--max-tokens", str(args.max_tokens), "-o", str(result_path)]
        if case.get("system_prompt"):
            command.extend(["--system-prompt", case["system_prompt"]])
        if args.tools:
            command.extend(["--tools", *args.tools])
        if args.no_tools:
            command.extend(["--preset", "minimal"])
        if args.verbose:
            command.append("-v")
        if args.execution_profile:
            worker = Path(__file__).resolve().parent / "paper_full/worker.py"
            command = [sys.executable, "-u", str(worker),
                       "--case", str(prefix.with_suffix(".case.json")),
                       "--profile", str(root / "execution_profile.json"), "--output", str(result_path)]
        emit(f"\n[{index}/{len(cases)}] START gpu={case_env.get('CUDA_VISIBLE_DEVICES', 'default')} {case.get('id', index)}")
        if args.dry_run:
            emit(json.dumps(command, ensure_ascii=False))
            return None
        # A result may have reached disk just before interruption, before its
        # summary row was written. Re-score that result without another model call.
        snapshot = prefix.with_suffix(".case.json")
        if resuming and result_path.exists() and snapshot.exists():
            try:
                result = json.loads(result_path.read_text(encoding="utf-8"))
                if json.loads(snapshot.read_text(encoding="utf-8")) == case and isinstance(result.get("success"), bool) and isinstance(result.get("output"), str):
                    emit(f"[{index}/{len(cases)}] RECOVER saved result (no model call)")
                    return {"id": case.get("id", index), "task": case["task"],
                            "scorer": args.scorer, "correct": None, "case_index": index,
                            "gpu": case_env.get("CUDA_VISIBLE_DEVICES"), "wall_seconds": 0,
                            "returncode": 0, "timed_out": False, "recovered_result": True,
                            "log": str(prefix.with_suffix(".log")), "result": str(result_path),
                            "execution_success": False, "exact_match": None}
            except (OSError, ValueError):
                pass
        # Keep incomplete attempts, but never mistake their result for the new run.
        if resuming:
            archive = root / "interrupted_attempts" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
            for extension in [".case.json", ".log", ".result.json"]:
                old = prefix.with_suffix(extension)
                if old.exists():
                    archive.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(old), str(archive / old.name))
        atomic_json(prefix.with_suffix(".case.json"), case)
        started = time.monotonic()
        timed_out = threading.Event()
        process = subprocess.Popen(command, env=case_env, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True,
                                   encoding="utf-8", errors="replace", start_new_session=True)

        def expire():
            if process.poll() is None:
                timed_out.set()
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass

        with active_lock:
            active.add(process)
            if stopped.is_set():
                expire()
        timer = threading.Timer(args.timeout, expire)
        timer.start()
        try:
            with prefix.with_suffix(".log").open("w", encoding="utf-8") as log:
                for line in process.stdout:
                    if args.workers == 1:
                        emit(line, end="")
                    log.write(line)
                    log.flush()
            returncode = process.wait()
        except KeyboardInterrupt:
            expire()
            process.wait()
            raise
        finally:
            timer.cancel()
            process.stdout.close()
            with active_lock:
                active.discard(process)
        row = {"id": case.get("id", index), "task": case["task"],
               "scorer": args.scorer, "correct": None, "case_index": index,
               "gpu": case_env.get("CUDA_VISIBLE_DEVICES"),
               "wall_seconds": round(time.monotonic() - started, 3),
               "returncode": returncode, "timed_out": timed_out.is_set(),
               "log": str(prefix.with_suffix(".log")), "result": str(result_path),
               "execution_success": False, "exact_match": None}
        return row

    def worker(slot):
        case_env = env.copy()
        if gpu_pool:
            case_env["CUDA_VISIBLE_DEVICES"] = gpu_pool[slot]
        while not stopped.is_set():
            try:
                index, case = pending.get_nowait()
            except queue.Empty:
                return
            try:
                row = run_case(index, case, case_env)
                completed.put((case, row, None))
            except Exception as exc:
                completed.put((case, None, exc))
                stopped.set()
                return

    # A terminal disconnect / scheduler termination also goes through cleanup.
    def interrupted(signum, frame):
        raise KeyboardInterrupt(f"Signal {signum}; resume from {root}")

    previous_signals = {sig: signal.signal(sig, interrupted) for sig in (signal.SIGTERM, signal.SIGHUP)}
    pool = ThreadPoolExecutor(max_workers=args.workers)
    futures = [pool.submit(worker, slot) for slot in range(args.workers)]
    try:
        if not args.dry_run:
            show_progress()
        for _ in range(pending_count):
            while True:
                try:
                    case, row, error = completed.get(timeout=args.progress_interval)
                    break
                except queue.Empty:
                    if not args.dry_run:
                        show_progress()
            if error is not None:
                raise error
            if row is None:
                continue
            result_path = Path(row["result"])
            returncode = row["returncode"]
            try:
                result = json.loads(result_path.read_text(encoding="utf-8"))
                if args.execution_profile and result.get("stop_reason") == "query_timeout":
                    row["timed_out"] = True
                row.update(output=result.get("output"), iterations=result.get("iterations"),
                           tool_calls=result.get("tool_calls"), tokens_used=result.get("tokens_used"),
                           execution_time=result.get("execution_time"),
                           execution_success=bool(result.get("success")) and returncode == 0 and not row["timed_out"])
                if "expected" in case:
                    row["expected"] = case["expected"]
                    row["exact_match"] = row["execution_success"] and normalize(result.get("output") or "") == normalize(case["expected"])
                    row["correct"] = row["exact_match"]
                    if args.scorer == "effgen-arc-c":
                        sample = sample_type(**case["sample"])
                        matched, prediction = arc_c.score(sample, result.get("output") or "")
                        row["extracted_answer"] = prediction
                        row["valid_labels"] = sample.meta["labels"]
                        row["correct"] = row["execution_success"] and bool(matched)
                    if args.scorer == "effgen-longmemeval":
                        sample = sample_type(**case["sample"])
                        credit, prediction = longmemeval.score(sample, result.get("output") or "")
                        row["extracted_answer"] = prediction
                        row["question_type"] = sample.meta["question_type"]
                        row["score"] = float(credit) if row["execution_success"] else 0.0
                        row["correct"] = row["score"] == 1.0
                    if args.scorer == "effgen-bb-easy":
                        sample = sample_type(**case["sample"])
                        matched, prediction = bb_easy.score(sample, result.get("output") or "")
                        row["extracted_answer"] = prediction
                        row["expected_value"] = sample.answer
                        row["task_type"] = sample.meta["task"]
                        row["list_size"] = sample.meta["list_size"]
                        row["correct"] = row["execution_success"] and bool(matched)
                    if args.scorer == "effgen-short-answer":
                        row["extracted_answer"] = extract_short_answer(result.get("output") or "")
                        row["correct"] = row["execution_success"] and short_answers_match(row["extracted_answer"], case["expected"])
                    if args.scorer == "math":
                        row["correct"] = False
                        if row["execution_success"]:
                            try:
                                gold = parse("$" + case["expected"] + "$", extraction_config=[LatexExtractionConfig()])
                                pred = parse(result.get("output") or "", extraction_config=[LatexExtractionConfig(boxed_match_priority=0), ExprExtractionConfig()])
                                row["gold_parsed"] = [str(x) for x in gold]
                                row["prediction_parsed"] = [str(x) for x in pred]
                                row["correct"] = bool(gold and pred and verify(gold, pred))
                            except Exception as exc:
                                row["scoring_error"] = str(exc)
            except (OSError, ValueError) as exc:
                row["result_error"] = str(exc)
            if "expected" in case and row["correct"] is None:
                row["correct"] = False
            if "score" not in row:
                row["score"] = float(row["correct"]) if row["correct"] is not None else None
            attach_grade(result_path, row, case=case, scorer_source=scorer_source)
            rows.append(row)
            with (root / "summary.jsonl").open("a", encoding="utf-8") as summary:
                summary.write(json.dumps(row, ensure_ascii=False) + "\n")
                summary.flush()
                os.fsync(summary.fileno())
            emit(f"[{row['case_index']}/{len(cases)}] DONE score={row['score']} correct={row['correct']} wall={row['wall_seconds']}s log={row['log']}")
            show_progress()
    finally:
        stopped.set()
        with active_lock:
            for process in list(active):
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        pool.shutdown(wait=True, cancel_futures=True)
        for sig, handler in previous_signals.items():
            signal.signal(sig, handler)
        if run_lock is not None and sys.exc_info()[0] is not None:
            run_lock.close()
    if not args.dry_run:
        scored = [r for r in rows if r["correct"] is not None]
        report = {"cases": len(rows), "execution_successes": sum(r["execution_success"] for r in rows),
                  "scored_cases": len(scored),
                  "scorer": args.scorer,
                  "accuracy": sum(r["score"] for r in scored) / len(scored) if scored else None,
                  "score_mean": sum(r["score"] for r in scored) / len(scored) if scored else None,
                  "full_credit_rate": sum(r["correct"] for r in scored) / len(scored) if scored else None,
                  "metric": "mean partial credit" if args.scorer == "effgen-longmemeval" else "binary accuracy",
                  "scoring_errors": sum("scoring_error" in r for r in rows),
                  "scoring_notices": notices,
                  "scorer_source": scorer_source,
                  "note": "Accuracy includes execution failures/timeouts as incorrect; execution success is not answer correctness."}
        atomic_json(root / "report.json", report)
        print(f"\nResults: {root.resolve()}\n{json.dumps(report, ensure_ascii=False)}")
    if run_lock is not None:
        run_lock.close()


if __name__ == "__main__":
    main()
