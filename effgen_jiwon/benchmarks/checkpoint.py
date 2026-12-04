"""Validated, process-locked benchmark checkpoints."""
import fcntl
import hashlib
import json
from pathlib import Path

SETTINGS = ("model", "scorer", "tools", "no_tools", "max_tokens", "max_iterations", "timeout", "limit", "offset")
LEGACY_DEFAULTS = {"no_tools": False, "offset": 0, "limit": None}


def cases_digest(cases):
    return hashlib.sha256(json.dumps(cases, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def atomic_json(path, document):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(document, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def open_run(args, cases, scorer_source, new_root):
    """Return root, held lock, saved rows. Completed failures also stay completed."""
    root = new_root
    if args.resume:
        if args.resume == "latest":
            candidates = sorted(path.parent for path in args.out.glob("*/config.json"))
            if candidates:
                root = candidates[-1]
        else:
            root = Path(args.resume).expanduser().resolve()
            if not (root / "config.json").is_file():
                raise ValueError(f"No config.json in resume directory: {root}")
    resuming = (root / "config.json").exists()
    if args.dry_run:
        lock = None
    else:
        root.mkdir(parents=True, exist_ok=True)
        lock = (root / ".run.lock").open("a")
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            lock.close()
            raise ValueError(f"Another evaluator is already using {root}") from None
    try:
        rows = []
        if resuming:
            config = json.loads((root / "config.json").read_text(encoding="utf-8"))
            for key in SETTINGS:
                saved_value = config.get(key, LEGACY_DEFAULTS.get(key))
                if key == "no_tools" and saved_value is None:
                    saved_value = False
                if saved_value != getattr(args, key):
                    raise ValueError(f"Resume setting mismatch: {key}: saved={saved_value!r}, requested={getattr(args, key)!r}")
            if config.get("scorer_source") != scorer_source:
                raise ValueError("Resume scorer source differs from saved run")
            if config.get("execution_profile_sha256") != getattr(args, "execution_profile_sha256", None):
                raise ValueError("Resume execution profile differs from saved run")
            if config.get("cases_sha256") and config["cases_sha256"] != cases_digest(cases):
                raise ValueError("Resume cases differ from saved run (content/order/answers changed)")
            # Also support runs created before checkpoint support was added.
            for snapshot in root.glob("*.case.json"):
                index = int(snapshot.name.split(".")[0])
                try:
                    saved_case = json.loads(snapshot.read_text(encoding="utf-8"))
                except (json.JSONDecodeError, UnicodeDecodeError):
                    continue  # Incomplete old-format snapshot; rerun/recover by result below.
                if not 1 <= index <= len(cases) or saved_case != cases[index - 1]:
                    raise ValueError(f"Resume input differs at {snapshot.name}")
            summary = root / "summary.jsonl"
            saved = {}
            lines = summary.read_bytes().split(b"\n") if summary.exists() else []
            for position, line in enumerate(lines):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except (json.JSONDecodeError, UnicodeDecodeError):
                    if any(rest.strip() for rest in lines[position + 1:]):
                        raise ValueError("Corrupt summary entry before end of checkpoint") from None
                    break  # A kill during the final append can leave a partial line.
                index = row["case_index"]
                if not 1 <= index <= len(cases):
                    raise ValueError(f"Invalid saved case index: {index}")
                case = cases[index - 1]
                if row.get("id") != case.get("id", index) or row.get("task") != case["task"] or row.get("scorer") != args.scorer:
                    raise ValueError(f"Saved summary does not match case {index}")
                if "expected" in row and row["expected"] != case.get("expected"):
                    raise ValueError(f"Saved answer differs for case {index}")
                if "score" not in row:
                    # Binary scorers originally saved only `correct`. Preserve
                    # their existing grades; never coerce memory partial credit.
                    if args.scorer != "effgen-longmemeval" and isinstance(row.get("correct"), bool):
                        row["score"] = float(row["correct"])
                    else:
                        raise ValueError(f"Saved case {index} has no benchmark score")
                row["log"] = str(root / f"{index:04d}.log")
                row["result"] = str(root / f"{index:04d}.result.json")
                saved[index] = row
            rows = list(saved.values())
            if not args.dry_run:
                temporary = root / "summary.jsonl.tmp"
                temporary.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
                temporary.replace(summary)
        return root, lock, rows, resuming
    except BaseException:
        if lock is not None:
            lock.close()
        raise
