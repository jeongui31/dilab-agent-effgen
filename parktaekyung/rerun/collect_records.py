"""Copies the settings and per-item routing / tool-call records of the team runs
into one folder for sharing, and prints a summary table. Reads only; no model calls.

For each <bench>-<system> (math500 / bb_easy x team_paper / team_code / team_raw)
it writes run_records/<bench>-<system>/:
    condition.json    the settings this condition uses (prompt optimization, routing, limits)
    manifest.json     the cell's identity.json (model, generation, steps, sample hash, revision)
    prompt_opt.json   the system prompt before and after the optimizer, and the optimizer's result
    routing.jsonl     the cell's own routing log, one line per item (C(q) and the decision)
    tool_budget.jsonl per item: tool calls the parent ran, calls refused at the cap, decomposition
    summary.json      accuracy and the counts below

    .venv-effgen/bin/python rerun/collect_records.py [--results results_rerun] [--out share/run_records]
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
from pathlib import Path

KIT = Path(__file__).resolve().parents[1]
REPO = Path(os.environ.get("EFFGEN_REPO", KIT / "effGen")).resolve()
sys.path[:0] = [str(REPO), str(KIT), str(KIT / "rerun")]

import components_on as C  # noqa: E402
import run_one as R  # noqa: E402

MODEL_DIR = R.MODEL.replace("/", "_")
BENCHES = ("math500", "bb_easy")
SYSTEMS = ("team_paper", "team_code", "team_raw")
CONDITION = {
    "team_paper": {"prompt_opt": "system prompt only / MEDIUM", "routing": "paper (C(q) >= 7.0 -> sub-agents)",
                   "tool_calling_mode": "react", "memory": "Table 28 MEDIUM",
                   "sub_max_iterations": "parent // 2 = 5", "math500_tools": ["calculator", "python_exec"]},
    "team_code": {"prompt_opt": "system prompt only / SMALL", "routing": "effgen v1.3.0 AUTO router",
                  "tool_calling_mode": "auto", "memory": "v1.3.0 defaults",
                  "sub_max_iterations": "v1.3.0 per role (research 5, coding 8, analysis 5, synthesis 3, general 5)",
                  "math500_tools": ["calculator"]},
    "team_raw": {"prompt_opt": None, "routing": None, "tools": None},
}


def records(cell: Path) -> dict:
    rows = {}
    for f in sorted(cell.glob("*.jsonl")):
        if f.name == "routing.jsonl":
            continue
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                rows[r["sample_id"]] = r  # a re-run replaces
    return rows


def decomp(r):
    for m in (r.get("attempt") or {}).get("messages") or []:
        if isinstance(m, dict) and m.get("type") == "task_decomposition":
            d = m.get("data") or {}
            return {"num_subtasks": d.get("num_subtasks"), "strategy": d.get("strategy")}
    return None


def plain(x):
    if dataclasses.is_dataclass(x):
        x = dataclasses.asdict(x)
    elif hasattr(x, "__dict__"):
        x = vars(x)
    return json.loads(json.dumps(x, default=str))


def prompt_opt(system: str, bench: str) -> dict:
    from tests.benchmarks.agentloop import live

    before = live.load_benchmark(bench).system_prompt(True)
    if system == "team_paper" and bench == "math500":
        before = before.replace(C.MATH_CALC_LINE, C.MATH_CALC_LINE + C.MATH_CODE_LINE)
    size = "MEDIUM" if system == "team_paper" else "SMALL"
    result = C._optimizer(size).optimize(before)
    return {"target": "system prompt", "size": size, "before": before,
            "after": result.optimized_prompt, "optimizer_result": plain(result)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(KIT / "results_rerun"))
    ap.add_argument("--out", default=str(KIT / "share" / "run_records"))
    ap.add_argument("--markdown", default=None, help="also write the summary as a markdown table here")
    args = ap.parse_args()
    table = []
    for bench in BENCHES:
        for system in SYSTEMS:
            cell = Path(args.results) / MODEL_DIR / bench / system
            if system == "team_raw" and not cell.exists():
                cell = cell.parent / "raw"  # MATH-500: the team file is the same 500 items as data/rerun
            if not (cell / "identity.json").exists():
                print(f"missing {cell}")
                continue
            dst = Path(args.out) / f"{bench}-{system}"
            dst.mkdir(parents=True, exist_ok=True)
            identity = json.loads((cell / "identity.json").read_text())
            (dst / "manifest.json").write_text(json.dumps(identity, indent=2, ensure_ascii=False))
            cond = {**CONDITION[system], "max_iterations": identity["max_steps"],
                    "max_tool_calls": identity.get("tool_call_limit")}
            (dst / "condition.json").write_text(json.dumps(cond, indent=2, ensure_ascii=False))
            rows = records(cell)
            n = len(rows)
            correct = sum(bool(r.get("correct")) for r in rows.values())
            empty = sum(not (r.get("output") or "").strip() for r in rows.values())
            summary = {"n": n, "correct": correct, "accuracy": round(100 * correct / n, 1) if n else None,
                       "empty_outputs": empty}
            if system != "team_raw":
                (dst / "prompt_opt.json").write_text(
                    json.dumps(prompt_opt(system, bench), indent=2, ensure_ascii=False))
                routing = [json.loads(x) for x in (cell / "routing.jsonl").read_text().splitlines() if x.strip()]
                (dst / "routing.jsonl").write_text((cell / "routing.jsonl").read_text())
                budget, split, hit, calls = [], 0, 0, 0
                for sid, r in rows.items():
                    tc = (r.get("attempt") or {}).get("tool_calls") or []
                    refused = sum(str(c.get("result", "")).startswith(C.TOOL_LIMIT_PREFIX) for c in tc)
                    d = decomp(r)
                    split += d is not None
                    hit += refused > 0
                    calls += len(tc) - refused
                    budget.append({"sample_id": sid, "tool_calls_run": len(tc) - refused,
                                   "tool_calls_refused": refused, "decomposed": d})
                (dst / "tool_budget.jsonl").write_text("".join(json.dumps(b) + "\n" for b in budget))
                scores = [x["score"] for x in routing if x.get("score") is not None]
                summary.update({
                    "avg_complexity": round(sum(scores) / len(scores), 2) if scores else None,
                    "routing_log_sub_agents": sum(bool(x.get("sub_agents")) for x in routing),
                    "routing_log_lines": len(routing),
                    "decomposed_items": split,
                    "items_hitting_tool_cap": hit,
                    "avg_tool_calls_run": round(calls / n, 2) if n else None,
                })
            (dst / "summary.json").write_text(json.dumps(summary, indent=2))
            table.append((bench, system, summary))
    print(f"{'set':<9}{'system':<12}{'n':>5}{'acc':>7}{'avg C(q)':>10}{'split':>10}{'cap hit':>9}{'tools/item':>12}{'empty':>7}")
    for bench, system, s in table:
        print(f"{bench:<9}{system:<12}{s['n']:>5}{s['accuracy']:>7}{str(s.get('avg_complexity', '-')):>10}"
              f"{str(s.get('decomposed_items', '-')):>10}{str(s.get('items_hitting_tool_cap', '-')):>9}"
              f"{str(s.get('avg_tool_calls_run', '-')):>12}{s['empty_outputs']:>7}")
    if args.markdown:
        def cell(v):
            return "–" if v is None else str(v)
        lines = ["| 실험 | 문항 | 정확도 | 빈 출력 | 평균 C(q) | 라우팅 분할 판정 | 분할 문항 | 도구 한도에 걸린 문항 | 문항당 도구 호출 |",
                 "|---|---|---|---|---|---|---|---|---|"]
        name = {"math500": "MATH-500", "bb_easy": "BB-Easy"}
        for bench, system, s in table:
            lines.append(f"| {name[bench]} {system} | {s['n']} | {s['accuracy']} | {s['empty_outputs']} | "
                         f"{cell(s.get('avg_complexity'))} | {cell(s.get('routing_log_sub_agents'))} | "
                         f"{cell(s.get('decomposed_items'))} | {cell(s.get('items_hitting_tool_cap'))} | "
                         f"{cell(s.get('avg_tool_calls_run'))} |")
        Path(args.markdown).write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
