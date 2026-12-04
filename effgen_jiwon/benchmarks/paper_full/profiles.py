"""Load the comparison settings relative to this checkout."""

import json
from pathlib import Path

BENCHMARKS_ROOT = Path(__file__).resolve().parents[1]
FRAMEWORK_ROOT = BENCHMARKS_ROOT.parent
PROFILES_DIR = BENCHMARKS_ROOT / "profiles"
DATA_DIR = BENCHMARKS_ROOT / "data"
BENCHMARKS = ("math500", "bb_easy", "simpleqa", "longmemeval", "arc_c")
TOOL_BUDGETS = {"math500": 10, "bb_easy": 10, "simpleqa": 3, "longmemeval": 5, "arc_c": 8}


def load_profile(variant, model_size, tool_budget=False):
    profile = json.loads((PROFILES_DIR / f"{variant}.json").read_text(encoding="utf-8"))
    profile["framework_root"] = str(FRAMEWORK_ROOT)
    if model_size == "7b":
        profile["model"] = "Qwen/Qwen2.5-7B-Instruct"
        profile["name"] += "-qwen7b"
        profile["common_protocol"] = [
            note.replace("Qwen2.5-3B", "Qwen2.5-7B") for note in profile["common_protocol"]
        ]
    if tool_budget:
        profile["name"] += "-tool-budget-rerun"
        for name, limit in TOOL_BUDGETS.items():
            profile["benchmarks"][name]["max_tool_calls"] = limit
    return profile
