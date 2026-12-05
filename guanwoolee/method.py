"""Prompt preparation and paper-inspired agent routing for EffGen 1.3_mod."""
from concurrent.futures import ThreadPoolExecutor
from collections.abc import Mapping
import json
import math
import re


_SUBTASK_ID = re.compile(r"[A-Za-z][A-Za-z0-9_-]{0,31}")
_FORMAT_MARKERS = re.compile(
    r"\b(?:answer format|final answer|output format|return only|respond with|"
    r"do not|must|never|required|question|options?|choices?|context|history|"
    r"input|output|tools?)\b|\d|[\x60<>{}\[\]\\]|"
    r"^\s*(?:[-*#>|]|[A-Za-z][.)]\s)",
    re.IGNORECASE,
)


def _token_estimate(text):
    """Use the estimate documented by the upstream optimizer."""
    return int((len(text) / 4 + len(text.split()) * 1.3) / 2)


def _locked_lines(text, anchors):
    spans = []
    for anchor in anchors:
        if not isinstance(anchor, str) or not anchor:
            continue
        offset = text.find(anchor)
        while offset != -1:
            spans.append((offset, offset + len(anchor)))
            offset = text.find(anchor, offset + len(anchor))
    start = 0
    fence = None
    for line in text.splitlines(keepends=True):
        tag = line.lstrip()[:3]
        end = start + len(line)
        quoted = fence is not None or tag in ("```", "~~~")
        if tag in ("```", "~~~"):
            fence = tag if fence is None else None if tag == fence else fence
        locked = (quoted or bool(_FORMAT_MARKERS.search(line))
                  or any(left < end and start < right for left, right in spans))
        yield line, locked
        start = end


def _shorten(text, anchors, target, optimize):
    lines = list(_locked_lines(text, anchors))
    protected_cost = sum(_token_estimate(line) for line, locked in lines if locked)
    flexible_cost = sum(_token_estimate(line) for line, locked in lines if not locked)
    available = max(0, target - protected_cost)
    if not flexible_cost or not available:
        return text, 0

    pieces = []
    edits = 0
    for line, locked in lines:
        body = line.rstrip("\r\n")
        cost = _token_estimate(body)
        share = math.floor(available * cost / flexible_cost)
        if locked or not 0 < share < cost:
            pieces.append(line)
            continue
        offset = len(body) - len(body.lstrip())
        prefix, content = body[:offset], body[offset:]
        result = optimize(content, share)
        candidate = getattr(result, "optimized_prompt", result)
        techniques = getattr(result, "techniques_applied", ())
        if (not isinstance(candidate, str) or not candidate.strip()
                or "\n" in candidate or "\r" in candidate or "truncation" in techniques
                or _token_estimate(candidate) >= _token_estimate(content)):
            pieces.append(line)
            continue
        pieces.append(prefix + candidate.strip() + line[len(body):])
        edits += 1
    return "".join(pieces), edits


def _prepare_prompts(system, user, task_text, context, benchmark, options, optimize):
    target = options["target"]
    if benchmark == "longmemeval" and target != "off":
        target = options["longmemeval"]
    active = ("system", "user") if target == "both" else ("system",) if target == "system" else ()
    prompts = {"system": system, "user": user}
    audit = {}
    for role in active:
        text = prompts[role]
        before = _token_estimate(text)
        other = "user" if role == "system" else "system"
        cap = max(0, min(
            options["max_prompt_tokens"],
            options["max_context_tokens"] - _token_estimate(prompts[other]),
            math.floor(before * options["target_compression_ratio"]),
        ))
        anchors = (task_text, context)
        if role == "user" and (not task_text or task_text not in text):
            shortened, edits = text, 0
        elif cap < before:
            shortened, edits = _shorten(text, anchors, cap, optimize)
        else:
            shortened, edits = text, 0
        prompts[role] = shortened
        after = _token_estimate(shortened)
        audit[role] = {
            "original_tokens": before, "effective_tokens": after,
            "target_tokens": cap, "edited_lines": edits, "target_met": after <= cap,
        }
    return prompts["system"], prompts["user"], {
        "target": target, "profile": options["profile"], "targets": audit,
        "context_target_met": sum(map(_token_estimate, prompts.values())) <= options["max_context_tokens"],
    }


def _complexity(value):
    if isinstance(value, Mapping):
        value = value.get("overall", value.get("overall_complexity"))
    elif not isinstance(value, (int, float)):
        value = getattr(value, "overall", getattr(value, "overall_complexity", None))
    if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 10:
        raise ValueError("The complexity analyzer must report a finite score from 0 to 10")
    return float(value)


def _read_plan(raw):
    if not isinstance(raw, str) or len(raw) > 32_768:
        raise ValueError("Invalid routing plan")
    clean = raw.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", clean, re.IGNORECASE | re.DOTALL)
    obj = json.loads(fenced[1] if fenced else clean)
    tasks = obj.get("subtasks") if isinstance(obj, dict) else None
    if not isinstance(tasks, list) or not 2 <= len(tasks) <= 5:
        raise ValueError("A routing plan must have two to five subtasks")
    plan = {}
    for task in tasks:
        if not isinstance(task, dict) or set(task) != {"id", "description", "depends_on"}:
            raise ValueError("Invalid subtask fields")
        key, goal, parents = task["id"], task["description"], task["depends_on"]
        if (not isinstance(key, str) or not _SUBTASK_ID.fullmatch(key) or key in plan
                or not isinstance(goal, str) or not goal.strip() or len(goal) > 4_000
                or not isinstance(parents, list) or len(parents) > 4
                or any(not isinstance(parent, str) for parent in parents)
                or len(set(parents)) != len(parents) or key in parents):
            raise ValueError("Invalid subtask")
        plan[key] = goal.strip(), tuple(parents)
    if any(parent not in plan for _, parents in plan.values() for parent in parents):
        raise ValueError("Unknown subtask dependency")

    waves = []
    ready = set()
    while len(ready) != len(plan):
        wave = [key for key, (_, parents) in plan.items() if key not in ready and ready.issuperset(parents)]
        if not wave:
            raise ValueError("Cyclic routing plan")
        waves.append(wave)
        ready.update(wave)
    return plan, waves


def _pick_route(waves, hierarchical):
    if hierarchical:
        return "hierarchical"
    if len(waves) == 1:
        return "parallel"
    if all(len(wave) == 1 for wave in waves):
        return "sequential"
    return "hybrid"


def solve(system, user, task_text, context, benchmark, settings, *, analyze, optimize, generate, stage):
    """Solve one case through the selected route and return its answer and metadata."""
    options = settings["optimization"]
    budget = settings["budget"]
    routing = settings["routing"]
    original_user = user
    complexity = _complexity(analyze(task_text))
    system, user, optimization = _prepare_prompts(
        system, user, task_text, context, benchmark, options, optimize,
    )
    telemetry = {"complexity": complexity, "route": "single", "optimization": optimization}
    mode = routing["mode"].upper()
    if mode not in {"AUTO", "SINGLE", "SUB_AGENTS"}:
        raise ValueError("Unknown routing mode")
    split = mode == "SUB_AGENTS" or (mode == "AUTO" and complexity >= routing["complexity_threshold"])
    if not split:
        return stage("parent", system, user, budget["parent_iterations"]), telemetry

    hierarchical = complexity >= routing["hierarchical_threshold"]
    planner = (
        "Decompose the problem into two to five subproblems. Return JSON only: "
        '{"subtasks":[{"id":"step1","description":"what to solve","depends_on":[]}]}. '
        "List prerequisites by id. The dependency graph must be acyclic."
    )
    if hierarchical:
        planner += " Assign worker roles and identify which findings need cross-checking."
    raw_plan = generate("manager_plan" if hierarchical else "decomposition", planner, original_user)
    try:
        plan, waves = _read_plan(raw_plan)
    except (ValueError, RecursionError):
        telemetry["fallback"] = "invalid_plan"
        return stage("parent", system, user, budget["parent_iterations"]), telemetry

    answers = {}

    def work(key):
        description, parents = plan[key]
        dependencies = {parent: answers[parent] for parent in parents}
        assignment = f"{user}\n\nAssigned subproblem: {description}"
        if dependencies:
            assignment += "\nPrerequisite findings: " + json.dumps(dependencies, ensure_ascii=False)
        return stage(f"worker_{key}", system, assignment, budget["child_iterations"])

    route = _pick_route(waves, hierarchical)
    if route == "sequential":
        for wave in waves:
            key = wave[0]
            answers[key] = work(key)
    else:
        with ThreadPoolExecutor(max_workers=routing["max_parallel_agents"]) as pool:
            for wave in waves:
                answers.update(zip(wave, pool.map(work, wave)))

    reports = [{"subtask": plan[key][0], "answer": answers[key]} for key in plan]
    final_system = system + (
        "\nUse the worker reports as evidence. Resolve conflicts and give the requested final answer."
    )
    final_user = user + "\n\nWorker reports: " + json.dumps(reports, ensure_ascii=False)
    telemetry.update(route=route, subtasks=len(plan))
    final_stage = "manager" if hierarchical else "synthesis"
    return stage(final_stage, final_system, final_user, budget["parent_iterations"]), telemetry
