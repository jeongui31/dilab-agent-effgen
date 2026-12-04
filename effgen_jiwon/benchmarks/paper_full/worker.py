#!/usr/bin/env python3
"""Execute one case via the real effGen API with explicit paper-aligned modules."""
import argparse
from dataclasses import asdict
import hashlib
import importlib.metadata
import json
from pathlib import Path
import signal
import shutil
import sys
import time
import traceback
import subprocess

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from checkpoint import atomic_json
from components import (install_locked_generation, make_router, ToolBudget,
                        build_tools, optimizer_for, install_parallel_dispatch, few_shot_prompt, install_child_iteration_policy)


class QueryDeadline(BaseException):
    pass


def serializable_result(document):
    """Serialize structured call records inside nested synthesis metadata."""
    def convert(value):
        method = getattr(value, "to_dict", None)
        if callable(method):
            return method()
        raise TypeError(f"Unsupported result value: {type(value).__name__}")
    return json.loads(json.dumps(document, ensure_ascii=False, default=convert))


def execute(case, profile, output, model_factory=None):
    # Explicitly select the checkout; editable-install state cannot silently change it.
    sys.path.insert(0, profile["framework_root"])
    import effgen
    from effgen.core.agent import Agent, AgentConfig, AgentMode
    expected = Path(profile["framework_root"]) / "effgen"
    if Path(effgen.__file__).resolve().parent != expected.resolve():
        raise RuntimeError(f"Wrong framework imported: {effgen.__file__}")
    bench = case["paper_benchmark"]
    spec = profile["benchmarks"][bench]
    audit = {"profile_name": profile["name"], "framework_path": effgen.__file__,
             "generation": profile["generation"], "modules": {}, "model_calls": [],
             "tool_attempts": [], "memory_events": [], "deviations": profile["declared_deviations"]}
    revision = subprocess.run(
        ["git", "-C", profile["framework_root"], "rev-parse", "HEAD"],
        capture_output=True, text=True, check=False,
    ) if shutil.which("git") and (expected.parent / ".git").exists() else None
    audit["framework_revision"] = revision.stdout.strip() if revision and revision.returncode == 0 else None
    audit["implementation_sha256"] = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in [
        HERE / 'worker.py', HERE / 'components.py',
        Path(profile['framework_root']) / 'effgen/core/sub_agent_manager.py']}
    server_manifest = HERE / "server_manifest.json"
    audit["server_launch"] = json.loads(server_manifest.read_text()) if server_manifest.exists() else None
    audit["versions"] = {}
    for package in ["effgen", "openai", "ddgs", "torch", "sentence-transformers", "faiss-cpu"]:
        try:
            audit["versions"][package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            pass
    output = Path(output)
    if model_factory:
        model = model_factory()
    else:
        from effgen import load_model
        model = load_model(profile["model"], provider="openai_compatible", base_url=profile["base_url"],
                           api_key="EMPTY", engine_config={"context_length": profile["server"]["max_model_len"],
                                                          "max_retries": profile["model_transport_attempts"] - 1, "timeout": 300})
    install_locked_generation(model, profile["generation"], audit["model_calls"])
    budget = ToolBudget(spec["max_tool_calls"], spec["tool_attempts"],
                        HERE / "search_cache", audit["tool_attempts"])
    tools = build_tools(spec["tools"], budget)
    optimizer = optimizer_for(profile["optimization"])
    optimize_prompt = spec.get("optimize_prompt", True)
    optimized = optimizer.optimize(case["system_prompt"]) if optimize_prompt else None
    audit["prompt_optimization"] = asdict(optimized) if optimized else {"enabled": False, "reason": "Preserve public LongMemEval system prompt verbatim"}
    example_text, audit["few_shot"] = few_shot_prompt(case, optimizer)
    effective_system_prompt = (optimized.optimized_prompt if optimized else case["system_prompt"]) + example_text
    audit["effective_system_prompt"] = effective_system_prompt
    task = case["task"]
    if spec.get("optimize_task", False):
        task_optimization = optimizer.optimize(task)
        audit["task_optimization"] = asdict(task_optimization)
        task = task_optimization.optimized_prompt
        task, _ = optimizer.ensure_within_context(task)
    mem_cfg = {key: value for key, value in profile["memory"].items() if key in {
        "short_term_max_tokens", "short_term_max_messages", "summarization_threshold",
        "keep_recent_messages", "summary_budget_ratio"}}
    enable_memory = spec.get("enable_memory", True)
    mode = AgentMode(spec.get("mode", "auto"))
    config = AgentConfig(name=f"paper-{bench}", model=model, tools=tools,
        system_prompt=effective_system_prompt, temperature=0.0,
        max_tokens=profile["generation"]["max_tokens"], top_p=0.9, top_k=50, seed=42,
        repetition_penalty=1.0, mode=mode, enable_sub_agents=spec.get("enable_sub_agents", True), enable_memory=enable_memory,
        memory_config=mem_cfg, max_iterations=profile["max_iterations"],
        context_budget=spec.get('context_budget', 'auto'),
        max_sub_agent_depth=profile.get("sub_agent_depth", profile["optimization"]["chain_max_depth"]),
        tool_calling_mode="react", raise_on_error=False,
        max_context_length=profile["server"]["max_model_len"],
        sub_agent_config={"max_parallel_agents": profile["routing"]["max_sub_agents"]})
    agent = Agent(config)
    if mode == AgentMode.AUTO:
        route_source = case["task"] if profile['routing'].get('score_original_task') else case["routing_task"]
        agent.router = make_router(agent, profile["routing"], route_source)
        install_parallel_dispatch(agent.sub_agent_manager)
        if profile.get('child_iteration_policy') == 'parent-half':
            install_child_iteration_policy(agent.sub_agent_manager, profile['max_iterations'])
    audit["input_protocol"] = case.get("input_protocol")
    routing_label = "disabled: SINGLE" if mode == AgentMode.SINGLE else ("public-default AUTO" if profile["routing"].get("implementation") == "public-default" else "paper threshold AUTO")
    audit["modules"] = {"routing": routing_label, "prompt_optimizer": optimize_prompt,
                        "short_term_memory": enable_memory, "persistent_memory": False,
                        "vector_memory": False, "tools": spec["tools"],
                        "question_text_preserved": task == case['task'],
                        "task_optimizer": spec.get('optimize_task', False)}
    audit['execution_limits'] = {'parent_iterations': profile['max_iterations'],
        'child_policy': profile.get('child_iteration_policy', 'public-specialization-defaults'),
        'sub_agent_depth': config.max_sub_agent_depth,
        'optimizer_chain_setting': profile['optimization']['chain_max_depth'],
        'note': 'Optimizer chain setting is not an enforced count of internal model reasoning steps.'}
    started = time.monotonic()
    old_alarm = signal.getsignal(signal.SIGALRM)

    def timeout(signum, frame):
        raise QueryDeadline("300-second query budget exhausted")

    signal.signal(signal.SIGALRM, timeout)
    signal.alarm(profile["query_timeout_seconds"])
    result = None
    try:
        audit["effective_task"] = task
        audit["effective_task_sha256"] = hashlib.sha256(task.encode()).hexdigest()
        print(f"Task: {case['id']} | benchmark={bench} | mode={mode.value} | tools={spec['tools']}", flush=True)
        response = agent.run(task, mode=mode, **profile["generation"])
        from effgen.cli.commands.run import run_document
        result = run_document(response)
        result["task"] = case["task"]
        print("\nResponse\n" + str(response.output), flush=True)
        from effgen.core.thread_render import render_thread
        print("\nConversation", flush=True)
        for step in render_thread(response.thread):
            print(step.to_text(), flush=True)
        from effgen.cli.progress import execution_trace_lines, execution_timeline_lines
        print("\nTimeline", flush=True)
        for _, text in execution_timeline_lines(response.execution_trace, stream=sys.stdout):
            print(text, flush=True)
        print("\nExecution Trace", flush=True)
        for _, text in execution_trace_lines(response.execution_trace, stream=sys.stdout):
            print(text, flush=True)
    except QueryDeadline as exc:
        result = {"success": False, "output": "", "stop_reason": "query_timeout", "task": case["task"],
                  "mode": "auto", "execution_time": time.monotonic() - started,
                  "metadata": {"error": str(exc)}}
    except Exception as exc:
        traceback.print_exc()
        result = {"success": False, "output": "", "stop_reason": "paper_execution_error", "task": case["task"],
                  "mode": "auto", "execution_time": time.monotonic() - started,
                  "metadata": {"error": str(exc)}}
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old_alarm)
        audit["tool_calls_used"] = budget.used
        if mode == AgentMode.AUTO and agent.router.last_decision is not None:
            audit["routing_decision"] = agent.router.last_decision.to_dict()
        audit["routing_input"] = agent.router.last_input if mode == AgentMode.AUTO else None
        if result is not None:
            # Raw prompts and retrieval events make module activation auditable.
            result["paper_execution"] = audit
            atomic_json(output, serializable_result(result))
        agent.close()
    return bool(result and result.get("success"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, required=True)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    case = json.loads(args.case.read_text(encoding="utf-8"))
    profile = json.loads(args.profile.read_text(encoding="utf-8"))
    return 0 if execute(case, profile, args.output) else 1


if __name__ == "__main__":
    sys.exit(main())
