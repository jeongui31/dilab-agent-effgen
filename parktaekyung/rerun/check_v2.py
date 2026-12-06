"""Builds the paper_v2 agent for two sets without calling the model and prints
what it was given: tools, system prompt (MATH-500), memory values, and the
iteration limit a sub-agent would get. Run before the full paper_v2 run.

    .venv-effgen/bin/python rerun/check_v2.py
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

KIT = Path(__file__).resolve().parents[1]
REPO = Path(os.environ.get("EFFGEN_REPO", KIT / "effGen")).resolve()
sys.path[:0] = [str(REPO), str(KIT)]

from effgen.core.sub_agent_manager import SubAgentConfig  # noqa: E402
from effgen.models import load_model  # noqa: E402
from tests.benchmarks.agentloop import live  # noqa: E402
from tests.benchmarks.agentloop.agent_binding import build_tools  # noqa: E402

import components_on as C  # noqa: E402

STEPS = {"math500": 11, "arc_c": 9}
out = tempfile.mkdtemp()
ok = True
for bench, steps in STEPS.items():
    model = load_model("Qwen/Qwen2.5-3B-Instruct", provider="openai_compatible",
                       base_url="http://127.0.0.1:8001/v1", api_key="EMPTY", context_length=32768)
    specs = live.build_tool_specs(bench, None)
    builder = SimpleNamespace(
        plan=SimpleNamespace(bench=bench, temperature=0.0, top_p=0.9, seed=42, max_steps=steps, out_dir=out),
        max_tokens=2048, benchmark=live.load_benchmark(bench),
        _ensure=lambda m=model, s=specs: (m, build_tools(list(s))))
    agent = C.make_factory("sys", "react", "paper-q", size="MEDIUM", memory="MEDIUM",
                           paper_extras=True)(builder)._agent
    tools = sorted(agent.tools)
    mem = {k: agent.config.memory_config.get(k) for k in C.MEMORY_T28["MEDIUM"]}
    stm = agent._new_short_term_memory()

    seen = {}
    manager = agent.sub_agent_manager
    probe = SimpleNamespace(sub_agent_manager=SimpleNamespace(
        _run_real_sub_agent=lambda st, c: seen.setdefault("n", c.max_iterations)),
        config=agent.config)
    C._half_child_iterations(probe)
    probe.sub_agent_manager._run_real_sub_agent(None, SubAgentConfig.get_default_config("coding"))

    print(f"[{bench}] tools={tools}")
    print(f"[{bench}] memory_config={mem}  short-term: threshold={stm.summarization_threshold} "
          f"keep_recent={stm.keep_recent_messages}")
    print(f"[{bench}] parent max_iterations={agent.config.max_iterations}  child gets {seen['n']} "
          f"(role default coding=8)  patched={manager._run_real_sub_agent.__name__ == 'run_half'}")
    if bench == "math500":
        print("[math500] system prompt:\n" + agent.config.system_prompt)
        ok &= tools == ["calculator", "python_exec"] and "python_exec" in agent.config.system_prompt
    ok &= mem == C.MEMORY_T28["MEDIUM"] and seen["n"] == steps // 2
    ok &= manager._run_real_sub_agent.__name__ == "run_half"
print("CHECK", "OK" if ok else "FAILED")
