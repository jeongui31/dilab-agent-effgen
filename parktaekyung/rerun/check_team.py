"""Builds the team_paper and team_code agents for MATH-500 and BB-Easy without
calling the model, and checks the team limits: parent max_iterations 10, the
tool-call cap shared by parent and sub-agent (cap calls run between them, the
next one is refused), and the child limit
(team_paper 10 // 2 = 5; team_code keeps v1.3.0's per-role counts).
The tools themselves run (calculator / python_exec), the model is never asked.

    .venv-effgen/bin/python rerun/check_team.py
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

KIT = Path(__file__).resolve().parents[1]
REPO = Path(os.environ.get("EFFGEN_REPO", KIT / "effGen")).resolve()
sys.path[:0] = [str(REPO), str(KIT), str(KIT / "rerun")]

from effgen.models import load_model  # noqa: E402
from tests.benchmarks.agentloop import live  # noqa: E402
from tests.benchmarks.agentloop.agent_binding import build_tools  # noqa: E402

import components_on as C  # noqa: E402
import run_one as R  # noqa: E402

PROBE = {"calculator": "2+3", "python_exec": "print(2+3)"}
out = tempfile.mkdtemp()
ok = True
import time  # noqa: E402

for system in ("team_paper", "team_code", "team_paper2"):
    for bench in ("math500", "bb_easy"):
        model = load_model(R.MODEL, provider="openai_compatible",
                           base_url="http://127.0.0.1:8001/v1", api_key="EMPTY", context_length=32768)
        specs = live.build_tool_specs(bench, None)
        builder = SimpleNamespace(
            plan=SimpleNamespace(bench=bench, temperature=0.0, top_p=0.9, seed=42,
                                 max_steps=R.TEAM_ITERATIONS, out_dir=out),
            max_tokens=2048, benchmark=live.load_benchmark(bench),
            _ensure=lambda m=model, s=specs: (m, build_tools(list(s))))
        built = R.team_factory(system, bench)(builder)
        agent = getattr(built, "_agent", built)
        cap = R.TEAM_TOOL_CALLS[bench]
        tool = sorted(agent.tools)[-1]  # python_exec where present, else calculator
        # A sub-agent built as v1.3.0 builds one (sub_agent_manager.py, _run_real_sub_agent:
        # the parent's tool objects) must draw on the same count: the parent makes half
        # the calls, the child the rest, and the next call (the child's) is refused.
        from effgen.core.agent import Agent, AgentConfig
        child = Agent(AgentConfig(name="child_check", model=model, tools=list(agent.tools.values()),
                                  enable_sub_agents=False, enable_memory=False, require_model=False,
                                  capability_probe=False, tool_calling_mode="react"))
        half = cap // 2
        results = ([agent._execute_tool(tool, PROBE[tool]) for _ in range(half)]
                   + [child._execute_tool(tool, PROBE[tool]) for _ in range(cap - half + 1)])
        refused = [r.startswith(C.TOOL_LIMIT_PREFIX) for r in results]
        halved = agent.sub_agent_manager._run_real_sub_agent.__name__ == "run_half"
        print(f"[{system}/{bench}] max_iterations={agent.config.max_iterations} tools={sorted(agent.tools)} "
              f"cap={cap}: parent {half} + child {cap - half + 1} -> ran {refused.count(False)}, refused {refused.count(True)} "
              f"(first result {results[0][:40]!r})  child=half:{halved}")
        ok &= agent.config.max_iterations == 10
        ok &= refused == [False] * cap + [True]
        ok &= halved == (system in ("team_paper", "team_paper2"))
        if bench == "math500":
            ok &= ("python_exec" in agent.tools) == (system in ("team_paper", "team_paper2"))
        if system == "team_paper2":
            # A failing call is retried (Table 50) with 1-2-4 s waits and counts as one call;
            # the route scores the question itself with the paper's C(q).
            fresh = R.team_factory(system, bench)(builder)
            inner = getattr(fresh, "_agent", fresh)
            bad = {"calculator": "2+", "python_exec": "raise SystemExit(3)"}[tool]
            t0 = time.time()
            out1 = inner._execute_tool(tool, bad)
            waited = time.time() - t0
            out2 = inner._execute_tool(tool, PROBE[tool])
            want = sum(2 ** i for i in range(R.TEAM_TOOL_RETRIES[bench]))
            qmap = fresh._questions
            prompt, question = next(iter(qmap.items()))
            print(f"    retries={R.TEAM_TOOL_RETRIES[bench]}: failing call waited {waited:.1f}s (want >= {want}), "
                  f"result {out1[:40]!r}; next call {out2[:20]!r} | questions mapped {len(qmap)}, "
                  f"prompt != question: {prompt != question} | C(q) paper {C.paper_complexity(question).overall:.2f}")
            ok &= waited >= want and not out2.startswith(C.TOOL_LIMIT_PREFIX) and len(qmap) > 0
            ok &= fresh._paper_scorer
print("CHECK", "OK" if ok else "FAILED")
