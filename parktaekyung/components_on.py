"""Builds the agent with EffGen's components switched on. Written by us.

The public harness builds every agent with the components off: mode left at
SINGLE (no routing or decomposition), enable_memory=False, and no prompt
optimizer (it is not wired into any release). This module is handed to the
harness through its own hook, ``LiveRun.agent_factory``, so nothing in the
repository is edited and the run, scoring and records stay the harness's.

What is switched on, and from where:

* routing + decomposition: ``AgentConfig.mode = AgentMode.AUTO`` (a config
  switch in effGen). Note v1.3.0's router decides from keyword triggers and
  requirement counts (router.py ``_should_use_sub_agents``), not the paper's
  tau = 7 rule.
* memory: ``AgentConfig.enable_memory = True`` (a config switch).
* prompt optimization: ``effgen.prompts.PromptOptimizer`` with
  ``OptimizationConfig.for_model_size(ModelSize.SMALL)``, as in the paper's
  p.36 example for Qwen2.5-3B. Where it is applied is our choice, because the
  paper gives two:
    - ``sys``:   the system prompt, compressed before the agent is built (p.36);
    - ``query``: the task text the loop receives, p <- phi(q, M) (Algorithm 1).
      The optimizer truncates to 1,024 tokens from the front, so on
      LongMemEval (history ~3,000 tokens, question last) the question is cut.
* tool calling: ``AgentConfig.tool_calling_mode`` = ``react`` (text ReAct),
  ``native`` (server-side tool calls, vLLM hermes parser) or ``auto`` (effGen's
  default: resolved from the capability probe, as the public harness agent does).
"""

from __future__ import annotations

import json
import threading
from functools import lru_cache
from pathlib import Path


#: Paper Appendix Table 28 (p.69), short-term memory by model size. v1.3.0 reads
#: these keys from AgentConfig.memory_config; when absent it uses 4,096 / 100 /
#: 0.8 / 4 (agent.py), which is what every run before paper_v2 used.
MEMORY_T28 = {
    "TINY": {"short_term_max_tokens": 1024, "short_term_max_messages": 50,
             "summarization_threshold": 0.70, "keep_recent_messages": 5},
    "SMALL": {"short_term_max_tokens": 2048, "short_term_max_messages": 75,
              "summarization_threshold": 0.80, "keep_recent_messages": 8},
    "MEDIUM": {"short_term_max_tokens": 4096, "short_term_max_messages": 100,
               "summarization_threshold": 0.85, "keep_recent_messages": 10},
    "LARGE": {"short_term_max_tokens": 8192, "short_term_max_messages": 150,
              "summarization_threshold": 0.90, "keep_recent_messages": 15},
}


#: MATH-500 in the paper's Table 48 (p.115) lists "Calculator, Code"; the public
#: harness gives it the calculator only. paper_v2 adds the harness's own
#: python_exec tool and one line naming it, worded like the BeyondBench prompt.
MATH_CODE_LINE = ("Use the python_exec tool for longer computations: write a short "
                  "program and print the result.\n")
MATH_CALC_LINE = "Use the calculator tool for numeric steps instead of doing them in your head.\n"


def _half_child_iterations(agent) -> None:
    """Sub-agents get half the parent's max_iterations (paper p.51, Algorithm:
    As.max_iterations <- Ap.max_iterations / 2). v1.3.0 gives each role its own
    fixed count instead (research 5, coding 8, analysis 5, synthesis 3, general 5;
    sub_agent_manager.py). The one place a child is built is _run_real_sub_agent,
    which reads max_iterations from the role's SubAgentConfig."""
    import dataclasses

    manager = agent.sub_agent_manager
    run_child = manager._run_real_sub_agent
    child_iterations = max(1, agent.config.max_iterations // 2)

    def run_half(subtask, config):
        return run_child(subtask, dataclasses.replace(config, max_iterations=child_iterations))

    manager._run_real_sub_agent = run_half


#: Marks a tool call refused for being over the limit, so records can count them.
TOOL_LIMIT_PREFIX = "[tool limit]"


def _cap_tool_calls(agent, cap: int, log_path=None, retries: int = 0) -> None:
    """At most ``cap`` tool calls per item (Table 50, "Max Tool Calls"), shared by
    the parent and every sub-agent of that item. v1.3.0 has no such limit, only
    max_iterations. A call past the limit does not run; the model is told to answer.

    The count sits on the tool objects: every call path (text ReAct, native tool
    calls, the AUTO loop) ends in ``tool.execute`` (agent_tool_execution.py,
    _execute_tool_once), and a sub-agent is built with the parent's tool objects
    (sub_agent_manager.py, _run_real_sub_agent: ``tools=list(parent.tools.values())``).
    The harness hands the same tool objects to every item, so each item gets its
    own shallow copies with one counter between them; the factory builds one agent
    per item, so the count starts at 0 for each item.

    log_path: one line per item when its run ends (task head, calls asked for,
    calls refused, retries), so records can count refusals made inside sub-agents too.

    retries: Table 50 "Max Retries" with T.3.5's backoff t = 1 s * 2^(n-1). A call
    whose result is a failure (ToolResult.success False, or the harness tool's
    "Error..." text: harness tools return their errors as text) runs again, up to
    ``retries`` more times; the last result goes to the model. Retries are not tool
    calls of their own (Table 50 lists the two limits separately).
    (Until 2026-11-30 the count was on the parent's Agent._execute_tool, so
    sub-agents' calls were neither counted nor capped.)"""
    import copy

    from effgen.tools.base_tool import ToolResult

    import asyncio

    lock = threading.Lock()
    used = [0]
    retried = [0]

    def failed(result) -> bool:
        if not getattr(result, "success", True):
            return True
        return str(getattr(result, "output", result)).lstrip().startswith("Error")

    def capped_copy(tool):
        own = copy.copy(tool)
        run_tool = tool.execute  # bound to the shared tool: same behaviour as before

        async def with_retries(**kwargs):
            result = await run_tool(**kwargs)
            for n in range(1, retries + 1):
                if not failed(result):
                    break
                await asyncio.sleep(2 ** (n - 1))
                with lock:
                    retried[0] += 1
                result = await run_tool(**kwargs)
            return result

        def execute(**kwargs):
            with lock:
                used[0] += 1
                over = used[0] > cap
            if over:
                return ToolResult(success=True, output=(
                    f"{TOOL_LIMIT_PREFIX} This task allows {cap} tool calls and all of them "
                    "have been used. Do not call any tool again; write your final answer now."))
            return with_retries(**kwargs) if retries else run_tool(**kwargs)

        own.execute = execute
        return own

    for name in list(agent.tools):
        agent.tools[name] = capped_copy(agent.tools[name])

    if log_path is not None:
        run = agent.run

        def logged_run(task, *args, **kwargs):
            try:
                return run(task, *args, **kwargs)
            finally:
                row = {"head": str(task)[:80], "calls": used[0], "refused": max(0, used[0] - cap),
                       "cap": cap, "retries": retried[0]}
                with _route_lock, open(log_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(row) + "\n")

        agent.run = logged_run


@lru_cache(maxsize=4)
def _optimizer(size: str = "SMALL"):
    """SMALL: the paper's p.36 example for Qwen2.5-3B, and the code's own default
    (OptimizationConfig() is SMALL). MEDIUM: the paper's Definition 3.1, where
    3B <= |M| < 7B is MEDIUM."""
    from effgen.prompts import ModelSize, OptimizationConfig, PromptOptimizer

    return PromptOptimizer(OptimizationConfig.for_model_size(getattr(ModelSize, size)))


class _CompressQuery:
    """The agent, with the task compressed before the loop sees it."""

    def __init__(self, agent, size: str = "SMALL") -> None:
        self._agent, self._size = agent, size

    def run(self, task, *args, **kwargs):
        return self._agent.run(_optimizer(self._size).optimize(task).optimized_prompt, *args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._agent, name)


_route_lock = threading.Lock()


#: Paper Appendix D, Tables 14-16 (pp.39-40), as printed. v1.3.0's ComplexityAnalyzer
#: has shorter lists plus Spanish words and matches whole words; v0.2.10 (the paper's
#: release) matched substrings, as Table 14's caption and Algorithm 8 line 15 say.
PAPER_DOMAINS = {
    "technical": ["code", "programming", "software", "algorithm", "debug", "implement", "script", "api",
                  "function", "class", "module"],
    "research": ["study", "research", "investigate", "analyze", "survey", "review", "literature", "paper",
                 "publication", "scholarly"],
    "business": ["market", "sales", "revenue", "business", "strategy", "roi", "profit", "customer",
                 "competitor", "stakeholder"],
    "creative": ["design", "create", "write", "compose", "generate", "draft", "brainstorm", "ideate",
                 "creative", "artistic"],
    "data": ["data", "statistics", "analytics", "metrics", "dataset", "visualization", "analysis", "chart",
             "graph"],
    "scientific": ["experiment", "hypothesis", "theory", "scientific", "methodology", "findings", "result",
                   "observation", "empirical"],
    "legal": ["legal", "law", "regulation", "compliance", "contract", "policy", "terms", "agreement",
              "clause", "statute"],
    "financial": ["financial", "accounting", "budget", "investment", "forecast", "valuation", "asset",
                  "liability", "equity", "capital"],
}
PAPER_TOOLS = {
    "web": ["search", "find online", "look up", "google", "web", "browse", "internet", "online",
            "retrieve information"],
    "code": ["run code", "execute", "test", "python", "script", "compile", "program", "coding",
             "implementation"],
    "calc": ["calculate", "compute", "math", "equation", "formula", "arithmetic", "sum", "multiply",
             "divide", "numerical"],
    "file": ["file", "document", "read", "write", "save", "load", "open", "csv", "json", "text file",
             "spreadsheet"],
    "api": ["api", "request", "fetch data", "endpoint", "rest", "http", "get", "post", "service",
            "web service"],
    "db": ["database", "sql", "query", "table", "records", "select", "insert", "update", "storage",
           "postgres", "mysql"],
    "image": ["image", "picture", "photo", "visualization", "chart", "graph", "plot", "diagram", "figure",
              "visual"],
    "video": ["video", "movie", "stream", "multimedia", "audio", "recording", "playback", "media file", "mp4"],
}
PAPER_REASONING = (  # highest level first (Eq. 18: precedence to higher levels)
    (9.0, ["synthesize", "design", "create strategy", "optimize", "architect", "comprehensive", "formulate",
           "construct", "devise"]),
    (7.0, ["analyze", "evaluate", "compare", "assess", "critique", "differentiate", "examine", "investigate",
           "distinguish"]),
    (5.0, ["explain", "describe", "how", "summarize", "outline", "interpret", "clarify", "discuss", "express"]),
    (3.0, ["list", "what is", "define", "show", "display", "name", "identify", "state", "recall", "recognize"]),
)


def paper_complexity(q: str):
    """C(q) as paper Appendix D.2 defines it (Eqs. 12-18), returned as effGen's
    ComplexityScore so ``should_use_sub_agents`` reads it unchanged.
    f_len: word count bands 20/50/100/200 -> 2/4/6/8/10. f_req: min(10, 2 n_req),
    n_req = max(1, ? + " and " + numbered items + bullets + ;) counted with v0.2.10's
    string checks (the paper: "the implementation's lightweight string checks").
    f_dom, f_tool: min(10, 2.5 x categories with a keyword as a lowercase substring).
    f_reas: highest level with an indicator as a substring, else 5.0."""
    import re

    from effgen.core.complexity_analyzer import ComplexityScore

    low = q.lower()
    words = len(q.split())
    f_len = 2.0 if words < 20 else 4.0 if words < 50 else 6.0 if words < 100 else 8.0 if words < 200 else 10.0
    n_req = max(1, q.count("?") + low.count(" and ") + len(re.findall(r"\d+[\.)]\s", q))
                + len(re.findall(r"[-*]\s", q)) + q.count(";"))
    domains = [k for k, ws in PAPER_DOMAINS.items() if any(w in low for w in ws)]
    tools = [k for k, ws in PAPER_TOOLS.items() if any(w in low for w in ws)]
    f_reas = next((s for s, ws in PAPER_REASONING if any(w in low for w in ws)), 5.0)
    parts = {"task_length": f_len, "num_requirements": min(10.0, 2.0 * n_req),
             "domain_breadth": min(10.0, 2.5 * len(domains)),
             "tool_requirements": min(10.0, 2.5 * len(tools)), "reasoning_depth": f_reas}
    weights = {"task_length": 0.15, "num_requirements": 0.25, "domain_breadth": 0.20,
               "tool_requirements": 0.20, "reasoning_depth": 0.20}
    overall = min(10.0, sum(weights[k] * v for k, v in parts.items()))
    return ComplexityScore(overall=overall, **parts,
                           breakdown={"word_count": words, "num_requirements": n_req,
                                      "domains_identified": domains, "tools_needed": tools})


class _PaperRoute:
    """The paper's routing rule (Algorithm 1): C(q) >= tau -> decompose, else single.

    effGen v1.3.0's AUTO mode does not use the score (router.py
    ``_should_use_sub_agents`` decides from keywords and requirement counts).
    The score and the threshold here are effGen's own:
    ``ComplexityAnalyzer.analyze`` and ``should_use_sub_agents(threshold=7.0)``.
    The run is then sent with ``mode=SUB_AGENTS`` (always decompose) or
    ``mode=SINGLE``. Every decision is appended to routing.jsonl in the cell.

    scope="question": q is the question only. On LongMemEval the harness puts
    the whole history in the prompt before "\\n\\nQuestion: "; the paper keeps
    history in memory and scores q, so only the text after that marker is
    scored. The other sets have no such marker and are scored whole.
    scope="full": q is everything the agent receives.

    paper_scorer: C(q) from ``paper_complexity`` (Appendix D as printed) instead of
    v1.3.0's ComplexityAnalyzer. questions: harness prompt -> the sample's question,
    so q is the question itself and not the harness's wrapper around it (MATH-500's
    "Problem: ... Solve it step by step and put the final answer in \\boxed{}").
    """

    def __init__(self, agent, scope: str, log_path, paper_scorer: bool = False,
                 questions: dict | None = None, solve_question: bool = False) -> None:
        self._agent, self._scope, self._log = agent, scope, log_path
        self._paper_scorer, self._questions = paper_scorer, questions or {}
        # solve_question: the agent is also given q, not the harness prompt around it
        # (Algorithm 1: p <- phi(q, M); r <- ReActLoop(M, p, T)). Only for prompts found
        # in ``questions``, so a prompt that carries more than q (LongMemEval) is kept.
        self._solve_question = solve_question

    def run(self, task, *args, **kwargs):
        from effgen.core.agent import AgentMode
        from effgen.core.complexity_analyzer import ComplexityAnalyzer

        text = task
        if self._scope == "question" and task in self._questions:
            text = self._questions[task]
        elif self._scope == "question" and "\n\nQuestion: " in task:
            text = task.rsplit("\n\nQuestion: ", 1)[1]
        analyzer = ComplexityAnalyzer()
        score = paper_complexity(text) if self._paper_scorer else analyzer.analyze(text)
        split = analyzer.should_use_sub_agents(score, threshold=7.0)
        with _route_lock, open(self._log, "a", encoding="utf-8") as f:
            f.write(json.dumps({"score": round(score.overall, 2), "sub_agents": split,
                                "scored_chars": len(text), "head": text[:60]}) + "\n")
        kwargs["mode"] = AgentMode.SUB_AGENTS if split else AgentMode.SINGLE
        if self._solve_question and task in self._questions:
            return self._agent.run(self._questions[task], *args, **kwargs)
        return self._agent.run(task, *args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._agent, name)


def _log_auto_route(agent, log_path) -> None:
    """Records v1.3.0 AUTO's own routing decision for each item. Observation only:
    the decision and what the agent does with it are unchanged."""
    route = agent.router.route

    def logged(task, *args, **kwargs):
        d = route(task, *args, **kwargs)
        c = getattr(d, "complexity_score", None)
        row = {"sub_agents": bool(d.use_sub_agents), "strategy": str(getattr(d, "strategy", "")),
               "num_sub_agents": getattr(d, "num_sub_agents", None),
               "score": round(c.overall, 2) if getattr(c, "overall", None) is not None else None,
               "scored_chars": len(str(task)), "head": str(task)[:60]}
        with _route_lock, open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        return d

    agent.router.route = logged


def make_factory(compress: str, tool_mode: str, route: str = "auto", size: str = "SMALL",
                 memory: str | None = None, paper_extras: bool = False,
                 tool_cap: int | None = None, tool_retries: int = 0, paper_scorer: bool = False,
                 questions: dict | None = None, solve_question: bool = False):
    """An ``agent_factory`` for ``LiveRun``: called once per sample.

    route: "auto" (v1.3.0 AUTO mode), "paper-q" or "paper-full" (_PaperRoute).
    memory: None keeps v1.3.0's memory defaults; "SMALL"/"MEDIUM" applies Table 28.
    paper_extras: MATH-500 also gets python_exec (Table 48), and sub-agents get
    half the parent's iterations (p.51).
    tool_cap: None leaves tool calls unlimited (only max_iterations bounds them);
    a number caps tool calls per item (_cap_tool_calls); tool_retries retries a
    failed call that many times (Table 50).
    paper_scorer, questions: _PaperRoute scores the question itself with Appendix D's
    C(q) (route "paper-q" only).
    """
    assert memory in (None, *MEMORY_T28), memory
    assert compress in ("sys", "query"), compress
    assert size in ("TINY", "SMALL", "MEDIUM", "LARGE"), size
    assert tool_mode in ("react", "native", "auto"), tool_mode
    assert route in ("auto", "paper-q", "paper-full"), route

    def factory(builder):
        from effgen.core.agent import Agent, AgentConfig, AgentMode
        from tests.benchmarks.agentloop.agent_binding import agent_config_kwargs

        model, tools = builder._ensure()  # same model and tools as the harness arm
        plan = builder.plan
        system_prompt = builder.benchmark.system_prompt(bool(tools))
        if paper_extras and plan.bench == "math500":
            from tests.benchmarks.agentloop import live
            from tests.benchmarks.agentloop.agent_binding import build_tools

            assert MATH_CALC_LINE in system_prompt, "MATH-500 prompt changed"
            tools = list(tools) + build_tools([live.TOOLS["python_exec"]])
            system_prompt = system_prompt.replace(MATH_CALC_LINE, MATH_CALC_LINE + MATH_CODE_LINE)
        if compress == "sys":
            system_prompt = _optimizer(size).optimize(system_prompt).optimized_prompt

        kwargs = agent_config_kwargs(
            AgentConfig,
            temperature=plan.temperature,
            top_p=plan.top_p,
            max_tokens=builder.max_tokens,
            seed=plan.seed,
        )
        kwargs["enable_memory"] = True  # the harness helper pins it to False
        if memory:
            base = AgentConfig.__dataclass_fields__["memory_config"].default_factory()
            kwargs["memory_config"] = {**base, **MEMORY_T28[memory]}
        config = AgentConfig(
            name="measured_agent",
            model=model,
            tools=tools,
            system_prompt=system_prompt,
            max_iterations=plan.max_steps,
            mode=AgentMode.AUTO,
            enable_sub_agents=True,
            tool_calling_mode=tool_mode,
            **kwargs,
        )
        agent = Agent(config=config)
        if paper_extras:
            _half_child_iterations(agent)
        if tool_cap is not None:
            _cap_tool_calls(agent, tool_cap, Path(plan.out_dir) / "tool_budget.ndjson", tool_retries)
        if route == "auto":
            _log_auto_route(agent, Path(plan.out_dir) / "routing.jsonl")
        else:
            scope = "question" if route == "paper-q" else "full"
            agent = _PaperRoute(agent, scope, Path(plan.out_dir) / "routing.jsonl",
                                paper_scorer=paper_scorer, questions=questions,
                                solve_question=solve_question)
        return _CompressQuery(agent, size) if compress == "query" else agent

    return factory
