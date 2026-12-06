"""--routing paper: 논문 (arXiv 2602.00887) 라우팅, 분해, sub-agent. Agent 인스턴스에만 붙인다.

complexity() Appendix D / PaperRouter Algorithm 7 / decompose() E.4 / run_multi() Algorithm 1, F / GEN Y.3
로그: routing.jsonl, subagents.jsonl, model_calls.jsonl
"""

from __future__ import annotations

import concurrent.futures
import contextvars
import dataclasses
import json
import re
import threading
import types
from pathlib import Path

# ---------------------------------------------------------------- 설정

TAU = 7.0                # Algorithm 7
TAU_H = 9.0              # Algorithm 7
MAX_DEPTH = 3            # Table 23
MAX_PARALLEL = 5         # Table 23
SUB_ITER_FRACTION = 0.5  # Table 23, Algorithm 11
MAX_SUBTASKS = 5         # E.4.1, E.4.2

# Y.3 Table 71, Table 73
GEN = dict(temperature=0.0, max_tokens=2048, top_p=0.9, top_k=50, repetition_penalty=1.0, seed=42)

# ---------------------------------------------------------------- 1. 복잡도 (Appendix D)

WEIGHTS = {"task_length": 0.15, "num_requirements": 0.25, "domain_breadth": 0.20,
           "tool_requirements": 0.20, "reasoning_depth": 0.20}  # Eq. 12

DOMAINS = {  # Table 14, 부분 문자열 매칭
    "technical": "code programming software algorithm debug implement script api function class module",
    "research": "study research investigate analyze survey review literature paper publication scholarly",
    "business": "market sales revenue business strategy roi profit customer competitor stakeholder",
    "creative": "design create write compose generate draft brainstorm ideate creative artistic",
    "data": "data statistics analytics metrics dataset visualization analysis chart graph",
    "scientific": "experiment hypothesis theory scientific methodology findings result observation empirical",
    "legal": "legal law regulation compliance contract policy terms agreement clause statute",
    "financial": "financial accounting budget investment forecast valuation asset liability equity capital",
}
DOMAINS = {k: v.split() for k, v in DOMAINS.items()}

TOOLS = {  # Table 15, 단어 단위 매칭 (Eq. 17: p in tokenize(q))
    "web": ["search", "find online", "look up", "google", "web", "browse", "internet", "online",
            "retrieve information"],
    "code": ["run code", "execute", "test", "python", "script", "compile", "program", "coding", "implementation"],
    "calc": ["calculate", "compute", "math", "equation", "formula", "arithmetic", "sum", "multiply", "divide",
             "numerical"],
    "file": ["file", "document", "read", "write", "save", "load", "open", "csv", "json", "text file",
             "spreadsheet"],
    "api": ["api", "request", "fetch data", "endpoint", "rest", "http", "get", "post", "service", "web service"],
    "db": ["database", "sql", "query", "table", "records", "select", "insert", "update", "storage", "postgres",
           "mysql"],
    "image": ["image", "picture", "photo", "visualization", "chart", "graph", "plot", "diagram", "figure", "visual"],
    "video": ["video", "movie", "stream", "multimedia", "audio", "recording", "playback", "media file", "mp4"],
}

REASONING = [  # Table 16, 높은 단계 우선 (Algorithm 8, 단어 단위 매칭)
    ("very_complex", 9.0, ["synthesize", "design", "create strategy", "optimize", "architect", "comprehensive",
                           "formulate", "construct", "devise"]),
    ("complex", 7.0, ["analyze", "evaluate", "compare", "assess", "critique", "differentiate", "examine",
                      "investigate", "distinguish"]),
    ("moderate", 5.0, ["explain", "describe", "how", "summarize", "outline", "interpret", "clarify", "discuss",
                       "express"]),
    ("simple", 3.0, ["list", "what is", "define", "show", "display", "name", "identify", "state", "recall",
                     "recognize"]),
]


def _word(text: str, phrase: str) -> bool:
    """phrase 가 단어 경계에서 나오는가 (여러 단어 구문 포함)."""
    return re.search(r"(?<![a-z0-9])" + re.escape(phrase) + r"(?![a-z0-9])", text) is not None


def complexity(q: str) -> dict:
    """C(q) 와 factor 별 점수."""
    lower = q.lower()
    words = len(q.split())
    f_len = 2.0 if words < 20 else 4.0 if words < 50 else 6.0 if words < 100 else 8.0 if words < 200 else 10.0

    counts = {"?": q.count("?"), "and": lower.count(" and "),            # Eq. 14
              "numbered": len(re.findall(r"\d+[\.)]\s", q)),
              "bullets": len(re.findall(r"[-*]\s", q)), ";": q.count(";")}
    n_req = max(1, sum(counts.values()))
    f_req = min(10.0, 2.0 * n_req)                                       # Eq. 15

    domains = [k for k, kws in DOMAINS.items() if any(w in lower for w in kws)]
    tools = [k for k, ps in TOOLS.items() if any(_word(lower, p) for p in ps)]
    f_dom = min(10.0, 2.5 * len(domains))                                # Eq. 16
    f_tool = min(10.0, 2.5 * len(tools))                                 # Eq. 17

    level, f_reas = "default", 5.0                                       # Eq. 18
    for name, score, indicators in REASONING:
        if any(_word(lower, w) for w in indicators):
            level, f_reas = name, score
            break

    factors = {"task_length": f_len, "num_requirements": f_req, "domain_breadth": f_dom,
               "tool_requirements": f_tool, "reasoning_depth": f_reas}
    return {"C": sum(WEIGHTS[k] * v for k, v in factors.items()), "factors": factors,
            "evidence": {"word_count": words, "requirement_counts": counts, "n_req": n_req,
                         "domains": domains, "tools": tools, "reasoning_level": level}}


# ---------------------------------------------------------------- 2. 분해 (Appendix E.4, 원문 그대로)

PROMPTS = {
    "parallel": """You are a task decomposition expert. Break down this complex task into independent subtasks that can be executed in parallel.
Task: {task}
Requirements:
1. Identify 2-5 independent subtasks
2. Each subtask should be self-contained
3. Subtasks should not depend on each other
4. Cover all aspects of the original task
5. Be specific about what each subtask should accomplish
Format your response as JSON: { "subtasks": [ { "id": "st_1", "description": "Detailed description of what to do", "expected_output": "What this subtask should produce", "estimated_complexity": 5.0, "required_specialization": "research|coding|analysis|synthesis|data|creative|general", "priority": "high|medium|low" } ], "reasoning": "Brief explanation of decomposition strategy" }
Respond with ONLY the JSON, no additional text.""",
    "sequential": """You are a task decomposition expert. Break down this complex task into dependent subtasks that must be executed in sequence.
Task: {task}
Requirements:
1. Identify 2-5 subtasks in logical order
2. Each subtask builds on previous results
3. Show dependencies clearly using the depends_on field
4. Cover all aspects of the original task
5. Be specific about inputs and outputs
Format your response as JSON: { "subtasks": [ { "id": "st_1", "description": "Detailed description", "depends_on": [], "expected_output": "What this produces", "estimated_complexity": 5.0, "required_specialization": "research|coding|analysis|synthesis|data|creative|general", "priority": "high|medium|low" } ], "reasoning": "Brief explanation of decomposition strategy" }
Respond with ONLY the JSON, no additional text.""",
    "hierarchical": """You are a task decomposition expert creating a hierarchical task structure. This task is very complex and requires coordination between a manager and specialized workers.
Task: {task}
Requirements:
1. Create a hierarchical structure with manager and worker subtasks
2. The manager subtask coordinates overall execution
3. Worker subtasks handle specific aspects
4. Define clear communication points between levels
5. Aim to cover all major aspects of the original task
Format your response as JSON: { "manager_task": { "description": "Coordination and synthesis task", "responsibilities": ["coordinate", "synthesize", "quality_check"] }, "worker_subtasks": [ { "id": "wk_1", "description": "Detailed worker task", "reports_to": "manager", "expected_output": "What this worker produces", "estimated_complexity": 5.0, "required_specialization": "research|coding|analysis|synthesis|data|creative|general" } ], "reasoning": "Explanation of hierarchical structure" }
Respond with ONLY the JSON, no additional text.""",
    "hybrid": """You are a task decomposition expert. Break down this complex task into a hybrid structure with both parallel and sequential subtasks.
Task: {task}
Requirements:
1. Identify subtasks that can run in parallel
2. Identify subtasks that depend on others
3. Optimize for both speed and correctness
4. Cover all aspects of the original task
5. Use depends_on to specify dependencies
Format your response as JSON: { "subtasks": [ { "id": "st_1", "description": "Detailed description of what to do", "depends_on": ["st_0"], "expected_output": "What this subtask should produce", "estimated_complexity": 5.0, "required_specialization": "research|coding|analysis|synthesis|data|creative|general", "priority": "high|medium|low" } ], "parallel_groups": [["st_1", "st_2"], ["st_4", "st_5"]], "reasoning": "Brief explanation of decomposition strategy" }
Respond with ONLY the JSON, no additional text.""",
}
SPECS = {"research", "coding", "analysis", "synthesis", "data", "creative", "general"}


def decompose(agent, strategy: str, task: str) -> dict:
    """부모 모델로 분해한다."""
    prompt = PROMPTS[strategy].replace("{task}", task)
    raw = str(agent._generate(prompt).get("text", "") or "")
    data = json.loads(raw[raw.find("{"): raw.rfind("}") + 1])
    items = data.get("worker_subtasks" if strategy == "hierarchical" else "subtasks") or []
    if strategy != "hierarchical":
        items = items[:MAX_SUBTASKS]
    if not items:
        raise ValueError("no subtasks in decomposition")
    subtasks = []
    for i, s in enumerate(items):
        spec = str(s.get("required_specialization", "")).strip().lower()
        subtasks.append({"id": str(s.get("id") or f"st_{i + 1}"), "description": str(s["description"]),
                         "expected_output": str(s.get("expected_output", "")),
                         "depends_on": [str(d) for d in s.get("depends_on") or []],
                         "specialization": spec if spec in SPECS else "general"})
    ids = [s["id"] for s in subtasks]
    for s in subtasks:  # 없는 id와 자기 자신은 뺀다
        s["depends_on"] = [d for d in s["depends_on"] if d in ids and d != s["id"]]
    return {"subtasks": subtasks, "manager": data.get("manager_task"), "reasoning": data.get("reasoning", ""),
            "prompt": prompt, "raw": raw}


def levels(subtasks: list[dict]) -> list[list[dict]]:
    """위상 정렬 단계. 같은 단계의 작업은 서로 독립."""
    out, done, left = [], set(), list(subtasks)
    while left:
        ready = [s for s in left if all(d in done for d in s["depends_on"])]
        if not ready:            # 순환
            ready = left
        out.append(ready)
        done.update(s["id"] for s in ready)
        left = [s for s in left if s not in ready]
    return out


def strategy_from_deps(subtasks: list[dict]) -> str:
    """Algorithm 7: 의존 없음 parallel, 선형 사슬 sequential, 그 외 hybrid."""
    edges = sum(len(s["depends_on"]) for s in subtasks)
    if edges == 0:
        return "parallel"
    if all(len(lv) == 1 for lv in levels(subtasks)) and edges == len(subtasks) - 1:
        return "sequential"
    return "hybrid"


# ---------------------------------------------------------------- 로그

class Log:
    def __init__(self, out_dir: Path, task_to_id: dict) -> None:
        self.out_dir, self.task_to_id = out_dir, task_to_id
        self._lock = threading.Lock()

    def write(self, name: str, row: dict) -> None:
        with self._lock, open(self.out_dir / name, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")


# ---------------------------------------------------------------- 2. 라우터 (Algorithm 7)

class PaperRouter:
    """Algorithm 7 라우터."""

    def __init__(self, agent, depth: int, sample_id, log: Log, route_text: str | None = None) -> None:
        self.agent, self.depth, self.sample_id, self.log = agent, depth, sample_id, log
        self.route_text = route_text   # 자식은 하위 작업 설명으로 라우팅

    def route(self, task: str, context=None):
        from effgen.core.router import RoutingDecision, RoutingStrategy

        if self.depth == 0:
            self.sample_id = self.log.task_to_id.get(task)
        q = self.route_text or task
        cx = complexity(q)
        row = {"sample_id": self.sample_id, "depth": self.depth, "input": q,
               "complexity": round(cx["C"], 3), "factors": cx["factors"], "evidence": cx["evidence"]}

        strategy, decomposition, probe = "single", None, None
        try:
            if cx["C"] < TAU:
                pass
            elif cx["C"] >= TAU_H:
                strategy = "hierarchical"
                decomposition = decompose(self.agent, "hierarchical", q)
            else:
                # hybrid 프롬프트로 의존성을 파악하고, 정해진 전략의 프롬프트로 분해한다.
                probe = decompose(self.agent, "hybrid", q)
                strategy = strategy_from_deps(probe["subtasks"])
                decomposition = probe if strategy == "hybrid" else decompose(self.agent, strategy, q)
                if strategy == "parallel":
                    for s in decomposition["subtasks"]:
                        s["depends_on"] = []
                if strategy == "sequential" and not any(s["depends_on"] for s in decomposition["subtasks"]):
                    for prev, s in zip(decomposition["subtasks"], decomposition["subtasks"][1:]):
                        s["depends_on"] = [prev["id"]]
        except Exception as exc:   # 분해 실패 -> single
            row["decomposition_error"] = f"{type(exc).__name__}: {exc}"
            row["intended_strategy"] = strategy
            strategy, decomposition = "single", None

        row["strategy"] = strategy
        if probe is not None:
            row["dependency_probe"] = {k: probe[k] for k in ("prompt", "raw", "subtasks")}
        if decomposition is not None:
            row["decomposition"] = decomposition
        self.log.write("routing.jsonl", {**row, "use_sub_agents": strategy != "single",
                                         "rule": "paper"})

        enum = {"single": RoutingStrategy.SINGLE_AGENT, "parallel": RoutingStrategy.PARALLEL_SUB_AGENTS,
                "sequential": RoutingStrategy.SEQUENTIAL_SUB_AGENTS, "hybrid": RoutingStrategy.HYBRID,
                "hierarchical": RoutingStrategy.HIERARCHICAL}[strategy]
        return RoutingDecision(use_sub_agents=strategy != "single", strategy=enum,
                               num_sub_agents=len(decomposition["subtasks"]) if decomposition else 0,
                               reasoning=f"C(q)={cx['C']:.2f} -> {strategy}",
                               metadata={"paper": decomposition})


# ---------------------------------------------------------------- 3. sub-agent 실행 (Algorithm 1, Appendix F)

def make_child(parent, subtask: dict, system_prompt: str):
    """Algorithm 11: 부모 모델과 도구 상속, 깊이 +1, max_iterations x 0.5."""
    from effgen.core.agent import Agent
    from effgen.core.agent_config import AgentMode

    depth = parent._paper_depth + 1
    can_spawn = depth < MAX_DEPTH
    cfg = dataclasses.replace(
        parent.config, name=f"sub_agent_{subtask['id']}", model=parent.model,
        tools=list(parent.tools.values()), system_prompt=system_prompt,
        max_iterations=max(1, int(parent.config.max_iterations * SUB_ITER_FRACTION)),
        enable_sub_agents=can_spawn, mode=AgentMode.AUTO if can_spawn else AgentMode.SINGLE,
        require_model=False)
    child = Agent(config=cfg)
    attach(child, depth, parent.router.sample_id, parent._paper_log, route_text=subtask["description"])
    return child


def specialized_prompt(parent, spec: str) -> str:
    """specialization 프롬프트 + 부모 system prompt."""
    from effgen.core.sub_agent_manager import SubAgentConfig

    base = SubAgentConfig.get_default_config(spec).system_prompt
    if parent.config.system_prompt:
        base += ("\n\nAdditionally, follow this instruction from the coordinating agent: "
                 f"\"{parent.config.system_prompt}\"")
    return base


def run_sub(parent, subtask: dict, done: dict, *, system_prompt: str | None = None,
            extra: str | None = None) -> dict:
    """하위 작업 하나를 실행한다. 선행 작업 결과를 입력에 붙인다."""
    prior = [done[d] for d in subtask["depends_on"] if d in done]
    text = subtask["description"]
    if extra:
        text = extra + "\n\n" + text
    if prior:
        text += "\n\nResults from previous subtasks:\n" + "\n\n".join(
            f"[{p['id']}] {p['description']}\n{p['output']}" for p in prior)
    system_prompt = system_prompt or specialized_prompt(parent, subtask["specialization"])
    child = make_child(parent, subtask, system_prompt)
    try:
        response = child.run(text)
        output, ok = str(response.output or ""), bool(response.success)
        stop, calls = response.stop_reason, response.tool_calls
    except Exception as exc:
        output, ok, stop, calls = "", False, f"{type(exc).__name__}: {exc}", 0
    finally:
        child.close()
    result = {**subtask, "output": output, "success": ok}
    parent._paper_log.write("subagents.jsonl", {
        "sample_id": parent.router.sample_id, "depth": parent._paper_depth + 1, "subtask_id": subtask["id"],
        "specialization": subtask["specialization"], "max_iterations": child.config.max_iterations,
        "context_from": [p["id"] for p in prior], "system_prompt": system_prompt, "input": text,
        "output": output, "success": ok, "stop_reason": stop,
        "tool_calls": calls if isinstance(calls, int) else len(calls or [])})
    return result


def run_level(parent, level: list[dict], done: dict) -> None:
    """독립 작업들을 병렬 실행한다."""
    with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_PARALLEL) as pool:
        futures = [pool.submit(contextvars.copy_context().run, run_sub, parent, s, done) for s in level]
        for f in futures:
            r = f.result()
            done[r["id"]] = r


SYNTHESIS_PROMPT = """Synthesize the following results into a comprehensive answer for: {task}

Results from sub-agents:
{results}

Provide a well-structured, comprehensive response that integrates all findings."""


def synthesize(parent, task: str, results: list[dict]) -> str:
    """Algorithm 1 Synthesize. 프롬프트는 effGen synthesize()와 같다."""
    text = "\n".join(f"{i + 1}. {r['output']}" for i, r in enumerate(results))
    return str(parent._generate(SYNTHESIS_PROMPT.format(task=task, results=text)).get("text", "") or "").strip()


def run_multi(self, task: str, routing_decision, context, **kwargs):
    """Algorithm 1 5-24행. self는 부모 Agent."""
    from effgen.core.agent import AgentMode, AgentResponse

    plan = routing_decision.metadata["paper"]
    subtasks, strategy = plan["subtasks"], routing_decision.strategy.value
    done: dict[str, dict] = {}

    if strategy == "parallel_sub_agents":            # 병렬 -> 합성
        run_level(self, subtasks, done)
        output = synthesize(self, task, [done[s["id"]] for s in subtasks])
    elif strategy == "sequential_sub_agents":        # 순서대로, 마지막이 답
        order = [s for lv in levels(subtasks) for s in lv]
        for s in order:
            done[s["id"]] = run_sub(self, s, done)
        output = done[order[-1]["id"]]["output"]
    elif strategy == "hybrid":                       # 단계별 -> 합성
        for lv in levels(subtasks):
            run_level(self, lv, done)
        output = synthesize(self, task, [done[s["id"]] for s in subtasks])
    else:                                            # hierarchical: workers -> manager
        for lv in levels(subtasks):
            run_level(self, lv, done)
        m = plan.get("manager") or {}
        manager = {"id": "manager", "description": m.get("description") or "Coordination and synthesis task",
                   "expected_output": "", "depends_on": [s["id"] for s in subtasks], "specialization": "synthesis"}
        manager_prompt = (
            "You are the manager of a team of worker agents. Responsibilities: "
            f"{', '.join(m.get('responsibilities') or ['coordinate', 'synthesize', 'quality_check'])}. "
            "Check the worker results, combine them into one answer to the original task, and give the final answer."
            + (f"\n\nAdditionally, follow this instruction from the coordinating agent: \"{self.config.system_prompt}\""
               if self.config.system_prompt else ""))
        output = run_sub(self, manager, done, system_prompt=manager_prompt,
                         extra=f"Original task:\n{task}")["output"]

    return AgentResponse(output=output, success=bool(output.strip()), mode=AgentMode.SUB_AGENTS,
                         iterations=len(done), routing_decision=routing_decision,
                         stop_reason="final_answer" if output.strip() else "sub_agent_failed",
                         metadata={"paper_strategy": strategy})


# ---------------------------------------------------------------- 4. 생성 설정 (Y.3) + 5. 모델 호출 로그

_CALLER = contextvars.ContextVar("paper_caller", default=None)


def attach(agent, depth: int, sample_id, log: Log, route_text: str | None = None) -> None:
    """라우터, 실행기, 모델 호출 로그를 붙인다."""
    agent.router = PaperRouter(agent, depth, sample_id, log, route_text)
    agent._paper_depth, agent._paper_log = depth, log
    agent._run_with_sub_agents = types.MethodType(run_multi, agent)
    generate = agent._generate

    def logged_generate(prompt, **kwargs):
        slot = {"requests": []}
        token = _CALLER.set(slot)
        try:
            result = generate(prompt, **kwargs)
        finally:
            _CALLER.reset(token)
        log.write("model_calls.jsonl", {"sample_id": agent.router.sample_id, "agent": agent.name, "depth": depth,
                                        "requests": slot["requests"], "output": result.get("text")})
        return result

    agent._generate = logged_generate
    force_generation_config(agent.model)


def force_generation_config(model) -> None:
    """모든 요청에 GEN을 강제하고 요청을 기록한다 (effGen 재시도 temperature 상승도 덮어씀)."""
    if getattr(model, "_paper_gen", False):
        return
    build = model._build_request_params

    def build_request(messages, config, stream=False):
        params = build(messages, config, stream=stream)
        params.update(temperature=GEN["temperature"], top_p=GEN["top_p"], seed=GEN["seed"],
                      max_completion_tokens=GEN["max_tokens"])
        params.setdefault("extra_body", {}).update(top_k=GEN["top_k"],
                                                   repetition_penalty=GEN["repetition_penalty"])
        slot = _CALLER.get()
        if slot is not None:
            slot["requests"].append({k: v for k, v in params.items() if k != "stream"})
        return params

    model._build_request_params = build_request
    model._paper_gen = True


# ---------------------------------------------------------------- 하네스 설치

def install(live, out_dir: Path, task_to_id: dict) -> None:
    """부모 에이전트를 AUTO + GEN으로 만들고 문항마다 attach한다."""
    from effgen.core.agent_config import AgentMode
    from tests.benchmarks.agentloop import agent_binding

    orig_kwargs = agent_binding.agent_config_kwargs

    def agent_config_kwargs(config_cls, **kwargs):
        return {**orig_kwargs(config_cls, **kwargs), **GEN, "mode": AgentMode.AUTO,
                "max_sub_agent_depth": MAX_DEPTH}

    agent_binding.agent_config_kwargs = agent_config_kwargs
    log = Log(out_dir, task_to_id)
    orig_agent = live._AgentBuilder.agent

    def agent(builder):
        built = orig_agent(builder)
        attach(built, 0, None, log)
        return built

    live._AgentBuilder.agent = agent
