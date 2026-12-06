"""agentloop 하네스로 벤치마크 하나를 실행한다. 하네스 코드는 고치지 않고 함수를 바꿔 끼운다.

기본: 논문 생성 설정 (Table 49/50), 논문 도구 (Table 48), web_search 재시도 (T.3.5).
논문 기법 (기본 꺼짐):
  --prompt-opt system   시스템 프롬프트 최적화 (§3.1)
  --routing effgen      effGen 라우터 그대로
  --routing paper       논문 Algorithm 1/7, Appendix D-F, Y.3 (paper_routing.py)
실행 한도 (기본 꺼짐): --max-steps, --sub-max-iterations, --tool-retries, --max-tool-calls
records.jsonl이 있으면 이어서 실행한다. condition.json이 다르면 거부한다.

예: python run_harness.py --bench math500 --samples runs/samples/math500.jsonl --max-steps 10 --out runs/x
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import dataclasses
import importlib.util
import json
import os
import statistics
import sys
import threading
import time
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))

# 나머지 하네스 모듈은 AGENTLOOP_DATA_DIR를 정한 뒤 main()에서 import한다.
from tests.benchmarks.agentloop.harness.benchmarks.specs import BY_KEY  # noqa: E402

# 논문 Table 49/50
PAPER = dict(temperature=0.0, top_p=0.9, max_tokens=2048, max_steps=10,
             max_retries=3, timeout_s=300.0, context_length=32768)

# 논문 Table 48
PAPER_TOOLS = {"arc_c": ("web_search",), "math500": ("calculator", "python_exec")}

# 논문 T.3.5: 재시도 간격
TOOL_RETRY_DELAYS = (1.0, 2.0, 4.0)

# --routing paper 구현 판. condition.json에 남겨 예전 결과 폴더에 섞이지 않게 한다.
PAPER_IMPL = "alg1-alg7-appD-F-Y3/v1"

OVERRIDES = (
    ("temperature", float), ("top_p", float), ("max_tokens", int), ("max_steps", int),
    ("max_retries", int), ("timeout_s", float), ("context_length", int), ("seed", int),
)
PROMPT_OPT_SIZES = ("auto", "tiny", "small", "medium", "large")


# ================================================================ 도구 (Table 48, T.3.5)

def _failed(result) -> bool:
    return str(result).startswith("Error")


def with_retry(spec, cache, delays=TOOL_RETRY_DELAYS):
    """외부 도구에 재시도를 붙이고 성공한 결과만 캐시한다."""
    inner = spec.func

    def call(**kwargs):
        result = inner(**kwargs)
        for delay in delays:
            if not _failed(result):
                break
            time.sleep(delay)
            result = inner(**kwargs)
        return result

    if cache is None:
        return dataclasses.replace(spec, func=call)

    arg = spec.arg_names[0] if spec.arg_names else "query"

    def cached(**kwargs):
        query = str(kwargs.get(arg, ""))
        path = cache._path(spec.name, query)
        if path.exists():
            stored = json.loads(path.read_text())["result"]
            if not _failed(stored):
                with cache._lock:
                    cache.hits += 1
                return stored
        result = call(**kwargs)
        if not _failed(result):
            path.write_text(json.dumps({"query": query, "result": result}))
        with cache._lock:
            cache.misses += 1
        return result

    return dataclasses.replace(spec, func=cached)


def install_paper_tools(live) -> None:
    """PAPER_TOOLS로 도구를 바꾸고 (프롬프트의 도구 이름도) web_search에 재시도를 붙인다."""
    orig_load = live.load_benchmark

    def build_tool_specs(bench, cache):
        names = PAPER_TOOLS.get(bench) or live.find_spec(bench).tools
        specs = [live.TOOLS[name] for name in names if name in live.TOOLS]
        return [with_retry(s, cache) if s.name in live.CACHEABLE_TOOLS else s for s in specs]

    def load_benchmark(bench):
        b = orig_load(bench)
        if bench in PAPER_TOOLS:
            original = b.system_prompt
            tool_prompt = original(True)
            for old_name in live.find_spec(bench).tools:
                if old_name in PAPER_TOOLS[bench]:
                    continue
                for new_name in PAPER_TOOLS[bench]:
                    tool_prompt = tool_prompt.replace(old_name, new_name)
            b.system_prompt = lambda with_tools: tool_prompt if with_tools else original(False)
        return b

    live.build_tool_specs, live.load_benchmark = build_tool_specs, load_benchmark


def install_search_backend(live, backend: str) -> None:
    """web_search의 ddgs 검색 엔진을 고정한다 (예: "google,bing")."""
    from tests.benchmarks.agentloop.harness.tools import builtin

    def web_search(query: str) -> str:
        q = str(query).strip()
        if not q:
            return "Error: empty query"
        from ddgs import DDGS
        try:
            with DDGS() as ddgs:
                hits = list(ddgs.text(q, max_results=builtin.WEB_SEARCH_RESULTS, backend=backend))
        except Exception as exc:
            return f"Error: search failed ({exc})"
        if not hits:
            return "No results found."
        return "\n\n".join(f"[Result {i}] {h.get('title', '')}\n{(h.get('body') or '')[:500]}"
                           for i, h in enumerate(hits, 1))

    spec = live.TOOLS["web_search"]
    live.TOOLS["web_search"] = dataclasses.replace(spec, func=web_search)


# ================================================================ 프롬프트 최적화 (§3.1)

def install_prompt_optimizer(live, model: str, size: str) -> dict:
    """시스템 프롬프트만 PromptOptimizer로 변환한다. 변환 전후 기록을 돌려준다."""
    from effgen.prompts.optimizer import (
        ModelSize, OptimizationConfig, PromptOptimizer, create_optimizer_for_model,
    )

    if size == "auto":
        optimizer = create_optimizer_for_model(model)
    else:
        optimizer = PromptOptimizer(OptimizationConfig.for_model_size(ModelSize(size)))
    record = {"model_size": optimizer.config.model_size.value, "prompts": {}}
    orig_load = live.load_benchmark

    def load_benchmark(bench):
        b = orig_load(bench)
        inner = b.system_prompt

        def system_prompt(with_tools):
            key = f"{bench}:{'tools' if with_tools else 'raw'}"
            if key not in record["prompts"]:
                original = inner(with_tools)
                result = optimizer.optimize(original)
                record["prompts"][key] = {
                    "original": original, "optimized": result.optimized_prompt,
                    "original_tokens": result.original_tokens,
                    "optimized_tokens": result.optimized_tokens,
                    "techniques": result.techniques_applied,
                }
            return record["prompts"][key]["optimized"]

        b.system_prompt = system_prompt
        return b

    live.load_benchmark = load_benchmark
    return record


# ================================================================ 라우팅과 분해 (§3.2, §3.3)

def install_routing(rule: str, log_path: Path, task_to_id: dict[str, str]) -> None:
    """AgentMode.AUTO + effGen 라우터. 결정을 routing.jsonl에 남긴다. (paper는 paper_routing.py)"""
    from effgen.core.agent_config import AgentMode
    from effgen.core.router import SubAgentRouter
    from tests.benchmarks.agentloop import agent_binding

    orig_kwargs = agent_binding.agent_config_kwargs

    def agent_config_kwargs(config_cls, **kwargs):
        return {**orig_kwargs(config_cls, **kwargs), "mode": AgentMode.AUTO}

    agent_binding.agent_config_kwargs = agent_config_kwargs

    if rule == "paper":
        def should_use_sub_agents(self, complexity_score, task):
            return complexity_score.overall >= self.config["complexity_threshold"]

        SubAgentRouter._should_use_sub_agents = should_use_sub_agents

    orig_route = SubAgentRouter.route
    lock = threading.Lock()

    def route(self, task, context=None):
        decision = orig_route(self, task, context)
        score = decision.complexity_score
        row = {
            "sample_id": task_to_id.get(task),
            "rule": rule,
            "complexity": round(score.overall, 3) if score else None,
            "breakdown": score.breakdown if score else None,
            "use_sub_agents": decision.use_sub_agents,
            "strategy": decision.strategy.value,
            "num_sub_agents": decision.num_sub_agents,
            "subtasks": [st.description for st in decision.decomposition],
            "reasoning": decision.reasoning,
        }
        with lock, open(log_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
        return decision

    SubAgentRouter.route = route


def routing_summary(log_path: Path) -> str:
    """문항별 마지막 결정으로 single/multi 분포를 요약한다."""
    if not log_path.exists():
        return "no routing decisions recorded"
    last = {}
    for line in open(log_path, encoding="utf-8"):
        row = json.loads(line)
        # 문항(depth 0) 결정만
        if row["sample_id"] is not None and row.get("depth", 0) == 0:
            last[row["sample_id"]] = row
    if not last:
        return "no routing decisions recorded"
    rows = list(last.values())
    if not rows:
        return "no routing decisions recorded"
    multi = sum(r["use_sub_agents"] for r in rows)
    scores = [r["complexity"] for r in rows if r["complexity"] is not None]
    strategies = Counter(r["strategy"] for r in rows if r["use_sub_agents"])
    return (f"n={len(rows)} mean C={statistics.mean(scores):.2f}±{statistics.pstdev(scores):.2f} "
            f"single {100 * (len(rows) - multi) / len(rows):.0f}% / multi {100 * multi / len(rows):.0f}% "
            f"strategies={dict(strategies)}")


# ================================================================ 실행 한도

def install_sub_max_iterations(limit: int) -> None:
    """자식 max_iterations를 limit으로 고정한다 (effGen 기본: specialization별)."""
    from effgen.core.sub_agent_manager import SubAgentConfig

    orig = SubAgentConfig.get_default_config.__func__

    def get_default_config(cls, specialization):
        return dataclasses.replace(orig(cls, specialization), max_iterations=limit)

    SubAgentConfig.get_default_config = classmethod(get_default_config)


# ================================================================ 도구 호출 형식 (Appendix V.4, Table 71)

def install_tool_calling_mode(mode: str) -> None:
    """부모 에이전트의 tool_calling_mode를 정한다 (react: 논문 V.4)."""
    from tests.benchmarks.agentloop import agent_binding

    orig_kwargs = agent_binding.agent_config_kwargs

    def agent_config_kwargs(config_cls, **kwargs):
        return {**orig_kwargs(config_cls, **kwargs), "tool_calling_mode": mode}

    agent_binding.agent_config_kwargs = agent_config_kwargs


# ================================================================ 벤치마크 교체 (도구 이름, 채점)

def install_benchmark_patches(live, python_repl: bool, paper_scorer: bool) -> None:
    """프롬프트의 python_exec 이름을 바꾸고, 채점을 논문 방식(T.3.3, Y.4)으로 바꾼다."""
    import bb_easy_paper_scorer
    import math500_paper_scorer

    orig_load = live.load_benchmark

    def load_benchmark(bench):
        b = orig_load(bench)
        if python_repl and "python_exec" in live.find_spec(bench).tools:
            prompt = b.system_prompt
            b.system_prompt = lambda with_tools: prompt(with_tools).replace("python_exec", "python_repl")
        if paper_scorer and bench == "bb_easy":
            def score(sample, output):
                correct, predicted, _ = bb_easy_paper_scorer.score(sample.meta["task"], sample.answer, output)
                return correct, predicted
            b.score = score
        if paper_scorer and bench == "math500":
            def score(sample, output):
                correct, predicted, _ = math500_paper_scorer.score(sample.answer, output)
                return correct, predicted
            b.score = score
        return b

    live.load_benchmark = load_benchmark


# ================================================================ 문항별 도구 (호출 한도, 재시도)
# 문항마다 도구를 새로 만든다. 자식 에이전트는 부모 도구를 받으므로 한도를 함께 쓴다.

class ToolBudget:
    """한 문항의 도구 사용 횟수. limit None이면 세기만 한다."""

    def __init__(self, limit: int | None) -> None:
        self.limit = limit
        self.used = self.denied = self.retried = 0
        self._lock = threading.Lock()

    def take(self) -> bool:
        """실행 한 번을 차감한다. 한도가 다 찼으면 False."""
        with self._lock:
            if self.limit is not None and self.used >= self.limit:
                self.denied += 1
                return False
            self.used += 1
            return True

    def row(self, sample_id) -> dict:
        return {"sample_id": sample_id, "limit": self.limit, "executed": self.used,
                "denied": self.denied, "retried": self.retried}


def install_per_question_tools(live, limit: int | None, python_repl: bool, retries: int,
                               log_path: Path, task_to_id: dict[str, str],
                               effgen_calculator: bool = False) -> None:
    """문항마다 도구를 새로 만든다.

    limit: 문항당 실행 상한 (부모+자식). 넘으면 "답을 내라" 문구를 돌려준다.
    python_repl / effgen_calculator: effGen PythonREPL (I.3) / Calculator (I.2)로 바꾼다.
    retries: 실패 시 재시도 횟수 (Table 50). 시도마다 limit에서 차감한다.
    사용 횟수는 tool_budget.jsonl에 남긴다.
    """
    from effgen.tools.builtin.calculator import Calculator
    from effgen.tools.builtin.python_repl import PythonREPL
    from effgen.utils.async_bridge import run_coroutine_sync
    from tests.benchmarks.agentloop import agent_binding

    denied_text = (f"Error: tool call limit reached ({limit} tool calls per question). "
                   "No further tool calls will be executed. Give your final answer now.")

    def limited(spec, budget: ToolBudget):
        """하네스 도구에 한도와 재시도를 붙인다."""
        tries = 1 + (0 if spec.name in live.CACHEABLE_TOOLS else retries)

        def call(**kwargs):
            for attempt in range(tries):
                if not budget.take():
                    return denied_text
                result = spec.func(**kwargs)
                if not _failed(result) or attempt == tries - 1:
                    return result
                budget.retried += 1
                time.sleep(TOOL_RETRY_DELAYS[attempt])

        return dataclasses.replace(spec, func=call)

    class QuestionREPL(PythonREPL):
        """문항 전용 python_repl."""

        def __init__(self, budget: ToolBudget) -> None:
            super().__init__()
            self.budget = budget

        async def _execute(self, code, **kwargs):
            tries = 1 + retries
            for attempt in range(tries):
                if not self.budget.take():
                    return self._failure(denied_text)
                result = await super()._execute(code, **kwargs)
                if result.get("success", True) or attempt == tries - 1:
                    return result
                self.budget.retried += 1
                await asyncio.sleep(TOOL_RETRY_DELAYS[attempt])

    class QuestionCalculator(Calculator):
        """문항 전용 effGen calculator. 예외를 실패로 본다."""

        def __init__(self, budget: ToolBudget) -> None:
            super().__init__()
            self.budget = budget

        async def _execute(self, expression, **kwargs):
            tries = 1 + retries
            for attempt in range(tries):
                if not self.budget.take():
                    raise ValueError(denied_text)
                try:
                    return await super()._execute(expression, **kwargs)
                except ValueError:
                    if attempt == tries - 1:
                        raise
                self.budget.retried += 1
                await asyncio.sleep(TOOL_RETRY_DELAYS[attempt])

    def question_tools(specs, budget: ToolBudget):
        """문항의 도구 목록과 REPL."""
        use_repl = python_repl and any(s.name == "python_exec" for s in specs)
        if use_repl:
            specs = [s for s in specs if s.name != "python_exec"]
        use_calc = effgen_calculator and any(s.name == "calculator" for s in specs)
        if use_calc:
            specs = [s for s in specs if s.name != "calculator"]
        tools = agent_binding.build_tools([limited(s, budget) for s in specs])
        repl = QuestionREPL(budget) if use_repl else None
        calc = QuestionCalculator(budget) if use_calc else None
        return [t for t in [calc] if t] + tools + ([repl] if repl else []), repl

    orig_agent = live._AgentBuilder.agent
    lock = threading.Lock()

    def agent(builder):
        builder._ensure()
        budget = ToolBudget(limit)
        tools, repl = question_tools(builder._tool_specs, budget)
        question_builder = copy.copy(builder)
        question_builder._tools = tools
        built = orig_agent(question_builder)
        orig_run = built.run

        def run(task, *args, **kwargs):
            try:
                return orig_run(task, *args, **kwargs)
            finally:
                if repl is not None:
                    run_coroutine_sync(repl.cleanup())
                with lock, open(log_path, "a", encoding="utf-8") as handle:
                    handle.write(json.dumps(budget.row(task_to_id.get(task))) + "\n")

        built.run = run
        return built

    live._AgentBuilder.agent = agent


def tool_budget_summary(log_path: Path) -> str:
    """문항별 도구 사용을 요약한다."""
    if not log_path.exists():
        return "no tool budget rows recorded"
    last = {}
    for line in open(log_path, encoding="utf-8"):
        row = json.loads(line)
        last[row["sample_id"]] = row
    rows = list(last.values())
    capped = sum(1 for r in rows if r["denied"])
    return (f"n={len(rows)} limit={rows[0]['limit']} mean executed="
            f"{statistics.mean(r['executed'] for r in rows):.2f} "
            f"max executed={max(r['executed'] for r in rows)} "
            f"hit the limit: {capped} ({100 * capped / len(rows):.1f}%) "
            f"retried: {sum(r.get('retried', 0) for r in rows)}")


# ================================================================ 문제 파일, 조건, 채점

def build_from_loader(bench: str, target: Path) -> Path:
    """벤치마크 load() 결과를 문제 파일로 쓴다."""
    from tests.benchmarks.agentloop.harness.benchmarks import load_benchmark

    samples = load_benchmark(bench).load()
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "w", encoding="utf-8") as handle:
        for s in samples:
            handle.write(json.dumps({
                "sample_id": s.sample_id, "question": s.question, "answer": s.answer,
                "context": s.context, "meta": s.meta,
            }, ensure_ascii=False) + "\n")
    print(f"{len(samples)} samples from {bench} load() -> {target}")
    return target


def resolve_samples(args, default_samples_path) -> Path:
    """문제 파일 우선순위: --samples > <data dir>/samples/<bench>.jsonl > fixture."""
    if args.from_loader:
        target = args.samples or REPO / "runs" / "samples" / f"{args.bench}.jsonl"
        return build_from_loader(args.bench, target)
    if args.samples:
        return args.samples
    data_samples = Path(os.environ["AGENTLOOP_DATA_DIR"]) / "samples" / f"{args.bench}.jsonl"
    return data_samples if data_samples.exists() else default_samples_path(args.bench)


# 나중에 생긴 condition 항목의 기본값 (예전 결과 폴더용)
CONDITION_DEFAULTS = {
    "sub_max_iterations": None,
    "max_tool_calls": None,
    "python_tool": "exec",
    "calculator": "harness",
    "tool_retries": 0,
    "tool_calling_mode": "auto",
    "scorer": "harness",
    "paper_impl": None,
}


def check_condition(out_dir: Path, condition: dict) -> str | None:
    """이어서 실행할 폴더의 조건이 같은지 확인한다. 다르면 오류 문구."""
    path = out_dir / "condition.json"
    if not (out_dir / "records.jsonl").exists():
        return None
    before = json.loads(path.read_text()) if path.exists() else {"prompt_opt": "off", "routing": "off"}
    before = {**CONDITION_DEFAULTS, **before}
    if before != condition:
        return f"{out_dir} holds records run with {before}, not {condition}; give a new --out"
    return None


def paper_rescore(records: Path) -> dict[str, float] | None:
    """MATH-500 답안을 math500_paper_scorer.py로 다시 채점한다."""
    path = REPO / "math500_paper_scorer.py"
    if not path.exists():
        return None
    spec = importlib.util.spec_from_file_location("paper_scorer", path)
    scorer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scorer)
    rows = [json.loads(line) for line in open(records, encoding="utf-8") if line.strip()]
    if not rows:
        return None
    return {
        name: round(100 * sum(fn(r.get("output") or "", r["ground_truth"], {})
                              for r in rows) / len(rows), 2)
        for name, fn in scorer.SCORERS.items()
    }


# ================================================================ main

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bench", required=True, choices=sorted(BY_KEY))
    p.add_argument("--out", required=True, type=Path, help="출력 디렉터리 (기록이 있으면 이어서 실행)")
    p.add_argument("--model", default="Qwen2.5-3B-Instruct")
    p.add_argument("--base-url", default="http://127.0.0.1:8400/v1")
    p.add_argument("--concurrency", type=int, default=32)
    p.add_argument("--n", type=int, default=None, help="앞에서부터 N문제만")
    p.add_argument("--offset", type=int, default=0, help="앞의 N문제를 건너뜀")

    data = p.add_argument_group("데이터")
    data.add_argument("--samples", type=Path, default=None, help="문제 파일 (JSON Lines)")
    data.add_argument("--from-loader", action="store_true", help="벤치마크의 load()로 문제 파일을 먼저 만듦")
    data.add_argument("--data-dir", type=Path, default=None,
                      help="AGENTLOOP_DATA_DIR (기본: 저장소의 agentloop_data/)")
    data.add_argument("--tool-cache-dir", type=Path, default=None, help="web_search 결과 캐시 디렉터리")

    gen = p.add_argument_group("생성 설정 (기본: 논문 Table 49/50)")
    gen.add_argument("--harness-defaults", action="store_true", help="논문 값 대신 하네스 기본값")
    for name, kind in OVERRIDES:
        gen.add_argument(f"--{name.replace('_', '-')}", dest=name, type=kind, default=None)

    tech = p.add_argument_group("논문 기법")
    tech.add_argument("--harness-tools", action="store_true",
                      help="하네스 원래 도구, 재시도 없음 (Table 48 교체와 T.3.5 재시도를 끔)")
    tech.add_argument("--search-backend", default="auto",
                      help="web_search 검색 엔진 (ddgs backend, 예: google,bing). 기본 auto")
    tech.add_argument("--prompt-opt", choices=("off", "system"), default="off",
                      help="§3.1 프롬프트 최적화: system = 시스템 프롬프트를 PromptOptimizer로 변환")
    tech.add_argument("--prompt-opt-size", choices=PROMPT_OPT_SIZES, default="medium",
                      help="최적화 모델 크기 등급 (auto: 3B -> small; 논문 정의 3.1로는 medium)")
    tech.add_argument("--routing", choices=("off", "effgen", "paper"), default="off",
                      help="§3.2-3.3 라우팅과 분해: effgen = effGen 라우터 그대로, "
                           "paper = 논문 Algorithm 1/7, Appendix D-F, Y.3 (paper_routing.py)")
    tech.add_argument("--scorer", choices=("harness", "paper"), default="harness",
                      help="채점: harness(하네스 기본) 또는 paper(BB-Easy 논문 T.3.3 bb_easy_paper_scorer.py, "
                           "MATH-500 논문 Y.4 math500_paper_scorer.py)")
    tech.add_argument("--tool-calling-mode", choices=("auto", "native", "react", "hybrid"), default="auto",
                      help="effGen AgentConfig.tool_calling_mode (기본 auto: probe 결과에 따라 보통 hybrid)")
    tech.add_argument("--python-tool", choices=("exec", "repl"), default="exec",
                      help="Python 도구: exec = 하네스 python_exec (호출마다 새 프로세스), "
                           "repl = effGen python_repl (문항 안에서 세션 유지)")
    tech.add_argument("--calculator", choices=("harness", "effgen"), default="harness",
                      help="계산기: harness = 하네스 calculator, effgen = effGen Calculator (논문 I.2)")

    limits = p.add_argument_group("실행 한도")
    limits.add_argument("--sub-max-iterations", type=int, default=None,
                        help="자식 에이전트 max_iterations를 이 값으로 고정 (기본: effGen specialization별 값)")
    limits.add_argument("--tool-retries", type=int, default=0,
                        help="실패한 도구 호출 재시도 횟수 (논문 Table 50: MATH-500 3, BB-Easy 2). 기본 0")
    limits.add_argument("--max-tool-calls", type=int, default=None,
                        help="문항당 도구 실행 횟수 상한, 부모와 자식 합산 (기본: 한도 없음)")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    os.environ["AGENTLOOP_DATA_DIR"] = str(
        (args.data_dir or Path(os.environ.get("AGENTLOOP_DATA_DIR", REPO / "agentloop_data"))).resolve())

    from tests.benchmarks.agentloop import live
    from tests.benchmarks.agentloop.live import LiveRun, default_samples_path, load_samples, run_cell

    samples = resolve_samples(args, default_samples_path)
    if not samples.exists():
        sys.exit(f"no sample file for {args.bench!r} at {samples}; pass --samples or --from-loader")

    condition = {"prompt_opt": "off", "routing": args.routing,
                 "sub_max_iterations": args.sub_max_iterations, "max_tool_calls": args.max_tool_calls,
                 "python_tool": args.python_tool, "calculator": args.calculator,
                 "tool_retries": args.tool_retries,
                 "tool_calling_mode": args.tool_calling_mode, "scorer": args.scorer,
                 "paper_impl": PAPER_IMPL if args.routing == "paper" else None}
    use_repl = args.python_tool == "repl"

    # (1) 도구
    if args.search_backend != "auto":
        install_search_backend(live, args.search_backend)
    if not args.harness_tools:
        install_paper_tools(live)
    # (2) 벤치마크 패치: 프롬프트 최적화보다 먼저
    if use_repl or args.scorer == "paper":
        install_benchmark_patches(live, python_repl=use_repl, paper_scorer=args.scorer == "paper")
    # (3) 프롬프트 최적화
    prompt_opt = None
    if args.prompt_opt == "system":
        prompt_opt = install_prompt_optimizer(live, args.model, args.prompt_opt_size)
        condition["prompt_opt"] = f"system/{prompt_opt['model_size']}"

    error = check_condition(args.out, condition)
    if error:
        sys.exit(error)

    benchmark = live.load_benchmark(args.bench)
    tools = [t.name for t in live.build_tool_specs(args.bench, None)]
    if use_repl:
        tools = ["python_repl" if name == "python_exec" else name for name in tools]
    task_to_id = {benchmark.user_prompt(s, bool(tools)): s.sample_id
                  for s in load_samples(args.bench, samples, None, 0)}
    # (4) 에이전트
    if args.routing == "paper":
        if args.sub_max_iterations is not None:
            sys.exit("--routing paper fixes sub-agent max_iterations at parent x 0.5; drop --sub-max-iterations")
        import paper_routing
        paper_routing.install(live, args.out, task_to_id)
    elif args.routing != "off":
        install_routing(args.routing, args.out / "routing.jsonl", task_to_id)
    if args.sub_max_iterations is not None and args.routing != "paper":
        install_sub_max_iterations(args.sub_max_iterations)
    if args.tool_calling_mode != "auto":
        install_tool_calling_mode(args.tool_calling_mode)
    use_effgen_calc = args.calculator == "effgen"
    if args.max_tool_calls is not None or use_repl or args.tool_retries or use_effgen_calc:
        install_per_question_tools(live, args.max_tool_calls, use_repl, args.tool_retries,
                                   args.out / "tool_budget.jsonl", task_to_id, use_effgen_calc)

    settings = {} if args.harness_defaults else dict(PAPER)
    settings.update({name: getattr(args, name) for name, _ in OVERRIDES if getattr(args, name) is not None})

    retry = "" if args.harness_tools else f" (web_search retry after {TOOL_RETRY_DELAYS} s)"
    print(f"{BY_KEY[args.bench].label}: tools={tools}{retry} samples={samples}")
    print(f"system prompt: {benchmark.system_prompt(bool(tools))!r}")
    print(f"condition: {condition}")
    print(f"settings: {settings or 'harness defaults'}")
    print(f"limits: parent max_iterations={settings.get('max_steps', 'harness default')} "
          f"sub max_iterations={args.sub_max_iterations or ('parent x 0.5 (Algorithm 11)' if args.routing == 'paper' else 'effGen per specialization')} "
          f"max tool calls per question={args.max_tool_calls or 'unlimited'} "
          f"tool retries={args.tool_retries}")
    print(f"tool calling mode: {args.tool_calling_mode}  scorer: {args.scorer}")
    print(f"data dir: {os.environ['AGENTLOOP_DATA_DIR']}")
    print(f"search backend: {args.search_backend}")

    args.out.mkdir(parents=True, exist_ok=True)
    if "web_search" in tools:
        # 실행 구간별 검색 엔진 기록
        with open(args.out / "search_backend.log", "a", encoding="utf-8") as handle:
            handle.write(f"{time.strftime('%F %T')} backend={args.search_backend} "
                         f"records_before={sum(1 for _ in open(args.out / 'records.jsonl')) if (args.out / 'records.jsonl').exists() else 0}\n")
    (args.out / "condition.json").write_text(json.dumps(condition, indent=2))
    if prompt_opt is not None:
        (args.out / "prompt_opt.json").write_text(json.dumps(prompt_opt, indent=2, ensure_ascii=False))

    out = run_cell(LiveRun(
        bench=args.bench, model=args.model, base_url=args.base_url, out_dir=args.out,
        n=args.n, offset=args.offset, concurrency=args.concurrency,
        samples_path=samples, tool_cache_dir=args.tool_cache_dir, **settings,
    ))
    summary = out.summary
    print(f"harness accuracy: {summary.get('accuracy')}  "
          f"(n={summary.get('completed')}, state={summary.get('state')}) -> {out.directory}")
    if args.routing != "off":
        print("routing:", routing_summary(args.out / "routing.jsonl"))
    if (args.out / "tool_budget.jsonl").exists():
        print("tool budget:", tool_budget_summary(args.out / "tool_budget.jsonl"))
    if args.bench == "math500":
        rescored = paper_rescore(args.out / "records.jsonl")
        if rescored is not None:
            print("paper scorers on the same answers:", rescored)
    return 0


if __name__ == "__main__":
    sys.exit(main())
