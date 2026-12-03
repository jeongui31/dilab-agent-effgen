"""Shared benchmark data, author bindings, agent settings and scoring."""
from itertools import islice
from pathlib import Path
import importlib
import importlib.util
import json
import sys

from effgen.core.agent import Agent, AgentConfig, AgentMode
from .source import REVISION

PARENT_ITERATIONS = 10
MODELS = {"1.5B": "Qwen/Qwen2.5-1.5B-Instruct", "3B": "Qwen/Qwen2.5-3B-Instruct"}
BENCHMARKS = ("math500", "bb_easy")


def load_harness(root):
    root = Path(root).resolve()
    name = "_effgen_local_bench_harness"
    if name in sys.modules:
        if Path(sys.modules[name].__file__).resolve() != root / "__init__.py":
            raise ValueError("Cannot load two different effGen harness roots in one process")
        return name
    spec = importlib.util.spec_from_file_location(name, root / "__init__.py",
                                                submodule_search_locations=[str(root)])
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load effGen harness at {root}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return name


def cases(data_dir, benchmark, offset=0, limit=None):
    with (Path(data_dir) / (benchmark + ".jsonl")).open(encoding="utf-8") as stream:
        for line in islice(stream, offset, None if limit is None else offset + limit):
            yield json.loads(line)


class Benchmark:
    def __init__(self, benchmark, root, model_size):
        if benchmark not in BENCHMARKS or model_size not in MODELS:
            raise ValueError(f"Unsupported benchmark/model: {benchmark}/{model_size}")
        self.model_name = MODELS[model_size]
        package = load_harness(root / "tests/benchmarks/agentloop")
        self.bench = importlib.import_module(package + ".harness.benchmarks").load_benchmark(benchmark)
        self.sample_type = importlib.import_module(package + ".harness.types").Sample
        self.binding = importlib.import_module(package + ".agent_binding")
        self.get_tools = importlib.import_module(package + ".harness.tools").get_tools

    def sample(self, case):
        if self.bench.key == "bb_easy":
            return self.sample_type(**case["sample"])
        return self.sample_type(sample_id=case["id"], question=case["task"], answer=case["expected"])

    def describe_input(self, sample, question, limit):
        return {"arm": self.arm, "benchmark": self.bench.key, "id": sample.sample_id,
                "effgen_revision": REVISION, "model": self.model_name, "optimizer": self.tier,
                "system_prompt": self.system, "router_input": question,
                "tools": [spec.name for spec in self.specs], "parent_iterations": PARENT_ITERATIONS,
                "tool_limit": limit}

    def agent(self, model, specs):
        config = AgentConfig(
            name=self.arm + "-" + self.bench.key, model=model, tools=self.binding.build_tools(specs),
            system_prompt=self.system, mode=AgentMode.AUTO, max_iterations=PARENT_ITERATIONS,
            **self.binding.agent_config_kwargs(AgentConfig, temperature=0.0, top_p=0.9,
                                               max_tokens=2048, seed=42),
        )
        return Agent(config)

    def result(self, sample, record, response, routing, executed, calls):
        output = self.binding.answer_text(response)
        correct, prediction = self.bench.score(sample, output)
        return {**record, "routing": routing, "execution_strategy": executed,
                "success": response.success, "output": output, "correct": bool(correct),
                "prediction": prediction, "tool_calls": calls}
