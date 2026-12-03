"""Paper settings for MATH-500 and BB-Easy."""
from dataclasses import replace
from functools import partial
import threading
import time

from effgen.prompts.optimizer import ModelSize, OptimizationConfig, PromptOptimizer
from ..experiment_setup.benchmark import Benchmark
from .routing import run_paper

TIERS = {"1.5B": ModelSize.SMALL, "3B": ModelSize.MEDIUM}
LIMITS = {"math500": (10, 3), "bb_easy": (15, 2)}  # Table 50: calls, retries after failure


class ToolBudget:
    """One counter shared by the actual tools of every agent on one question."""
    def __init__(self, limit, retries):
        self.limit = limit
        self.retries = retries
        self.used = 0
        self.lock = threading.Lock()

    def call(self, function, **kwargs):
        for attempt in range(self.retries + 1):
            with self.lock:
                if self.used >= self.limit:
                    return f"Error: tool-call budget exhausted ({self.limit})"
                self.used += 1
            # ToolSpec.call is the author's error-to-text boundary.
            result = function(**kwargs)
            if not result.startswith(("Error:", "Error evaluating expression:")) or attempt == self.retries:
                return result
            time.sleep(2 ** attempt)


class Condition(Benchmark):
    arm = "paper"

    def __init__(self, benchmark, root, model_size):
        super().__init__(benchmark, root, model_size)
        tools = ("calculator", "python_exec") if benchmark == "math500" else self.bench.tools
        self.specs = self.get_tools(tools)
        optimizer = PromptOptimizer(OptimizationConfig.for_model_size(TIERS[model_size]))
        self.tier = optimizer.config.model_size.value
        self.system = optimizer.optimize(self.bench.system_prompt(with_tools=True)).optimized_prompt

    def describe(self, sample):
        return self.describe_input(sample, sample.question, LIMITS[self.bench.key][0])

    def run(self, sample, model):
        record = self.describe(sample)
        budget = ToolBudget(*LIMITS[self.bench.key])
        specs = [replace(spec, func=partial(budget.call, spec.call)) for spec in self.specs]
        parent = self.agent(model, specs)
        try:
            response, routing = run_paper(parent, record["router_input"])
            return self.result(sample, record, response, routing, routing["strategy"], budget.used)
        finally:
            parent.close()
