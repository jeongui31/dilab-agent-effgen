"""Use effGen's model-name optimizer, benchmark input and native AUTO router."""
from effgen.core.agent import AgentMode
from effgen.core.router import RoutingStrategy
from effgen.prompts.optimizer import create_optimizer_for_model
from ..experiment_setup.benchmark import Benchmark


class Condition(Benchmark):
    arm = "code"

    def __init__(self, benchmark, root, model_size):
        super().__init__(benchmark, root, model_size)
        self.specs = self.get_tools(self.bench.tools)
        optimizer = create_optimizer_for_model(self.model_name)
        self.tier = optimizer.config.model_size.value
        self.system = optimizer.optimize(self.bench.system_prompt(with_tools=True)).optimized_prompt

    def describe(self, sample):
        question = self.bench.user_prompt(sample, with_tools=True)
        return self.describe_input(sample, question, limit=None)

    def run(self, sample, model):
        record = self.describe(sample)
        parent = self.agent(model, self.specs)
        try:
            response = parent.run(record["router_input"], mode=AgentMode.AUTO)
            history = parent.router.get_decision_history(limit=1)
            routing = history[-1]["decision"] if history else {}
            executed = routing.get("strategy")
            if executed == RoutingStrategy.HIERARCHICAL.value and response.mode == AgentMode.SUB_AGENTS:
                executed = RoutingStrategy.SEQUENTIAL_SUB_AGENTS.value
            if response.mode == AgentMode.SINGLE:
                executed = RoutingStrategy.SINGLE_AGENT.value
            return self.result(sample, record, response, routing, executed, response.tool_call_count)
        finally:
            parent.close()
