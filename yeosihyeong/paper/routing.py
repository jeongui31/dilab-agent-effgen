"""Paper complexity scoring, split decisions and subtask execution."""
import asyncio
from contextlib import ExitStack
from dataclasses import replace
import re

from effgen.core.agent import Agent, AgentMode, _AgentDecompositionClient
from effgen.core.agent_response import AgentResponse
from effgen.core.complexity_analyzer import ComplexityAnalyzer, ComplexityScore, _mentions
from effgen.core.orchestrator import MultiAgentOrchestrator, OrchestrationPattern
from effgen.core.router import RoutingStrategy, SubAgentRouter
from effgen.core.sub_agent_manager import SubAgentConfig
from ..experiment_setup.benchmark import PARENT_ITERATIONS

PAPER_ROUTING = {
    "complexity_threshold": 7.0, "hierarchical_threshold": 9.0, "max_sub_agents": 5,
    "weights": {"task_length": .15, "num_requirements": .25, "domain_breadth": .2,
                "tool_requirements": .2, "reasoning_depth": .2},
}


def install_child_iteration_policy(manager, parent_iterations):
    """Appendix F Algorithm 11: each child gets half the parent iteration limit."""
    from types import MethodType
    original = manager.spawn_sub_agent
    def spawn(self, subtask, specialization=None):
        info = original(subtask, specialization)
        info["config"].max_iterations = max(1, parent_iterations // 2)
        return info
    manager.spawn_sub_agent = MethodType(spawn, manager)


class PaperAnalyzer(ComplexityAnalyzer):
    # Appendix D Tables 14-16. Deliberately retain substring matching from
    # the paper instead of the modern library's bilingual/whole-word rules.
    DOMAINS = {
        "technical": "code programming software algorithm debug implement script api function class module".split(),
        "research": "study research investigate analyze survey review literature paper publication scholarly".split(),
        "business": "market sales revenue business strategy roi profit customer competitor stakeholder".split(),
        "creative": "design create write compose generate draft brainstorm ideate creative artistic".split(),
        "data": "data statistics analytics metrics dataset visualization analysis chart graph".split(),
        "scientific": "experiment hypothesis theory scientific methodology findings result observation empirical".split(),
        "legal": "legal law regulation compliance contract policy terms agreement clause statute".split(),
        "financial": "financial accounting budget investment forecast valuation asset liability equity capital".split(),
    }
    TOOL_INDICATORS = {
        "web": ["search", "find online", "look up", "google", "web", "browse", "internet", "online", "retrieve information"],
        "code": ["run code", "execute", "test", "python", "script", "compile", "program", "coding", "implementation"],
        "calc": "calculate compute math equation formula arithmetic sum multiply divide numerical".split(),
        "file": ["file", "document", "read", "write", "save", "load", "open", "csv", "json", "text file", "spreadsheet"],
        "api": ["api", "request", "fetch data", "endpoint", "rest", "http", "get", "post", "service", "web service"],
        "db": "database sql query table records select insert update storage postgres mysql".split(),
        "image": "image picture photo visualization chart graph plot diagram figure visual".split(),
        "video": ["video", "movie", "stream", "multimedia", "audio", "recording", "playback", "media file", "mp4"],
    }
    REASONING_INDICATORS = {
        "simple": ["list", "what is", "define", "show", "display", "name", "identify", "state", "recall", "recognize"],
        "moderate": "explain describe how summarize outline interpret clarify discuss express".split(),
        "complex": "analyze evaluate compare assess critique differentiate examine investigate distinguish".split(),
        "very_complex": ["synthesize", "design", "create strategy", "optimize", "architect", "comprehensive", "formulate", "construct", "devise"],
    }

    def _count_requirements(self, task):
        return max(1, task.count("?") + len(re.findall(r"\band\b", task.lower()))
                   + len(re.findall(r"\d+[\.)]\s", task)) + len(re.findall(r"[-*]\s", task)) + task.count(";"))

    def _score_tool_requirements(self, task):
        return min(10., 2.5 * len(self._identify_tools(task)))

    def _identify_tools(self, task):
        return [key for key, terms in self.TOOL_INDICATORS.items() if any(term in task for term in terms)]

    def analyze(self, task, context=None):
        # Paper specifies lowercase substring checks, not accent folding.
        lower = task.lower()
        values = {"task_length": self._score_task_length(task),
                  "num_requirements": self._score_requirements(task),
                  "domain_breadth": self._score_domain_breadth(lower),
                  "tool_requirements": self._score_tool_requirements(lower),
                  "reasoning_depth": self._score_reasoning_depth(lower)}
        return ComplexityScore(overall=min(10., sum(self.weights[key] * value for key, value in values.items())),
            **values, breakdown={"word_count": len(task.split()), "num_questions": task.count("?"),
                "num_requirements": self._count_requirements(task),
                "domains_identified": self._identify_domains(lower), "tools_needed": self._identify_tools(lower),
                "reasoning_level": self._identify_reasoning_level(lower)})

class PaperRouter(SubAgentRouter):
    def _should_use_sub_agents(self, score, task):
        return score.overall >= PAPER_ROUTING["complexity_threshold"]

    def _determine_strategy(self, structure, score):
        if score.overall >= PAPER_ROUTING["hierarchical_threshold"]:
            return RoutingStrategy.HIERARCHICAL
        if not structure.has_dependencies:
            return RoutingStrategy.PARALLEL_SUB_AGENTS
        # Before decomposition there is no concrete dependency graph yet.
        # Hybrid preserves mixed dependencies; classify its actual DAG below.
        return RoutingStrategy.HYBRID

    def _strategy_from_subtasks(self, subtasks, score):
        if score.overall >= PAPER_ROUTING["hierarchical_threshold"]:
            return RoutingStrategy.HIERARCHICAL
        ids = {item.id for item in subtasks}
        edges = {(dep, item.id) for item in subtasks for dep in item.depends_on if dep in ids}
        if not edges:
            return RoutingStrategy.PARALLEL_SUB_AGENTS
        indegree = {key: 0 for key in ids}
        outdegree = dict(indegree)
        for source, target in edges:
            indegree[target] += 1
            outdegree[source] += 1
        if (len(edges) == len(ids) - 1 and max(indegree.values()) <= 1
                and max(outdegree.values()) <= 1):
            roots = [key for key in ids if indegree[key] == 0]
            visited = set()
            current = roots[0] if len(roots) == 1 else None
            while current is not None and current not in visited:
                visited.add(current)
                current = next((target for source, target in edges if source == current), None)
            if visited == ids:
                return RoutingStrategy.SEQUENTIAL_SUB_AGENTS
        return RoutingStrategy.HYBRID


def paper_router(agent):
    settings = PAPER_ROUTING
    router = PaperRouter(
        config={
            "complexity_threshold": settings["complexity_threshold"],
            "complexity_analyzer": {"weights": settings["weights"]},
            "max_subtasks": settings["max_sub_agents"],
        },
        llm_client=_AgentDecompositionClient(agent),
    )
    router.complexity_analyzer = PaperAnalyzer({"weights": settings["weights"]})
    return router


def paper_score(router, question):
    """Use Appendix D tables and Algorithm 8's token match for reasoning."""
    analyzer = router.complexity_analyzer
    score = analyzer.analyze(question)
    levels = {"very_complex": 9, "complex": 7, "moderate": 5, "simple": 3}
    lower = question.lower()
    level = next((name for name in levels
                  if _mentions(lower, analyzer.REASONING_INDICATORS[name])), "moderate")
    depth = levels[level]
    overall = score.overall + analyzer.weights["reasoning_depth"] * (depth - score.reasoning_depth)
    return replace(score, reasoning_depth=depth, overall=round(overall, 10),
                   breakdown={**score.breakdown, "reasoning_level": level})


def hierarchical(parent, task):
    """Use the author's actual manager -> named workers -> manager workflow."""
    with ExitStack() as stack:
        def member(name, instruction):
            config = replace(parent.config, name=name, enable_sub_agents=False, enable_memory=False,
                             max_iterations=PARENT_ITERATIONS // 2,
                             system_prompt=instruction + "\n" + parent.config.system_prompt)
            agent = Agent(config)
            stack.callback(agent.close)
            return agent

        manager = member("manager", "Coordinate the workers and verify their answer.")
        workers = [member(role, SubAgentConfig.get_default_config(role).system_prompt)
                   for role in ("analysis", "coding")]
        orchestrator = MultiAgentOrchestrator()
        team = orchestrator.create_team("paper", workers, OrchestrationPattern.HIERARCHICAL,
                                        manager_agent=manager)
        response = orchestrator.assign_task(task, team)
        # A synthesis with an empty delegation list is not a completed team run.
        return response.output, response.success and bool(response.agent_responses), {
            "manager_plan": response.metadata.get("manager_decomposition"),
            "workers": response.agent_responses,
        }


def execute_paper_plan(parent, strategy, subtasks, question):
    """Execute the author's subtasks in dependency order (Algorithm 1)."""
    manager = parent.sub_agent_manager
    install_child_iteration_policy(manager, PARENT_ITERATIONS)
    results = {}
    for stage in manager._group_by_dependencies(subtasks):
        ready = []
        for task in stage:
            if any(dep not in results for dep in task.depends_on):
                raise ValueError(f"Invalid dependencies for {task.id}: {task.depends_on}")
            context = [f"{dep}: {results[dep].result['output']}" for dep in task.depends_on]
            prompt = "\n".join([task.description, *context])
            ready.append(replace(task, description=prompt))
        if len(ready) > 1:
            completed = asyncio.run(manager.execute_parallel(ready))
        else:
            completed = manager.execute_sequential(ready)
        results.update((item.subtask_id, item) for item in completed)
        failed = [item for item in completed if not item.success]
        if failed:
            return "", False, {"failed_workers": [item.subtask_id for item in failed]}
    if not results:
        raise ValueError("Paper decomposition returned no subtasks")
    if strategy == RoutingStrategy.SEQUENTIAL_SUB_AGENTS:
        output = completed[-1].result["output"]
    else:
        output = manager.synthesize_results(list(results.values()), question, strategy)["final_output"]
    return output, True, {"workers": list(results)}


def run_paper(parent, question):
    router = paper_router(parent)
    score = paper_score(router, question)
    audit = {"complexity_score": score.overall}
    if not router._should_use_sub_agents(score, question):
        response = parent.run(question, mode=AgentMode.SINGLE)
        return response, {**audit, "strategy": RoutingStrategy.SINGLE_AGENT.value}
    if score.overall >= PAPER_ROUTING["hierarchical_threshold"]:
        strategy = RoutingStrategy.HIERARCHICAL
        output, success, detail = hierarchical(parent, question)
    else:
        engine = router.decomposition_engine
        structure = engine.analyze_task_structure(question)
        initial = router._determine_strategy(structure, score)
        subtasks = engine.decompose(question, initial.value, structure,
                                   {"system_prompt": parent.config.system_prompt})
        strategy = router._strategy_from_subtasks(subtasks, score)
        output, success, detail = execute_paper_plan(parent, strategy, subtasks, question)
    return AgentResponse(output=output, success=success, mode=AgentMode.SUB_AGENTS), {
        **audit, "strategy": strategy.value, **detail,
    }
