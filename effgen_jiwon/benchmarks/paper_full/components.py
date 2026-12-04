"""Explicit paper-aligned policies; no edits to the checked-out effGen package."""
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import threading
import time


def install_parallel_dispatch(manager):
    """Run real specialists in threads without nested asyncio-loop coupling.

    The framework still constructs, runs and synthesizes every child. Only the
    async-to-thread dispatcher is replaced in this isolated profile process.
    """
    import contextvars
    from concurrent.futures import ThreadPoolExecutor
    from types import MethodType

    async def execute_parallel(self, subtasks, progress_callback=None):
        agents = [self.spawn_sub_agent(task) for task in subtasks]
        with self._decomposition_scope(), ThreadPoolExecutor(max_workers=self.max_parallel) as pool:
            futures = [pool.submit(contextvars.copy_context().run, self._execute_sub_agent,
                                   info, task, progress_callback) for info, task in zip(agents, subtasks)]
            return [future.result() for future in futures]

    manager.execute_parallel = MethodType(execute_parallel, manager)


def install_child_iteration_policy(manager, parent_iterations):
    """Appendix F Algorithm 11: each child gets half the parent iteration limit."""
    from types import MethodType
    original = manager.spawn_sub_agent
    def spawn(self, subtask, specialization=None):
        info = original(subtask, specialization)
        info["config"].max_iterations = max(1, parent_iterations // 2)
        return info
    manager.spawn_sub_agent = MethodType(spawn, manager)


def install_locked_generation(model, generation, trace):
    """Pin every model call, including decomposition and specialist calls."""
    from effgen.models.base import GenerationConfig
    original = model.generate
    lock = threading.Lock()

    def generate(prompt, config=None, **kwargs):
        effective = replace(config or GenerationConfig(), **generation)
        for key in generation:
            kwargs.pop(key, None)
        kwargs["extra_body"] = {**kwargs.get("extra_body", {}),
                                "top_k": generation["top_k"],
                                "repetition_penalty": generation["repetition_penalty"]}
        with lock:
            trace.append({"config": dict(generation), "prompt_sha256": hashlib.sha256(str(prompt).encode()).hexdigest(),
                          "prompt_chars": len(str(prompt)), "prompt": str(prompt)})
        return original(prompt, config=effective, **kwargs)

    model.generate = generate


def make_router(agent, settings, routing_task):
    from effgen.core.router import SubAgentRouter, RoutingStrategy
    from effgen.core.complexity_analyzer import ComplexityAnalyzer
    import re

    if settings.get("implementation") == "public-default":
        class PublicRouter(SubAgentRouter):
            def route(self, task, context=None):
                self.last_input = task
                decision = super().route(task, context)
                self.last_decision = decision
                return decision
        from effgen.core.agent import _AgentDecompositionClient
        router = PublicRouter(llm_client=_AgentDecompositionClient(agent))
        router.last_decision = None
        router.last_input = None
        return router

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
            from effgen.core.complexity_analyzer import ComplexityScore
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
            return score.overall >= settings["complexity_threshold"]

        def _determine_strategy(self, structure, score):
            if score.overall >= settings["hierarchical_threshold"]:
                return RoutingStrategy.HIERARCHICAL
            if not structure.has_dependencies:
                return RoutingStrategy.PARALLEL_SUB_AGENTS
            # Before decomposition there is no concrete dependency graph yet.
            # Hybrid preserves mixed dependencies; classify its actual DAG below.
            return RoutingStrategy.HYBRID

        def _strategy_from_subtasks(self, subtasks, score):
            if score.overall >= settings["hierarchical_threshold"]:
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

        def route(self, task, context=None):
            # Score exactly the task supplied to agent.run(), before optimization.
            scoring_task = routing_task if settings.get("score_original_task") else task
            decision = super().route(scoring_task, context)
            if decision.use_sub_agents and decision.decomposition:
                decision.strategy = self._strategy_from_subtasks(decision.decomposition, decision.complexity_score)
            self.last_input = scoring_task
            self.last_decision = decision
            return decision

    from effgen.core.agent import _AgentDecompositionClient
    router = PaperRouter(config={
        "complexity_threshold": settings["complexity_threshold"],
        "complexity_analyzer": {"weights": settings["weights"]},
        "max_subtasks": settings["max_sub_agents"],
    }, llm_client=_AgentDecompositionClient(agent))
    router.last_decision = None
    router.last_input = None
    router.complexity_analyzer = PaperAnalyzer({"weights": settings["weights"]})
    return router


class ToolBudget:
    def __init__(self, limit, attempts, cache_dir, events):
        self.limit = limit
        self.attempts = attempts
        self.cache_dir = Path(cache_dir)
        self.events = events
        self.used = 0
        self.lock = threading.Lock()

    def call(self, name, function, kwargs):
        with self.lock:
            if self.used >= self.limit:
                raise RuntimeError(f"Paper tool-call budget exhausted ({self.limit})")
            self.used += 1
        for attempt in range(1, self.attempts + 1):
            started = time.monotonic()
            try:
                output = function(**kwargs)
                if str(output).lower().startswith(("error:", "no results found")):
                    raise RuntimeError(str(output))
                self.events.append({"tool": name, "arguments": kwargs, "attempt": attempt,
                                    "success": True, "seconds": time.monotonic() - started, "result": str(output)})
                return str(output)
            except Exception as exc:
                self.events.append({"tool": name, "arguments": kwargs, "attempt": attempt,
                                    "success": False, "seconds": time.monotonic() - started, "error": str(exc)})
                if attempt == self.attempts:
                    raise
                time.sleep(2 ** (attempt - 1))

    def search(self, query):
        """Match the public harness's DDGS default-engine selection."""
        from ddgs import DDGS
        from importlib.metadata import version
        search_version = version("ddgs")
        policy = f"ddgs-default:{search_version}:max_results=3"
        key = hashlib.sha256((policy + "\n" + query).encode()).hexdigest()
        path = self.cache_dir / f"{key}.json"
        if path.exists():
            document = json.loads(path.read_text())
            if document["query"] != query:
                raise RuntimeError("Search cache query mismatch")
            return json.dumps(document["results"], ensure_ascii=False)
        with DDGS(timeout=20) as search:
            results = list(search.text(query, max_results=3))
        if not results:
            raise RuntimeError("No results found")
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        document = {"query": query, "results": results,
                    "retrieved_at": time.time(), "provider": "ddgs/default-auto",
                    "ddgs_version": search_version, "selection_policy": policy,
                    "actual_engine": "not exposed by DDGS result API",
                    "results_sha256": hashlib.sha256(json.dumps(results, sort_keys=True).encode()).hexdigest()}
        # Independent processes can reach the same query: publish complete JSON only.
        import os
        temporary = path.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
        temporary.write_text(json.dumps(document, ensure_ascii=False), encoding="utf-8")
        temporary.replace(path)
        return json.dumps(results, ensure_ascii=False)


def build_tools(names, budget, memory_search=None):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from effgen_harness import load_harness
    import importlib
    package = load_harness()
    specs = importlib.import_module(f"{package}.harness.tools").TOOLS
    from effgen.tools.base_tool import BaseTool, ToolMetadata, ToolCategory, ParameterSpec, ParameterType
    result = []
    for name in names:
        if name == "memory_search":
            function = memory_search
            argument = "query"
            description = "Search the previous conversation sessions in persistent and vector memory."
            category = ToolCategory.INFORMATION_RETRIEVAL
        else:
            spec = specs[name]
            function = budget.search if name == "web_search" else spec.func
            argument = spec.arg_names[0]
            description = spec.description
            category = ToolCategory.INFORMATION_RETRIEVAL if name == "web_search" else ToolCategory.CODE_EXECUTION if name == "python_exec" else ToolCategory.COMPUTATION

        class PaperTool(BaseTool):
            def __init__(self, name=name, function=function, argument=argument, description=description, category=category):
                self.function = function
                super().__init__(metadata=ToolMetadata(name=name, description=description, category=category,
                    parameters=[ParameterSpec(name=argument, type=ParameterType.STRING, required=True, description=argument)]))

            async def _execute(self, **kwargs):
                return budget.call(self.metadata.name, self.function, kwargs)

        result.append(PaperTool())
    return result


def optimizer_for(settings):
    from effgen.prompts.optimizer import OptimizationConfig, ModelSize, PromptOptimizer
    fields = {key: value for key, value in settings.items() if key != "scope"}
    fields["model_size"] = ModelSize(fields["model_size"])
    preset = OptimizationConfig.for_model_size(fields["model_size"])
    return PromptOptimizer(replace(preset, **fields))


def few_shot_prompt(case, optimizer):
    """Use effGen's first-N, token-budgeted selector on a frozen disjoint pool."""
    pool = case.get("few_shot_pool")
    if not pool:
        return "", {"used": 0, "selected_examples": []}
    examples = pool["examples"]
    question = " ".join(case["routing_task"].split()).casefold()
    if any(" ".join(ex["question"].split()).casefold() == question for ex in examples):
        raise ValueError("Few-shot example overlaps the evaluation question")
    selected = optimizer.select_few_shot_examples(examples, case["routing_task"])
    if not selected:
        raise ValueError("Few-shot examples do not fit the optimizer's token budget")
    block = "\n\nAnswer-format examples (separate questions, not evidence for the current question):\n"
    for index, example in enumerate(selected, 1):
        block += f"\nExample {index}\nQuestion: {example['question']}\nAnswer: {example['answer']}\n"
    return block, {**{key: value for key, value in pool.items() if key != "examples"},
                   "selection": "effGen PromptOptimizer.select_few_shot_examples: first-N with 30% prompt budget",
                   "used": len(selected), "selected_examples": selected}


class ThreeTierMemory:
    """Per-question SQLite + real MiniLM/FAISS + agent short-term memory."""
    def __init__(self, settings, directory):
        self.settings = settings
        self.directory = Path(directory)
        self.agent = None
        self.vector = None
        self.events = []
        self.question_date = None

    def ingest(self, agent, sessions, dates, question_date=None):
        from effgen.memory.vector_store import VectorMemoryStore, EmbeddingProvider
        from effgen.memory.long_term import MemoryType, ImportanceLevel
        from effgen.utils.embedding_backend import load_sentence_transformer

        class CPUEmbedding(EmbeddingProvider):
            def __init__(self, name):
                self.model = load_sentence_transformer(name, device="cpu")
                self.dimension = self.model.get_sentence_embedding_dimension()

            @property
            def embedding_dim(self):
                return self.dimension

            def embed(self, text):
                return self.model.encode(text, normalize_embeddings=True)

            def embed_batch(self, texts):
                return self.model.encode(texts, normalize_embeddings=True)

        self.agent = agent
        self.question_date = question_date
        self.vector = VectorMemoryStore(backend_type="faiss",
            embedding_provider=CPUEmbedding(self.settings["embedding_model"]),
            persist_directory=self.directory / "vectors", consolidation_threshold=100000)
        agent.long_term_memory.consolidation_interval = self.settings["consolidation_interval"]
        for index, session in enumerate(sessions):
            date = dates[index] if index < len(dates) else f"Session {index + 1}"
            for turn in session:
                role = turn.get("role", "user")
                content = f"[Session {index + 1}; {date}] {role}: {turn.get('content', '')}"
                importance = ImportanceLevel.HIGH if role == "user" else ImportanceLevel.MEDIUM
                entry = agent.long_term_memory.add_memory(content, MemoryType.CONVERSATION, importance=importance,
                    metadata={"session_date": date, "session_index": index, "importance": importance.value / 4})
                self.vector.add(content, entry_id=entry.id, metadata=entry.metadata)
                if role == "user":
                    agent.short_term_memory.add_user_message(content)
                else:
                    agent.short_term_memory.add_assistant_message(content)
        self.vector.save()
        self.events.append({"stage": "ingest", "sessions": len(sessions), "records": len(self.vector.entries),
                            "sqlite": str(self.directory / "long_term.db"), "embedding": self.settings["embedding_model"]})

    def search(self, query):
        from dateutil.parser import parse
        hits = self.vector.search(query, k=max(100, self.settings["max_results"]),
                                  min_similarity=self.settings["similarity_threshold"])
        ranked = []
        for hit in hits:
            metadata = hit.entry.metadata
            recency = 0.0
            try:
                days = max(0, (parse(self.question_date) - parse(metadata["session_date"])).days)
                recency = 0.5 ** (days / self.settings["decay_halflife_days"])
            except (TypeError, ValueError, OverflowError):
                pass
            weights = self.settings["weights"]
            frequency = hit.entry.access_count / (1 + hit.entry.access_count)
            score = weights["recency"] * recency + weights["frequency"] * frequency + weights["importance"] * metadata["importance"] + weights["similarity"] * hit.similarity
            ranked.append((score, hit))
        ranked.sort(key=lambda item: item[0], reverse=True)
        selected = ranked[:self.settings["max_results"]]
        for _, hit in selected:
            self.agent.long_term_memory.get_memory(hit.entry.id, update_access=True)
        self.events.append({"stage": "retrieve", "query": query,
            "hits": [{"id": hit.entry.id, "similarity": float(hit.similarity), "rank_score": float(score)} for score, hit in selected]})
        return "\n\n".join(hit.entry.content for _, hit in selected) or "No matching memory above the configured similarity threshold."
