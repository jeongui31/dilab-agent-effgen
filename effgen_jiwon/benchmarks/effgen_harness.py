"""Load the checked-out effGen benchmark harness without importing its test suite."""
import importlib
import importlib.util
from pathlib import Path
import sys

DEFAULT_ROOT = Path(__file__).resolve().parent.parent / "tests/benchmarks/agentloop"


def load_harness(root=DEFAULT_ROOT):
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


def load_bb_easy(root=DEFAULT_ROOT):
    package = load_harness(root)
    benchmark = importlib.import_module(f"{package}.harness.benchmarks.beyondbench").BeyondBenchEasy()
    sample_type = importlib.import_module(f"{package}.harness.types").Sample
    return benchmark, sample_type


def load_longmemeval(root=DEFAULT_ROOT):
    package = load_harness(root)
    module = importlib.import_module(f"{package}.harness.benchmarks.memory")
    sample_type = importlib.import_module(f"{package}.harness.types").Sample
    return module.LongMemEval(), sample_type, module._clip


def load_arc_c(root=DEFAULT_ROOT):
    package = load_harness(root)
    benchmark = importlib.import_module(f"{package}.harness.benchmarks.retrieval").ARCChallenge()
    sample_type = importlib.import_module(f"{package}.harness.types").Sample
    return benchmark, sample_type


def register_python_exec(root=DEFAULT_ROOT):
    package = load_harness(root)
    binding = importlib.import_module(f"{package}.agent_binding")
    tools = importlib.import_module(f"{package}.harness.tools")
    from effgen.tools.registry import get_registry
    for tool in binding.build_tools(tools.get_tools(["python_exec"])):
        get_registry().register_tool(tool, override=True)
