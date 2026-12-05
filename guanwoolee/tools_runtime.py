"""EffGen benchmark tools and the Linux Python runner."""
from dataclasses import replace
from functools import cache
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import textwrap


TOOL_NAMES = {
    "math500": ("calculator", "python_exec"),
    "bb_easy": ("python_exec",),
    "simpleqa": ("web_search",),
    "longmemeval": (),
    "arc_c": ("knowledge_search",),
}
SOURCE_LIMIT = 32_768
RESULT_LIMIT = 4_000
WALL_SECONDS = 30

_PYTHON_DRIVER = r"""
import ast
import resource
import sys

limits = (
    (resource.RLIMIT_CPU, 4, 5),
    (resource.RLIMIT_AS, 512 << 20, 512 << 20),
    (resource.RLIMIT_FSIZE, 64 << 10, 64 << 10),
    (resource.RLIMIT_NOFILE, 32, 32),
    (resource.RLIMIT_NPROC, 0, 0),
    (resource.RLIMIT_CORE, 0, 0),
)
for kind, soft, hard in limits:
    old_soft, old_hard = resource.getrlimit(kind)
    if old_hard != resource.RLIM_INFINITY:
        hard = min(hard, old_hard)
    if old_soft != resource.RLIM_INFINITY:
        soft = min(soft, old_soft)
    resource.setrlimit(kind, (min(soft, hard), hard))

tree = ast.parse(sys.stdin.read(), filename="<solution>")
last = tree.body.pop().value if tree.body and isinstance(tree.body[-1], ast.Expr) else None
scope = {"__name__": "__main__"}
exec(compile(tree, "<solution>", "exec"), scope)
if last is not None:
    result = eval(compile(ast.Expression(last), "<solution>", "eval"), scope)
    if result is not None:
        print(repr(result) if isinstance(result, str) else result)
"""


@cache
def _python_command():
    bwrap = shutil.which("bwrap")
    python = Path("/usr/bin/python3")
    if sys.platform != "linux" or not bwrap or not python.is_file():
        raise RuntimeError("The Python tool requires Linux, bubblewrap, and system Python 3.")
    if os.getuid() == 0:
        raise RuntimeError("Run the Python tool under a regular Linux account.")
    python = python.resolve()
    if python.parent != Path("/usr/bin"):
        raise RuntimeError("Could not locate the system Python executable.")

    command = [
        bwrap, "--unshare-all", "--unshare-user", "--die-with-parent", "--new-session",
        "--clearenv", "--disable-userns", "--cap-drop", "ALL",
        "--proc", "/proc", "--dev", "/dev",
        "--size", str(8 << 20), "--tmpfs", "/tmp", "--chdir", "/tmp",
    ]
    for directory in ("/usr/lib", "/usr/lib64", "/lib", "/lib64"):
        if Path(directory).is_dir():
            command.extend(("--ro-bind", directory, directory))
    command.extend(("--ro-bind", str(python), str(python), "--",
                    str(python), "-I", "-S", "-B", "-c", _PYTHON_DRIVER))
    return tuple(command)


def _run_isolated_python(source, timeout=WALL_SECONDS):
    with tempfile.TemporaryFile() as output, tempfile.TemporaryFile() as errors:
        process = subprocess.run(_python_command(), input=source, stdout=output,
                                 stderr=errors, timeout=min(timeout, WALL_SECONDS), env={}, check=False)
        stream = errors if process.returncode else output
        stream.seek(0)
        return process.returncode, stream.read(64 << 10).decode("utf-8", errors="replace")


@cache
def require_python_sandbox():
    """Check that the configured host can actually create the required namespaces."""
    try:
        status, output = _run_isolated_python(b'print(17)')
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError("The isolated Python tool could not start.") from exc
    if status != 0 or output.strip() != "17":
        raise RuntimeError("The isolated Python tool is unavailable. Check bubblewrap and user namespaces.")


def isolated_python(code, *, timeout=WALL_SECONDS):
    source = textwrap.dedent(str(code)).strip()
    if not source:
        return "Error: no Python code supplied."
    encoded = source.encode("utf-8")
    if len(encoded) > SOURCE_LIMIT:
        return "Error: the Python program exceeds the input limit."

    try:
        status, output = _run_isolated_python(encoded, timeout)
    except subprocess.TimeoutExpired:
        return "Error: the Python tool reached its time limit."
    except (OSError, RuntimeError):
        return "Error: the isolated Python tool is unavailable."
    if status < 0:
        return "Error: the Python tool reached a resource limit."
    if status:
        if output.lstrip().startswith("bwrap:"):
            return "Error: the isolated Python tool could not start."
        detail = next((line.strip() for line in reversed(output.splitlines()) if line.strip()), "")
        return f"Error: {detail[:300] or 'the Python program failed.'}"
    return output.strip()[:RESULT_LIMIT] or "The program produced no output."


_WEB_SEARCH_DRIVER = """
import json
import sys
sys.path.insert(0, sys.argv[1])
from tests.benchmarks.agentloop.harness.tools.builtin import web_search
print(json.dumps(web_search(sys.stdin.read())[:4000]))
"""


def call_with_timeout(spec, args, timeout):
    if spec.name == "python_exec":
        return isolated_python(args.get("code", ""), timeout=timeout)
    if spec.name != "web_search":
        return spec.call(**args)

    from tests.benchmarks.agentloop.harness.tools import builtin
    upstream = Path(builtin.__file__).resolve().parents[5]
    query = str(args.get("query", ""))[:2_000]
    try:
        result = subprocess.run(
            [sys.executable, "-I", "-B", "-c", _WEB_SEARCH_DRIVER, str(upstream)],
            input=query, capture_output=True, text=True, timeout=min(timeout, WALL_SECONDS),
            env={}, check=True,
        )
        return json.loads(result.stdout)
    except subprocess.TimeoutExpired:
        return "Error: the web search reached its time limit."
    except (OSError, ValueError, subprocess.CalledProcessError):
        return "Error: the web search failed."

def specs_for(benchmark, profile=None, *, knowledge_search=None):
    """Keep the pinned harness tool descriptions and substitute local implementations."""
    from tests.benchmarks.agentloop.harness.tools.builtin import TOOLS

    key = benchmark if isinstance(benchmark, str) else benchmark.key
    expected = TOOL_NAMES[key]
    if profile and "tools" in profile and tuple(profile["tools"]) != expected:
        raise ValueError(f"Tool list differs from the 1.3_mod condition for {key}.")
    if "knowledge_search" in expected and not callable(knowledge_search):
        raise ValueError("ARC-C requires a search function built from a public reference corpus.")

    replacements = {"python_exec": isolated_python, "knowledge_search": knowledge_search}
    return [replace(TOOLS[name], func=replacements[name]) if name in replacements else TOOLS[name]
            for name in expected]
