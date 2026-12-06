"""A Python tool that keeps its variables between calls, like a notebook: one worker
process per item, each call runs in the same namespace.

Output of one call:
  - what the code printed;
  - if the last line is an expression, its value (as Python prints it);
  - if nothing was printed and the last line is an assignment, "name = value" for the names
    it set, so code like "result = 508 - -791" does not come back empty;
  - otherwise "(the code printed nothing; print() the value you need)";
  - on an exception, what was printed so far and the traceback (only the user's code frames).
A call that runs longer than the time limit kills the worker; the next call starts a fresh
one and says that earlier variables are gone.
"""

from __future__ import annotations

import json
import os
import select
import subprocess
import sys

WORKER = r'''
import ast, contextlib, io, json, sys, traceback
proto_in, proto_out = sys.stdin, sys.stdout
sys.stdin = io.StringIO()
g = {"__name__": "__main__"}
for line in proto_in:
    code = json.loads(line)["code"]
    buf = io.StringIO()
    try:
        tree = ast.parse(code, "<code>", "exec")
        last = tree.body[-1] if tree.body else None
        expr, names = None, []
        if isinstance(last, ast.Expr):
            expr = ast.Expression(last.value)
            tree.body = tree.body[:-1]
        elif isinstance(last, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
            for t in (last.targets if isinstance(last, ast.Assign) else [last.target]):
                names += [n.id for n in ast.walk(t) if isinstance(n, ast.Name)]
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            exec(compile(tree, "<code>", "exec"), g)
            if expr is not None:
                v = eval(compile(expr, "<code>", "eval"), g)
                if v is not None:
                    print(v)
        out = buf.getvalue()
        if not out.strip() and names:
            out = "\n".join(f"{n} = {g[n]!r}" for n in dict.fromkeys(names) if n in g)
        if not out.strip():
            out = "(the code printed nothing; print() the value you need)"
    except BaseException as e:
        tb = e.__traceback__.tb_next if e.__traceback__ is not None else None
        out = buf.getvalue() + "Error: " + "".join(traceback.format_exception(type(e), e, tb))
    proto_out.write(json.dumps({"out": out}) + "\n")
    proto_out.flush()
'''


class PySession:
    def __init__(self, timeout: float = 30.0, python: str | None = None) -> None:
        self.timeout = timeout
        self.python = python or sys.executable
        self.p = None
        self.lost = False  # the previous worker was killed; tell the model once

    def _start(self) -> None:
        env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
        self.p = subprocess.Popen([self.python, "-I", "-u", "-c", WORKER], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
                                  encoding="utf-8", env=env)

    def run(self, code: str) -> str:
        note = ""
        if self.p is None or self.p.poll() is not None:
            if self.p is not None or self.lost:
                note = "(note: the Python session was restarted; earlier variables are gone)\n"
            self._start()
            self.lost = False
        self.p.stdin.write(json.dumps({"code": code}) + "\n")
        self.p.stdin.flush()
        ready, _, _ = select.select([self.p.stdout], [], [], self.timeout)
        line = self.p.stdout.readline() if ready else ""
        if not line:
            self.close()
            self.lost = True
            return note + f"Error: the code did not finish within {self.timeout:.0f} seconds (or crashed)"
        return note + json.loads(line)["out"]

    def close(self) -> None:
        if self.p is not None:
            try:
                self.p.kill()
                self.p.wait(timeout=5)
            except Exception:
                pass
            self.p = None
