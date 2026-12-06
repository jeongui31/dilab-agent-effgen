"""Raw model + one tool, nothing else. No effGen agent: no ReAct text, no routing or
sub-agents, no prompt compression, no memory.

Per item, the Raw request exactly as the Raw runs sent it (the harness's
system_prompt(False) and user_prompt(sample, False); GSM-Hard: rf/run.py's Raw prompt),
plus the bench's tool through vLLM's standard function calling (the server needs
--enable-auto-tool-choice --tool-call-parser hermes; Qwen2.5's own chat template puts the
tool list in the prompt). The loop:

    model -> tool call(s)? run them, send the results back, ask again
          -> no tool call: that reply is the answer
    after --max-calls tool calls the model is asked once more with tool_choice "none"

Tools (one per bench):
    math500, bb_easy, gsmhard   python_exec       pysession.PySession: one Python process per
                                                  item that keeps variables between calls (like
                                                  a notebook); a trailing expression is printed;
                                                  a trailing assignment shows "name = value"
                                                  when nothing else was printed
    simpleqa                    web_search        Tavily, the same output layout as before
                                                  (3 results, title + 500 characters);
                                                  results are cached, failures are not
    arc_c                       knowledge_search  the harness's knowledge DB search

Each item also gets a plain Raw request in the same run (same server, same settings), so
"Raw right, tool run wrong" compares like with like. Scoring: the harness scorer (GSM-Hard:
rf/score.py), on the final reply.

Calls vLLM's hermes parser could not read are read from the text by textcalls.py (also
the shapes with one "}" short, "()}" or "}]" at the end, or a leading comma). Any tool name
other than the bench's tool gets an error result.

v3 (results_rawtool3) differs from v2 (results_rawtool2) only in those three tool-side
fixes: the v2 python tool forgot variables between calls, the v2 text reader missed the
broken-brace shapes, and code ending in an assignment came back as "printed nothing".

Writes results_rawtool3/<model>/<bench>/rawtool/records.jsonl (the agent run, with the full
message list) and .../raw/records.jsonl; reruns skip items already written.

    .venv-effgen/bin/python rerun/rawtool.py --port 8001 --bench math500,bb_easy,gsmhard
    .venv-effgen/bin/python rerun/rawtool.py --report
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_one as R  # noqa: E402  (puts effGen and the kit on sys.path, sets the data dir)

import httpx  # noqa: E402

from tests.benchmarks.agentloop import live  # noqa: E402
from pysession import PySession  # noqa: E402
from textcalls import parse_text_calls  # noqa: E402

KIT = R.KIT
DATA = R.DATA
GEN = dict(R.GENERATION)  # temperature 0, top_p 0.9, top_k 50, 2,048 tokens, seed 42
SAMPLES = {"math500": DATA / "rerun" / "math500.jsonl", "bb_easy": DATA / "team" / "bb_easy.jsonl",
           "simpleqa": DATA / "rerun" / "simpleqa.jsonl", "arc_c": DATA / "rerun" / "arc_c.jsonl"}
TOOL_OF = {"math500": "python_exec", "bb_easy": "python_exec", "gsmhard": "python_exec",
           "simpleqa": "web_search", "arc_c": "knowledge_search"}
SPECS = {
    "python_exec": {"type": "function", "function": {
        "name": "python_exec",
        "description": "Run Python code and return what it prints. Variables are kept between "
                       "calls. If the last line is an expression, its value is printed.",
        "parameters": {"type": "object", "properties": {
            "code": {"type": "string", "description": "Python code to run"}}, "required": ["code"]}}},
    "web_search": {"type": "function", "function": {
        "name": "web_search",
        "description": "Search the web. Returns up to 3 results, each a title and a short text.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string", "description": "search query"}}, "required": ["query"]}}},
    "knowledge_search": {"type": "function", "function": {
        "name": "knowledge_search",
        "description": "Search a science knowledge base. Returns related entries.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string", "description": "search query"}}, "required": ["query"]}}},
}
ARG = {"python_exec": "code", "web_search": "query", "knowledge_search": "query"}
MAX_TOOL_TEXT = 4000


# ------------------------------------------------------------------ benches
class HarnessBench:
    def __init__(self, name: str, n: int | None) -> None:
        self.name = name
        self.b = live.load_benchmark(name)
        self.samples = live.load_samples(name, SAMPLES[name], None, 0)[: n or None]
        self.system = self.b.system_prompt(False)

    def items(self):
        return [(s.sample_id, s) for s in self.samples]

    def prompt(self, s):
        return self.system, self.b.user_prompt(s, False)

    def info(self, s) -> dict:
        return {"question": s.question, "ground_truth": s.answer, "meta": s.meta}

    def score(self, s, text: str) -> tuple[bool, str]:
        ok, pred = self.b.score(s, text)
        return bool(ok), str(pred)


class GsmBench:
    def __init__(self, n: int | None) -> None:
        sys.path.insert(0, str(KIT / "rf"))
        try:  # rf/score.py imports math_verify for MATH; the GSM-Hard part does not use it
            import math_verify  # noqa: F401
        except ImportError:
            import types

            stub = types.ModuleType("math_verify")
            for k in ("ExprExtractionConfig", "LatexExtractionConfig", "parse", "verify"):
                setattr(stub, k, None)
            sys.modules["math_verify"] = stub
        from run import RAW  # noqa: E402
        from score import Scorer  # noqa: E402

        self.name = "gsmhard"
        self.system, self.user = RAW["gsmhard"]
        self.sc = Scorer("gsmhard")
        rows = [json.loads(x) for x in open(DATA / "team" / "gsmhard.jsonl", encoding="utf-8") if x.strip()]
        self.rows = rows[: n or None]
        self.lock = threading.Lock()

    def items(self):
        return [(r["sample_id"], r) for r in self.rows]

    def prompt(self, r):
        return self.system, self.user.format(q=r["question"])

    def info(self, r) -> dict:
        return {"question": r["question"], "ground_truth": r["answer"], "meta": {**(r.get("meta") or {}), "group": (r.get("meta") or {}).get("task")}}

    def score(self, r, text: str) -> tuple[bool, str]:
        p = self.sc.read(r, text)
        return bool(self.sc.same(r, p, self.sc.gold(r))), self.sc.show(p)


# ------------------------------------------------------------------ tools
class Tools:
    def __init__(self, out_root: Path) -> None:
        self.search = None
        self.cache = out_root / "_search_cache"
        self.lock = threading.Lock()

    def web(self, q: str) -> str:
        if self.search is None:
            with self.lock:
                if self.search is None:
                    if not os.environ.get("TAVILY_API_KEY", "").strip():
                        raise SystemExit("TAVILY_API_KEY is not set: read -rs TAVILY_API_KEY && export TAVILY_API_KEY")
                    self.cache.mkdir(parents=True, exist_ok=True)
                    self.search = R.TavilySearch(self.cache / "SEARCH_HALTED")
        f = self.cache / (hashlib.sha256(q.strip().encode()).hexdigest()[:24] + ".json")
        if f.exists():
            return json.loads(f.read_text())["result"]
        res = self.search(q)
        if not res.startswith(("Error", R.HALT)):
            f.write_text(json.dumps({"query": q, "result": res}, ensure_ascii=False))
        return res

    def run(self, name: str, args: dict, tool: str, py: PySession | None = None) -> str:
        """Run one call. Only the bench's own tool exists for the model; any other name
        (made up, or another bench's tool) gets an error."""
        if name != tool:
            return f"Error: unknown tool '{name}'. The only tool is '{tool}'."
        arg = args.get(ARG[name], "") if isinstance(args, dict) else ""
        if not str(arg).strip():
            return f"Error: missing argument '{ARG[name]}'"
        try:
            if name == "python_exec":
                out = py.run(str(arg))
            elif name == "web_search":
                out = self.web(str(arg))
            else:
                out = live.TOOLS["knowledge_search"].call(query=str(arg))
        except Exception as exc:  # a tool crash is shown to the model as an error
            out = f"Error: {type(exc).__name__}: {exc}"
        out = str(out)
        return out if len(out) <= MAX_TOOL_TEXT else out[:MAX_TOOL_TEXT] + " …[cut]"


# ------------------------------------------------------------------ model
class Client:
    def __init__(self, port: int, model: str) -> None:
        self.url = f"http://127.0.0.1:{port}/v1/chat/completions"
        self.model = model
        self.http = httpx.Client(timeout=R.TIMEOUT_S)

    def chat(self, messages, tools=None, tool_choice=None) -> tuple[dict, str, int]:
        body = {"model": self.model, "messages": messages, **GEN}
        if tools:
            body["tools"] = tools
            body["tool_choice"] = tool_choice or "auto"
        for attempt in range(R.MAX_RETRIES + 1):
            try:
                r = self.http.post(self.url, json=body)
                r.raise_for_status()
                break
            except httpx.HTTPError as exc:
                if attempt == R.MAX_RETRIES:
                    detail = getattr(getattr(exc, "response", None), "text", "")[:300]
                    raise RuntimeError(f"{exc} {detail}") from exc
                time.sleep(2 ** attempt)
        d = r.json()
        c = d["choices"][0]
        return c["message"], c.get("finish_reason") or "", int((d.get("usage") or {}).get("total_tokens") or 0)


def run_raw(cli: Client, bench, s) -> dict:
    system, user = bench.prompt(s)
    msg, fin, tok = cli.chat([{"role": "system", "content": system}, {"role": "user", "content": user}])
    text = msg.get("content") or ""
    ok, pred = bench.score(s, text)
    return {"correct": ok, "prediction": pred, "output": text, "finish": fin, "tokens": tok}


def run_tool(cli: Client, bench, s, tools: Tools, max_calls: int) -> dict:
    system, user = bench.prompt(s)
    name = TOOL_OF[bench.name]
    spec = [SPECS[name]]
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    calls = []
    py = PySession() if name == "python_exec" else None  # one notebook-like session per item
    try:
        text, tok, stop, turns, ran_on = _loop(cli, msgs, spec, name, tools, py, max_calls, calls)
    finally:
        if py is not None:
            py.close()
    msgs.append({"role": "assistant", "content": text})
    ok, pred = bench.score(s, text)
    return {"correct": ok, "prediction": pred, "output": text,
            "attempt": {"tool_calls": calls, "stop_reason": stop, "llm_calls": turns, "tokens": tok,
                        "messages": msgs[2:], "malformed_call": "<tool_call>" in text,
                        "repaired_calls": sum(c.get("repaired", False) for c in calls),
                        "ran_on_turns": ran_on}}


def _loop(cli, msgs, spec, name, tools, py, max_calls, calls):
    tok, stop, turns, ran_on = 0, "answer", 0, 0
    while True:
        over = len(calls) >= max_calls
        msg, fin, t = cli.chat(msgs, spec, "none" if over else "auto")
        tok += t
        turns += 1
        ran_on += "<|im_start|>" in (msg.get("content") or "")
        tcs = msg.get("tool_calls") or []
        repaired, orig = False, msg.get("content") or ""
        if not tcs and not over and "<tool_call>" in (msg.get("content") or ""):
            tcs = parse_text_calls(msg["content"], ARG)  # vLLM's parser gave up on it
            repaired = bool(tcs)
            if repaired:
                msg = {**msg, "content": msg["content"].split("<tool_call>")[0].strip()}
        if not tcs or over:
            text = msg.get("content") or ""
            stop = "limit" if over else ("length" if fin == "length" else "answer")
            break
        sent = [{"id": tc.get("id") or f"call_{len(calls) + i}", "type": "function",
                 "function": tc.get("function") or {}} for i, tc in enumerate(tcs)]
        msgs.append({"role": "assistant", "content": msg.get("content") or "", "tool_calls": sent})
        for tc in sent:
            f = tc["function"]
            raw_args = f.get("arguments") or "{}"
            try:
                args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
            except json.JSONDecodeError:
                args = None
            result = tools.run(f.get("name", ""), args, name, py) if args is not None else \
                f"Error: the arguments are not valid JSON: {str(raw_args)[:200]}"
            calls.append({"name": f.get("name"), "arguments": raw_args, "result": result,
                          "turn": turns, "thought": msg.get("content") or "", "repaired": repaired,
                          **({"raw_text": orig} if repaired else {})})
            msgs.append({"role": "tool", "tool_call_id": tc["id"], "content": result})
    return text, tok, stop, turns, ran_on


# ------------------------------------------------------------------ run / report
def done_ids(p: Path) -> set:
    if not p.exists():
        return set()
    return {json.loads(x)["sample_id"] for x in p.read_text().splitlines() if x.strip()}


def run_bench(a, name: str, cli: Client, tools: Tools) -> None:
    bench = GsmBench(a.n) if name == "gsmhard" else HarnessBench(name, a.n)
    base = Path(a.out) / a.model.replace("/", "_") / name
    paths = {k: base / k / "records.jsonl" for k in ("rawtool", "raw")}
    for p in paths.values():
        p.parent.mkdir(parents=True, exist_ok=True)
    have = {k: done_ids(p) for k, p in paths.items()}
    todo = [(sid, s) for sid, s in bench.items() if sid not in have["rawtool"] or sid not in have["raw"]]
    print(f"== {name}: {len(todo)} of {len(bench.items())} items to run ({TOOL_OF[name]}, max {a.max_calls} calls)",
          flush=True)
    lock = threading.Lock()
    count = [0]

    def job(item):
        sid, s = item
        base_rec = {"sample_id": sid, **bench.info(s)}
        out = {}
        try:
            if sid not in have["raw"]:
                out["raw"] = {**base_rec, **run_raw(cli, bench, s)}
            if sid not in have["rawtool"]:
                out["rawtool"] = {**base_rec, **run_tool(cli, bench, s, tools, a.max_calls)}
        except Exception as exc:  # leave the item for the next run
            print(f"   {sid}: {type(exc).__name__}: {str(exc)[:200]}", flush=True)
            return
        if out.get("rawtool", {}).get("output", "").startswith(R.HALT) or any(
                str(c["result"]).startswith(R.HALT) for c in out.get("rawtool", {}).get("attempt", {}).get("tool_calls", [])):
            out.pop("rawtool")  # search stopped (credits / quota): redo next time, do not score
        with lock:
            for k, rec in out.items():
                with paths[k].open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
            count[0] += 1
            if count[0] % 50 == 0:
                print(f"   {name}: {count[0]}/{len(todo)}", flush=True)

    conc = min(a.concurrency, 4) if name == "simpleqa" else a.concurrency
    with ThreadPoolExecutor(conc) as ex:
        list(ex.map(job, todo))


def load(p: Path) -> dict:
    if not p.exists():
        return {}
    return {r["sample_id"]: r for r in (json.loads(x) for x in p.read_text().splitlines() if x.strip())}


def report(a) -> None:
    root = Path(a.out)
    for mdir in sorted(root.glob("*_*")):
        if mdir.name.startswith("_"):
            continue
        for bdir in sorted(mdir.iterdir()):
            raw, tl = load(bdir / "raw" / "records.jsonl"), load(bdir / "rawtool" / "records.jsonl")
            ids = [i for i in tl if i in raw]
            if bdir.name == "gsmhard":
                clean = {json.loads(x)["sample_id"] for x in open(DATA / "team" / "gsmhard.jsonl", encoding="utf-8")
                         if x.strip() and (json.loads(x).get("meta") or {}).get("task") == "clean"}
                ids = [i for i in ids if i in clean]  # the 705 items with trusted labels
            if not ids:
                continue
            n = len(ids)
            rk = sum(raw[i]["correct"] for i in ids)
            tk = sum(tl[i]["correct"] for i in ids)
            lost = sum(raw[i]["correct"] and not tl[i]["correct"] for i in ids)
            gained = sum(tl[i]["correct"] and not raw[i]["correct"] for i in ids)
            nc = [len(tl[i]["attempt"]["tool_calls"]) for i in ids]
            err = sum(str(c["result"]).startswith("Error") for i in ids for c in tl[i]["attempt"]["tool_calls"])
            stops = {}
            for i in ids:
                k = tl[i]["attempt"]["stop_reason"]
                stops[k] = stops.get(k, 0) + 1
            mal = sum(tl[i]["attempt"].get("malformed_call", False) for i in ids)
            rep = sum(tl[i]["attempt"].get("repaired_calls", 0) for i in ids)
            ron = sum(tl[i]["attempt"].get("ran_on_turns", 0) > 0 for i in ids)
            print(f"{mdir.name:<28}{bdir.name:<10} n={n:<4} Raw {100 * rk / n:5.1f}  +tool {100 * tk / n:5.1f}"
                  f"  lost {lost:3}  gained {gained:3}  no call {sum(x == 0 for x in nc) / n * 100:5.1f}%"
                  f"  calls/item {sum(nc) / n:4.2f}  call errors {err}  stops {stops}  bad call text left {mal}  calls read from text {rep}  items with made-up turns {ron}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8001)
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--bench", default="math500,bb_easy,gsmhard")
    ap.add_argument("--max-calls", type=int, default=5)
    ap.add_argument("--n", type=int, default=None, help="first n items only (for a quick check)")
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--out", default=str(KIT / "results_rawtool3"))
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.report:
        report(a)
        return
    cli = Client(a.port, a.model)
    tools = Tools(Path(a.out))
    for name in a.bench.split(","):
        run_bench(a, name, cli, tools)
    report(a)


if __name__ == "__main__":
    main()
