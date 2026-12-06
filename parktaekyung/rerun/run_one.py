"""One cell of the three-system comparison, on the repository's own runner (live.run_cell).

    raw     Raw Model: one chat request, no tools, the harness's raw prompt
            (Benchmark.system_prompt(False): "prompted directly with no tools,
            exactly as in the paper"). The harness ships no raw runner, so the
            request is made here.
    paper   EffGen as the paper describes it, on the v1.3.0 engine (v0.2.10's
            sub-agents are placeholders that never call the model):
              - Algorithm 1 routing, C(q) >= 7 on the question -> decompose;
              - the system prompt pre-compressed (p.36, SMALL as in that example);
              - memory on;
              - text ReAct (Algorithm 1 "ReActLoop"; Table 49 stop sequences).
            Built by components_on.py.
    public  EffGen as published: the harness's own agent, untouched (SINGLE,
            memory off, no compression, tool_calling_mode auto).
    public_on  the public code with EffGen's four components on, each by the
            code's own logic: v1.3.0 AUTO routing/decomposition (router.py, not
            the paper's tau = 7), memory on, tool_calling_mode auto, and the
            PromptOptimizer (SMALL) on the system prompt -- no release wires the
            optimizer in, so it is applied where the paper system applies it.
            Differs from paper_auto only in the routing rule.
    paper_med  paper with the prompt optimizer at MEDIUM, the size the paper's
            Definition 3.1 gives a 3B model (3B <= |M| < 7B); paper uses SMALL as in
            the p.36 example. Differs from paper only in that size.
    paper_v2  paper_med with three more of the paper's settings:
              - short-term memory as Table 28 gives MEDIUM (4,096 tokens, 100
                messages, summarize at 0.85, keep 10); paper_med used v1.3.0's
                defaults (0.8, keep 4);
              - MATH-500 gets python_exec as well as the calculator (Table 48),
                with one prompt line naming it;
              - sub-agents get half the parent's max_iterations (p.51), not
                v1.3.0's per-role counts.
    team_paper / team_code  the limits the team agreed on 11/26, on the team's
            shared data (data/team, from benchmark-datasets.zip; MATH-500 is the
            same 500 items, BB-Easy is 500 items instead of the fixture's 240):
              - parent max_iterations 10 on every set (v1.3.0's default; the
                paper gives no per-set value);
              - tool calls capped per item: MATH 10, BB 15, ARC 8, LME 5, SQA 3
                (Table 50), one count shared by the parent and its sub-agents.
                Runs before 2026-11-30 used BB 10 and counted the parent only
                (identity without "tool_cap_scope"), so those cells are not resumed: rerun into
                another --results folder (results_team2);
              - team_paper = paper_v2 otherwise (children 10 // 2 = 5);
                team_code = public_on otherwise (children by v1.3.0 role: 5/8/5/3/5).
    team_raw  raw on the team's data (no tools, so the limits do not apply).
    team_paper2  team_paper with four more of the paper's settings (2026-11-30):
              - C(q) from Appendix D as printed (Tables 14-16 keyword lists, lowercase
                substring matching, as v0.2.10 did) instead of v1.3.0's analyzer;
              - C(q) of the question itself, not the harness's prompt around it;
              - failed tool calls retried per Table 50 (calculator/web/SimpleQA 3,
                code/memory 2) with T.3.5's 1-2-4 s backoff, not counted as calls;
              Not taken: Table 49's stop sequences "\n\nObservation:", "\n\nFinal Answer:".
                vLLM takes at most 4 stop strings, so they can only replace effGen's
                own four ("\nObservation:", "\nQuestion:", "\nHuman:", "\nUser:", the
                same in v0.2.10). Tried on 10 MATH items (2026-11-30): 28 of 41 replies
                wrote their own "Observation:" and some answers were cut at
                "Final Answer:" (2/10 correct vs 5/10 for team_paper), so effGen's own
                stops stay, as the paper's own release sent them.
    team_paper2_stop  team_paper2 with Table 49's two stop sequences sent in place of
            effGen's four, as 박지원, 여시형 and 이관우 ran their paper settings; run beside
            team_paper2 to measure what that one setting does.
    team_paper3  team_paper2_stop with the agent also given the question itself, not the
            harness prompt around it (Algorithm 1 runs the ReAct loop on p = phi(q, M),
            the q it scored). MATH-500 only differs: the harness's BB-Easy prompt is the
            question already. MATH's answer format stays in the system prompt.
    team_code_default  team_code with the public code's own generation settings: the
            harness defaults (live.py: temperature 0.1, top_p 0.95, 1,024 tokens, seed 42,
            context 16,384, 2 model-call retries) and no request rewriting, so effGen's
            per-stage values stand (sub-agents 0.3-0.7 by role with 1,024 tokens,
            decomposition 0.3 / 1,000, synthesis 0.6, +0.1 per retry). The team limits
            (10 iterations, shared tool cap) stay, as in team_code.

The same for all three: model and server, sample file, scorer, and the
generation settings of Tables 49/71. effGen changes settings by itself on some
calls (temperature +0.1 on a retry, 0.3-0.7 and 1,024 tokens in sub-agents, 0.6
in synthesis, top_k never sent), so they are set on every outgoing request.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import shutil
import sys
import threading
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
KIT = HERE.parent
REPO = Path(os.environ.get("EFFGEN_REPO", KIT / "effGen")).resolve()
DATA = Path(os.environ.get("KIT_DATA_DIR", KIT / "data")).resolve()
os.environ["AGENTLOOP_DATA_DIR"] = str(DATA)
sys.path[:0] = [str(REPO), str(KIT)]

import httpx  # noqa: E402

from tests.benchmarks.agentloop import live  # noqa: E402

MODEL = "Qwen/Qwen2.5-3B-Instruct"  # --model replaces it (other Qwen2.5 sizes)


SIZE_OVERRIDE: str | None = None  # --paper-size: set the tier instead of reading it from the name


def paper_size(model: str) -> str:
    """Definition 3.1: TINY < 1B <= SMALL < 3B <= MEDIUM < 7B <= LARGE, from the name.
    --paper-size overrides it (e.g. Qwen2.5-7B at MEDIUM, as v1.3.0's own
    create_optimizer_for_model maps "7b", to separate size from tier)."""
    if SIZE_OVERRIDE:
        return SIZE_OVERRIDE
    m = re.search(r"(\d+(?:\.\d+)?)[bB]", model.split("/")[-1])
    b = float(m.group(1)) if m else 3.0
    return "TINY" if b < 1 else "SMALL" if b < 3 else "MEDIUM" if b < 7 else "LARGE"
#: Appendix Table 49 and Table 71.
GENERATION = {"temperature": 0.0, "top_p": 0.9, "top_k": 50,
              "repetition_penalty": 1.0, "max_tokens": 2048, "seed": 42}
#: Table 50, "Max Tool Calls". The loop needs one more turn to write the answer.
MAX_TOOL_CALLS = {"math500": 10, "bb_easy": 15, "simpleqa": 3, "longmemeval": 5, "arc_c": 8}
MAX_RETRIES = 3          # Y.5
TIMEOUT_S = 300.0        # T.3.4
CONTEXT = 32768          # 4.1 "maximum context per model"
#: paper_auto: the paper system with the public code's tool-call setting (auto), so
#: paper vs paper_auto differs only in the call format, paper_auto vs public only in
#: the system-prompt compression (routing never splits, memory carries nothing).
SYSTEMS = ("raw", "paper", "public", "paper_auto", "public_on", "paper_med", "paper_v2",
           "team_paper", "team_code", "team_raw", "team_paper2", "team_paper2_stop", "team_paper3",
           "team_code_default")
RAW = ("raw", "team_raw")
#: team_*: tool-call cap per item and one max_iterations for every set (docstring).
TEAM_TOOL_CALLS = {"math500": 10, "bb_easy": 15, "simpleqa": 3, "longmemeval": 5, "arc_c": 8}
TEAM_ITERATIONS = 10
#: team_paper2: Table 50 "Max Retries" by category, and Table 49's stop sequences.
TEAM_TOOL_RETRIES = {"math500": 3, "bb_easy": 2, "simpleqa": 3, "longmemeval": 2, "arc_c": 3}
PAPER_STOPS = ["\n\nObservation:", "\n\nFinal Answer:"]

#: SimpleQA search for the two EffGen systems. The harness's web_search (ddgs,
#: no key) is blocked on the server, so the same tool name, schema and output
#: format are served from Tavily's keyed API. 3 results, as the harness asks for;
#: basic depth and auto_parameters off keep it at 1 credit with no answer text.
SEARCH = {"backend": "tavily", "search_depth": "basic", "max_results": 3, "topic": "general",
          "chunks_per_source": 1, "include_answer": False, "include_raw_content": False,
          "include_images": False, "auto_parameters": False}
TAVILY_URL = os.environ.get("TAVILY_BASE_URL", "https://api.tavily.com").rstrip("/") + "/search"
SEARCH_LIMIT = int(os.environ.get("TAVILY_MAX_REQUESTS", "1600"))  # per cell; 500 items x 3 calls = 1,500
HALT = "Error: search halted"  # an item that met this is redone, not scored
#: Tavily's rate limit is per key, and the two EffGen cells share one key, so each
#: process spaces its requests (1.5 s each -> 80 a minute for both together).
MIN_INTERVAL_S = float(os.environ.get("TAVILY_MIN_INTERVAL", "1.5"))
RATE_LIMIT_RETRIES = 8  # a 429 is our quota, not a tool failure: wait it out longer
#: Failures that come from our side (quota, network, Tavily's servers), not from the
#: query. Records that met one before this was handled are redone, not scored.
TRANSIENT = re.compile(r"Error: search failed \((HTTP Error (429|5\d\d)|<urlopen error|[^)]*timed out)")


class TavilySearch:
    """web_search over Tavily, retried as in Appendix T.3.5 (1 s, 2 s, 4 s).

    Uses urllib, not httpx: the harness counts every httpx request in a sample as
    a model call, and a search is not one.
    """

    def __init__(self, halt_marker: Path) -> None:
        self.key = os.environ.get("TAVILY_API_KEY", "").strip()
        self.marker = halt_marker
        self.lock = threading.Lock()
        self.counts = Counter()
        self.next_slot = 0.0

    def _pace(self) -> None:
        with self.lock:
            now = time.monotonic()
            at = max(now, self.next_slot)
            self.next_slot = at + MIN_INTERVAL_S
        time.sleep(at - now)

    def _post(self, query: str) -> dict:
        import urllib.error
        import urllib.request

        body = json.dumps({"query": query, **{k: v for k, v in SEARCH.items() if k != "backend"}})
        req = urllib.request.Request(TAVILY_URL, data=body.encode(), method="POST", headers={
            "Authorization": f"Bearer {self.key}", "Content-Type": "application/json"})
        attempt = rate_limited = 0
        while True:
            wait = 2 ** attempt
            self._pace()
            try:
                with urllib.request.urlopen(req, timeout=60) as r:
                    return json.loads(r.read())
            except urllib.error.HTTPError as e:
                with self.lock:
                    self.counts[f"http_{e.code}"] += 1
                if e.code in (401, 432, 433):  # bad key, plan or pay-as-you-go limit
                    self.halt(f"Tavily HTTP {e.code}: {e.read()[:200]!r}")
                    raise
                if e.code == 429:
                    rate_limited += 1
                    if rate_limited > RATE_LIMIT_RETRIES:
                        raise
                    wait = min(60.0, max(2.0 ** rate_limited, float(e.headers.get("Retry-After") or 0)))
                    time.sleep(wait)
                    continue  # does not use up the tool-failure retries
                if e.code < 500 or attempt == MAX_RETRIES:
                    raise
            except (urllib.error.URLError, TimeoutError):
                with self.lock:
                    self.counts["transport_error"] += 1
                if attempt == MAX_RETRIES:
                    raise
            time.sleep(wait)
            attempt += 1

    def halt(self, why: str) -> None:
        with self.lock:
            if not self.marker.exists():
                self.marker.write_text(f"{time.ctime()} {why}\n")

    def __call__(self, query: str) -> str:
        q = str(query).strip()
        if not q:
            return "Error: empty query"
        with self.lock:
            stop = self.marker.exists() or self.counts["requests"] >= SEARCH_LIMIT
            if not stop:
                self.counts["requests"] += 1
        if stop:  # halt() takes the lock itself
            self.halt("request limit for this cell reached")
            return f"{HALT} (no credits left for this run; the item will be redone)"
        try:
            hits = self._post(q).get("results") or []
        except Exception as exc:
            if self.marker.exists():
                return f"{HALT} ({type(exc).__name__}; the item will be redone)"
            msg = f"Error: search failed ({exc})"
            if TRANSIENT.match(msg):  # our quota or network: redo the item, do not score it
                with self.lock:
                    self.counts["transient_redo"] += 1
                return f"{HALT} ({exc}; the item will be redone)"
            return msg
        if not hits:
            return "No results found."
        # Same layout as the harness's web_search.
        return "\n\n".join(f"[Result {i}] {h.get('title', '')}\n{(h.get('content') or '')[:500]}"
                           for i, h in enumerate(hits, 1))


def purge_failed_searches(cache_dir: Path) -> int:
    """A cached failure would be replayed for the same query; drop it first."""
    gone = 0
    for f in cache_dir.glob("web_search-*.json"):
        try:  # the other EffGen cell may be purging the same folder
            if json.loads(f.read_text())["result"].startswith(("Error", HALT)):
                f.unlink(missing_ok=True)
                gone += 1
        except (FileNotFoundError, json.JSONDecodeError):
            pass
    return gone


def drop_halted_items(records: Path) -> int:
    """Items that met the halt or a transient search failure are removed, so the next run redoes them."""
    rows = records.read_text(encoding="utf-8").splitlines(keepends=True)
    keep = [r for r in rows if HALT not in r and not TRANSIENT.search(r)]
    records.write_text("".join(keep), encoding="utf-8")
    return len(rows) - len(keep)


class Wire:
    """Sets GENERATION on every chat request and notes what was asked for."""

    def __init__(self, invalid_marker: Path, log_path: Path | None = None) -> None:
        self.marker = invalid_marker
        self.lock = threading.Lock()
        self.seen = Counter()
        self.requested = Counter()
        self.log_path = log_path  # --wire-log: every chat request's tail and the raw reply
        self.unify = True  # False (team_code_default): send effGen's own settings as they are
        self.extra_stop: list[str] = []  # team_paper2: Table 49's stop sequences, sent instead of effGen's

    def log(self, request, response) -> None:
        """Appends the last request messages and the raw reply, before effGen parses it."""
        if self.log_path is None or not request.url.path.endswith("/chat/completions"):
            return
        try:
            body = json.loads(request.content)
            if body.get("stream"):
                return
            reply = response.json()
            row = {"t": time.time(), "native_tools": bool(body.get("tools")),
                   "request_tail": body.get("messages", [])[-3:],
                   "reply": reply.get("choices", [{}])[0]}
        except Exception as exc:  # never let the log break a run
            row = {"t": time.time(), "log_error": f"{type(exc).__name__}: {exc}"}
        with self.lock, open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    def rewrite(self, module, request):
        if not request.url.path.endswith("/chat/completions"):
            return request
        body = json.loads(request.read())
        asked = {k: body.get(k) for k in GENERATION}
        if asked["max_tokens"] is None:
            asked["max_tokens"] = body.get("max_completion_tokens")
        with self.lock:
            self.seen["requests"] += 1
            self.seen["with_native_tools" if body.get("tools") else "without_native_tools"] += 1
            self.requested[json.dumps(asked, sort_keys=True)] += 1
        if not self.unify:  # counted above; sent exactly as effGen built it
            return request
        body.pop("max_completion_tokens", None)
        body.update(GENERATION)
        if self.extra_stop:  # replaces effGen's own list: vLLM takes at most 4 stop strings
            body["stop"] = list(self.extra_stop)
        headers = [(k, v) for k, v in request.headers.multi_items() if k.lower() != "content-length"]
        return module.Request(request.method, request.url, headers=headers,
                              content=json.dumps(body).encode(), extensions=request.extensions)

    def unreachable(self, exc) -> None:
        with self.lock:
            self.seen["connect_errors"] += 1
            self.marker.write_text(f"{time.ctime()} {type(exc).__name__}: {exc}\n")

    def install(self, port: int) -> None:
        # Must run before live.timing.install(), which then wraps these.
        for name in ("httpx", "httpx2"):
            try:
                module = __import__(name)
            except ImportError:
                continue
            send, asend = module.Client.send, module.AsyncClient.send

            def patched(client, request, _m=module, _send=send, **kw):
                if request.url.port != port:
                    return _send(client, request, **kw)
                try:
                    sent = self.rewrite(_m, request)
                    response = _send(client, sent, **kw)
                    if self.log_path is not None and not kw.get("stream"):
                        response.read()
                        self.log(sent, response)
                    return response
                except _m.ConnectError as exc:
                    self.unreachable(exc)
                    raise

            async def apatched(client, request, _m=module, _send=asend, **kw):
                if request.url.port != port:
                    return await _send(client, request, **kw)
                try:
                    sent = self.rewrite(_m, request)
                    response = await _send(client, sent, **kw)
                    if self.log_path is not None and not kw.get("stream"):
                        await response.aread()
                        self.log(sent, response)
                    return response
                except _m.ConnectError as exc:
                    self.unreachable(exc)
                    raise

            module.Client.send, module.AsyncClient.send = patched, apatched


class RawModel:
    """Direct prompting."""

    def __init__(self, builder) -> None:
        self.plan = builder.plan
        self.system = builder.benchmark.system_prompt(False)

    def run(self, task: str):
        body = {"model": self.plan.model, **GENERATION,
                "messages": [{"role": "system", "content": self.system},
                             {"role": "user", "content": task}]}
        url = self.plan.base_url.rstrip("/") + "/chat/completions"
        with httpx.Client(timeout=self.plan.timeout_s) as client:
            for attempt in range(self.plan.max_retries + 1):
                try:
                    reply = client.post(url, json=body)
                    reply.raise_for_status()
                    break
                except (httpx.TransportError, httpx.HTTPStatusError):
                    if attempt == self.plan.max_retries:
                        raise
                    time.sleep(2 ** attempt)
        choice = reply.json()["choices"][0]
        reason = "final_answer" if choice.get("finish_reason") == "stop" else choice.get("finish_reason")
        return SimpleNamespace(output=choice["message"].get("content") or "", success=True,
                               tool_calls=[], metadata={"reason": reason})


def factory_for(system: str):
    if system == "public":
        return None  # live.py then builds the repository's own agent
    if system == "raw":
        return RawModel
    from components_on import make_factory

    if system == "public_on":
        return make_factory("sys", "auto", "auto")
    if system == "paper_med":
        return make_factory("sys", "react", "paper-q", size="MEDIUM")
    if system == "paper_v2":
        return make_factory("sys", "react", "paper-q", size="MEDIUM", memory="MEDIUM",
                            paper_extras=True)
    if system.startswith("team_"):
        raise ValueError("team systems take a tool cap: use team_factory")
    return make_factory("sys", "auto" if system == "paper_auto" else "react", "paper-q")


def team_factory(system: str, bench: str):
    from components_on import make_factory

    if system == "team_raw":
        return RawModel
    cap = TEAM_TOOL_CALLS[bench]
    size = paper_size(MODEL)
    if system in ("team_paper2", "team_paper2_stop", "team_paper3"):
        return make_factory("sys", "react", "paper-q", size=size, memory=size,
                            paper_extras=True, tool_cap=cap, tool_retries=TEAM_TOOL_RETRIES[bench],
                            paper_scorer=True, questions=question_map(bench),
                            solve_question=system == "team_paper3")
    if system == "team_paper":
        return make_factory("sys", "react", "paper-q", size=size, memory=size,
                            paper_extras=True, tool_cap=cap)
    return make_factory("sys", "auto", "auto", tool_cap=cap)  # as public_on


def question_map(bench: str) -> dict:
    """The prompt the harness sends for each team sample -> that sample's question."""
    path = DATA / "team" / f"{bench}.jsonl"
    benchmark = live.load_benchmark(bench)
    return {benchmark.user_prompt(s, True): s.question
            for s in live.load_samples(bench, path, None, 0)}


def preflight(bench: str, system: str, base_url: str) -> None:
    served = httpx.get(base_url + "/models", timeout=15).json()["data"]
    ours = next((m for m in served if m["id"] == MODEL), None)
    if ours is None:
        sys.exit(f"{base_url} does not serve {MODEL}")
    if ours.get("max_model_len") not in (None, CONTEXT):
        sys.exit(f"{base_url}: max_model_len {ours['max_model_len']}, expected {CONTEXT}")
    if system not in RAW and bench == "arc_c":
        found = live.TOOLS["knowledge_search"].call(query="plants photosynthesis energy")
        if found.startswith("Error"):
            sys.exit(f"knowledge_search is not working: {found}")
    if system not in RAW and bench == "simpleqa":
        if not os.environ.get("TAVILY_API_KEY", "").strip():
            sys.exit("TAVILY_API_KEY is not set (rerun/README.md, SimpleQA)")
        import tempfile

        marker = Path(tempfile.mkdtemp()) / "halt"
        probe = TavilySearch(marker)  # one credit
        try:
            hits = probe._post("Canberra capital of Australia").get("results")
        except Exception as exc:
            why = marker.read_text().strip() if marker.exists() else str(exc)
            sys.exit(f"Tavily check failed: {why}")
        if not hits:
            sys.exit("Tavily check returned no results")


def prepare_cell(out: Path, identity: dict) -> None:
    """Never resume over invalid records or over records made under other conditions."""
    if (out / "INVALID").exists():
        aside = out.parent.parent.parent.parent / "_invalid" / f"{out.parent.name}-{out.name}-{int(time.time())}"
        aside.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(out), str(aside))
        print(f"server was lost during the last try; set aside to {aside}")
    out.mkdir(parents=True, exist_ok=True)
    stamp = out / "identity.json"
    if stamp.exists() and json.loads(stamp.read_text()) != identity:
        sys.exit(f"{out} was made under other conditions; use another results folder")
    stamp.write_text(json.dumps(identity, indent=2))


def main() -> None:
    global MODEL, SIZE_OVERRIDE
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", required=True, choices=SYSTEMS)
    ap.add_argument("--bench", required=True, choices=list(MAX_TOOL_CALLS))
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--model", default=MODEL, help="served model id; team_* paper settings size by Definition 3.1")
    ap.add_argument("--paper-size", default=None, choices=["TINY", "SMALL", "MEDIUM", "LARGE"],
                    help="optimizer / Table 28 memory tier for team_* paper settings, instead of the one Definition 3.1 gives the model")
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--ids", default=None,
                    help="comma-separated sample ids: run only these (use a separate --results)")
    ap.add_argument("--wire-log", action="store_true",
                    help="write each chat request's tail and the raw model reply to wire_log.ndjson (not .jsonl: analyze.load reads every .jsonl as records)")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--results", default=str(KIT / "results_rerun"))
    args = ap.parse_args()
    MODEL = args.model
    SIZE_OVERRIDE = args.paper_size

    base_url = f"http://127.0.0.1:{args.port}/v1"
    preflight(args.bench, args.system, base_url)
    team = args.system.startswith("team_")
    samples = DATA / ("team" if team else "rerun") / f"{args.bench}.jsonl"
    if not samples.exists():
        how = "rerun/make_team_samples.py <benchmark-datasets.zip>" if team else "rerun/make_samples.py"
        sys.exit(f"missing {samples}: run {how}")

    root = Path(args.results).resolve()
    if args.ids:
        wanted = set(args.ids.split(","))
        rows = [x for x in samples.read_text(encoding="utf-8").splitlines()
                if x.strip() and json.loads(x)["sample_id"] in wanted]
        missing = wanted - {json.loads(x)["sample_id"] for x in rows}
        if missing:
            sys.exit(f"--ids not in {samples}: {sorted(missing)}")
        subset = root / "_subsets" / f"{args.bench}_{args.system}.jsonl"
        subset.parent.mkdir(parents=True, exist_ok=True)
        subset.write_text("\n".join(rows) + "\n", encoding="utf-8")
        samples = subset
    out = root / MODEL.replace("/", "_") / args.bench / args.system
    steps = TEAM_ITERATIONS if team else MAX_TOOL_CALLS[args.bench] + 1
    code_default = args.system == "team_code_default"
    #: team_code_default: the harness's own defaults instead of Tables 49/71 and Y.5.
    gen = ({"temperature": live.DEFAULT_TEMPERATURE, "top_p": live.DEFAULT_TOP_P,
            "max_tokens": live.DEFAULT_MAX_TOKENS, "seed": live.DEFAULT_SEED} if code_default
           else GENERATION)
    context = live.DEFAULT_CONTEXT_LENGTH if code_default else CONTEXT
    retries = live.DEFAULT_MAX_RETRIES if code_default else MAX_RETRIES
    searches = args.bench == "simpleqa" and args.system not in RAW
    identity = {
        "system": args.system, "model": MODEL, "generation": gen, "max_steps": steps,
        "samples_sha256": hashlib.sha256(samples.read_bytes()).hexdigest(),
        "effgen_revision": live._head_revision(),
    }
    if searches:
        identity["search"] = SEARCH
    if args.system == "paper_v2":
        from components_on import MEMORY_T28
        identity["memory_config"] = MEMORY_T28["MEDIUM"]
        identity["paper_extras"] = {"math500_tools": ["calculator", "python_exec"],
                                    "child_max_iterations": steps // 2}
    if team and args.system != "team_raw":
        identity["tool_call_limit"] = TEAM_TOOL_CALLS[args.bench]
        identity["tool_cap_scope"] = "parent+sub-agents"
        if args.system in ("team_paper", "team_paper2", "team_paper2_stop", "team_paper3"):
            from components_on import MEMORY_T28
            identity["memory_config"] = MEMORY_T28[paper_size(MODEL)]
            identity["paper_extras"] = {"math500_tools": ["calculator", "python_exec"],
                                        "child_max_iterations": steps // 2}
            if paper_size(MODEL) != "MEDIUM" or SIZE_OVERRIDE:
                identity["paper_size"] = paper_size(MODEL)
    if code_default:
        identity["generation_forced"] = False
        identity["context_length"], identity["max_retries"] = context, retries
    if args.system in ("team_paper2", "team_paper2_stop", "team_paper3"):
        identity["paper_strict"] = {"scorer": "Appendix D Tables 14-16, substring",
                                    "scored_text": "question",
                                    "stop": (PAPER_STOPS if args.system in ("team_paper2_stop", "team_paper3")
                                             else "effGen's own"),
                                    "tool_retries": TEAM_TOOL_RETRIES[args.bench]}
    if args.system == "team_paper3":
        identity["paper_strict"]["agent_input"] = "question"
    prepare_cell(out, identity)
    wire = Wire(out / "INVALID", out / "wire_log.ndjson" if args.wire_log else None)
    if args.system in ("team_paper2_stop", "team_paper3"):
        wire.extra_stop = PAPER_STOPS
    if code_default:
        wire.unify = False
    wire.install(args.port)
    search = None
    if searches:
        import dataclasses

        (out / "SEARCH_HALTED").unlink(missing_ok=True)
        if (out / "records.jsonl").exists():
            redo = drop_halted_items(out / "records.jsonl")
            print(f"simpleqa/{args.system}: {redo} items that met a search stop or a transient "
                  "search failure are redone", flush=True)
        cache = root / "_tool_cache"
        cache.mkdir(parents=True, exist_ok=True)
        purge_failed_searches(cache)
        search = TavilySearch(out / "SEARCH_HALTED")
        live.TOOLS["web_search"] = dataclasses.replace(live.TOOLS["web_search"], func=search)
        args.concurrency = min(args.concurrency, 4)  # the free plan allows 100 requests a minute
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    outcome = live.run_cell(live.LiveRun(
        bench=args.bench, model=MODEL, base_url=base_url, out_dir=out,
        n=args.n, concurrency=args.concurrency, max_steps=steps,
        temperature=gen["temperature"], top_p=gen["top_p"],
        max_tokens=gen["max_tokens"], seed=gen["seed"],
        context_length=context, timeout_s=TIMEOUT_S, max_retries=retries,
        capture_prompts=True,  # keeps the trajectory with every record
        samples_path=samples, label=args.system,
        agent_factory=team_factory(args.system, args.bench) if team else factory_for(args.system),
        tool_cache_dir=(root / "_tool_cache") if searches else None,
    ))
    if wire.seen["requests"]:  # a resume with nothing left sends nothing
        (out / "wire.json").write_text(json.dumps(
            {"counts": wire.seen, "asked_before_unifying": wire.requested,
             "sent": GENERATION if wire.unify else "effGen's own (not rewritten)", "search": dict(search.counts) if search else None}, indent=2))
    if search is not None and (out / "SEARCH_HALTED").exists():
        redo = drop_halted_items(out / "records.jsonl")
        purge_failed_searches(root / "_tool_cache")
        sys.exit(f"simpleqa/{args.system}: search stopped ({(out / 'SEARCH_HALTED').read_text().strip()}); "
                 f"{redo} items set to be redone; run again when credits are available")
    if search is not None and search.counts["transient_redo"]:
        redo = drop_halted_items(out / "records.jsonl")
        purge_failed_searches(root / "_tool_cache")
        sys.exit(f"simpleqa/{args.system}: {redo} items met a search the API would not serve "
                 f"(rate limit or network); they are set to be redone; run again")
    if (out / "INVALID").exists():
        sys.exit(f"{args.bench}/{args.system}: the model server was unreachable; "
                 "the cell is invalid and will be redone on the next run")
    s = outcome.summary
    if s["state"] != "done":
        sys.exit(f"{args.bench}/{args.system}: {s['error']}")
    print(f"{args.bench}/{args.system}: {s['accuracy']:.2f}% on {s['completed']} "
          f"(errors={s['errors']})")


if __name__ == "__main__":
    main()
