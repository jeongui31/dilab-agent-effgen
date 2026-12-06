"""Pilot: reason first, then let the tool only re-compute the model's own steps.

Outside effGen, straight to the vLLM server, with the harness's own prompts, python_exec
tool and scorers. Same generation as Table 49 (temperature 0, top_p 0.9, 2,048 tokens,
seed 42). Per item:

  1 solve      the Raw prompt (system_prompt(False), user_prompt): a natural-language
               solution with a \\boxed{} answer a1.                         (= Raw)
  2 tool       variant "compute": write Python that re-computes the calculations of
               THAT solution, as written, and prints the final value it leads to.
               variant "solve":   write Python that solves the problem (the agent habit
               of handing the problem to code), and prints the answer.
  3 decide     tool value t agrees with a1 (the harness scorer, t given as \\boxed{t}
               against a1)  -> answer a1.
               otherwise    -> show the solution, the code and t; the model checks the
               calculation and writes the final \\boxed{} answer.

Reported per variant: accuracy (Raw = step 1 alone), how often tool and solution agree,
what happened on disagreement, and tokens per item.

    .venv-effgen/bin/python rerun/pilot_rf.py --port 8001 --bench math500 --every 5
    .venv-effgen/bin/python rerun/pilot_rf.py --port 8001 --bench bb_easy --every 5
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

KIT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(KIT / "effGen"), str(KIT)]

import httpx  # noqa: E402

from tests.benchmarks.agentloop import live  # noqa: E402
from tests.benchmarks.agentloop.harness.tools.builtin import python_exec  # noqa: E402
from tests.benchmarks.agentloop.harness.types import Sample  # noqa: E402

GEN = {"temperature": 0.0, "top_p": 0.9, "top_k": 50, "repetition_penalty": 1.0,
       "max_tokens": 2048, "seed": 42}
CODE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.S)

COMPUTE_PROMPT = (
    "Below is a problem and a solution written for it.\n\n"
    "PROBLEM:\n{q}\n\nSOLUTION:\n{sol}\n\n"
    "Write one short Python program that re-does the calculations of THIS solution exactly "
    "as the solution sets them up (same numbers, same formulas, same steps; do not look for "
    "a different method and do not change the setup). The program must print only the final "
    "value the solution's steps lead to. Reply with the program in one ```python block."
)
SOLVE_PROMPT = (
    "PROBLEM:\n{q}\n\n"
    "Write one short Python program that solves this problem and prints only the final "
    "answer. Reply with the program in one ```python block."
)
DECIDE_PROMPT = (
    "PROBLEM:\n{q}\n\nYOUR SOLUTION:\n{sol}\n\n"
    "A program re-checking the calculations was run:\n```python\n{code}\n```\nIt printed: {t}\n\n"
    "Your solution's answer and the program's output differ. Check where the difference comes "
    "from. If an arithmetic or counting step in your solution is wrong, correct it; if the "
    "program set the problem up wrongly, keep your reasoning. Then give the final answer in "
    "\\boxed{{}}."
)


class Client:
    def __init__(self, port: int, model: str) -> None:
        self.url = f"http://127.0.0.1:{port}/v1/chat/completions"
        self.model = model
        self.http = httpx.Client(timeout=300)
        self.lock = threading.Lock()

    def chat(self, messages) -> tuple[str, int]:
        body = {"model": self.model, "messages": messages, **GEN}
        for attempt in range(3):
            try:
                r = self.http.post(self.url, json=body)
                r.raise_for_status()
                break
            except httpx.HTTPError:
                if attempt == 2:
                    raise
        d = r.json()
        u = d.get("usage") or {}
        return d["choices"][0]["message"].get("content") or "", int(u.get("total_tokens") or 0)


def last_line(text: str) -> str:
    lines = [x.strip() for x in str(text).strip().splitlines() if x.strip()]
    return lines[-1] if lines else ""


def run_item(cli: Client, bench, s: Sample, variant: str) -> dict:
    system = bench.system_prompt(False)
    user = bench.user_prompt(s, False)
    sol, tok1 = cli.chat([{"role": "system", "content": system}, {"role": "user", "content": user}])
    raw_ok, a1 = bench.score(s, sol)
    rec = {"sample_id": s.sample_id, "raw_correct": bool(raw_ok), "a1": str(a1), "tokens": tok1}
    q = s.question if not s.context else f"{s.context}\n\n{s.question}"
    prompt = (COMPUTE_PROMPT.format(q=q, sol=sol) if variant == "compute" else SOLVE_PROMPT.format(q=q))
    reply, tok2 = cli.chat([{"role": "user", "content": prompt}])
    rec["tokens"] += tok2
    m = CODE.search(reply)
    code = m.group(1) if m else reply
    out = python_exec(code)
    t = last_line(out)
    rec["tool_error"] = out.startswith("Error") or out.startswith("(the program printed nothing")
    agree = False
    if not rec["tool_error"] and t:
        try:
            agree = bool(bench.score(Sample(s.sample_id, s.question, a1, s.context, s.meta), f"\\boxed{{{t}}}")[0])
        except Exception:
            agree = False
    rec["agree"] = agree
    rec["tool_value"] = t[:200]
    rec["tool_correct"] = bool(t) and bool(bench.score(s, f"\\boxed{{{t}}}")[0])
    if agree or rec["tool_error"] or not t:
        final = sol
        rec["path"] = "agree" if agree else "tool failed, kept solution"
    else:
        final, tok3 = cli.chat([{"role": "user", "content": DECIDE_PROMPT.format(q=q, sol=sol, code=code, t=t)}])
        rec["tokens"] += tok3
        rec["path"] = "decided"
    ok, pred = bench.score(s, final)
    rec["correct"] = bool(ok)
    rec["prediction"] = str(pred)
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--bench", default="math500")
    ap.add_argument("--every", type=int, default=5, help="take every k-th item of the team file")
    ap.add_argument("--variants", default="compute,solve")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--out", default=str(KIT / "results_pilot"))
    a = ap.parse_args()
    bench = live.load_benchmark(a.bench)
    samples = live.load_samples(a.bench, KIT / "data" / "team" / f"{a.bench}.jsonl", None, 0)[::a.every]
    cli = Client(a.port, a.model)
    out_dir = Path(a.out) / a.model.replace("/", "_") / a.bench
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"{a.bench}: {len(samples)} items (every {a.every}th), model {a.model}")
    for v in a.variants.split(","):
        with ThreadPoolExecutor(a.concurrency) as ex:
            recs = list(ex.map(lambda s: run_item(cli, bench, s, v), samples))
        (out_dir / f"{v}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs))
        n = len(recs)
        raw = sum(r["raw_correct"] for r in recs)
        fin = sum(r["correct"] for r in recs)
        agree = [r for r in recs if r["agree"]]
        dec = [r for r in recs if r["path"] == "decided"]
        failed = [r for r in recs if r["tool_error"]]
        print(f"\n-- variant {v}: Raw {100 * raw / n:.1f} -> final {100 * fin / n:.1f}   tokens/item {sum(r['tokens'] for r in recs) / n:.0f}")
        print(f"   tool agreed {len(agree)}, tool failed {len(failed)}, disagreed -> decided {len(dec)}")
        if dec:
            fix = sum(not r["raw_correct"] and r["correct"] for r in dec)
            hurt = sum(r["raw_correct"] and not r["correct"] for r in dec)
            print(f"   on disagreement: raw wrong -> fixed {fix}, raw right -> broken {hurt},"
                  f" tool value right {sum(r['tool_correct'] for r in dec)}/{len(dec)}")
        print(f"   tool value right overall {sum(r['tool_correct'] for r in recs)}/{n}")


if __name__ == "__main__":
    main()
