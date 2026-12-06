"""How much did public_on decompose, and was its drop the decomposition? Written by us.

Measured per item from the record itself: a decomposed run's trace (attempt.messages)
holds a ``task_decomposition`` event with the number of subtasks and the strategy;
its stop_reason is ``sub_agent_failed`` when no subtask answered.

paper_auto and public_on differ only in the routing rule (paper tau = 7: nothing split;
v1.3.0 AUTO: some items split). The yes/no part of the AUTO router (complexity +
_should_use_sub_agents) needs no model, so it is recomputed here per item on the exact
task the harness sends, and checked against the counts in public_on/routing.jsonl.
Then every system is scored on the split and the unsplit items separately.

    .venv-effgen/bin/python rerun/split.py > logs/rerun/split.txt
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from deep import BENCHES, DATA, ROOT, Judge, calls, load, mcnemar, no_final, ok  # noqa: E402
from analyze import GAVE_UP  # noqa: E402

SYSTEMS = ("raw", "paper", "public", "paper_auto", "public_on")
MODEL_DIR = "Qwen_Qwen2.5-3B-Instruct"


def cut(s, n, tail=False):
    s = str(s if s is not None else "").strip().replace("\n", " ⏎ ")
    return s if len(s) <= n else ("…" + s[-n:] if tail else s[:n] + "…")


def pct(rows):
    return f"{100 * sum(map(ok, rows)) / len(rows):5.1f} (n={len(rows)})" if rows else "    - (n=0)"


def decomp(r):
    """(subtasks, strategy) if this record's run was decomposed, else None."""
    for m in (r.get("attempt") or {}).get("messages") or []:
        if isinstance(m, dict) and m.get("type") == "task_decomposition":
            d = m.get("data") or {}
            return d.get("num_subtasks"), d.get("strategy")
    return None


def mean(xs):
    xs = [x for x in xs if x is not None]
    return f"{sum(xs) / len(xs):.1f}" if xs else "-"


def main() -> None:
    from effgen.core.router import SubAgentRouter
    from components_on import _optimizer

    router = SubAgentRouter()
    for b, label in BENCHES.items():
        j = Judge(b)
        bench = j.scorer
        ctx = {"system_prompt": _optimizer().optimize(bench.system_prompt(True)).optimized_prompt}
        split = {}
        for sid, s in j.samples.items():
            task = bench.user_prompt(s, True)
            split[sid] = bool(router._should_use_sub_agents(router.complexity_analyzer.analyze(task, ctx), task))
        log = Path(ROOT) / MODEL_DIR / b / "public_on" / "routing.jsonl"
        rows = [json.loads(x) for x in log.read_text().splitlines() if x.strip()] if log.exists() else []
        print(f"\n===== {label}: split {sum(split.values())}/{len(split)} recomputed | routing.jsonl "
              f"{sum(r['sub_agents'] for r in rows)}/{len(rows)} logged "
              f"(lines > items when retried items were logged twice)")
        if rows:
            st = Counter(r["strategy"] for r in rows if r["sub_agents"])
            n_sub = [r["num_sub_agents"] for r in rows if r["sub_agents"] and r["num_sub_agents"] is not None]
            print("  strategies:", dict(st), "| mean sub-agents:",
                  f"{sum(n_sub) / len(n_sub):.1f}" if n_sub else "-")

        d = {s: load(ROOT, b, s) for s in SYSTEMS}
        on = d["public_on"]
        real = {i: decomp(r) for i, r in on.items()}
        done = [i for i in on if real[i]]
        print("  decomposed items by system (trace): " + "  ".join(
            f"{s}={sum(bool(decomp(r)) for r in d[s].values())}/{len(d[s])}" for s in SYSTEMS if s != "raw"))
        att = lambda i, k: (on[i].get("attempt") or {}).get(k)
        print(f"  decomposed (trace): {len(done)}/{len(on)} | router said split but ran single "
              f"(decomposition failed → fallback): {sum(split.get(i, False) and not real[i] for i in on)} | "
              f"split without the router saying so: {sum(bool(real[i]) and not split.get(i, False) for i in on)}")
        if done:
            n = Counter(real[i][0] for i in done)
            print(f"  subtasks per decomposed item: mean {mean([real[i][0] for i in done])}, "
                  f"distribution {dict(sorted(n.items(), key=lambda kv: (kv[0] is None, kv[0] or 0)))}")
            print(f"  strategy: {dict(Counter(real[i][1] for i in done))}")
            print(f"  no subtask answered (sub_agent_failed): {sum(att(i, 'stop_reason') == 'sub_agent_failed' for i in done)}"
                  f" | run error: {sum(bool(att(i, 'error')) for i in done)}")
            rest = [i for i in on if not real[i]]
            for name, ids in (("decomposed", done), ("single", rest)):
                print(f"  cost {name:<10} n={len(ids):<4} llm calls {mean([att(i, 'llm_calls') for i in ids])}"
                      f"  tokens {mean([att(i, 'total_tokens') for i in ids])}"
                      f"  latency {mean([att(i, 'latency_s') for i in ids])}s")
        for grp, want in (("decomposed", True), ("not decomposed", False)):
            ids = [i for i in on if bool(real[i]) is want and all(i in d[s] for s in SYSTEMS)]
            print(f"  [{grp}] " + "  ".join(f"{s}={pct([d[s][i] for i in ids])}" for s in SYSTEMS))
            if ids:
                x = sum(ok(d["paper_auto"][i]) and not ok(d["public_on"][i]) for i in ids)
                y = sum(ok(d["public_on"][i]) and not ok(d["paper_auto"][i]) for i in ids)
                nf = sum(no_final(d["public_on"][i], b) for i in ids)
                nf0 = sum(no_final(d["paper_auto"][i], b) for i in ids)
                gu = sum(bool(GAVE_UP.search(d["public_on"][i].get("output") or "")) for i in ids)
                gu0 = sum(bool(GAVE_UP.search(d["paper_auto"][i].get("output") or "")) for i in ids)
                ln = sum(len(d["public_on"][i].get("output") or "") for i in ids) / len(ids)
                ln0 = sum(len(d["paper_auto"][i].get("output") or "") for i in ids) / len(ids)
                print(f"      paper_auto→public_on lost {x}, gained {y}, p={mcnemar(x, y):.3g} | "
                      f"no answer format {nf0}→{nf} | says-not-found {gu0}→{gu} | "
                      f"output chars {ln0:.0f}→{ln:.0f}")

        # one real example: decomposed, paper_auto right, public_on wrong, shortest question
        cand = [i for i in on if real[i] and i in d["paper_auto"]
                and ok(d["paper_auto"][i]) and not ok(d["public_on"][i])]
        cand.sort(key=lambda i: (len(d["public_on"][i]["question"]), i))
        for i in cand[:1]:
            a, r = d["paper_auto"][i], d["public_on"][i]
            q = r["question"]
            if "\n\nQuestion: " in q:
                q = "[history …] Question: " + q.rsplit("\n\nQuestion: ", 1)[1]
            print(f"  -- example {i}\n     Q: {cut(q, 500)}\n     GOLD: {cut(r['ground_truth'], 150)}")
            print(f"     paper_auto pred={cut(a.get('prediction'), 100)!r}")
            print(f"     public_on  pred={cut(r.get('prediction'), 100)!r}  subtasks={real[i][0]} "
                  f"strategy={real[i][1]}  llm calls={(r.get('attempt') or {}).get('llm_calls')}")
            print(f"     public_on output: {cut(r.get('output'), 700, tail=True)}")


if __name__ == "__main__":
    main()
