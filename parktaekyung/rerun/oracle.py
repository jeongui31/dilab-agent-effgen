"""How much a perfect per-item router between Raw and an EffGen setting could gain.
Reads records only; no model calls.

EffGen settings have 3 runs each (results_team2/3/4); Raw has one run (temperature 0).
For each item, p_agent = share of the 3 runs that got it right, p_raw = 0 or 1.

  always Raw / always agent   accuracy when every item goes one way (agent: 3-run mean)
  oracle                      mean over items of max(p_raw, p_agent): a router that knows
                              which side is better on average per item. With one Raw run
                              (p_raw 0 or 1) this equals picking the better side run by run.
  to agent                    items the expected oracle sends to the agent (p_agent > p_raw)
  tokens                      mean prompt+completion tokens per item, when every item goes
                              one way, and for the expected oracle (ties go to Raw)

Also an oracle over three options (Raw, paper setting, code setting).

    .venv-effgen/bin/python rerun/oracle.py
"""

from __future__ import annotations

import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analyze import load, ok  # noqa: E402

KIT = Path(__file__).resolve().parents[1]
ROOTS = ("results_team2", "results_team3", "results_team4")
SETTINGS = {"paper": "team_paper2_stop", "paper(code stops)": "team_paper2",
            "code": "team_code", "code(code gen)": "team_code_default"}


def raw_rows(bench: str) -> dict:
    if bench == "math500":
        return load(str(KIT / "results_rerun"), bench, "raw")
    for root in ("results_team2", "results_rerun"):
        rows = load(str(KIT / root), bench, "team_raw")
        if rows:
            return rows
    return {}


def tokens(r) -> float:
    a = r.get("attempt") or {}
    return float((a.get("prompt_tokens") or 0) + (a.get("completion_tokens") or 0))


def main() -> None:
    for bench in ("math500", "bb_easy"):
        raw = raw_rows(bench)
        runs = {k: [load(str(KIT / r), bench, s) for r in ROOTS] for k, s in SETTINGS.items()}
        runs = {k: v for k, v in runs.items() if all(v)}
        ids = sorted(set(raw).intersection(*[set(x) for v in runs.values() for x in v]))
        n = len(ids)
        p_raw = {i: float(ok(raw[i])) for i in ids}
        t_raw = {i: tokens(raw[i]) for i in ids}
        print(f"\n##### {bench}: {n} items | always Raw {100 * sum(p_raw.values()) / n:.1f}"
              f" | Raw tokens/item {st.mean(t_raw.values()):.0f}")
        print(f"{'setting':<18}{'always agent':>13}{'oracle':>9}{'to agent':>9}"
              f"{'tok agent':>10}{'tok oracle':>11}")
        p_ag = {}
        for k, rs in runs.items():
            p = {i: sum(ok(x[i]) for x in rs) / 3 for i in ids}
            p_ag[k] = p
            t = {i: st.mean(tokens(x[i]) for x in rs) for i in ids}
            always = 100 * sum(p.values()) / n
            exp = 100 * sum(max(p_raw[i], p[i]) for i in ids) / n
            to_agent = [i for i in ids if p[i] > p_raw[i]]
            tok_oracle = st.mean(t[i] if i in set(to_agent) else t_raw[i] for i in ids)
            print(f"{k:<18}{always:>13.1f}{exp:>9.1f}{len(to_agent):>9}"
                  f"{st.mean(t.values()):>10.0f}{tok_oracle:>11.0f}")
        if "paper" in p_ag and "code" in p_ag:
            best = {i: max(p_raw[i], p_ag["paper"][i], p_ag["code"][i]) for i in ids}
            pick = {i: max((p_raw[i], "raw"), (p_ag["code"][i], "code"), (p_ag["paper"][i], "paper"))[1]
                    for i in ids}
            share = {s: sum(v == s for v in pick.values()) for s in ("raw", "code", "paper")}
            print(f"oracle over Raw / paper / code: {100 * sum(best.values()) / n:.1f}"
                  f"  picks {share} (ties go to Raw, then code)")


if __name__ == "__main__":
    main()
