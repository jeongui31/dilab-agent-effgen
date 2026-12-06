"""Dump failed agent runs as readable text, to read by hand and find shared failure types.

Per benchmark and setting, up to --n items the agent got wrong (one run per item), losses
(Raw right, agent wrong) first, then items both got wrong. Each item: question, gold, Raw's
answer, every tool call (input and output), the agent's messages between calls, the final
output and the extracted answer, plus two plain checks:
  gold in tool text   MATH / BB: an output is the gold as a \\boxed answer (deep.Judge);
                      SimpleQA: the normalized gold is a substring of the normalized tool text;
                      ARC-C: the correct option's text is a substring of the tool text
  Raw right / wrong

Writes fail_dump/<bench>_<label>.txt and fail_dump.tgz.

    .venv-effgen/bin/python rerun/dump_fail.py
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import tarfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from deep import KIT, calls, meta  # noqa: E402  (first: deep puts the kit root on sys.path)
import analyze  # noqa: E402
from analyze import load, norm, ok  # noqa: E402
from why_math import make_judge, raw_rows  # noqa: E402

TEAM = "results_team2+results_team3+results_team4"
CELLS = [f"math500:{TEAM}:team_paper2_stop:paper", f"math500:{TEAM}:team_code:code",
         f"bb_easy:{TEAM}:team_paper2_stop:paper", f"bb_easy:{TEAM}:team_code:code",
         "simpleqa:results_rerun:paper", "simpleqa:results_rerun:public",
         "arc_c:results_rerun:paper", "arc_c:results_rerun:public"]


def cut(t, n) -> str:
    t = str(t if t is not None else "")
    return t if len(t) <= n else t[:n] + f" …[+{len(t) - n}]"


def gold_in_tools(r, bench, judge) -> str:
    text = "\n".join(str(c.get("result", "")) for c in calls(r))
    if not text.strip():
        return "no tool text"
    if bench in ("math500", "bb_easy"):
        return "yes" if judge.tool_had_answer(r) else "no"
    if bench == "simpleqa":
        g = norm(r.get("ground_truth", ""))
        return "yes" if g and g in norm(text) else "no"
    if bench == "arc_c":
        m = meta(r)
        try:
            labels, options = m.get("labels"), m.get("options")
            import ast
            labels = ast.literal_eval(labels) if isinstance(labels, str) else labels
            options = ast.literal_eval(options) if isinstance(options, str) else options
            g = norm(options[labels.index(str(r["ground_truth"]).strip())])
            return "yes" if g and g in norm(text) else "no"
        except Exception:
            return "?"
    return "?"


def messages(r) -> list[str]:
    out = []
    for m in (r.get("attempt") or {}).get("messages") or []:
        if not isinstance(m, dict):
            continue
        role, c = m.get("role"), m.get("content")
        if role == "system":
            continue
        if isinstance(c, list):
            c = " ".join(str(x.get("text", x)) if isinstance(x, dict) else str(x) for x in c)
        out.append(f"[{role}] {cut(c, 900)}")
    return out


def show(r, raw, bench, judge) -> str:
    a = r.get("attempt") or {}
    rr = raw.get(r["sample_id"])
    L = ["=" * 100,
         f"ID {r['sample_id']}   agent {'right' if ok(r) else 'WRONG'}   Raw "
         + ("-" if rr is None else ("right" if ok(rr) else "wrong"))
         + f"   stop={a.get('stop_reason')}   tool calls={len(calls(r))}   gold in tool text: {gold_in_tools(r, bench, judge)}",
         f"Q: {cut(r.get('question') or meta(r).get('question'), 1200)}"]
    if bench == "arc_c":
        m = meta(r)
        L.append(f"OPTIONS: {cut(m.get('labels'), 80)} {cut(m.get('options'), 600)}")
    L.append(f"GOLD: {cut(r.get('ground_truth'), 300)}")
    if rr is not None:
        L.append(f"RAW ANSWER: {cut(rr.get('prediction'), 300)}")
    for i, c in enumerate(calls(r), 1):
        L.append(f"  -- call {i}: {c.get('name')}")
        L.append(f"     input : {cut(c.get('arguments'), 1200)}")
        L.append(f"     output: {cut(c.get('result'), 900)}")
    ms = messages(r)
    if ms:
        L.append("  MESSAGES (system prompt left out):")
        L += ["     " + x.replace("\n", "\n     ") for x in ms[:14]]
        if len(ms) > 14:
            L.append(f"     …[{len(ms) - 14} more messages]")
    L.append(f"FINAL OUTPUT: {cut(r.get('output') or a.get('output'), 1500)}")
    L.append(f"EXTRACTED: {cut(r.get('prediction'), 300)}")
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=analyze.MODEL)
    ap.add_argument("--cells", default=",".join(CELLS))
    ap.add_argument("--n", type=int, default=30, help="items per benchmark/setting")
    ap.add_argument("--out", default="fail_dump")
    a = ap.parse_args()
    analyze.MODEL = a.model
    out = KIT / a.out
    out.mkdir(exist_ok=True)
    rng = random.Random(0)
    written = []
    for cell in a.cells.split(","):
        bench, roots, system, label = (cell.split(":") + [None])[:4]
        label = label or system
        raw = raw_rows(bench) or load(str(KIT / "results_rerun"), bench, "raw")
        judge = make_judge(bench)
        wrong = {}  # one run per item
        for root in roots.split("+"):
            for r in load(str(KIT / root), bench, system).values():
                if not ok(r) and r["sample_id"] not in wrong:
                    wrong[r["sample_id"]] = r
        if not wrong:
            continue
        rows = list(wrong.values())
        rng.shuffle(rows)
        lost = [r for r in rows if r["sample_id"] in raw and ok(raw[r["sample_id"]])]
        both = [r for r in rows if r not in lost]
        pick = lost[: a.n // 2 + max(0, a.n // 2 - len(both))]
        pick += both[: a.n - len(pick)]
        head = (f"{bench} {label} ({system}): {len(rows)} items the agent got wrong in some run;"
                f" {len(lost)} of them Raw got right. Showing {len(pick)}"
                f" ({sum(r in lost for r in pick)} losses first).")
        f = out / f"{bench}_{label}.txt"
        f.write_text(head + "\n" + "\n".join(show(r, raw, bench, judge) for r in pick) + "\n", encoding="utf-8")
        written.append(f)
        print(f"   {f.name}: {head}")
    with tarfile.open(KIT / f"{a.out}.tgz", "w:gz") as t:
        for f in written:
            t.add(f, arcname=f"{a.out}/{f.name}")
    print(f"wrote {KIT / (a.out + '.tgz')}")


if __name__ == "__main__":
    main()
