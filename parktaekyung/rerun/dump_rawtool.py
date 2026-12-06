"""Readable dump of rawtool.py runs, to read failures by hand.

Per benchmark: every loss (Raw right, Raw + tool wrong; up to --n), then up to --both items
both got wrong in which the tool was called. Each item: question, gold, Raw's answer and the
end of its reply, then the tool run turn by turn (the model's text, each call and its
result), the final reply's end and the scored answer, and flags (stop reason, calls read
from the model's text, turns where it wrote a made-up tool result).

Writes rawtool_dump/<bench>.txt and rawtool_dump.tgz.

    .venv-effgen/bin/python rerun/dump_rawtool.py
"""

from __future__ import annotations

import argparse
import json
import random
import tarfile
from pathlib import Path

KIT = Path(__file__).resolve().parents[1]


def cut(t, n) -> str:
    t = str(t if t is not None else "")
    return t if len(t) <= n else t[:n] + f" …[+{len(t) - n}]"


def tail(t, n) -> str:
    t = str(t if t is not None else "")
    return t if len(t) <= n else f"…[{len(t) - n} chars] " + t[-n:]


def load(p: Path) -> dict:
    if not p.exists():
        return {}
    return {r["sample_id"]: r for r in (json.loads(x) for x in p.read_text().splitlines() if x.strip())}


def show(t: dict, r: dict) -> str:
    a = t["attempt"]
    L = ["=" * 100,
         f"ID {t['sample_id']}   Raw {'right' if r['correct'] else 'wrong'}   +tool {'right' if t['correct'] else 'WRONG'}"
         f"   stop={a['stop_reason']}   calls={len(a['tool_calls'])}   read from text={a.get('repaired_calls', 0)}"
         f"   made-up turns={a.get('ran_on_turns', 0)}",
         f"Q: {cut(t.get('question'), 1200)}"]
    meta = t.get("meta") or {}
    if meta.get("options"):
        L.append(f"OPTIONS: {cut(meta.get('labels'), 60)} {cut(meta.get('options'), 600)}")
    L.append(f"GOLD: {cut(t.get('ground_truth'), 300)}")
    L.append(f"RAW ANSWER: {cut(r.get('prediction'), 200)}   | raw reply end: {tail(r.get('output'), 400)}")
    for m in a.get("messages") or []:
        role = m.get("role")
        if role == "assistant":
            if m.get("content"):
                L.append(f"  [model] {tail(m['content'], 900) if not m.get('tool_calls') else cut(m['content'], 900)}")
            for tc in m.get("tool_calls") or []:
                L.append(f"  [call]  {cut((tc.get('function') or {}).get('arguments'), 900)}")
        elif role == "tool":
            L.append(f"  [result] {cut(m.get('content'), 700)}")
    rep = [c for c in a["tool_calls"] if c.get("repaired")]
    if rep:
        L.append(f"  (first call read from text; the model wrote: {cut(rep[0].get('raw_text'), 700)!r})")
    L.append(f"EXTRACTED: {cut(t.get('prediction'), 300)}")
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results_rawtool2")
    ap.add_argument("--model", default="Qwen_Qwen2.5-3B-Instruct")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--both", type=int, default=15)
    ap.add_argument("--out", default="rawtool_dump")
    ap.add_argument("--bench", default="", help="comma list; default all benches under --root")
    ap.add_argument("--ids", default="", help="gold_in_result.json: dump only items whose tool result held the gold")
    a = ap.parse_args()
    out = KIT / a.out
    out.mkdir(exist_ok=True)
    rng = random.Random(0)
    files = []
    for bdir in sorted((KIT / a.root / a.model).iterdir()):
        if a.bench and bdir.name not in a.bench.split(","):
            continue
        raw, tl = load(bdir / "raw" / "records.jsonl"), load(bdir / "rawtool" / "records.jsonl")
        ids = [i for i in tl if i in raw]
        if bdir.name == "gsmhard":
            data = KIT / "data" / "team" / "gsmhard.jsonl"
            clean = {json.loads(x)["sample_id"] for x in open(data, encoding="utf-8")
                     if x.strip() and (json.loads(x).get("meta") or {}).get("task") == "clean"}
            ids = [i for i in ids if i in clean]
        if not ids:
            continue
        lost = [i for i in ids if raw[i]["correct"] and not tl[i]["correct"]]
        both = [i for i in ids if not raw[i]["correct"] and not tl[i]["correct"] and tl[i]["attempt"]["tool_calls"]]
        rng.shuffle(lost)
        rng.shuffle(both)
        if a.ids:  # only items where a tool result already held the gold answer
            g = json.loads(Path(a.ids).read_text()).get(bdir.name)
            if not g:
                continue
            lost = [i for i in lost if i in set(g["lost_gold"])]
            both = [i for i in both if i in set(g["both_gold"])]
        pick = lost[: a.n] + both[: a.both]
        head = (f"{bdir.name}: {len(ids)} items; losses {len(lost)} (showing {min(len(lost), a.n)}),"
                f" both wrong with a tool call {len(both)} (showing {min(len(both), a.both)})")
        f = out / f"{bdir.name}.txt"
        f.write_text(head + "\n" + "\n".join(show(tl[i], raw[i]) for i in pick) + "\n", encoding="utf-8")
        files.append(f)
        print("  " + head)
    with tarfile.open(KIT / f"{a.out}.tgz", "w:gz") as t:
        for f in files:
            t.add(f, arcname=f"{a.out}/{f.name}")
    print(f"wrote {KIT / (a.out + '.tgz')}")


if __name__ == "__main__":
    main()
