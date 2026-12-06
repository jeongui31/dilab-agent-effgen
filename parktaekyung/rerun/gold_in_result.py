"""How often was the right answer already in a tool result, yet the final answer was wrong?

For every Raw + tool item: does any tool result hold the gold answer, and is the final
answer right? Counts per bench, split by Raw right / Raw wrong.

"Holds the gold answer":
  python benches (math500, bb_easy, gsmhard): a value the tool returned as output, not any
    digit inside it. Candidates per result: the whole result, each printed line, the value
    of each "name = value" line, and each element of a top-level tuple "(a, b, c)". Results
    that are errors are skipped (a traceback repeats the model's own code). Each candidate is
    scored by the bench's own scorer as "\\boxed{candidate}".
  simpleqa: the gold text (lower-cased, punctuation dropped) is inside the search result
    text. Dates or names written another way are missed, so this is a lower bound.
  arc_c: the gold option's text is inside the knowledge search result.
GSM-Hard extra: among "gold in result, final wrong", how many finals are the gold rounded
to a whole number, or the gold with its decimals cut.

    .venv-effgen/bin/python rerun/gold_in_result.py            # v3 python benches + v2 search
    .venv-effgen/bin/python rerun/gold_in_result.py --diag     # also: which MATH scorer runs
Writes gold_in_result.json (the item ids per group) for reading them later.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rawtool as T  # noqa: E402

PY_BENCH = ("math500", "bb_easy", "gsmhard")
NUM = re.compile(r"-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")


def candidates(result: str) -> list[str]:
    r = str(result).strip()
    if r.startswith("(note:"):  # "the Python session was restarted" line before the output
        r = r.split("\n", 1)[1].strip() if "\n" in r else ""
    if not r or r.startswith(("Error", "(the code printed nothing")):
        return []
    out = [r]
    for line in r.splitlines():
        line = line.strip()
        if not line:
            continue
        out.append(line)
        m = re.match(r"^[A-Za-z_]\w*\s*=\s*(.+)$", line)
        if m:
            out.append(m.group(1).strip())
    for c in list(out):
        if c.startswith("(") and c.endswith(")") and "," in c:
            out += [x.strip() for x in c[1:-1].split(",") if x.strip()]
    for c in list(out):  # 4.4675e-05 -> 0.000044675, so a scorer that reads plain digits sees it
        if re.fullmatch(r"-?\d+(?:\.\d+)?[eE][-+]?\d+", c):
            out.append(f"{float(c):.15f}".rstrip("0").rstrip("."))
    seen, uniq = set(), []
    for c in out:
        if c not in seen and len(c) <= 400:
            seen.add(c)
            uniq.append(c)
    return uniq[:40]


def norm(t: str) -> str:
    t = unicodedata.normalize("NFKD", str(t)).encode("ascii", "ignore").decode().lower()
    t = re.sub(r"[^a-z0-9]+", " ", t)
    return " ".join(t.split())


def load_bench(name: str):
    b = T.GsmBench(None) if name == "gsmhard" else T.HarnessBench(name, None)
    return b, dict(b.items())


def gold_in_result(name, bench, s, rec) -> bool:
    results = [c.get("result", "") for c in rec["attempt"]["tool_calls"]]
    if name in PY_BENCH:
        for res in results:
            for c in candidates(res):
                # a printed list holds every number of the question; for BB only a sorting
                # answer may come from a whole list (else min/max/first element would match)
                if c.lstrip().startswith("[") and (name != "bb_easy" or "sorting" not in str(rec.get("sample_id"))):
                    if name == "bb_easy":
                        continue
                try:
                    ok, _ = bench.score(s, "\\boxed{" + c + "}")
                except Exception:
                    ok = False
                if ok:
                    return True
        return False
    gold = str(rec.get("ground_truth") or "")
    if name == "arc_c":
        meta = rec.get("meta") or {}
        labels, opts = meta.get("labels") or [], meta.get("options") or []
        if gold in labels and len(opts) == len(labels):
            gold = opts[labels.index(gold)]
    g = norm(gold)
    return bool(g) and any(g in norm(res) for res in results)


def rounded(rec) -> str:
    """For GSM-Hard: 'round' if the final is the gold rounded, 'cut' if decimals dropped."""
    try:
        g = float(str(rec["ground_truth"]).replace(",", ""))
        p = float(NUM.findall(str(rec.get("prediction") or "").replace(",", ""))[-1])
    except (ValueError, IndexError):
        return ""
    if g == int(g):
        return ""
    if p == round(g):
        return "round"
    if p == math.trunc(g):
        return "cut"
    return ""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v3", default=str(T.KIT / "results_rawtool3"))
    ap.add_argument("--v2", default=str(T.KIT / "results_rawtool2"))
    ap.add_argument("--model", default="Qwen_Qwen2.5-3B-Instruct")
    ap.add_argument("--diag", action="store_true")
    a = ap.parse_args()
    clean = {json.loads(x)["sample_id"] for x in open(T.DATA / "team" / "gsmhard.jsonl", encoding="utf-8")
             if x.strip() and (json.loads(x).get("meta") or {}).get("task") == "clean"}
    plan = [("math500", a.v3), ("bb_easy", a.v3), ("gsmhard", a.v3), ("arc_c", a.v2), ("simpleqa", a.v2)]
    ids, rows = {}, []
    for name, root in plan:
        d = Path(root) / a.model / name
        raw, tl = T.load(d / "raw" / "records.jsonl"), T.load(d / "rawtool" / "records.jsonl")
        if not tl:
            print(f"{name}: no records under {d}")
            continue
        bench, samples = load_bench(name)
        keep = [i for i in tl if i in raw and i in samples and (name != "gsmhard" or i in clean)]
        g = {k: [] for k in ("lost_gold", "both_gold", "right_gold", "wrong_nogold", "called")}
        rnd = {"round": 0, "cut": 0}
        for i in keep:
            rec = tl[i]
            if rec["attempt"]["tool_calls"]:
                g["called"].append(i)
            has = gold_in_result(name, bench, samples[i], rec) if rec["attempt"]["tool_calls"] else False
            if rec["correct"]:
                if has:
                    g["right_gold"].append(i)
                continue
            if has:
                g["lost_gold" if raw[i]["correct"] else "both_gold"].append(i)
                if name == "gsmhard" and rounded(rec):
                    rnd[rounded(rec)] += 1
            else:
                g["wrong_nogold"].append(i)
        n = len(keep)
        wrong = n - sum(tl[i]["correct"] for i in keep)
        gw = len(g["lost_gold"]) + len(g["both_gold"])
        has_all = gw + len(g["right_gold"])
        rows.append((name, n, wrong, gw, len(g["lost_gold"]), len(g["both_gold"]), has_all,
                     f"{rnd['round']}+{rnd['cut']}" if name == "gsmhard" else "-"))
        ids[name] = g
    print("\nbench     items  +tool wrong  wrong but gold in a result (Raw right / Raw wrong)"
          "  gold in a result at all  GSM: of those wrong, rounded+cut")
    for name, n, wrong, gw, lg, bg, has_all, rc in rows:
        print(f"{name:<9} {n:>5}  {wrong:>11}  {gw:>5} ({100 * gw / max(wrong, 1):4.1f}% of wrong)  ({lg} / {bg})"
              f"  {has_all:>5} -> final right {has_all - gw}  {rc:>6}")
    out = T.KIT / "gold_in_result.json"
    out.write_text(json.dumps(ids, indent=1))
    print(f"wrote {out}")
    if a.diag:
        import importlib.util
        import inspect

        try:
            mv = importlib.util.find_spec("math_verify") is not None
        except ValueError:  # GsmBench put an empty stand-in module there: not installed
            mv = False
        print("\nmath_verify installed:", mv)
        b, samples = load_bench("math500")
        for sid, ans in (("math500-97", "\\text{east}"), ("math500-362", "\\frac14"), ("math500-362", "\\frac{1}{4}")):
            if sid in samples:
                print(f"  score({sid}, \\boxed{{{ans}}}) ->", b.score(samples[sid], "\\boxed{" + ans + "}"),
                      " gold:", samples[sid].answer)
        try:
            src = inspect.getsource(type(b.b).score)
            print("\nMATH scorer source:", inspect.getsourcefile(type(b.b)))
            print("\n".join(src.splitlines()[:60]))
        except Exception as exc:
            print("could not show scorer source:", exc)


if __name__ == "__main__":
    main()
