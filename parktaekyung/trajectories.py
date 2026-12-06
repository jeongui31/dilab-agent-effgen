"""Print agent trajectories from the per-item records, for case studies. Written by us.

    python trajectories.py keys    <bench> <system>            what one record holds
    python trajectories.py show    <bench> <system> <type> [n] n examples of one failure type
    python trajectories.py types   <bench> <system>            failure types and counts
    python trajectories.py id      <bench> <system> <sample_id>
    python trajectories.py lenient <system> [root]             SimpleQA items scored right
                                                               only by the loose match rule

<type> is a failure type from analyze.py (e.g. "no_boxed", "gave up", "wrong answer"),
matched as a prefix, or "correct" for solved items. Results root defaults to "results".
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter

from analyze import att, failure_type, load, norm, ok

CUT_ARG, CUT_RES, CUT_OUT = 300, 500, 1200


def short(text, n):
    text = str(text)
    return text if len(text) <= n else text[:n] + f" …[+{len(text) - n} chars]"


def show(r) -> None:
    a = att(r)
    print("=" * 100)
    print(f"[{r['sample_id']}] correct={ok(r)}  stop={a.get('stop_reason')}  "
          f"llm_calls={a.get('llm_calls')}  tool_calls={len(a.get('tool_calls') or [])}")
    print(f"meta: {r.get('meta')}")
    print(f"Q: {short(r.get('question'), 600)}")
    print(f"GOLD: {short(r.get('ground_truth'), 200)}")
    for i, c in enumerate(a.get("tool_calls") or [], 1):
        print(f"  -- step {i}: {c.get('name')}")
        print(f"     input : {short(c.get('arguments'), CUT_ARG)}")
        print(f"     output: {short(c.get('result'), CUT_RES)}")
    print(f"FINAL OUTPUT:\n{short(a.get('output') or r.get('output'), CUT_OUT)}")
    print(f"EXTRACTED: {short(r.get('prediction'), 200)}")
    extra = {k: v for k, v in r.items() if re.search(r"messag|trace|step|transcript|history", k, re.I)}
    extra.update({k: v for k, v in a.items() if re.search(r"messag|trace|step|transcript|history", k, re.I)})
    for k, v in extra.items():
        print(f"[extra field {k}]: {short(json.dumps(v, ensure_ascii=False), 2000)}")


def main() -> None:
    cmd = sys.argv[1]
    if cmd == "lenient":
        system = sys.argv[2]
        root = sys.argv[3] if len(sys.argv) > 3 else "results"
        rows = load(root, "simpleqa", system)
        right = [r for r in rows.values() if ok(r)]
        loose = [r for r in right if norm(r.get("prediction", "")) != norm(r.get("ground_truth", ""))]
        print(f"{system} ({root}): {len(right)} right, {len(loose)} of them not an exact match")
        for r in loose:
            print(f"  gold={str(r['ground_truth'])[:50]!r:<52} pred={str(r.get('prediction'))[:80]!r}")
        return
    bench, system = sys.argv[2], sys.argv[3]
    root = "results_simpleqa500" if bench == "simpleqa500" else "results"
    rows = load(root, "simpleqa" if bench == "simpleqa500" else bench, system)
    b = "simpleqa" if bench == "simpleqa500" else bench
    if cmd == "keys":
        r = next(iter(rows.values()))
        print("record keys :", list(r.keys()))
        print("attempt keys:", list(att(r).keys()))
        c = (att(r).get("tool_calls") or [{}])[0]
        print("tool_call keys:", list(c.keys()))
    elif cmd == "types":
        c = Counter("correct" if ok(r) else failure_type(r, b) for r in rows.values())
        for k, v in c.most_common():
            print(f"  {v:5d}  {k}")
    elif cmd == "id":
        show(rows[sys.argv[4]])
    elif cmd == "show":
        want = sys.argv[4].lower()
        n = int(sys.argv[5]) if len(sys.argv) > 5 else 3
        sel = [r for r in rows.values()
               if (want == "correct" and ok(r)) or (not ok(r) and failure_type(r, b).lower().startswith(want))]
        print(f"{len(sel)} items of type {want!r}; showing {min(n, len(sel))}")
        for r in sel[:n]:
            show(r)


if __name__ == "__main__":
    main()
