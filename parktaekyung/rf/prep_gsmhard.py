"""GSM-Hard (reasoning-machines/gsm-hard, gsmhardv2.jsonl) -> data/team/gsmhard.jsonl.

GSM-Hard took GSM8K questions, swapped one number for a large one, and took the answer
from a PAL program edited the same way. The edit often went wrong, so many reference
answers do not fit the question. Each item is put in one group (meta.task), found by
comparing the original question (the program's docstring), the new question and the
program's number literals. The program is only parsed, never run.

  unchanged   question same as the original GSM8K one (plain GSM8K difficulty)
  clean       one number changed, program uses it wherever the question does, answer >= 0
  flagged     anything else: the new number is missing from the program or used fewer
              times than in the question ("3 sprints 3 times" -> both 3s changed in the
              text, one in the program), several numbers or other words changed, or a
              negative answer (16 eggs - 4933828 eggs used for muffins)

A hand check of 22 random "clean" items found 2 more wrong answers the rules miss, so
expect roughly 10% noise there too.

    python rf/prep_gsmhard.py gsmhardv2.jsonl
"""

from __future__ import annotations

import ast
import difflib
import json
import re
import sys
from collections import Counter
from pathlib import Path

KIT = Path(__file__).resolve().parents[1]
WORDS = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
         "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "fifteen": 15,
         "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "hundred": 100}
TOK = re.compile(r"\d[\d,]*(?:\.\d+)?|[A-Za-z]+|[^\w\s]")
NUM = re.compile(r"\d[\d,]*(?:\.\d+)?")


def value(tok: str):
    t = tok.replace(",", "")
    if re.fullmatch(r"\d+(?:\.\d+)?", t):
        return float(t)
    return float(WORDS[tok.lower()]) if tok.lower() in WORDS else None


def check(item: dict) -> tuple[str, list[str]]:
    tree = ast.parse(item["code"])
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef))
    doc = ast.get_docstring(fn) or ""
    body = fn.body[1:] if doc else fn.body
    lits = [float(n.value) for b in body for n in ast.walk(b)
            if isinstance(n, ast.Constant) and isinstance(n.value, (int, float))
            and not isinstance(n.value, bool)]
    old, new = TOK.findall(doc), TOK.findall(item["input"])
    subs, other = set(), False
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, old, new, autojunk=False).get_opcodes():
        if op == "equal":
            continue
        if op == "replace" and i2 - i1 == j2 - j1:
            for x, y in zip(old[i1:i2], new[j1:j2]):
                vx, vy = value(x), value(y)
                if vx is not None and vy is not None and vx != vy:
                    subs.add((vx, vy))
                elif x != y:
                    other = True
        else:
            other = True
    if not subs and not other:
        return "unchanged", []
    nums = [float(x.replace(",", "")) for x in NUM.findall(item["input"])]
    why = []
    for _, n in subs:
        if lits.count(n) == 0:
            why.append("new number not in program")
        elif lits.count(n) < nums.count(n):
            why.append("new number only partly in program")
    if other:
        why.append("other text changed")
    if len({n for _, n in subs}) > 1:
        why.append("several numbers changed")
    if item["target"] < 0:
        why.append("negative answer")
    return ("flagged" if why else "clean"), sorted(set(why))


def main() -> None:
    src = Path(sys.argv[1] if len(sys.argv) > 1 else "gsmhardv2.jsonl")
    rows = [json.loads(x) for x in src.read_text().splitlines() if x.strip()]
    out = KIT / "data" / "team" / "gsmhard.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    groups, reasons = Counter(), Counter()
    with out.open("w") as f:
        for i, r in enumerate(rows):
            group, why = check(r)
            groups[group] += 1
            reasons.update(why)
            f.write(json.dumps({"sample_id": f"gsmhard_{i:04d}", "question": r["input"],
                                "answer": repr(float(r["target"])),
                                "meta": {"task": group, "label_flags": why}}) + "\n")
    print(f"{len(rows)} items -> {out}")
    print("groups:", dict(groups))
    print("flag reasons:", dict(reasons))


if __name__ == "__main__":
    main()
