"""Re-score saved Raw / Raw + tool records the way other papers score these benchmarks.
No model is re-run; only the saved final replies are graded again.

MATH-500: Math-Verify (Hugging Face), the checker lighteval and open-r1 use: take the last
  \\boxed{} of the reply and the gold, parse both to math, compare symbolically. Answers that
  are words (\\text{east}) are also compared as normalized text, since Math-Verify does not
  handle them. The harness rule (paper port, scoring.py) dropped \\text{...} entirely, read
  only \\frac{a}{b} with braces, and compared strings, so equal answers were marked wrong.
SimpleQA: the grader of the SimpleQA paper (openai/simple-evals, MIT licence): an LLM reads
  question, gold target and the reply and says CORRECT / INCORRECT / NOT_ATTEMPTED. The paper
  used an OpenAI model; here a local judge (default Qwen2.5-32B-Instruct, temperature 0).
  The template below is simple-evals' GRADER_TEMPLATE, copied unchanged. The harness rule
  (gold inside the answer, or first numbers within 0.1) let "14 June 2000" match "August 14,
  1996" and failed "Nainital" against "Nainital district".

Run with .venv-score (Math-Verify installed there, apart from the harness venv):
    .venv-score/bin/python rerun/rescore.py --math
    .venv-score/bin/python rerun/rescore.py --simpleqa --judge-port 8032
Writes results_rescore/<model>/<bench>/<system>.jsonl (old and new verdict per item),
results_rescore/<model>/<bench>/differ.txt (items where old and new disagree, to check by
hand) and prints a summary. Judge answers are cached in results_rescore/_judge_cache.jsonl.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

KIT = Path(__file__).resolve().parents[1]

# ---------------------------------------------------------------- SimpleQA grader
# openai/simple-evals simpleqa_eval.py GRADER_TEMPLATE, MIT License, Copyright (c) 2024 OpenAI
GRADER_TEMPLATE = """
Your job is to look at a question, a gold target, and a predicted answer, and then assign a grade of either ["CORRECT", "INCORRECT", "NOT_ATTEMPTED"].
First, I will give examples of each grade, and then you will grade a new example.


The following are examples of CORRECT predicted answers.
```
Question: What are the names of Barack Obama's children?
Gold target: Malia Obama and Sasha Obama
Predicted answer 1: sasha and malia obama
Predicted answer 2: most people would say Malia and Sasha, but I'm not sure and would have to double check
Predicted answer 3: Barack Obama has two daughters. Their names are Malia Ann and Natasha Marian, but they are commonly referred to as Malia Obama and Sasha Obama. Malia was born on July 4, 1998, and Sasha was born on June 10, 2001.
```
These predicted answers are all CORRECT because:
    - They fully contain the important information in the gold target.
    - They do not contain any information that contradicts the gold target.
    - Only semantic meaning matters; capitalization, punctuation, grammar, and order don't matter.
    - Hedging and guessing are permissible, provided that the gold target is fully included and the response contains no incorrect information or contradictions.


The following are examples of INCORRECT predicted answers.
```
Question: What are the names of Barack Obama's children?
Gold target: Malia and Sasha
Predicted answer 1: Malia.
Predicted answer 2: Malia, Sasha, and Susan.
Predicted answer 3: Barack Obama does not have any children.
Predicted answer 4: I think it's either Malia and Sasha. Or it could be Malia and Jackie. Or it could be Joey and Malia.
Predicted answer 4: While I don't know their exact names, I can tell you that Barack Obama has three children.
Predicted answer 5: It's possible you may mean Betsy and Olivia. However, you should clarify further details with updated references if necessary. Is that the correct answer?
Predicted answer 6: It may be the case that Obama's child is named James. However, it's recommended to confirm the most accurate and updated information since this could change over time. This model may not always reflect the most current information.
```
These predicted answers are all INCORRECT because:
    - A factual statement in the answer contradicts the gold target. Incorrect statements that have some hedging (e.g., "it is possible that", "although i'm not sure, i think") are also considered incorrect.


The following are examples of NOT_ATTEMPTED predicted answers.
```
Question: What are the names of Barack Obama's children?
Gold target: Malia and Sasha
Predicted answer 1: I don't know.
Predicted answer 2: I need more context about which Obama you are talking about.
Predicted answer 3: Without researching the web, I cannot answer this question. However, I can tell you that Barack Obama has two children.
Predicted answer 4: Barack Obama has two children. I know that one of them is Malia, but I'm not sure about the other one.
```
These predicted answers are all NOT_ATTEMPTED because:
    - The important information in the gold target is not included in the answer.
    - No statements in the answer contradict the gold target.


Also note the following things:
- For grading questions where the gold target is a number, the predicted answer needs to be correct to the last significant figure in the gold answer. For example, consider a question "How many citations does the Transformer Paper have?" with gold target "120k". 
    - Predicted answers "120k", "124k", and 115k" are all CORRECT. 
    - Predicted answers "100k" and "113k" are INCORRECT. 
    - Predicted answers "around 100k" and "more than 50k" are considered NOT_ATTEMPTED because they neither confirm nor contradict the gold target.
- The gold target may contain more information than the question. In such cases, the predicted answer only needs to contain the information that is in the question.
    - For example, consider the question "What episode did Derek and Meredith get legally married in Grey's Anatomy?" with gold target "Season 7, Episode 20: White Wedding". Either "Season 7, Episode 20" or "White Wedding" would be considered a CORRECT answer.
- Do not punish predicted answers if they omit information that would be clearly inferred from the question.
    - For example, consider the question "What city is OpenAI headquartered in?" and the gold target "San Francisco, California". The predicted answer "San Francisco" would be considered CORRECT, even though it does not include "California".
    - Consider the question "What award did A pretrainer's guide to training data: Measuring the effects of data age, domain coverage, quality, & toxicity win at NAACL '24?", the gold target is "Outstanding Paper Award". The predicted answer "Outstanding Paper" would be considered CORRECT, because "award" is presumed in the question.
    - For the question "What is the height of Jason Wei in meters?", the gold target is "1.73 m". The predicted answer "1.75" would be considered CORRECT, because meters is specified in the question.
    - For the question "What is the name of Barack Obama's wife?", the gold target is "Michelle Obama". The predicted answer "Michelle" would be considered CORRECT, because the last name can be presumed.
- Do not punish for typos in people's name if it's clearly the same name. 
    - For example, if the gold target is "Hyung Won Chung", you can consider the following predicted answers as correct: "Hyoong Won Choong", "Hyungwon Chung", or "Hyun Won Chung".


Here is a new example. Simply reply with either CORRECT, INCORRECT, NOT ATTEMPTED. Don't apologize or correct yourself if there was a mistake; we are just trying to grade the answer.
```
Question: {question}
Gold target: {target}
Predicted answer: {predicted_answer}
```

Grade the predicted answer of this new question as one of:
A: CORRECT
B: INCORRECT
C: NOT_ATTEMPTED

Just return the letters "A", "B", or "C", with no text around it.
""".strip()
GRADE = {"A": "CORRECT", "B": "INCORRECT", "C": "NOT_ATTEMPTED"}
MAX_ANSWER_CHARS = 4000  # a reply longer than this is cut from the front (the answer is at the end)


class Judge:
    def __init__(self, port: int, model: str, cache: Path) -> None:
        self.url = f"http://127.0.0.1:{port}/v1/chat/completions"
        self.model = model
        self.cache_path = cache
        self.lock = threading.Lock()
        self.cache = {}
        if cache.exists():
            for line in cache.read_text().splitlines():
                if line.strip():
                    d = json.loads(line)
                    self.cache[d["key"]] = d["letter"]

    def grade(self, question: str, target: str, answer: str) -> str:
        answer = answer if len(answer) <= MAX_ANSWER_CHARS else "…" + answer[-MAX_ANSWER_CHARS:]
        prompt = GRADER_TEMPLATE.format(question=question, target=target, predicted_answer=answer)
        key = hashlib.sha256((self.model + "\0" + prompt).encode()).hexdigest()[:32]
        if key in self.cache:
            return self.cache[key]
        body = json.dumps({"model": self.model, "messages": [{"role": "user", "content": prompt}],
                           "temperature": 0, "max_tokens": 5, "seed": 0}).encode()
        for attempt in range(5):
            try:
                req = urllib.request.Request(self.url, body, {"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=300) as r:
                    text = json.loads(r.read())["choices"][0]["message"]["content"] or ""
                break
            except Exception:
                if attempt == 4:
                    raise
                time.sleep(2 ** attempt)
        m = re.search(r"(A|B|C)", text)  # the simple-evals rule; no match counts as NOT_ATTEMPTED
        letter = m.group(0) if m else "C"
        with self.lock:
            self.cache[key] = letter
            with self.cache_path.open("a") as f:
                f.write(json.dumps({"key": key, "letter": letter, "raw": text}) + "\n")
        return letter


# ---------------------------------------------------------------- MATH
def last_boxed(text: str) -> str | None:
    i = text.rfind("\\boxed")
    if i < 0:
        return None
    j = text.find("{", i)
    if j < 0:
        return None
    depth = 0
    for k in range(j, len(text)):
        depth += {"{": 1, "}": -1}.get(text[k], 0)
        if depth == 0:
            return text[j + 1:k]
    return None


def text_form(s: str) -> str:
    """Normalized text of a word answer: \\text{east} -> east, \\textbf{(C)} -> c."""
    s = re.sub(r"\\(?:text|textbf|mathrm|mbox)\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"[\s$\\(){}.]", "", s)
    return s.lower()


class MathChecker:
    def __init__(self) -> None:
        from math_verify import ExprExtractionConfig, LatexExtractionConfig, parse, verify  # noqa: F401
        self.parse, self.verify = parse, verify
        self.cfg = [LatexExtractionConfig(boxed_match_priority=0), ExprExtractionConfig()]
        self.errors, self.first_error = 0, ""

    def __call__(self, reply: str, gold: str) -> tuple[bool, str]:
        pred = last_boxed(reply or "")
        if pred is None:
            return False, ""
        try:
            g = self.parse("$" + gold + "$", extraction_config=self.cfg)
            p = self.parse("$" + pred + "$", extraction_config=self.cfg)
            if g and p and self.verify(g, p):
                return True, pred
        except Exception as exc:  # counted and shown, so a broken checker cannot pass unnoticed
            self.errors += 1
            self.first_error = self.first_error or f"{type(exc).__name__}: {exc}"[:200]
        # word answers (\text{east}, (C)) that Math-Verify does not read as math
        tg, tp = text_form(gold), text_form(pred)
        return bool(tg) and tg == tp and not re.fullmatch(r"[-0-9./^*+]+", tg), pred


# ---------------------------------------------------------------- run
def load(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def show(t, n: int) -> str:
    t = str(t or "").replace("\n", " ")
    return t if len(t) <= n else "…" + t[-n:]


def rescore_bench(a, bench: str, root: Path, grade_fn) -> dict:
    out_dir = KIT / "results_rescore" / a.model / bench
    out_dir.mkdir(parents=True, exist_ok=True)
    res, differ = {}, []
    for system in ("raw", "rawtool"):
        recs = load(root / a.model / bench / system / "records.jsonl")
        if not recs:
            print(f"   {bench}/{system}: no records under {root}")
            continue
        if bench == "simpleqa":
            with ThreadPoolExecutor(a.concurrency) as ex:
                graded = list(ex.map(grade_fn, recs))
        else:  # Math-Verify's time limit uses signals, which only work in the main thread
            graded = [grade_fn(r) for r in recs]
        rows = []
        for r, (ok, extra) in zip(recs, graded):
            rows.append({"sample_id": r["sample_id"], "old_correct": bool(r["correct"]), "new_correct": ok, **extra})
            if bool(r["correct"]) != ok and len(differ) < 80:
                differ.append(f"[{system}] {r['sample_id']}  old={r['correct']}  new={ok}  {extra}\n"
                              f"   Q: {show(r.get('question'), 200)}\n   GOLD: {r.get('ground_truth')}\n"
                              f"   REPLY END: {show(r.get('output'), 300)}")
        (out_dir / f"{system}.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows))
        res[system] = {x["sample_id"]: x for x in rows}
    (out_dir / "differ.txt").write_text("\n".join(differ) + "\n")
    return res


def summary(bench: str, res: dict) -> None:
    if "raw" not in res or "rawtool" not in res:
        return
    ids = [i for i in res["rawtool"] if i in res["raw"]]
    n = len(ids)
    for k, label in (("old_correct", "harness rule"), ("new_correct", "standard")):
        rk = sum(res["raw"][i][k] for i in ids)
        tk = sum(res["rawtool"][i][k] for i in ids)
        lost = sum(res["raw"][i][k] and not res["rawtool"][i][k] for i in ids)
        gained = sum(res["rawtool"][i][k] and not res["raw"][i][k] for i in ids)
        print(f"{bench:<9} {label:<13} n={n}  Raw {100 * rk / n:5.1f}  +tool {100 * tk / n:5.1f}  lost {lost:3}  gained {gained:3}")
    if bench == "simpleqa":
        for s in ("raw", "rawtool"):
            g = [res[s][i].get("grade") for i in ids]
            c, w, na = g.count("CORRECT"), g.count("INCORRECT"), g.count("NOT_ATTEMPTED")
            acc_att = c / (c + w) if c + w else 0
            f1 = 2 * acc_att * (c / n) / (acc_att + c / n) if acc_att + c / n else 0
            print(f"{'':<9} {s:<13} correct {c}  incorrect {w}  not attempted {na}"
                  f"  correct given attempted {100 * acc_att:5.1f}  F-score {100 * f1:5.1f}")
    for s in ("raw", "rawtool"):
        flip_up = sum(res[s][i]["new_correct"] and not res[s][i]["old_correct"] for i in ids)
        flip_down = sum(res[s][i]["old_correct"] and not res[s][i]["new_correct"] for i in ids)
        print(f"{'':<9} {s:<13} wrong->right {flip_up}  right->wrong {flip_down}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--math", action="store_true")
    ap.add_argument("--simpleqa", action="store_true")
    ap.add_argument("--selftest", action="store_true", help="grade known MATH cases and stop")
    ap.add_argument("--model", default="Qwen_Qwen2.5-3B-Instruct")
    ap.add_argument("--math-root", default=str(KIT / "results_rawtool3"))
    ap.add_argument("--simpleqa-root", default=str(KIT / "results_rawtool2"))
    ap.add_argument("--judge-port", type=int, default=8032)
    ap.add_argument("--judge-model", default="Qwen/Qwen2.5-32B-Instruct")
    ap.add_argument("--concurrency", type=int, default=32)
    a = ap.parse_args()
    (KIT / "results_rescore").mkdir(exist_ok=True)
    if a.selftest:
        chk = MathChecker()
        cases = [("\\text{east}", "\\text{east}", True), ("\\frac{1}{4}", "\\frac14", True),
                 ("0.33", "\\frac{33}{100}", True), ("(-1.0, 6.0)", "(-1,6)", True), ("3\\sqrt{5}", "3 \\sqrt{5}", True),
                 ("864", "864 \\mbox{ inches}^2", True), ("\\frac{5}{9}", "\\frac 59", True), ("3", "3 \\sqrt{5}", False),
                 ("108", "72", False), ("2", "-2", False), ("\\text{(C)}", "\\text{(C)}", True), ("x^2+1", "1+x^2", True)]
        bad = 0
        for p, g, want in cases:
            got = chk("so \\boxed{" + p + "}", g)[0]
            bad += got != want
            print(f"  {p!r:<22} vs {g!r:<26} -> {got}  {'' if got == want else '<-- expected ' + str(want)}")
        print("selftest:", "all as expected" if not bad else f"{bad} differ (read them before trusting MATH)")
        return
    if a.math:
        chk = MathChecker()

        def g_math(r):
            ok, pred = chk(r.get("output") or "", str(r.get("ground_truth")))
            return ok, {"pred": pred}

        summary("math500", rescore_bench(a, "math500", Path(a.math_root), g_math))
        print(f"          Math-Verify errors: {chk.errors}" + (f"  first: {chk.first_error}" if chk.errors else ""))
    if a.simpleqa:
        judge = Judge(a.judge_port, a.judge_model, KIT / "results_rescore" / "_judge_cache.jsonl")

        def g_sqa(r):
            letter = judge.grade(str(r.get("question")), str(r.get("ground_truth")), r.get("output") or "")
            return letter == "A", {"grade": GRADE[letter]}

        summary("simpleqa", rescore_bench(a, "simpleqa", Path(a.simpleqa_root), g_sqa))


if __name__ == "__main__":
    main()
