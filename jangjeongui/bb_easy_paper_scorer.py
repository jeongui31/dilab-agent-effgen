"""BB-Easy 논문 방식 채점기 (T.3.3): 답 영역의 마지막 숫자, 소수 둘째 자리, 오차 0.01 미만이면 정답.

논문에 없는 부분: 음수 허용, 답 영역은 boxed > Final Answer > 마지막 줄, sorting은 하네스 방식.

사용법: python bb_easy_paper_scorer.py runs/eval_bb_easy/<결과 폴더> [...]
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent

# ================================================================ 답 추출과 채점 (논문 T.3.3)

LIST_TASKS = {"sorting"}

# 숫자 (부호, 과학적 표기법 포함)
_NUMBER = re.compile(r"(?:(?<![\w.])-)?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?")
_THOUSANDS_COMMA = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")
# LaTeX 과학적 표기법 -> 1.5e3
_LATEX_SCI = re.compile(r"(\d+(?:\.\d+)?)\s*(?:\\times|\\cdot|×|x)\s*10\s*\^\s*\{?\s*([+-]?\d+)\s*\}?")
_FINAL_ANSWER = re.compile(r"final\s+answer\s*:?", re.IGNORECASE)


def _boxed_contents(text: str) -> list[str]:
    """\\boxed{...} 내용들 (중첩 중괄호 처리)."""
    out = []
    for match in re.finditer(r"\\boxed\s*\{", text):
        depth, start = 1, match.end()
        for i in range(start, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    out.append(text[start:i])
                    break
    return out


def normalize(text: str) -> str:
    """천 단위 쉼표 제거, 과학적 표기법 변환."""
    text = _THOUSANDS_COMMA.sub("", text)
    return _LATEX_SCI.sub(lambda m: f"{m.group(1)}e{m.group(2)}", text)


def numbers(text: str) -> list[float]:
    return [float(n) for n in _NUMBER.findall(normalize(text))]


def answer_region(output: str) -> tuple[str | None, str]:
    """답이 있는 영역과 그 출처(boxed / final_answer / last_line)."""
    if not output:
        return None, "none"
    boxed = _boxed_contents(output)
    if boxed and _NUMBER.search(boxed[-1]):
        return boxed[-1], "boxed"
    labels = list(_FINAL_ANSWER.finditer(output))
    if labels:
        tail = output[labels[-1].end():]
        if _NUMBER.search(tail):
            return tail, "final_answer"
    lines = [line for line in output.strip().splitlines() if line.strip()]
    return (lines[-1], "last_line") if lines else (None, "none")


def score(task: str, truth, output: str) -> tuple[bool, object, str]:
    """(정답 여부, 예측값, 영역 출처)."""
    region, source = answer_region(output)
    if region is None:
        return False, None, source
    if task in LIST_TASKS:
        # 리스트 정답: 하네스 방식
        predicted = [int(n) for n in re.findall(r"-?\d+", region)] or None
        return predicted == list(truth), predicted, source
    nums = numbers(region)
    if not nums:
        return False, None, source
    predicted = round(nums[-1], 2)
    return abs(predicted - round(float(truth), 2)) < 0.01, predicted, source


# ================================================================ 결과 폴더 다시 채점

def harness_score(task: str, truth, output: str) -> tuple[bool, object]:
    """하네스 기본 채점 (비교용)."""
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    from tests.benchmarks.agentloop.harness.benchmarks.beyondbench import BeyondBenchEasy
    from tests.benchmarks.agentloop.harness.types import Sample
    correct, predicted = BeyondBenchEasy().score(Sample("x", "", truth, meta={"task": task}), output)
    return bool(correct), predicted


def rescore(run_dir: Path) -> dict:
    """records.jsonl을 두 방식으로 채점해 paper_scored.jsonl, paper_score_summary.json을 쓴다."""
    records = [json.loads(line) for line in open(run_dir / "records.jsonl", encoding="utf-8")]

    rows = []
    for r in records:
        task, truth, output = r["meta"]["task"], r["ground_truth"], r.get("output") or ""
        paper_correct, paper_pred, source = score(task, truth, output)
        harness_correct, harness_pred = harness_score(task, truth, output)
        rows.append({"sample_id": r["sample_id"], "task": task, "ground_truth": truth,
                     "paper_prediction": paper_pred, "paper_correct": paper_correct, "answer_source": source,
                     "harness_prediction": harness_pred, "harness_correct": harness_correct})

    with open(run_dir / "paper_scored.jsonl", "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")

    def accuracy(subset: list[dict]) -> dict:
        n = len(subset)
        return {"harness": round(100 * sum(x["harness_correct"] for x in subset) / n, 1),
                "paper": round(100 * sum(x["paper_correct"] for x in subset) / n, 1), "n": n}

    tasks = sorted({row["task"] for row in rows})
    harness_only = [x["sample_id"] for x in rows if x["harness_correct"] and not x["paper_correct"]]
    paper_only = [x["sample_id"] for x in rows if x["paper_correct"] and not x["harness_correct"]]
    summary = {
        "run": run_dir.name, "n": len(rows),
        "accuracy": {"ALL": accuracy(rows), **{t: accuracy([x for x in rows if x["task"] == t]) for t in tasks}},
        "answer_source": dict(Counter(x["answer_source"] for x in rows)),
        "flips": {"harness_only": {"count": len(harness_only), "sample_ids": harness_only},
                  "paper_only": {"count": len(paper_only), "sample_ids": paper_only}},
    }
    (run_dir / "paper_score_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


def main(argv: list[str]) -> None:
    if not argv:
        sys.exit(__doc__)
    for arg in argv:
        s = rescore(Path(arg))
        a = s["accuracy"]
        print(f"[{s['run']}] harness {a['ALL']['harness']}%  ->  paper {a['ALL']['paper']}%  (n={s['n']})")
        print(f"  answer source: {s['answer_source']}")
        print(f"  harness만 정답 {s['flips']['harness_only']['count']} / paper만 정답 {s['flips']['paper_only']['count']}")


if __name__ == "__main__":
    main(sys.argv[1:])
