"""MATH-500 논문 방식 채점기 (Appendix Y.4: LaTeX 정답 추출 전처리)."""
from __future__ import annotations

import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent

# ================================================================ 1. 답 추출


def _braced(text: str, start: int) -> tuple[str, int] | None:
    """text[start]가 '{'일 때 짝이 맞는 '}'까지의 내용과 그 다음 위치."""
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[start + 1:i], i + 1
    return None


def last_boxed(text: str) -> str | None:
    """마지막 \\boxed{...} / \\fbox{...}의 내용. '\\boxed 5'처럼 중괄호 없는 형태도 읽는다."""
    matches = list(re.finditer(r"\\(?:boxed|fbox)\s*", text))
    for m in reversed(matches):
        if m.end() < len(text) and text[m.end()] == "{":
            got = _braced(text, m.end())
            if got is not None:
                return got[0].strip()
        else:
            bare = re.match(r"[^\s$]+", text[m.end():])
            if bare:
                return bare.group(0)
    return None


_ANSWER_LABELS = [
    re.compile(r"final answer is\s*:?\s*(.+)", re.IGNORECASE),
    re.compile(r"final answer\s*:\s*(.+)", re.IGNORECASE),
    re.compile(r"the answer is\s*:?\s*(.+)", re.IGNORECASE),
]


def extract_answer(output: str) -> tuple[str | None, str]:
    """(추출한 답, 출처 boxed / final_answer / last_line / none)."""
    if not output:
        return None, "none"
    boxed = last_boxed(output)
    if boxed:
        return boxed, "boxed"
    for label in _ANSWER_LABELS:
        found = label.findall(output)
        if found:
            answer = found[-1].strip().split("\n")[0]
            answer = re.sub(r"^\$+|\$+\.?$|\.$", "", answer.strip()).strip()
            if answer:
                return answer, "final_answer"
    lines = [line.strip() for line in output.strip().splitlines() if line.strip()]
    return (lines[-1], "last_line") if lines else (None, "none")


# ================================================================ 2. LaTeX 전처리

_UNWRAP = re.compile(r"\\(?:text|textbf|textit|mathrm|mathbf|mbox|operatorname)\s*\{")
# 앞이 '\'이면 행렬 줄바꿈 '\\'의 일부이므로 지우지 않는다 ('\\ -2'의 '\ ')
_SPACING = re.compile(r"(?<!\\)\\[!,;: ]|\\q?quad")


def _unwrap_commands(s: str) -> str:
    """\\text{abc} -> abc. 중첩 중괄호도 처리한다."""
    while True:
        m = _UNWRAP.search(s)
        if not m:
            return s
        got = _braced(s, m.end() - 1)
        if got is None:
            return s[:m.start()] + s[m.end():]
        s = s[:m.start()] + got[0] + s[got[1]:]


def _brace_args(s: str, command: str, nargs: int) -> str:
    """\\frac12 -> \\frac{1}{2}, \\sqrt3 -> \\sqrt{3}: 중괄호 없는 한 글자 인자에 중괄호를 붙인다."""
    out, i = [], 0
    while True:
        j = s.find(command, i)
        if j == -1:
            out.append(s[i:])
            return "".join(out)
        k = j + len(command)
        if k < len(s) and s[k].isalpha():  # \fracx 같은 다른 명령의 일부
            out.append(s[i:k])
            i = k
            continue
        out.append(s[i:k])
        for _ in range(nargs):
            while k < len(s) and s[k] == " ":
                k += 1
            if k >= len(s):
                break
            if s[k] == "{":
                got = _braced(s, k)
                if got is None:
                    break
                out.append("{" + got[0] + "}")
                k = got[1]
            elif s[k] == "[" and command == "\\sqrt":  # \sqrt[3]{x}
                end = s.find("]", k)
                if end == -1:
                    break
                out.append(s[k:end + 1])
                k = end + 1
                continue
            else:
                out.append("{" + s[k] + "}")
                k += 1
        i = k


def normalize(answer: str | None) -> str:
    if answer is None:
        return ""
    s = str(answer).replace("\n", "").strip()
    s = _unwrap_commands(s)
    s = s.replace("\\left", "").replace("\\right", "")
    s = _SPACING.sub("", s)
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = re.sub(r"\^\s*\{\s*\\circ\s*\}|\^\s*\\circ|\\degree", "", s)
    s = s.replace("\\$", "").replace("$", "").replace("\\%", "").replace("%", "")
    s = re.sub(r"\s+", "", s).rstrip(".")
    s = _brace_args(s, "\\frac", 2)
    s = _brace_args(s, "\\sqrt", 1)
    # 좌변이 짧은 변수인 등식: "x=3" -> "3"
    parts = s.split("=")
    if len(parts) == 2 and 0 < len(parts[0]) <= 2:
        s = parts[1]
    if re.fullmatch(r"-?\d+/\d+", s):
        sign, body = ("-", s[1:]) if s.startswith("-") else ("", s)
        num, den = body.split("/")
        s = f"{sign}\\frac{{{num}}}{{{den}}}"
    s = re.sub(r"(?<![\d.])\.(\d)", r"0.\1", s)
    if re.fullmatch(r"\(([A-Za-z])\)", s):
        s = s[1]
    if re.fullmatch(r"-?\d{1,3}(?:,\d{3})+(?:\.\d+)?", s):
        s = s.replace(",", "")
    return s


# ================================================================ 3. 비교

_OPEN, _CLOSE = "([{", ")]}"


def _split_top_level(s: str) -> list[str]:
    """괄호 밖의 쉼표로 나눈다."""
    parts, depth, cur = [], 0, []
    for ch in s:
        if ch in _OPEN:
            depth += 1
        elif ch in _CLOSE:
            depth -= 1
        if ch == "," and depth == 0:
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    parts.append("".join(cur))
    return parts


def _outer(s: str) -> tuple[str, str, str]:
    """바깥 괄호 한 쌍과 안쪽. 바깥 괄호가 답 전체를 감쌀 때만 벗긴다."""
    if s.startswith("\\{") and s.endswith("\\}"):
        return "{", "}", s[2:-2]
    if len(s) >= 2 and s[0] in "([" and s[-1] in ")]":
        depth = 0
        for i, ch in enumerate(s):
            depth += ch in _OPEN
            depth -= ch in _CLOSE
            if depth == 0 and i < len(s) - 1:
                return "", "", s  # (a)+(b)처럼 맨 앞 괄호가 중간에 닫힘
        return s[0], s[-1], s[1:-1]
    return "", "", s


_SYMPY_OK = re.compile(r"[0-9A-Za-z_+\-*/().\s]*")
_FUNCS = ("sin", "cos", "tan", "cot", "sec", "csc", "arcsin", "arccos", "arctan", "ln", "log", "exp")


def _to_sympy_text(s: str) -> str | None:
    """정규화된 LaTeX를 sympy가 읽을 수 있는 식 문자열로. 모르는 명령이 남으면 None."""
    s = s.replace("\\cdot", "*").replace("\\times", "*").replace("\\pi", "pi").replace("\\infty", "oo")
    s = s.replace("\\ln", "log")
    for f in _FUNCS:
        s = s.replace("\\" + f, f)
    for _ in range(50):  # 안쪽 중괄호부터 한 겹씩 푼다
        before = s
        s = re.sub(r"\\frac\{([^{}]*)\}\{([^{}]*)\}", r"((\1)/(\2))", s)
        s = re.sub(r"\\sqrt\[([^\]]*)\]\{([^{}]*)\}", r"((\2)**(1/(\1)))", s)
        s = re.sub(r"\\sqrt\{([^{}]*)\}", r"sqrt(\1)", s)
        s = re.sub(r"\^\{([^{}]*)\}", r"**(\1)", s)
        s = re.sub(r"\{([^{}]*)\}", r"(\1)", s)
        if s == before:
            break
    s = s.replace("^", "**")
    if "\\" in s or "{" in s or "__" in s or len(s) > 200 or not _SYMPY_OK.fullmatch(s):
        return None
    return s


def _sympy_expr(s: str):
    text = _to_sympy_text(s)
    if text is None:
        return None
    try:
        from sympy.parsing.sympy_parser import (
            convert_xor, implicit_multiplication_application, parse_expr, standard_transformations)
        return parse_expr(text, transformations=standard_transformations
                          + (implicit_multiplication_application, convert_xor), evaluate=True)
    except Exception:
        return None


def _close(a: complex, b: complex) -> bool:
    return abs(a - b) <= 1e-6 * max(1.0, abs(b))


def _plain_number(s: str) -> float | None:
    m = re.fullmatch(r"-?\d+(?:\.\d+)?", s)
    return float(s) if m else None


def _scalar_equal(pred: str, gold: str) -> bool:
    if pred == gold:
        return True
    p, g = _plain_number(pred), _plain_number(gold)
    if p is not None and g is not None:
        return _close(p, g)
    a, b = _sympy_expr(pred), _sympy_expr(gold)
    if a is None or b is None:
        return False
    try:
        symbols = sorted(a.free_symbols | b.free_symbols, key=str)
        if not symbols:
            va, vb = complex(a.evalf()), complex(b.evalf())
            return _close(va, vb)
        # 변수가 있으면 정해진 값 몇 개를 대입해 모두 같아야 동치로 본다
        for trial in (0.37, 1.91, -2.53):
            env = {sym: trial + 0.11 * k for k, sym in enumerate(symbols)}
            if not _close(complex(a.evalf(subs=env)), complex(b.evalf(subs=env))):
                return False
        return True
    except Exception:
        return False


def answers_equal(pred: str | None, gold: str) -> bool:
    p, g = normalize(pred), normalize(gold)
    if not p or not g:
        return False
    if p == g:
        return True
    po, pc, pin = _outer(p)
    go, gc, gin = _outer(g)
    p_items, g_items = _split_top_level(pin), _split_top_level(gin)
    if len(g_items) == 1 and len(p_items) == 1:
        if (po, pc) != (go, gc):
            # 괄호 하나만 감싼 경우: (5)와 5는 같게 본다
            return _scalar_equal(pin if po in "(" else p, gin if go in "(" else g)
        return _scalar_equal(pin, gin)
    if len(p_items) != len(g_items):
        return False
    ordered = go in "([" and go != ""
    if ordered:
        if (po, pc) != (go, gc):
            return False
        return all(_scalar_equal(a, b) for a, b in zip(p_items, g_items))
    if po not in ("", "{"):
        return False
    remaining = list(g_items)
    for item in p_items:
        hit = next((k for k, cand in enumerate(remaining) if _scalar_equal(item, cand)), None)
        if hit is None:
            return False
        remaining.pop(hit)
    return True


def score(truth: str, output: str) -> tuple[bool, str | None, str]:
    """(정답 여부, 추출한 답, 출처)."""
    predicted, source = extract_answer(output)
    return answers_equal(predicted, str(truth)), predicted, source


def score_y4(output: str, truth: str, meta: dict | None = None) -> bool:
    """run_harness.paper_rescore / run_raw가 부르는 형태."""
    return score(truth, output)[0]


SCORERS = {"score_y4": score_y4}


# ================================================================ 결과 폴더 다시 채점

def harness_score(truth: str, output: str) -> tuple[bool, object]:
    """하네스 기본 채점(Math500.score). 비교용으로 다시 계산한다."""
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    from tests.benchmarks.agentloop.harness.benchmarks.math500 import Math500
    from tests.benchmarks.agentloop.harness.types import Sample
    correct, predicted = Math500().score(Sample("x", "", truth), output)
    return bool(correct), predicted


def rescore(run_dir: Path) -> dict:
    records = [json.loads(line) for line in open(run_dir / "records.jsonl", encoding="utf-8") if line.strip()]
    rows = []
    for r in records:
        truth, output = str(r["ground_truth"]), r.get("output") or ""
        paper_correct, paper_pred, source = score(truth, output)
        harness_correct, harness_pred = harness_score(truth, output)
        rows.append({"sample_id": r["sample_id"], "ground_truth": truth,
                     "paper_prediction": paper_pred, "paper_correct": paper_correct, "answer_source": source,
                     "harness_prediction": harness_pred, "harness_correct": harness_correct})
    with open(run_dir / "paper_scored.jsonl", "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    n = len(rows) or 1
    harness_only = [x["sample_id"] for x in rows if x["harness_correct"] and not x["paper_correct"]]
    paper_only = [x["sample_id"] for x in rows if x["paper_correct"] and not x["harness_correct"]]
    summary = {
        "run": run_dir.name, "n": len(rows),
        "accuracy": {"harness": round(100 * sum(x["harness_correct"] for x in rows) / n, 1),
                     "paper": round(100 * sum(x["paper_correct"] for x in rows) / n, 1)},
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
        print(f"[{s['run']}] harness {a['harness']}%  ->  paper {a['paper']}%  (n={s['n']})")
        print(f"  answer source: {s['answer_source']}")
        print(f"  harness만 정답 {s['flips']['harness_only']['count']} / paper만 정답 {s['flips']['paper_only']['count']}")


if __name__ == "__main__":
    main(sys.argv[1:])
