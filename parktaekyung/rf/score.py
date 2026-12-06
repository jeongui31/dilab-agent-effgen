"""Scoring without effGen.

MATH-500   math-verify (Hugging Face): parses LaTeX and plain expressions into sympy and
           compares them as maths, so \\frac 59, 5/9 and 0.5555556 are the same answer.
           A tool's printed value (Python/sympy text such as sqrt(5)/2, 6 + 9*I,
           Union(Interval...)) is first turned into LaTeX by sympy in a child process.
BB-Easy    the BeyondBench easy-task rule, copied from effGen's harness
           (tests/benchmarks/agentloop/harness/benchmarks/beyondbench.py) so BB numbers
           stay comparable: boxed span first, then an "answer" lead-in, then the last
           line; integers exact, sorted lists exact, division/mean/median within 0.1.

math-verify uses signal-based timeouts, so call these from the main thread only.
"""

from __future__ import annotations

import re
import subprocess
import sys
from typing import Any

from math_verify import ExprExtractionConfig, LatexExtractionConfig, parse, verify

# ------------------------------------------------------------------ MATH-500

_TO_LATEX = r"""
import re, sys, sympy
t = sys.stdin.read().strip()
t = re.sub(r"(?<![\w.])(\d+(?:\.\d+)?)j\b", r"\1*I", t)   # Python complex 9j -> 9*I
e = sympy.sympify(t)
try:
    e = sympy.nsimplify(e) if e.is_Float else sympy.simplify(e)
except Exception:
    pass
print(re.sub(r"\s+i\b", "i", sympy.latex(e)))   # "9 i" -> "9i", which math-verify reads as imaginary
"""


def tool_to_latex(text: str, timeout: float = 10.0) -> str | None:
    """sympy's LaTeX for a printed Python value, or None when it is not an expression."""
    t = str(text).strip()
    if not t or len(t) > 500:
        return None
    try:
        p = subprocess.run([sys.executable, "-I", "-c", _TO_LATEX], input=t, capture_output=True,
                           text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return None
    out = p.stdout.strip()
    return out if p.returncode == 0 and out else None


def math_gold(answer: str):
    return parse(f"${answer}$", extraction_config=[LatexExtractionConfig()])


def math_pred(text: str):
    """The answer a model's written solution ends with (last \\boxed{} first)."""
    return parse(str(text or ""))


def math_tool(value: str, tex: str | None = None):
    """A program's printed value: as LaTeX via sympy if possible, else read as it is.
    tex: tool_to_latex(value) when already computed (it is slow; run it in worker threads)."""
    tex = tex if tex is not None else tool_to_latex(value)
    if tex:
        got = parse(f"${tex}$", extraction_config=[LatexExtractionConfig()])
        if got:
            return got
    return parse(str(value), extraction_config=[ExprExtractionConfig(), LatexExtractionConfig()])


def math_same(a, b) -> bool:
    if not a or not b:
        return False
    try:
        return bool(verify(a, b))
    except Exception:
        return False


# ------------------------------------------------------------------- BB-Easy
# (copied from effGen's harness, see the module docstring)


def _boxed(response: str) -> str | None:
    if not response:
        return None
    for pattern in [r"\\boxed\{([^{}]+)\}", r"\\boxed\{\\text\{([^{}]+)\}\}", r"\[boxed\{([^{}]+)\}\]"]:
        matches = re.findall(pattern, response)
        if matches:
            return matches[-1].strip()
    return None


_ANSWER_LEAD = re.compile(
    r"(?:final\s+answer|the\s+answer\s+is|the\s+result\s+is|answer)\s*[:\-]?\s*(.+)", re.IGNORECASE)


def _answer_text(response: str) -> tuple[str | None, bool]:
    boxed = _boxed(response)
    if boxed:
        return boxed, True
    if not response:
        return None, False
    lines = [line.strip() for line in response.strip().splitlines() if line.strip()]
    if not lines:
        return None, False
    for line in reversed(lines):
        match = _ANSWER_LEAD.search(line)
        if match and match.group(1).strip():
            return match.group(1).strip(), False
    return lines[-1], False


def _pick_number(nums: list[str], boxed: bool) -> str | None:
    if not nums:
        return None
    return nums[0] if boxed else nums[-1]


def _parse_easy(answer: str | None, task: str, boxed: bool = True) -> Any:
    if not answer:
        return None
    try:
        if task == "sorting":
            nums = re.findall(r"-?\d+", answer)
            return [int(n) for n in nums] if nums else None
        if task == "comparison":
            low = answer.lower()
            for k in ("greater than", "less than", "equal to"):
                if k.split()[0] in low:
                    return k
            return answer
        if task in {"division", "mean", "median"}:
            picked = _pick_number(re.findall(r"-?\d+\.?\d*", answer), boxed)
            return float(picked) if picked is not None else None
        picked = _pick_number(re.findall(r"-?\d+", answer), boxed)
        return int(picked) if picked is not None else None
    except (ValueError, IndexError):
        return None


def bb_pred(text: str, task: str) -> Any:
    span, boxed = _answer_text(str(text or ""))
    return _parse_easy(span, task, boxed=boxed)


_FRAC = re.compile(r"^\(?\s*(-?\d+(?:\.\d+)?)\s*/\s*(-?\d+(?:\.\d+)?)\s*\)?$")
_FRAC_CALL = re.compile(r"^(?:Fraction|Rational|sympy\.Rational)\(\s*(-?\d+)\s*,\s*(-?\d+)\s*\)$")


def bb_tool(value: str, task: str) -> Any:
    """A program's printed value. An exact fraction (25/2, Fraction(25, 2), Rational(25, 2))
    is turned into its value first: the BB rule reads only the first number of a span, so
    "25/2" would otherwise be read as 25."""
    v = str(value or "").replace("\x08", "\\b").replace("\x0c", "\\f").strip()  # old records
    span, boxed = _answer_text(v)
    s = (span if boxed else v).strip()
    m = _FRAC.match(s) or _FRAC_CALL.match(s)
    if m and float(m.group(2)) != 0:
        x = float(m.group(1)) / float(m.group(2))
        s = str(int(x)) if x.is_integer() else repr(x)
    return _parse_easy(s, task, boxed=True)


def bb_same(a: Any, b: Any, task: str) -> bool:
    if a is None or b is None:
        return False
    if task == "sorting":
        return list(a) == list(b)
    if task == "comparison":
        return str(a).lower() == str(b).lower()
    if task in {"division", "mean", "median"}:
        try:
            return abs(float(a) - float(b)) < 0.1
        except (TypeError, ValueError):
            return False
    return a == b


# ----------------------------------------------------------------- GSM-Hard
# One number per answer. A parsed answer is (exact value, decimals as written).
# Two answers are the same when they differ by less than rounding of the less precise
# one to the decimals it shows (1550109.75 vs 1550109.8 is not, 19.99998 vs 19.999980473
# is), or by float noise (1806106.8000000003; 1e-6 plus 1e-15 relative). A whole number
# never matches a non-whole one: 4767233 is not 4767232.5.

from fractions import Fraction  # noqa: E402

_G_NUM = r"-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?"


def _boxed_full(text: str) -> str | None:
    """Content of the last \\boxed{...}, nested braces allowed."""
    i = text.rfind("\\boxed")
    while i != -1:
        j = text.find("{", i)
        if j != -1:
            depth, k = 0, j
            while k < len(text):
                depth += {"{": 1, "}": -1}.get(text[k], 0)
                if depth == 0:
                    return text[j + 1:k]
                k += 1
        i = text.rfind("\\boxed", 0, i)
    return None


def _g_clean(s: str) -> str:
    s = s.replace("\u2212", "-").replace("\\!", "").replace("\\,", "").replace("\\ ", " ")
    s = re.sub(r"\\(?:text|mathrm|textbf|mbox)\{[^{}]*\}", " ", s)
    s = re.sub(r"\\(?:d|t)?frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1)/(\2)", s)
    s = re.sub(r"(\d)\s*\\times\s*10\^\{?(-?\d+)\}?", r"\1e\2", s)
    s = re.sub(r"(?<=\d),(?=\d{3}\b)", "", s)  # 1,234,567
    return s.replace("$", " ").replace("\\%", " ").replace("%", " ")


def _g_value(s: str, last: bool):
    """(Fraction, decimals) of a fraction a/b or the first/last number in s."""
    s = _g_clean(s)
    m = (re.search(rf"\(?\s*({_G_NUM})\s*\)?\s*/\s*\(?\s*({_G_NUM})\s*\)?", s)
         or re.search(rf"(?:Fraction|Rational)\(\s*({_G_NUM})\s*,\s*({_G_NUM})\s*\)", s))
    if m and Fraction(m.group(2)) != 0 and len(s.strip()) <= len(m.group(0)) + 3:
        return Fraction(m.group(1)) / Fraction(m.group(2)), 99
    nums = re.findall(_G_NUM, s)
    if not nums:
        return None
    t = nums[-1] if last else nums[0]
    dec = 0 if "e" in t.lower() or "." not in t else len(t.split(".")[1])
    return Fraction(t), (99 if "e" in t.lower() else dec)


def gsm_pred(text: str):
    text = str(text or "")
    box = _boxed_full(text)
    if box is not None:
        return _g_value(box, last=False)
    return _g_value(text, last=True)


def gsm_tool(value: str):
    return _g_value(str(value or ""), last=True)


def gsm_same(a, b) -> bool:
    if a is None or b is None:
        return False
    (x, dx), (y, dy) = a, b
    # float noise only (a few ulp): a relative 1e-9 would let 6277334001 match 6277334000
    if abs(x - y) <= Fraction(1, 10**6) + Fraction(1, 10**15) * max(abs(x), abs(y)):
        return True
    d = min(dx, dy)
    if d == 0 or d >= 99:
        return False
    return abs(x - y) <= Fraction(1, 2 * 10**d) + Fraction(1, 10**12)


def gsm_show(p) -> str:
    if p is None:
        return ""
    x, _ = p
    return str(x.numerator) if x.denominator == 1 else repr(float(x))


# ------------------------------------------------------------------ one API


class Scorer:
    """read(item, text) / read_tool(item, value) give a parsed answer; same(item, a, b)
    compares two parsed answers; gold(item) is the parsed reference."""

    def __init__(self, bench: str) -> None:
        self.bench = bench

    def gold(self, item: dict):
        if self.bench == "math500":
            return math_gold(item["answer"])
        if self.bench == "gsmhard":
            return gsm_tool(item["answer"])
        return item["answer"]

    def read(self, item: dict, text: str):
        if self.bench == "math500":
            return math_pred(text)
        if self.bench == "gsmhard":
            return gsm_pred(text)
        return bb_pred(text, item["meta"]["task"])

    def prepare_tool(self, value: str) -> str | None:
        """Slow, thread-safe part of reading a tool value (MATH only)."""
        return tool_to_latex(value) if self.bench == "math500" else None

    def read_tool(self, item: dict, value: str, prepared: str | None = None):
        if self.bench == "math500":
            return math_tool(value, prepared if prepared is not None else "")
        if self.bench == "gsmhard":
            return gsm_tool(value)
        return bb_tool(value, item["meta"]["task"])

    def same(self, item: dict, a, b) -> bool:
        if self.bench == "math500":
            return math_same(a, b)
        if self.bench == "gsmhard":
            return gsm_same(a, b)
        return bb_same(a, b, item["meta"]["task"])

    def show(self, parsed) -> str:
        if self.bench == "math500":
            return str(parsed[-1]) if parsed else ""
        if self.bench == "gsmhard":
            return gsm_show(parsed)
        return "" if parsed is None else str(parsed)
