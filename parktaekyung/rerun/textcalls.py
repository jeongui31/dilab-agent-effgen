"""Read tool calls a small model wrote as <tool_call>...</tool_call> text that vLLM's hermes
parser could not read. No heavy imports, so it can be tested on its own.

Shapes seen in the 3B runs (results_rawtool2):
    {"name": "python_exec", "arguments": {"code": "..."}          one "}" short (most common)
    {"name": "python_exec", "arguments": {"code": "..."}\n()}     "()" before the last "}"
    {"name": "python_exec", "arguments": {"code": "..."}}]        stray "]"
    ,{"name": ...}                                                 leading comma
    code with raw newlines / tabs inside the JSON string
The fix for the brace shapes: keep everything up to the end of the last JSON string and
close the braces that are still open there.
"""

from __future__ import annotations

import json
import re

TAG = re.compile(r"<tool_call>\s*(.*?)\s*(?:</tool_call>|(?=<tool_call>)|$)", re.S)


def _loads(t: str):
    try:
        return json.loads(t, strict=False)  # strict=False: raw newlines/tabs inside strings
    except json.JSONDecodeError:
        return None


def _close_braces(t: str) -> str | None:
    """Cut right after the last complete JSON string and close the braces still open there
    (whatever followed, "}", "()}", "}]" or nothing, is replaced). None if the text does
    not look like a JSON object."""
    if not t.startswith("{"):
        return None
    depth, in_str, esc, last_end, depth_at = 0, False, False, -1, 0
    for i, ch in enumerate(t):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
                last_end, depth_at = i + 1, depth
        elif ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
    if last_end < 0 or depth_at <= 0:
        return None
    return t[:last_end] + "}" * depth_at


def _one(body: str, arg_name: dict) -> dict | None:
    body = body.strip()
    if body.startswith("```"):
        body = re.sub(r"^```\w*\s*|\s*```$", "", body).strip()
    body = body.lstrip(",>").strip()
    d = _loads(body)
    if not isinstance(d, dict):
        fixed = _close_braces(body)
        d = _loads(fixed) if fixed else None
    if isinstance(d, dict) and isinstance(d.get("name"), str):
        args = d.get("arguments", d.get("parameters", {}))
        if isinstance(args, str):
            args = _loads(args) or ({arg_name[d["name"]]: args} if d["name"] in arg_name else {})
        if not isinstance(args, dict):
            args = {}
        return {"function": {"name": d["name"], "arguments": json.dumps(args, ensure_ascii=False)}}
    # last resort: unescaped quotes inside the code break the JSON; take the argument string
    # from its opening quote to the last quote before the closing brackets
    for name, arg in arg_name.items():
        if re.search(r'"name"\s*:\s*"%s"' % name, body):
            m = re.search(r'"%s"\s*:\s*"(.*)"[\s})\](]*$' % arg, body, re.S)
            if m:
                val = m.group(1)
                v2 = _loads(f'"{val}"')
                if v2 is None:
                    v2 = val.encode().decode("unicode_escape", errors="ignore") if "\\n" in val else val
                return {"function": {"name": name, "arguments": json.dumps({arg: v2}, ensure_ascii=False)}}
    return None


def parse_text_calls(text: str, arg_name: dict) -> list[dict]:
    """All calls in the model's turn. A small model may not stop after its call and goes on
    to write "<|im_start|>user", a made-up tool result and more calls; only what comes
    before that is its turn. Calls to tools that do not exist are kept (the tool runner
    answers them with an error), so the model gets feedback instead of having its call
    text taken as the final answer."""
    text = text.split("<|im_start|>")[0]
    out = []
    for body in TAG.findall(text):
        c = _one(body, arg_name)
        if c:
            out.append(c)
    return out
