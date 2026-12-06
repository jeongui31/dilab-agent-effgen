"""Find SimpleQA records whose web search failed; optionally drop them. Written by us.

The harness's web_search (ddgs, no API key) is refused often enough that half
the SimpleQA items saw "Error: search failed". live.py also caches every
search result, refusals included, and replays it for the same query. So a
retry has to (1) remove the refused results from the cache and (2) remove the
affected records, after which run_cell.py's resume re-runs only those items.

    python drop_failed_searches.py <results_root> <system> count
    python drop_failed_searches.py <results_root> <system> drop

Prints one line:  "<k> of <n> records with a failed search"  (count), or
                  "dropped <k> of <n>; purged <m> cached failures"  (drop).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

MODEL_DIR = "Qwen_Qwen2.5-3B-Instruct"
MARK = "search failed"  # builtin.web_search: "Error: search failed (...)"


def failed(row: dict) -> bool:
    calls = (row.get("attempt") or {}).get("tool_calls") or []
    return any(MARK in str(c.get("result", "")) for c in calls)


def main() -> None:
    root, system, mode = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
    path = root / MODEL_DIR / "simpleqa" / system / "records.jsonl"
    rows = []
    if path.exists():
        rows = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
    bad = [r for r in rows if failed(r)]

    if mode == "count":
        print(f"{len(bad)} of {len(rows)} records with a failed search")
        return

    keep = [r for r in rows if not failed(r)]
    with open(path, "w", encoding="utf-8") as f:
        for r in keep:
            f.write(json.dumps(r, default=str) + "\n")
    purged = 0
    for cached in (root / "_tool_cache").glob("web_search-*.json"):
        try:
            if MARK in json.loads(cached.read_text()).get("result", ""):
                cached.unlink()
                purged += 1
        except Exception:
            pass
    print(f"dropped {len(bad)} of {len(rows)}; purged {purged} cached failures")


if __name__ == "__main__":
    main()
