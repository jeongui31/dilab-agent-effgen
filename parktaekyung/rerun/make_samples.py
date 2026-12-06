"""The five sample files for the three-system re-run. All three systems read these files.

ARC-C       300 of 1,172: proportional to schoolGrade (3..9), random within grade, seed 42.
            grade comes from AI2's ARC-V1-Feb2018.zip, joined on id == questionID.
SimpleQA    500 of 4,326: proportional to topic (10), random within topic, seed 42.
MATH-500    all 500, by the harness loader.
BB-Easy     all 240, the harness fixture (the public generator makes 240).
LongMemEval all 500, by the harness loader. The loader keeps only the last 12,000
            characters of the history, so each item is tagged with whether its
            evidence turns survived that cut (meta.evidence; no scorer reads it).

Allocation is largest remainder; the seats left over go to the largest fractions.

    .venv-effgen/bin/python rerun/make_samples.py
"""

from __future__ import annotations

import ast
import csv
import hashlib
import io
import json
import os
import random
import sys
import urllib.request
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

KIT = Path(__file__).resolve().parents[1]
REPO = Path(os.environ.get("EFFGEN_REPO", KIT / "effGen")).resolve()
DATA = Path(os.environ.get("KIT_DATA_DIR", KIT / "data")).resolve()
OUT = DATA / "rerun"
os.environ["AGENTLOOP_DATA_DIR"] = str(DATA)
sys.path.insert(0, str(REPO))

from tests.benchmarks.agentloop.harness.benchmarks import load_benchmark  # noqa: E402
from tests.benchmarks.agentloop.live import default_samples_path  # noqa: E402

SEED = 42
ARC_ZIP = "https://ai2-public-datasets.s3.amazonaws.com/arc/ARC-V1-Feb2018.zip"
ARC_MEMBER = "ARC-V1-Feb2018-2/ARC-Challenge/ARC-Challenge-Test.csv"
SIMPLEQA = "https://openaipublic.blob.core.windows.net/simple-evals/simple_qa_test_set.csv"


class RemoteFile(io.RawIOBase):
    """Seekable HTTP file, so one CSV can be read out of the 680 MB archive."""

    def __init__(self, url: str) -> None:
        self.url, self.pos = url, 0
        head = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(head, timeout=60) as r:
            self.size = int(r.headers["Content-Length"])

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        self.pos = (0, self.pos, self.size)[whence] + offset
        return self.pos

    def readinto(self, buf) -> int:
        if self.pos >= self.size or not len(buf):
            return 0
        last = min(self.size, self.pos + len(buf)) - 1
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{last}"})
        with urllib.request.urlopen(req, timeout=120) as r:
            if r.status != 206:
                raise OSError(f"{self.url}: expected HTTP 206, got {r.status}")
            data = r.read()
        buf[: len(data)] = data
        self.pos += len(data)
        return len(data)


def allocate(sizes: dict, k: int) -> dict:
    total = sum(sizes.values())
    quota = {g: k * n / total for g, n in sizes.items()}
    alloc = {g: int(q) for g, q in quota.items()}
    for g in sorted(quota, key=lambda g: (-(quota[g] - alloc[g]), g))[: k - sum(alloc.values())]:
        alloc[g] += 1
    return alloc


def stratified(strata: list, k: int) -> tuple[list[int], dict]:
    groups = defaultdict(list)
    for i, value in enumerate(strata):
        groups[value].append(i)
    alloc = allocate({g: len(v) for g, v in groups.items()}, k)
    rng = random.Random(SEED)
    picked = []
    for g in sorted(groups):
        picked += rng.sample(groups[g], alloc[g])
    return sorted(picked), {g: [len(groups[g]), alloc[g]] for g in sorted(groups)}


def arc_c() -> tuple[list[dict], dict]:
    from datasets import load_dataset

    with zipfile.ZipFile(RemoteFile(ARC_ZIP)) as z:  # zipfile checks the CRC
        meta = list(csv.DictReader(io.StringIO(z.read(ARC_MEMBER).decode("utf-8-sig"))))
    by_id = {r["questionID"]: r for r in meta}
    hf = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
    samples = load_benchmark("arc_c").load()  # same split, same order: arc_c-<row>
    assert len(samples) == len(hf) == len(by_id) == 1172
    for s, r in zip(samples, hf):
        assert s.question == r["question"], f"order differs at {s.sample_id}"
        assert r["id"] in by_id, f"{r['id']} has no questionID"
        assert r["answerKey"] == by_id[r["id"]]["AnswerKey"], f"answer differs at {r['id']}"

    picked, strata = stratified([by_id[r["id"]]["schoolGrade"] for r in hf], 300)
    rows = []
    for i in picked:
        d = samples[i].to_dict()
        d["meta"] = {**d["meta"], "arc_id": hf[i]["id"], "grade": by_id[hf[i]["id"]]["schoolGrade"]}
        rows.append(d)
    return rows, strata


def simpleqa() -> tuple[list[dict], dict]:
    with urllib.request.urlopen(SIMPLEQA, timeout=60) as r:
        table = list(csv.DictReader(io.StringIO(r.read().decode("utf-8"))))
    assert len(table) == 4326
    info = [ast.literal_eval(r["metadata"]) for r in table]
    picked, strata = stratified([m["topic"] for m in info], 500)
    rows = [{"sample_id": f"simpleqa-{i}", "question": table[i]["problem"],
             "answer": table[i]["answer"], "context": "",
             "meta": {"source": "openai/simple-evals", "topic": info[i]["topic"],
                      "answer_type": info[i]["answer_type"]}} for i in picked]
    return rows, strata


def longmemeval() -> tuple[list[dict], dict]:
    from tests.benchmarks.agentloop.harness.benchmarks.memory import MAX_CONTEXT_CHARS

    raw = json.loads((DATA / "longmemeval" / "longmemeval_oracle.json").read_text())
    bench = load_benchmark("longmemeval")
    samples = bench.load()
    assert len(samples) == len(raw) == 500
    rows, seen = [], Counter()
    for s, item in zip(samples, raw):
        history = bench._format_history(item)  # the loader's text, before it is cut
        cut = max(0, len(history) - MAX_CONTEXT_CHARS)
        spans, pos = [], 0
        for session, date in zip(item["haystack_sessions"], item["haystack_dates"]):
            for j, t in enumerate([None, *session]):
                line = (f"\n--- Conversation on {date} ---" if j == 0 else
                        ("User: " if t.get("role") == "user" else "Assistant: ") + t.get("content", ""))
                if j and t.get("has_answer"):
                    assert history[pos:pos + len(line)] == line
                    spans.append((pos, pos + len(line)))
                pos += len(line) + 1
        tag = ("unmarked" if not spans else
               "all_kept" if all(a >= cut for a, _ in spans) else
               "all_lost" if all(b <= cut for _, b in spans) else "incomplete")
        seen[tag] += 1
        d = s.to_dict()
        d["meta"] = {**d["meta"], "evidence": tag}
        rows.append(d)
    return rows, dict(seen)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fixture = default_samples_path("bb_easy")
    built = {
        "math500": ([s.to_dict() for s in load_benchmark("math500").load()], {}),
        "bb_easy": ([json.loads(x) for x in fixture.read_text().splitlines() if x.strip()], {}),
        "simpleqa": simpleqa(),
        "longmemeval": longmemeval(),
        "arc_c": arc_c(),
    }
    manifest = {"seed": SEED, "sets": {}}
    for bench, (rows, strata) in built.items():
        body = "".join(json.dumps(r, ensure_ascii=False, default=str) + "\n" for r in rows)
        path = OUT / f"{bench}.jsonl"
        if path.exists() and path.read_text(encoding="utf-8") != body:
            sys.exit(f"{path} exists and differs; move it away before drawing again")
        path.write_text(body, encoding="utf-8")
        ids = hashlib.sha256("\n".join(r["sample_id"] for r in rows).encode()).hexdigest()[:16]
        manifest["sets"][bench] = {"n": len(rows), "ids_sha256": ids, "strata": strata}
        print(f"{bench:<12} n={len(rows):<4} ids={ids}  {strata or ''}")
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
