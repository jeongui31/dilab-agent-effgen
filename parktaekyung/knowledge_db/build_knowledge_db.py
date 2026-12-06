"""Knowledge corpus for the retrieval sets (ARC-C here), rebuilt by us.

The public harness loads ``$AGENTLOOP_DATA_DIR/knowledge_db/build_knowledge_db.py``
and calls ``KnowledgeSearchTool().load()`` and ``.search_formatted(q, max_results=3)``,
but that file is not in the effGen repository. This is our stand-in, written to
the description in EffGen §4.1 ("Retrieval Benchmark Construction"):

* corpus from the train/validation question-answer pairs of ARC and
  CommonsenseQA (15K+ pairs), with every test instance excluded;
* entries sharing a question id, or over 90% token overlap with the query,
  are filtered;
* keyword extraction with stopword removal, BM25-style retrieval of 2-3 entries.

What the paper does not say, and what we chose:

* CommonsenseQA's validation split is its evaluation split (the paper scores it),
  so only its train split goes in;
* an entry is "question + correct option text"; the datasets carry no
  explanations;
* "90% overlap" is |query ∩ entry| / min(|query|, |entry|) over content tokens;
* BM25 with k1=1.5, b=0.75.

Run as a script to build ``entries.jsonl`` next to this file:

    python build_knowledge_db.py
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ENTRIES = HERE / "entries.jsonl"

STOPWORDS = set("""
a an the and or but if of to in on at by for with from as is are was were be been being
this that these those it its it's which who whom whose what when where why how
do does did doing have has had having can could will would shall should may might must
i you he she we they me him her us them my your his our their not no yes so than then
there here into about above below over under again further once all any both each few
more most other some such only own same too very just also up down out off s t
""".split())

_WORD = re.compile(r"[a-z0-9]+")


def tokens(text: str) -> list[str]:
    return [w for w in _WORD.findall(str(text).lower()) if w not in STOPWORDS and len(w) > 1]


# ------------------------------------------------------------------ building


def _arc_rows(config: str, split: str):
    from datasets import load_dataset

    for row in load_dataset("allenai/ai2_arc", config, split=split):
        labels = [str(x) for x in row["choices"]["label"]]
        texts = list(row["choices"]["text"])
        key = str(row["answerKey"]).strip()
        if key in labels:
            yield row["id"], row["question"], texts[labels.index(key)]


def _csqa_rows(split: str):
    from datasets import load_dataset

    for row in load_dataset("tau/commonsense_qa", split=split):
        labels = list(row["choices"]["label"])
        texts = list(row["choices"]["text"])
        key = str(row["answerKey"]).strip()
        if key in labels:
            yield row["id"], row["question"], texts[labels.index(key)]


def build() -> int:
    from datasets import load_dataset

    # Every test question of the three retrieval sets, so none can leak in.
    test_questions: set[str] = set()
    for config in ("ARC-Challenge", "ARC-Easy"):
        for row in load_dataset("allenai/ai2_arc", config, split="test"):
            test_questions.add(row["question"].strip().lower())
    for row in load_dataset("tau/commonsense_qa", split="validation"):
        test_questions.add(row["question"].strip().lower())

    sources = []
    for config in ("ARC-Challenge", "ARC-Easy"):
        for split in ("train", "validation"):
            sources.append((f"{config}/{split}", _arc_rows(config, split)))
    sources.append(("CommonsenseQA/train", _csqa_rows("train")))

    seen: set[str] = set()
    n = 0
    with open(ENTRIES, "w", encoding="utf-8") as out:
        for source, rows in sources:
            for qid, question, answer in rows:
                key = question.strip().lower()
                if key in test_questions or key in seen:
                    continue
                seen.add(key)
                out.write(json.dumps({"id": qid, "source": source,
                                      "question": question, "answer": answer}) + "\n")
                n += 1
    return n


# ------------------------------------------------------------------- the tool


class KnowledgeSearchTool:
    """BM25 over the entries. The interface the harness calls."""

    k1 = 1.5
    b = 0.75
    overlap_cutoff = 0.9

    def __init__(self) -> None:
        self.entries: list[dict] = []
        self.doc_tokens: list[list[str]] = []
        self.df: Counter = Counter()
        self.avgdl = 0.0

    def load(self) -> None:
        if not ENTRIES.exists():
            raise FileNotFoundError(f"{ENTRIES} missing; run build_knowledge_db.py")
        with open(ENTRIES, encoding="utf-8") as f:
            self.entries = [json.loads(line) for line in f if line.strip()]
        self.doc_tokens = [tokens(e["question"] + " " + e["answer"]) for e in self.entries]
        self.postings: dict[str, list[tuple[int, int]]] = {}
        for i, toks in enumerate(self.doc_tokens):
            for term, f in Counter(toks).items():
                self.postings.setdefault(term, []).append((i, f))
        self.df = Counter({t: len(p) for t, p in self.postings.items()})
        self.avgdl = sum(len(t) for t in self.doc_tokens) / max(len(self.doc_tokens), 1)

    def _idf(self, term: str) -> float:
        n = len(self.entries)
        df = self.df.get(term, 0)
        return math.log(1 + (n - df + 0.5) / (df + 0.5))

    def search(self, query: str, max_results: int = 3) -> list[dict]:
        q = tokens(query)
        if not q:
            return []
        qset = set(q)
        acc: dict[int, float] = {}
        for term in qset:
            idf = self._idf(term)
            for i, f in self.postings.get(term, ()):
                dl = len(self.doc_tokens[i])
                denom = f + self.k1 * (1 - self.b + self.b * dl / self.avgdl)
                acc[i] = acc.get(i, 0.0) + idf * f * (self.k1 + 1) / denom
        scored = sorted(((s, i) for i, s in acc.items()), reverse=True)
        hits = []
        for s, i in scored:
            entry_q = set(tokens(self.entries[i]["question"]))
            if entry_q:
                overlap = len(qset & entry_q) / min(len(qset), len(entry_q))
                if overlap > self.overlap_cutoff:
                    continue  # near-duplicate of the query: treated as leakage
            hits.append({**self.entries[i], "score": round(s, 3)})
            if len(hits) >= max_results:
                break
        return hits

    def search_formatted(self, query: str, max_results: int = 3) -> str:
        hits = self.search(query, max_results=max_results)
        if not hits:
            return "No relevant entries found."
        return "\n\n".join(
            f"[{k}] Q: {h['question']}\nA: {h['answer']}" for k, h in enumerate(hits, 1)
        )


if __name__ == "__main__":
    count = build()
    print(f"wrote {count} entries to {ENTRIES}")
