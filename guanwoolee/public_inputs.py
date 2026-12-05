"""Prepare the five evaluation sets and an ARC-C index from public sources."""

from __future__ import annotations

import ast
import csv
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, replace
from fractions import Fraction
from functools import partial
from hashlib import sha256
import heapq
from importlib import import_module
import io
import json
import math
from pathlib import Path
import random
import re
import tempfile
import unicodedata
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, build_opener


MAX_ASSET_BYTES = 128 * 1024 * 1024
UPSTREAM_REVISION = "a98f74f8daeb73b0bd54c2fd7dd4b10506e63ca9"
ARC_REVISION = "210d026faf9955653af8916fad021475a3f00453"
BENCHMARK_COUNTS = {"math500": 500, "bb_easy": 500, "simpleqa": 500, "longmemeval": 500, "arc_c": 300}


@dataclass(frozen=True)
class Asset:
    name: str
    url: str
    digest: str


MATH500 = Asset(
    "math500-test.jsonl",
    "https://huggingface.co/datasets/HuggingFaceH4/MATH-500/resolve/6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be/test.jsonl",
    "35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132",
)
SIMPLEQA = Asset(
    "simple_qa_test_set.csv",
    "https://openaipublic.blob.core.windows.net/simple-evals/simple_qa_test_set.csv",
    "feee3f7e7db3617e94e8fcf1977b756ec420ef8568f4e0fcbbe0e92e9d5fc032",
)
LONGMEMEVAL = Asset(
    "longmemeval_oracle.json",
    "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/98d7416c24c778c2fee6e6f3006e7a073259d48f/longmemeval_oracle.json",
    "821a2034d219ab45846873dd14c14f12cfe7776e73527a483f9dac095d38620c",
)
ARC = {
    split: Asset(
        f"arc-challenge-{split}.parquet",
        f"https://huggingface.co/datasets/allenai/ai2_arc/resolve/{ARC_REVISION}/ARC-Challenge/{split}-00000-of-00001.parquet",
        digest,
    )
    for split, digest in (
        ("test", "62f03257e737aed263f55c6abf87c7bb0028a44a6bdd2a26eb1279eb42c1d1e9"),
        ("train", "e488c1587ffdcfc8443f916c53488a95cd471c5790e0746c6bfe4cecf20962cb"),
        ("validation", "395a5c88d1580d69855fbaee9450270578df1ad5af6259771cd0a42c20e99f05"),
    )
}


class PublisherRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        address = urlsplit(newurl)
        host = address.hostname or ""
        allowed_host = (
            host == "huggingface.co" or host.endswith(".huggingface.co") or host.endswith(".hf.co")
            or host == "openaipublic.blob.core.windows.net"
        )
        if (address.scheme != "https" or not allowed_host or address.username is not None
                or address.password is not None or address.port not in (None, 443)):
            raise ValueError("The public asset redirected outside its publisher")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _read_verified(path, asset):
    with path.open("rb") as handle:
        data = handle.read(MAX_ASSET_BYTES + 1)
    if len(data) > MAX_ASSET_BYTES or sha256(data).hexdigest() != asset.digest:
        raise ValueError(f"Public source checksum mismatch for {asset.name}")
    return data


def _fetch(data_directory, asset):
    directory = Path(data_directory)
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / asset.name
    if target.is_file():
        return _read_verified(target, asset)
    opener = build_opener(PublisherRedirect())
    with opener.open(asset.url, timeout=60) as response:
        data = response.read(MAX_ASSET_BYTES + 1)
    if len(data) > MAX_ASSET_BYTES or sha256(data).hexdigest() != asset.digest:
        raise ValueError(f"Public source checksum mismatch for {asset.name}")
    with tempfile.NamedTemporaryFile(dir=directory, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            handle.write(data)
            handle.close()
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)
    return data


def _harness(name):
    return import_module(f"tests.benchmarks.agentloop.harness.{name}")


def _digest(value):
    return sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False).encode("utf-8")).hexdigest()


def _math_samples(data, sample_type):
    for index, line in enumerate(data.decode("utf-8").splitlines()):
        row = json.loads(line)
        yield sample_type(
            f"math500-{index}", row["problem"], str(row["answer"]),
            meta={"subject": row["subject"], "level": row["level"]},
        )


def _simpleqa_samples(data, count, seed, sample_type):
    rows = list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline="")))
    if len(rows) < count:
        raise ValueError("The SimpleQA population is smaller than its requested cohort")
    groups = defaultdict(list)
    for index, row in enumerate(rows):
        metadata = ast.literal_eval(row["metadata"])
        groups[metadata["topic"], metadata["answer_type"]].append(index)

    fractions = {group: Fraction(len(indices) * count, len(rows)) for group, indices in groups.items()}
    quotas = {group: int(proportion) for group, proportion in fractions.items()}
    remainder = count - sum(quotas.values())
    by_fraction = sorted(groups, key=lambda group: (quotas[group] - fractions[group], group))
    for group in by_fraction[:remainder]:
        quotas[group] += 1

    selected = []
    for group, indices in groups.items():
        chosen = sorted(indices, key=lambda index: (_digest([seed, group, str(index)]), index))[:quotas[group]]
        selected.extend((index, group) for index in chosen)
    for index, (topic, answer_type) in sorted(selected):
        row = rows[index]
        yield sample_type(str(index), row["problem"], row["answer"], meta={"topic": topic, "answer_type": answer_type})


def _easy_stratum(sample):
    task = sample.meta["task"]
    return (task, None) if task in {"subtraction", "division"} else (task, sample.meta["list_size"])


def _easy_samples(benchmark, count, seed):
    queues = defaultdict(deque)
    questions = {}
    seeds = list(range(seed, seed + 50, 5))
    weights = None
    initial_state = random.getstate()
    try:
        for batch_seed in seeds:
            batch = benchmark.load(seed=batch_seed)
            groups = Counter(_easy_stratum(sample) for sample in batch)
            if len(batch) != 240 or (weights is not None and groups != weights):
                raise ValueError("Unexpected BB-Easy generator population")
            if weights is None:
                weights = groups
            for sample in batch:
                question = " ".join(sample.question.split())
                if question in questions:
                    if questions[question] != sample.answer:
                        raise ValueError("A repeated BB-Easy question has conflicting answers")
                    continue
                questions[question] = sample.answer
                queues[_easy_stratum(sample)].append(replace(sample, sample_id=f"t48-{batch_seed}-{sample.sample_id}"))
    finally:
        random.setstate(initial_state)

    ordered = list(weights or ())
    pending = [(Fraction(0), rank, 0) for rank, group in enumerate(ordered) if queues[group]]
    heapq.heapify(pending)
    for _ in range(count):
        if not pending:
            raise ValueError("The BB-Easy generator did not produce enough distinct items")
        _, rank, used = heapq.heappop(pending)
        group = ordered[rank]
        yield queues[group].popleft()
        if queues[group]:
            heapq.heappush(pending, (Fraction(used + 1, weights[group]), rank, used + 1))


def _memory_samples(data, sample_type):
    memory = _harness("benchmarks.memory")
    for index, row in enumerate(json.loads(data)):
        yield sample_type(
            f"longmemeval-{row.get('question_id', index)}", row["question"], str(row["answer"]),
            context=memory._clip(memory.LongMemEval._format_history(row)),
            meta={"question_type": row.get("question_type", "unknown")},
        )


def _read_arc(data_directory, split, columns):
    from pyarrow import parquet

    return parquet.read_table(io.BytesIO(_fetch(data_directory, ARC[split])), columns=columns).to_pylist()


def _arc_samples(data_directory, count, seed):
    arc = _harness("benchmarks.retrieval").ARCChallenge()
    rows = _read_arc(data_directory, "test", ["question", "choices", "answerKey"])
    indices = sorted(random.Random(seed).sample(range(len(rows)), count))
    return [arc._make_sample(f"arc_c-{index}", rows[index]) for index in indices]


def source_description(benchmark):
    if benchmark == "bb_easy":
        return {
            "selection": "seeded public generator, unique questions balanced by variation",
            "source": (
                f"https://github.com/ctrl-gaurav/effGen/blob/{UPSTREAM_REVISION}/"
                "tests/benchmarks/agentloop/harness/benchmarks/beyondbench.py"
            ),
        }
    source, selection = {
        "math500": (MATH500, "full test split in source order"),
        "simpleqa": (SIMPLEQA, "proportional sample by topic and answer type"),
        "longmemeval": (LONGMEMEVAL, "full oracle set in source order"),
        "arc_c": (ARC["test"], "seeded sample in original test order"),
    }[benchmark]
    return {"selection": selection, "source": source.url, "source_sha256": source.digest}


def load_samples(benchmark, data_directory, sample_settings):
    """Return complete selected samples and a receipt before applying any run limit."""
    count = sample_settings["count"]
    seed = sample_settings["seed"]
    if type(count) is not int or count != BENCHMARK_COUNTS[benchmark] or type(seed) is not int:
        raise ValueError(f"Expected the published {benchmark} condition's count and an integer seed")
    sample_type = _harness("types").Sample
    if benchmark == "math500":
        samples = list(_math_samples(_fetch(data_directory, MATH500), sample_type))
    elif benchmark == "bb_easy":
        builder = _harness("benchmarks.beyondbench").BeyondBenchEasy()
        samples = list(_easy_samples(builder, count, seed))
    elif benchmark == "simpleqa":
        samples = list(_simpleqa_samples(_fetch(data_directory, SIMPLEQA), count, seed, sample_type))
    elif benchmark == "longmemeval":
        samples = list(_memory_samples(_fetch(data_directory, LONGMEMEVAL), sample_type))
    else:
        samples = _arc_samples(data_directory, count, seed)

    ids = [row.sample_id for row in samples]
    if len(ids) != count or len(set(ids)) != count:
        raise ValueError(f"The selected {benchmark} count or IDs do not match its definition")
    selected_digest = _digest(ids)
    designated_digest = sample_settings.get("selected_ids_sha256")
    if designated_digest is not None and designated_digest != selected_digest:
        raise ValueError(f"The selected {benchmark} IDs do not match the configured digest")
    receipt = {
        **source_description(benchmark), "count": count, "seed": seed,
        "selected_ids_sha256": selected_digest, "samples_sha256": _digest([row.to_dict() for row in samples]),
    }
    return samples, receipt


def _terms(text):
    return re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold())


def _identity(question):
    return " ".join(_terms(question))


class ArcSearch:
    """Read-only BM25 over public questions and unlabelled choices."""

    def __init__(self, documents, receipt):
        self.documents = tuple(documents)
        self.receipt = dict(receipt)
        postings = defaultdict(list)
        sizes = []
        for position, document in enumerate(self.documents):
            words = _terms(document)
            sizes.append(len(words))
            for word, frequency in Counter(words).items():
                postings[word].append((position, frequency))
        self.postings = dict(postings)
        average_size = sum(sizes) / len(sizes)
        self.length_norm = [1.2 * (0.25 + 0.75 * size / average_size) for size in sizes]

    def __call__(self, query):
        candidates = defaultdict(float)
        for term in dict.fromkeys(_terms(query[:2000])[:64]):
            entries = self.postings.get(term, ())
            weight = math.log1p((len(self.documents) - len(entries) + 0.5) / (len(entries) + 0.5))
            for index, frequency in entries:
                candidates[index] += weight * (frequency * 2.2) / (frequency + self.length_norm[index])
        top = sorted(candidates, key=lambda index: (-candidates[index], index))[:3]
        if not top:
            return "No matching entries."
        return "\n\n".join(f"[Match {number}] {self.documents[index][:1600]}"
                            for number, index in enumerate(top, 1))


def build_arc_search(data_directory, sample_settings, evaluation_samples):
    """Build the public retrieval substitute without reading any answer labels."""
    test_questions = _read_arc(data_directory, "test", ["question"])
    blocked = {_identity(row["question"]) for row in test_questions}
    blocked.update(_identity(sample.question) for sample in evaluation_samples)
    documents = []
    seen = set(blocked)
    for split in ("train", "validation"):
        for row in _read_arc(data_directory, split, ["question", "choices"]):
            question = row["question"]
            key = _identity(question)
            if not key or key in seen:
                continue
            seen.add(key)
            documents.append(question + "\n" + "\n".join(row["choices"]["text"]))
    if not documents:
        raise ValueError("No public ARC-Challenge retrieval documents remain")
    return ArcSearch(documents, {
        "provider": "public_arc_challenge_bm25",
        "corpus": "ARC-Challenge train and validation with test questions excluded",
        "documents": len(documents),
        "corpus_sha256": _digest(documents),
        "source_sha256": {split: asset.digest for split, asset in ARC.items()},
    })
