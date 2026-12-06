"""에이전트 없이 raw 모델만 평가한다 (문제당 호출 1번, 도구 없음, 논문 Table 49 설정).

python run_raw.py --bench math500 --out runs/raw-math500
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))

SAMPLES = {
    "math500": REPO / "runs/samples/math500.jsonl",
    "bb_easy": REPO / "tests/benchmarks/agentloop/fixtures/samples/bb_easy.jsonl",
    "simpleqa": REPO / "agentloop_data/samples/simpleqa.jsonl",
    "longmemeval": REPO / "runs/samples/longmemeval.jsonl",
    "arc_c": REPO / "agentloop_data/samples/arc_c.jsonl",
}

PAPER = dict(temperature=0.0, top_p=0.9, max_tokens=2048, seed=42)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--bench", required=True, choices=sorted(SAMPLES))
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--model", default="Qwen2.5-3B-Instruct")
    p.add_argument("--base-url", default="http://127.0.0.1:8400/v1")
    p.add_argument("--concurrency", type=int, default=32)
    p.add_argument("--n", type=int, default=None)
    p.add_argument("--context-length", type=int, default=32768)
    args = p.parse_args()

    os.environ.setdefault("AGENTLOOP_DATA_DIR", str(REPO / "agentloop_data"))
    from openai import OpenAI
    from tests.benchmarks.agentloop.harness.benchmarks import load_benchmark
    from tests.benchmarks.agentloop.live import load_samples

    bench = load_benchmark(args.bench)
    samples = load_samples(args.bench, SAMPLES[args.bench], args.n, 0)
    max_tokens = max(PAPER["max_tokens"], bench.min_max_tokens or 0)
    system = bench.system_prompt(False)
    client = OpenAI(base_url=args.base_url, api_key="EMPTY", timeout=300, max_retries=3)

    args.out.mkdir(parents=True, exist_ok=True)
    records_path = args.out / "records.jsonl"
    done = {}
    if records_path.exists():
        for line in open(records_path, encoding="utf-8"):
            if line.strip():
                row = json.loads(line)
                if not row["error"]:
                    done[row["sample_id"]] = row
    todo = [s for s in samples if s.sample_id not in done]
    print(f"{args.bench}: {len(samples)} samples ({len(todo)} to run), max_tokens={max_tokens}")
    print(f"system prompt: {system!r}")

    def one(sample):
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": bench.user_prompt(sample, False)}]
        output, error, usage, finish = "", None, None, None
        t0 = time.time()
        try:
            resp = client.chat.completions.create(
                model=args.model, messages=messages, max_tokens=max_tokens,
                temperature=PAPER["temperature"], top_p=PAPER["top_p"], seed=PAPER["seed"])
            output = resp.choices[0].message.content or ""
            finish = resp.choices[0].finish_reason
            usage = resp.usage.model_dump() if resp.usage else None
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        try:
            score, prediction = bench.score(sample, output)
        except Exception:
            score, prediction = 0.0, None
        return {"sample_id": sample.sample_id, "question": sample.question,
                "ground_truth": sample.answer, "prediction": prediction,
                "score": float(score), "correct": float(score) >= 0.5, "output": output,
                "finish_reason": finish, "usage": usage, "error": error,
                "latency_s": round(time.time() - t0, 3), "meta": sample.meta}

    with ThreadPoolExecutor(args.concurrency) as pool:
        for i, row in enumerate(pool.map(one, todo), 1):
            done[row["sample_id"]] = row
            if i % 50 == 0:
                print(f"  {i}/{len(todo)}", flush=True)

    rows = [done[s.sample_id] for s in samples if s.sample_id in done]
    with open(records_path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")

    summary = {
        "benchmark": args.bench, "model": args.model, "mode": "raw (single call, no tools)",
        "samples_file": str(SAMPLES[args.bench]), "n": len(rows),
        "accuracy": round(100 * sum(r["score"] for r in rows) / len(rows), 4),
        "exact_correct": sum(r["correct"] for r in rows),
        "errors": sum(bool(r["error"]) for r in rows),
        "truncated": sum(r["finish_reason"] == "length" for r in rows),
        "settings": {**PAPER, "max_tokens": max_tokens},
        "system_prompt": system,
    }
    if args.bench == "math500":
        import importlib.util
        spec = importlib.util.spec_from_file_location("paper_scorer", REPO / "math500_paper_scorer.py")
        scorer = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(scorer)
        summary["paper_scorers"] = {
            name: round(100 * sum(fn(r["output"] or "", r["ground_truth"], {})
                                  for r in rows) / len(rows), 2)
            for name, fn in scorer.SCORERS.items()}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps({k: v for k, v in summary.items() if k != "system_prompt"}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
