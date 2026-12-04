# effGen Paper vs. Code

This repository compares two effGen configurations with the same model, cases, and scorers. The packaged framework is based on effGen 1.3.0 at upstream commit `37de05a` and includes a local ReAct tool-calling fix in `effgen/core/sub_agent_manager.py`. [Upstream effGen](https://github.com/ctrl-gaurav/effGen)

| Profile | Configuration |
| --- | --- |
| `paper` | Paper-inspired complexity thresholds, MEDIUM optimizer, and parent-derived child iteration limits |
| `code` | Public effGen router, SMALL optimizer, and public specialization defaults |

Both profiles use Qwen2.5-3B-Instruct in FP16 by default. MEDIUM and SMALL are optimizer presets. This comparison applies selected settings from the paper to effGen 1.3.0. Each profile records differences from the original evaluation. [effGen paper, arXiv v2](https://arxiv.org/abs/2602.00887v2)

## Setup

Run the commands from the repository root. Live evaluation uses Linux and an NVIDIA GPU with a CUDA-compatible vLLM installation. The recorded comparison used vLLM 0.19.1. Offline dataset preparation and dry runs can be done without GPU inference.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e . -r benchmarks/paper_full/requirements-client.txt
python -m pip install 'vllm==0.19.1'
python benchmarks/prepare.py
```

Preparation fetches the pinned MATH-500 test split (500 cases) and generates BB-Easy with seed 42 (240 cases). It checks that both inputs match the SHA-256 hashes from the comparison. [MATH-500 dataset](https://huggingface.co/datasets/HuggingFaceH4/MATH-500)

The benchmark's `python_exec` tool runs model-generated Python with the local user's permissions. Run live evaluations in an isolated environment without credentials or sensitive files.

## Run MATH-500 and BB-Easy

Start the model server in one terminal and leave it running. The launcher records the settings required by the evaluator.

```bash
source .venv/bin/activate
python benchmarks/paper_full/serve_model.py --gpu 0
```

In a second terminal, run one of the following commands. Each runs the paper profile followed by the code profile.

```bash
source .venv/bin/activate

# MATH-500 (500 cases per profile)
python benchmarks/paper_full/run.py --variant both --benchmark math500

# BB-Easy (240 cases per profile)
python benchmarks/paper_full/run.py --variant both --benchmark bb_easy
```

- Use `--variant paper` or `--variant code` to evaluate one profile.
- Add `--dry-run --limit 1` to validate the prepared data and inspect the launch commands without contacting vLLM.
- Add `--limit 5 --workers 1 --out benchmarks/results/smoke` for a short live run.
- Add `--tool-budget` for the rerun settings, which cap both MATH-500 and BB-Easy at 10 tool calls per case.
- Pass `--model-size 7b` to both the server launcher and the evaluator to use Qwen2.5-7B-Instruct.
- Repeat a command with `--resume` to continue its latest matching run.

Runs write `report.json` for aggregate scores and `summary.jsonl` for case scores under `benchmarks/results/<model>/<profile>/<benchmark>_results/<timestamp>/`.

The evaluator also accepts `simpleqa`, `longmemeval`, and `arc_c` with their original formatted JSONL files in `benchmarks/data/`. The expected file names and checksums are listed in [the dataset manifest](benchmarks/profiles/datasets.json).

## Repository

- `effgen/` contains the Python package.
- `benchmarks/profiles/` contains the two evaluation configurations and dataset checksums.
- `benchmarks/paper_full/` contains the shared evaluator, worker, and vLLM launcher.

The framework retains its [Apache 2.0 license](LICENSE).
