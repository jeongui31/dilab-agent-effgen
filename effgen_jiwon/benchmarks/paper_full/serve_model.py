#!/usr/bin/env python3
"""Start one FP16 vLLM model shared by all benchmark workers."""
import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
from urllib.parse import urlparse

from profiles import load_profile

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-size", choices=("3b", "7b"), default="3b")
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    profile = load_profile("paper", args.model_size)
    server = profile["server"]
    url = urlparse(profile["base_url"])
    if url.hostname not in ("localhost", "127.0.0.1"):
        parser.error("Local model launcher requires a loopback base_url")
    command = [sys.executable, "-m", "vllm.entrypoints.openai.api_server",
               "--model", profile["model"], "--served-model-name", profile["model"],
               "--host", "127.0.0.1", "--port", str(url.port or 8000),
               "--dtype", server["dtype"], "--seed", str(server["seed"]),
               "--max-model-len", str(server["max_model_len"]),
               "--gpu-memory-utilization", str(server["gpu_memory_utilization"]),
               "--tensor-parallel-size", str(server["tensor_parallel_size"]),
               "--generation-config", "vllm"]
    print("CUDA_VISIBLE_DEVICES=" + args.gpu + " " + shlex.join(command), flush=True)
    if args.dry_run:
        return
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    import torch
    if not torch.cuda.is_available():
        parser.error("CUDA is unavailable; server was not started")
    manifest = {"command": command, "cuda_visible_devices": args.gpu,
                "server": server, "model": profile["model"],
                "vllm_version": importlib.metadata.version("vllm"), "pid": os.getpid()}
    (HERE / "server_manifest.json").write_text(json.dumps(manifest, indent=2))
    os.execv(sys.executable, command)


if __name__ == "__main__":
    main()
