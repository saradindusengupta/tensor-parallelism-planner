import importlib.metadata
import json
import os
import re
import subprocess
import time
from pathlib import Path

import modal

VLLM_VERSION = "0.11.0"  # PIN THIS. Put it on the slide.
TRANSFORMERS_VERSION = "4.57.6"  # PIN THIS TOO. vllm's >=4.55.2 floor lets pip pick transformers 5.x, which breaks it.
RESULTS = Path("/results")

image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.12"
    )
    .apt_install("git", "build-essential", "libopenmpi-dev", "openmpi-bin", "wget")
    .pip_install(f"vllm=={VLLM_VERSION}", "pandas", f"transformers=={TRANSFORMERS_VERSION}")
    # nccl-tests must be COMPILED — this is why we need the devel image
    .run_commands(
        "git clone --depth 1 https://github.com/NVIDIA/nccl-tests.git /opt/nccl-tests",
        "cd /opt/nccl-tests && make -j MPI=0",
    )
    .env({"HF_HOME": "/cache", "VLLM_WORKER_MULTIPROC_METHOD": "spawn"})
)

hf_cache = modal.Volume.from_name("hf-cache", create_if_missing=True)
results_vol = modal.Volume.from_name("demo-results", create_if_missing=True)

app = modal.App("mgpu-bench", image=image)

GPU_CONFIG = dict(
    gpu="H100:8",
    volumes={"/cache": hf_cache, "/results": results_vol},
    timeout=3600,
    retries=2,  # transient Modal control-plane errors (e.g. "failed to get new inputs") shouldn't cost a full re-run
)


def _write(name: str, payload: dict) -> None:
    """Persist a phase result and commit the volume immediately.
    Commit after EVERY phase — if a later phase crashes you keep earlier data."""
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / name).write_text(json.dumps(payload, indent=2))
    results_vol.commit()


# ---------------------------------------------------------------------------
# D2 — NCCL microbenchmark
# ---------------------------------------------------------------------------

NCCL_BIN = "/opt/nccl-tests/build/all_reduce_perf"
# -b start size, -e end size, -f multiplication factor, -g num GPUs, -n iters
NCCL_ARGS = ["-b", "1K", "-e", "256M", "-f", "2", "-g", "8", "-n", "50"]


def _parse_nccl_stdout(text: str) -> list[dict]:
    """nccl-tests emits a fixed-width table with '#' comment lines.

    Data columns (out-of-place first):
        size(B)  count  type  redop  root  time(us)  algbw  busbw  #wrong

    Take col 0 as size_bytes, col 5 as time_us, col 7 as busbw.
    Skip any line starting with '#' or blank.
    Guard against the trailing '# Avg bus bandwidth' summary line.
    """
    points = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        cols = line.split()
        if len(cols) < 8:
            continue
        try:
            size_bytes = int(cols[0])
            time_us = float(cols[5])
            busbw_gbps = float(cols[7])
        except ValueError:
            continue
        points.append(
            {"size_bytes": size_bytes, "time_us": time_us, "busbw_gbps": busbw_gbps}
        )
    return points


@app.function(**GPU_CONFIG)
def phase_nccl() -> dict:
    nccl_version = "unknown"
    try:
        import torch

        nccl_version = ".".join(str(v) for v in torch.cuda.nccl.version())
    except Exception:
        pass

    runs = []
    for label, extra_env in [("nvlink", {}), ("p2p_disabled", {"NCCL_P2P_DISABLE": "1"})]:
        env = {**os.environ, **extra_env}
        proc = subprocess.run(
            [NCCL_BIN, *NCCL_ARGS], env=env, capture_output=True, text=True, timeout=600
        )
        runs.append(
            {
                "label": label,
                "env": extra_env,
                "points": _parse_nccl_stdout(proc.stdout),
            }
        )
    payload = {"gpu": "H100:8", "nccl_version": nccl_version, "runs": runs}
    _write("nccl.json", payload)
    return payload


# ---------------------------------------------------------------------------
# D1-lite — TP sweep
# ---------------------------------------------------------------------------

WORKER_SRC = r'''
import json, sys, time

def main():
    from vllm import LLM, SamplingParams, TokensPrompt

    model, tp, bs, in_len, out_len, trials = sys.argv[1], int(sys.argv[2]), \
        int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6])

    t0 = time.perf_counter()
    llm = LLM(model=model, tensor_parallel_size=tp,
              gpu_memory_utilization=0.85, enforce_eager=False,
              max_model_len=2048, disable_log_stats=True)
    load_s = time.perf_counter() - t0

    # Fixed-length synthetic prompts so every TP setting does identical work.
    # generate() no longer takes a prompt_token_ids= kwarg (vLLM 0.11.0) —
    # pre-tokenized prompts go in via TokensPrompt through the prompts= arg.
    prompts = [TokensPrompt(prompt_token_ids=[1000 + (i % 5000)] * in_len) for i in range(bs)]
    sp = SamplingParams(max_tokens=out_len, ignore_eos=True, temperature=0.0)

    llm.generate(prompts[:2], sampling_params=sp)   # warmup

    # Loading the model is what's expensive (order of minutes); the timed
    # generate() call itself is order of seconds at this batch size, where
    # container/scheduling/CUDA-graph jitter is a large fraction of the
    # signal. Repeat the cheap part instead of trusting a single sample.
    trial_totals_s = []
    for _ in range(trials):
        t0 = time.perf_counter()
        llm.generate(prompts, sampling_params=sp)
        trial_totals_s.append(time.perf_counter() - t0)

    total_s = sum(trial_totals_s) / len(trial_totals_s)

    print("RESULT_JSON " + json.dumps({
        "tp": tp, "load_s": load_s, "total_s": total_s,
        "per_output_token_ms": total_s / out_len * 1000,
        "output_tok_per_s": bs * out_len / total_s,
        "trials": trials,
        "trial_per_output_token_ms": [t / out_len * 1000 for t in trial_totals_s],
    }))

# vLLM's V1 engine always spawns a separate EngineCore subprocess (even at TP=1),
# and VLLM_WORKER_MULTIPROC_METHOD=spawn re-imports this file as __main__ in that
# child process. Without this guard the whole script — including the LLM(...) call
# above — re-runs recursively, which Python's multiprocessing module detects and
# blocks with a "Safe importing of main module" error.
if __name__ == "__main__":
    main()
'''


@app.function(**GPU_CONFIG)
def phase_tp_sweep(
    model: str = "Qwen/Qwen3-8B",
    tp_sizes: list = [1, 2, 4, 8],
    batch_size: int = 32,
    input_len: int = 512,
    output_len: int = 256,
    trials: int = 3,
) -> dict:
    from transformers import AutoConfig

    Path("/tmp/worker.py").write_text(WORKER_SRC)

    cfg = AutoConfig.from_pretrained(model)
    try:
        vllm_version = importlib.metadata.version("vllm")
    except importlib.metadata.PackageNotFoundError:
        vllm_version = VLLM_VERSION

    payload = {
        "model": model,
        "num_layers": getattr(cfg, "num_hidden_layers", None),
        "num_kv_heads": getattr(cfg, "num_key_value_heads", None),
        "hidden_size": getattr(cfg, "hidden_size", None),
        "vllm_version": vllm_version,
        "config": {
            "batch_size": batch_size,
            "input_len": input_len,
            "output_len": output_len,
            "trials": trials,
        },
        "points": [],
    }

    for tp in tp_sizes:
        proc = subprocess.run(
            [
                "python",
                "/tmp/worker.py",
                model,
                str(tp),
                str(batch_size),
                str(input_len),
                str(output_len),
                str(trials),
            ],
            capture_output=True,
            text=True,
            timeout=900,
        )
        line = next(
            (l for l in proc.stdout.splitlines() if l.startswith("RESULT_JSON")), None
        )
        if line is None:
            print(f"TP={tp} FAILED:\n{proc.stderr[-2000:]}")
            continue  # keep going — partial data beats no data
        payload["points"].append(json.loads(line[len("RESULT_JSON ") :]))
        _write("tp_sweep.json", payload)  # incremental

    _write("tp_sweep.json", payload)
    return payload


# ---------------------------------------------------------------------------
# D3 — KV cache replication cliff
# ---------------------------------------------------------------------------

KV_LOG_PATTERNS = [
    # vLLM logs vary by version — try several, keep whatever matches.
    r"GPU KV cache size:\s*([\d,]+)\s*tokens",
    r"Maximum concurrency for\s*([\d,]+)\s*tokens per request:\s*([\d.]+)x",
    r"# GPU blocks:\s*(\d+)",
]

KV_WORKER_SRC = r'''
import json, sys

def main():
    from vllm import LLM
    model, tp = sys.argv[1], int(sys.argv[2])
    llm = LLM(model=model, tensor_parallel_size=tp,
              gpu_memory_utilization=0.90, max_model_len=8192,
              enforce_eager=True)          # eager: faster startup, no graph capture
    # Primary source: the engine's own config object.
    cc = llm.llm_engine.cache_config
    print("RESULT_JSON " + json.dumps({
        "tp": tp,
        "num_gpu_blocks": cc.num_gpu_blocks,
        "block_size": cc.block_size,
        "kv_cache_tokens": cc.num_gpu_blocks * cc.block_size,
    }))

# See the matching guard in WORKER_SRC above — same VLLM_WORKER_MULTIPROC_METHOD=spawn reason.
if __name__ == "__main__":
    main()
'''


DEFAULT_BLOCK_SIZE = 16  # vLLM's default; only used when the log gives blocks but not block_size


def _parse_kv_stderr(stderr: str) -> dict:
    """Fall back to regex over stderr when the cache_config attribute path fails.

    Each pattern needs different arithmetic to reach kv_cache_tokens, so branch
    on which one matched rather than treating all capture groups uniformly.
    """
    for pattern in KV_LOG_PATTERNS:
        m = re.search(pattern, stderr)
        if not m:
            continue
        result = {"matched_pattern": pattern, "raw_match": m.group(0)}
        try:
            if pattern == KV_LOG_PATTERNS[0]:  # "GPU KV cache size: N tokens"
                result["kv_cache_tokens"] = int(m.group(1).replace(",", ""))
            elif pattern == KV_LOG_PATTERNS[1]:  # "Maximum concurrency for N tokens per request: Xx"
                tokens_per_request = int(m.group(1).replace(",", ""))
                concurrency = float(m.group(2))
                result["kv_cache_tokens"] = int(tokens_per_request * concurrency)
            elif pattern == KV_LOG_PATTERNS[2]:  # "# GPU blocks: N"
                num_gpu_blocks = int(m.group(1))
                result["num_gpu_blocks"] = num_gpu_blocks
                result["kv_cache_tokens"] = num_gpu_blocks * DEFAULT_BLOCK_SIZE
        except (ValueError, IndexError):
            pass
        return result
    return {}


@app.function(**GPU_CONFIG)
def phase_kv_cliff(
    model: str = "Qwen/Qwen3-30B-A3B", tp_sizes: list = [2, 4, 8]
) -> dict:
    from transformers import AutoConfig

    Path("/tmp/kv_worker.py").write_text(KV_WORKER_SRC)
    cfg = AutoConfig.from_pretrained(model)
    payload = {
        "model": model,
        "num_kv_heads": getattr(cfg, "num_key_value_heads", None),
        "points": [],
    }

    for tp in tp_sizes:
        proc = subprocess.run(
            ["python", "/tmp/kv_worker.py", model, str(tp)],
            capture_output=True,
            text=True,
            timeout=900,
        )
        point = {"tp": tp, "raw_log": proc.stderr[-4000:]}
        line = next(
            (l for l in proc.stdout.splitlines() if l.startswith("RESULT_JSON")), None
        )
        if line is not None:
            point.update(json.loads(line[len("RESULT_JSON ") :]))
        else:
            print(f"TP={tp} attribute path failed, falling back to log regex")
            point.update(_parse_kv_stderr(proc.stderr))
        payload["points"].append(point)
        _write("kv_cliff.json", payload)  # incremental

    _write("kv_cliff.json", payload)
    return payload


# ---------------------------------------------------------------------------
# Prefetch — cheap, CPU-only, runs concurrently with the GPU container
# ---------------------------------------------------------------------------


@app.function(volumes={"/cache": hf_cache}, timeout=1800, retries=2)  # no GPU — cheap
def prefetch(model: str):
    from huggingface_hub import snapshot_download

    snapshot_download(model, ignore_patterns=["*.pt", "*.pth", "original/*"])
    hf_cache.commit()


# ---------------------------------------------------------------------------
# Local entrypoint
# ---------------------------------------------------------------------------


@app.local_entrypoint()
def main(phases: str = "nccl,tp", tp_batch_size: int = 32, tp_trials: int = 3):
    """Run selected phases. Default excludes kv — opt in once Gate 3 passes.

    modal run src/mgpu_bench/demos.py                                # nccl + tp
    modal run src/mgpu_bench/demos.py --phases kv                    # kv only, after download
    modal run src/mgpu_bench/demos.py --phases tp --tp-batch-size 8  # recovery path, spec §5.7 —
                                                                       # try if the TP curve comes back monotone
    modal run src/mgpu_bench/demos.py --phases tp --tp-trials 5      # more repeats if single runs look noisy
    """
    local_results = Path(__file__).resolve().parent.parent.parent / "results"
    local_results.mkdir(parents=True, exist_ok=True)

    dispatch = {
        "nccl": ("nccl.json", lambda: phase_nccl.remote()),
        "tp": ("tp_sweep.json", lambda: phase_tp_sweep.remote(batch_size=tp_batch_size, trials=tp_trials)),
        "kv": ("kv_cliff.json", lambda: phase_kv_cliff.remote()),
    }

    requested = [p.strip() for p in phases.split(",") if p.strip()]
    for name in ("nccl", "tp", "kv"):  # fixed order regardless of arg order
        if name not in requested:
            continue
        filename, call = dispatch[name]
        print(f"--- running phase: {name} ---")
        t0 = time.perf_counter()
        payload = call()
        print(f"--- phase {name} done in {time.perf_counter() - t0:.1f}s ---")
        (local_results / filename).write_text(json.dumps(payload, indent=2))
