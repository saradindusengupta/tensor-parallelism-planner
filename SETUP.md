# Setup — Running mgpu-bench and tf-parallelism-planner

`mgpu-bench` is the Modal app in `src/mgpu_bench/demos.py` that generates the
conference-talk demo data (NCCL microbenchmark, TP sweep, KV cache cliff) on
real 8×H100 hardware, plus `src/mgpu_bench/charts.py` which turns the results
into slide-ready PNGs. This doc covers environment setup and basic usage.

Prerequisites

- [`uv`](https://docs.astral.sh/uv/) installed
- A [Modal](https://modal.com) account with a **payment method on file** — see
  the gotcha below before you assume you're set up correctly

## 1. Create the environment

```bash
cd /Users/saradindusengupta/dev/tensor-parallelism-planner
uv venv .venv --python 3.12
uv pip install --python .venv -r requirements.txt
```

This installs `modal`, `matplotlib`, `streamlit`, `plotly` (plus the repo's
existing pandas/numpy/etc.) into `.venv`. Add test deps too if you want to run
the test suite:

```bash
uv pip install --python .venv -r requirements-test.txt
```

## 2. Authenticate with Modal

```bash
uv run --no-project --python .venv modal token new
```

Opens a browser to link the CLI to your account.

### Gotcha: GPU functions require a payment method — but only some tiers

Modal blocks GPU functions until you add a payment method, but **this isn't
uniform across GPU types** — in testing, `T4` ran with no card on file, while
`H100` returned "Please add a payment method to use H100 GPU functions."
`demos.py` requests `H100:8`, so you will hit this the first time you run it
if no card is on file.

**Fix:** log into the Modal dashboard → **Settings → Billing** → add a payment
method. Nothing is charged just by adding it — you're billed per-second only
while a function actually runs. No cleanup needed if you hit this error; it
fires before any container starts.

### Gotcha: `transformers` must stay pinned below 5.0

`demos.py` pins `transformers==4.57.6` alongside `vllm==0.11.0`. Don't drop
that pin. vLLM 0.11.0's own package metadata only declares
`transformers>=4.55.2` — no upper bound — so an unpinned or bare `"transformers"`
entry lets pip resolve the newest release, including 5.x. transformers 5.0.0
removed the `all_special_tokens_extended` property that vLLM 0.11.0's
tokenizer loader (`get_cached_tokenizer`) still reads, which fails identically
at every TP setting with:

```text
AttributeError: Qwen2Tokenizer has no attribute all_special_tokens_extended
```

If you ever bump `VLLM_VERSION`, re-check what transformers range the new
vLLM version actually supports before touching `TRANSFORMERS_VERSION`.

## 3. Why `--no-project`

`pyproject.toml` registers `src/tf_parallelism_planner` (the Streamlit planner,
§7) as the project package. For the `mgpu_bench`/Modal commands below that
package is irrelevant, and without `--no-project`, every `uv run` still tries
to build and install it first — harmless but noisy. All commands
below use it. To avoid retyping it, set up once per shell:

```bash
export UV_PROJECT_ENVIRONMENT=.venv
alias uvr="uv run --no-project"
```

Then every command below shortens, e.g. `uvr modal deploy src/mgpu_bench/demos.py`.

## 4. Running mgpu-bench

```bash
# Build and deploy the image (compiles nccl-tests, installs vLLM — a few minutes first time)
uv run --no-project --python .venv modal deploy src/mgpu_bench/demos.py

# Run one or more phases — comma-separated, always executes in nccl → tp → kv order
uv run --no-project --python .venv modal run src/mgpu_bench/demos.py --phases nccl
uv run --no-project --python .venv modal run src/mgpu_bench/demos.py --phases nccl,tp
uv run --no-project --python .venv modal run src/mgpu_bench/demos.py --phases kv

# Pre-warm the D3 model weights in a separate, cheap CPU-only function
uv run --no-project --python .venv modal run src/mgpu_bench/demos.py::prefetch --model Qwen/Qwen3-30B-A3B

# Stop the app — do this as soon as you're done, billed per second
uv run --no-project --python .venv modal app stop mgpu-bench

# Confirm nothing is left running
uv run --no-project --python .venv modal app list
```

Each phase writes its JSON to `results/` locally (and to the `demo-results`
Modal volume) — check it before spending on the next phase:

```bash
cat results/nccl.json
```

## 5. Generating charts (local, no GPU, no billing)

```bash
uv run --no-project --python .venv python src/mgpu_bench/charts.py
```

Reads `results/*.json`, writes `figures/d2_nccl.png`, `figures/d1_tp_sweep.png`,
`figures/d3_kv_cliff.png` (the last one skips gracefully if `kv_cliff.json`
doesn't exist yet). Override locations with `--indir`/`--outdir`.

## 6. Running the test suite

No GPU, no Modal billing — pure local checks against fixture data.

```bash
uv run --no-project --python .venv pytest tests/ -v
```

## 7. Running the Tensor Parallelism planner (Streamlit)

```bash
uv run --python .venv streamlit run src/tf_parallelism_planner/app.py
# or, equivalently:
make planner
```

No `--no-project` here — `pyproject.toml` now points at this package, so this
is the normal case. If `results/nccl.json` exists, the sidebar offers a
"Calibrated (results/nccl.json)" option for the per-hop latency parameter;
if `results/tp_sweep.json` / `results/kv_cliff.json` have real (non-empty)
points, they're overlaid on the predicted curves automatically. Missing or
empty result files degrade gracefully — the app just shows the predicted
curve alone.

## Output layout

```text
results/   nccl.json, tp_sweep.json, kv_cliff.json — raw measurements
figures/   d2_nccl.png, d1_tp_sweep.png, d3_kv_cliff.png — slide-ready PNGs
```
