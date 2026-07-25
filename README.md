# Tensor Parallelism Planner

Tools for measuring and predicting the cost of tensor-parallel LLM inference:
where the latency floor sits on real NVLink hardware, where adding more GPUs
stops helping decode latency, and where tensor parallelism silently
replicates the KV cache instead of sharding it.

Two components:

- **`src/mgpu_bench/`** — a Modal-based benchmark suite that runs real
  workloads on 8×H100 and produces measured data: an NCCL all-reduce
  microbenchmark, a tensor-parallel-size latency/throughput sweep, and a KV
  cache capacity sweep across TP settings.
- **`src/tf_parallelism_planner/`** — an interactive Streamlit app that
  predicts memory footprint, the KV-head replication ceiling, and
  communication cost across TP settings for a given model/GPU/workload, with
  optional calibration against the real measurements above.

## Results

Full writeup — methodology, metrics, and honest observations (including
where measurements disagreed with predictions): **[`docs/overview-results.md`](docs/overview-results.md)**.

Rendered charts: **[`figures/`](figures/)**

| Chart                       | What it shows                                                                                |
| --------------------------- | -------------------------------------------------------------------------------------------- |
| `figures/d2_nccl.png`     | NCCL all-reduce latency vs message size — latency floor and bandwidth-bound regimes         |
| `figures/d1_tp_sweep.png` | Per-output-token latency and throughput vs tensor-parallel size                              |
| `figures/d3_kv_cliff.png` | KV cache capacity vs tensor-parallel size — the replication cliff past`TP > num_kv_heads` |

Raw measured data backing these charts: `results/*.json`.

## Quickstart

```bash
make install    # creates .venv with uv, installs project + test deps
make tf-planner    # launches the Streamlit planner (no GPU required)
make test       # runs the test suite
make charts     # regenerates figures/*.png from results/*.json
```

Running the benchmark suite itself against real GPUs (not required to use
the planner or view existing results) needs a Modal account with a payment
method on file — see **[`SETUP.md`](SETUP.md)** for environment setup,
run commands, and known gotchas.

## Repository layout

```text
src/
├── mgpu_bench/               # Modal benchmark suite — demos.py (NCCL/TP-sweep/KV-cliff), charts.py
└── tf_parallelism_planner/   # Streamlit planner — model.py, presets.py, calibration.py, charts.py, app.py
docs/
└── overview-results.md       # full results writeup
figures/                      # rendered PNG charts
results/                      # raw measurement JSON
tests/                        # pytest suite for both components
SETUP.md                      # mgpu_bench environment setup and run instructions
Makefile                      # install / planner / test / charts targets
```

## Contributing

See [`CONTRIBUTING.md`](CONTRIBUTING.md).

## License

See [`LICENSE`](LICENSE).
