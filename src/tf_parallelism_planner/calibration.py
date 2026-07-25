"""Calibrate planner inputs from real mgpu_bench output (results/*.json) and load
measured data for overlay onto the predicted curves. All loaders return None on
missing file or empty data so the app runs identically with or without real data.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

FLAT_REGION_MAX_BYTES = 64 * 1024  # small-message region treated as latency-floor


def load_json(path: str | Path) -> dict | None:
    path = Path(path)
    if not path.exists():
        return None
    try:
        with open(path) as f:
            return json.load(f)
    except json.JSONDecodeError:
        return None


def _find_run(nccl_data: dict, label: str = "nvlink") -> dict | None:
    for run in nccl_data.get("runs", []):
        if run.get("label") == label:
            return run
    return None


def fit_alpha_from_nccl(nccl_data: dict, n: int = 8, algo: str = "ring", label: str = "nvlink") -> float | None:
    """Per-hop latency alpha (µs), fit from the flat small-message region.

    Ring: flat_time = 2*(n-1)*alpha. Tree/NVLS: flat_time = 2*log2(n)*alpha.
    """
    run = _find_run(nccl_data, label)
    if not run or not run.get("points"):
        return None
    flat_points = [p["time_us"] for p in run["points"] if p["size_bytes"] <= FLAT_REGION_MAX_BYTES]
    if not flat_points:
        flat_points = [min(run["points"], key=lambda p: p["size_bytes"])["time_us"]]
    flat_time_us = sorted(flat_points)[len(flat_points) // 2]  # median

    steps = 2 * (n - 1) if algo == "ring" else 2 * math.log2(n)
    if steps <= 0:
        return None
    return flat_time_us / steps


def fit_bandwidth_from_nccl(nccl_data: dict, label: str = "nvlink") -> float | None:
    """Empirical link bandwidth (GB/s), taken from busbw at the largest measured size."""
    run = _find_run(nccl_data, label)
    if not run or not run.get("points"):
        return None
    largest = max(run["points"], key=lambda p: p["size_bytes"])
    return largest.get("busbw_gbps")


def load_tp_sweep_points(path: str | Path) -> list[dict] | None:
    data = load_json(path)
    if not data or not data.get("points"):
        return None
    return data["points"]


def load_kv_cliff_points(path: str | Path) -> list[dict] | None:
    data = load_json(path)
    if not data or not data.get("points"):
        return None
    return data["points"]


@dataclass
class CalibrationRun:
    """A single measured results/*.json file, or a group of byte-identical ones."""
    path: Path
    aliases: list[Path] = field(default_factory=list)
    model: str = ""
    config: dict | None = None
    points: list[dict] = field(default_factory=list)
    raw: dict = field(default_factory=dict)


def normalize_model_name(name: str | None) -> str:
    """Normalize a model name for comparison across preset display names
    ("Qwen3-30B-A3B (MoE)") and HF repo ids ("Qwen/Qwen3-30B-A3B"): drop an
    org prefix, drop one trailing "(...)" annotation, lowercase. Deliberately
    does not strip punctuation beyond that — no collision in this repo's
    actual preset/measured-model pairs needs it, and broader stripping is a
    false-positive-match risk.
    """
    if not name:
        return ""
    name = name.strip()
    if "/" in name:
        name = name.rsplit("/", 1)[1]
    name = re.sub(r"\s*\([^)]*\)\s*$", "", name)
    return name.strip().lower()


def models_match(preset_name: str | None, measured_model: str | None) -> bool:
    """False (never raises) if either side is falsy — this is what makes a
    Custom/HF-imported model (no preset display name) degrade to "no match"
    instead of crashing or false-matching."""
    return bool(preset_name) and bool(measured_model) and \
        normalize_model_name(preset_name) == normalize_model_name(measured_model)


def discover_runs(results_dir: str | Path, pattern: str) -> list[CalibrationRun]:
    """Glob `pattern` under results_dir (sorted by filename), load each as JSON,
    skip files that fail to load or have no/empty "points". Content-identical
    files are collapsed into ONE CalibrationRun — the first-seen-by-sorted-name
    file becomes `.path`, every later file with the same content is appended to
    its `.aliases` — regardless of how far apart they are in the sorted listing.
    This is a fingerprint->run map checked across the whole sequence, not an
    adjacent-pair/groupby merge: two duplicate files are not guaranteed to sort
    next to each other (e.g. "tp_sweep.json" and "tp_sweep_batch8.json" sort
    four apart once "tp_sweep_batch32.json"/"tp_sweep_batch4_singleshot.json"
    land between them).
    """
    seen: dict[str, CalibrationRun] = {}
    for path in sorted(Path(results_dir).glob(pattern)):
        data = load_json(path)
        if not data or not data.get("points"):
            continue
        fingerprint = json.dumps(data, sort_keys=True)
        existing = seen.get(fingerprint)
        if existing is not None:
            existing.aliases.append(path)
            continue
        seen[fingerprint] = CalibrationRun(
            path=path, model=data.get("model", ""), config=data.get("config"),
            points=data["points"], raw=data,
        )
    return list(seen.values())


def discover_tp_sweep_runs(results_dir: str | Path) -> list[CalibrationRun]:
    return discover_runs(results_dir, "tp_sweep*.json")


def discover_kv_cliff_runs(results_dir: str | Path) -> list[CalibrationRun]:
    return discover_runs(results_dir, "kv_cliff*.json")


def filter_by_model(runs: list[CalibrationRun], preset_name: str | None) -> list[CalibrationRun]:
    return [r for r in runs if models_match(preset_name, r.model)]


def workload_distance(config: dict | None, ctx_len: float, conc: float) -> float:
    """Log-ratio distance between a measured run's {batch_size, input_len+
    output_len} and the sidebar's {conc, ctxLen} — 0.0 iff both match exactly,
    symmetric under 2x-over vs 2x-under. math.inf if config is falsy, missing
    batch_size/input_len/output_len, or if any denominator would be <= 0
    (guards math.log's domain error — the sidebar's Context length input has
    no min_value, so a user-typed 0 is reachable, not hypothetical).
    """
    if not config:
        return math.inf
    batch_size = config.get("batch_size")
    input_len = config.get("input_len")
    output_len = config.get("output_len")
    if batch_size is None or input_len is None or output_len is None:
        return math.inf
    file_ctx = input_len + output_len
    if batch_size <= 0 or conc <= 0 or file_ctx <= 0 or ctx_len <= 0:
        return math.inf
    return abs(math.log(batch_size / conc)) + abs(math.log(file_ctx / ctx_len))


def closest_run_index(runs: list[CalibrationRun], ctx_len: float, conc: float) -> int:
    """Index of the run whose workload_distance is smallest, tie-broken by
    filename for determinism. Callers only invoke this when `runs` is non-empty."""
    return min(range(len(runs)), key=lambda i: (workload_distance(runs[i].config, ctx_len, conc), runs[i].path.name))


def describe_run(run: CalibrationRun) -> str:
    label = run.path.name
    if run.aliases:
        label += f" (+{len(run.aliases)} identical)"
    if run.config:
        label += f" — batch={run.config.get('batch_size')}, ctx={run.config.get('input_len', 0) + run.config.get('output_len', 0)}"
    return label
