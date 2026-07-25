"""Core planner math — ported 1:1 from docs/parallelism-planner.html's evaluate()/render().

Formulas are kept byte-for-byte identical to the JS so the sweep table and
recommended-TP logic match the original tool exactly.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

GB = 1e9  # bytes per GB (decimal), matches the HTML's `const GB = 1e9`


@dataclass
class ModelConfig:
    pTotal: float          # total params, billions
    pActive: float         # active params, billions (== pTotal for dense models)
    nLayers: int
    hidden: int
    kvHeads: int
    headDim: int
    moe: dict | None = None   # {"n": num_experts, "k": experts_per_token} or None


@dataclass
class HardwareConfig:
    hbmGb: float
    hbmBw: float            # TB/s
    linkBw: float           # GB/s
    nGpus: int


@dataclass
class WorkloadConfig:
    ctxLen: int
    conc: int
    algo: str               # "ring" | "tree"
    alpha: float            # per-hop latency, microseconds
    wB: float                # weight dtype bytes/param (2, 1, 0.5)
    kvB: float                # KV cache dtype bytes/element (2, 1)


@dataclass
class EvalResult:
    tp: int
    wBytes: float
    kvTotal: float
    kvPerTok: float
    wPer: float
    kvPer: float
    totPer: float
    budget: float
    fits: bool
    replicated: bool
    kvShards: int
    tHbmUs: float
    tCommUs: float
    tArUs: float
    tLatUs: float
    tBwUs: float
    arBytes: float
    barriers: int
    tpotMs: float


def evaluate(model: ModelConfig, hw: HardwareConfig, workload: WorkloadConfig, tp: int) -> EvalResult:
    # ---- Memory ----
    # Every expert must be RESIDENT, so footprint uses total params.
    wBytes = model.pTotal * 1e9 * workload.wB
    kvPerTok = 2 * model.nLayers * model.kvHeads * model.headDim * workload.kvB
    kvTotal = kvPerTok * workload.ctxLen * workload.conc

    # KV shards only up to num_kv_heads. Past that every rank keeps >=1 head.
    kvShards = min(tp, model.kvHeads)
    replicated = tp > model.kvHeads

    wPer = wBytes / tp
    kvPer = kvTotal / kvShards
    totPer = wPer + kvPer
    budget = hw.hbmGb * GB * 0.90  # 10% for activations, fragmentation, CUDA graphs
    fits = totPer <= budget

    # ---- Decode step time (first order) ----
    # Only ACTIVE params are read per token; all KV for live sequences is read.
    readBytes = (model.pActive * 1e9 * workload.wB) / tp + kvPer
    tHbmUs = readBytes / (hw.hbmBw * 1e12) * 1e6

    # All-reduce over the [concurrency, hidden] activation tensor, BF16 on the wire.
    arBytes = workload.conc * model.hidden * 2
    tLatUs = 0.0
    tBwUs = 0.0
    if tp > 1:
        if workload.algo == "ring":
            tLatUs = 2 * (tp - 1) * workload.alpha
            tBwUs = (2 * (tp - 1) / tp) * arBytes / (hw.linkBw * 1e9) * 1e6
        else:  # tree / NVLS
            tLatUs = 2 * math.log2(tp) * workload.alpha
            tBwUs = 2 * arBytes / (hw.linkBw * 1e9) * 1e6

    tArUs = tLatUs + tBwUs
    barriers = 2 * model.nLayers
    tCommUs = barriers * tArUs

    tpotMs = (tHbmUs + tCommUs) / 1000

    return EvalResult(
        tp=tp, wBytes=wBytes, kvTotal=kvTotal, kvPerTok=kvPerTok, wPer=wPer, kvPer=kvPer,
        totPer=totPer, budget=budget, fits=fits, replicated=replicated, kvShards=kvShards,
        tHbmUs=tHbmUs, tCommUs=tCommUs, tArUs=tArUs, tLatUs=tLatUs, tBwUs=tBwUs,
        arBytes=arBytes, barriers=barriers, tpotMs=tpotMs,
    )


def default_tp_range(n_gpus: int, cap: int = 32) -> list[int]:
    max_tp = min(n_gpus, cap)
    return [t for t in (1, 2, 4, 8, 16, 32) if t <= max_tp]


def sweep(model: ModelConfig, hw: HardwareConfig, workload: WorkloadConfig,
          tps: list[int] | None = None) -> list[EvalResult]:
    if tps is None:
        tps = default_tp_range(hw.nGpus)
    return [evaluate(model, hw, workload, tp) for tp in tps]


def pick_best(rows: list[EvalResult]) -> EvalResult | None:
    """Lowest TPOT among configs that fit."""
    fitting = [r for r in rows if r.fits]
    if not fitting:
        return None
    return min(fitting, key=lambda r: r.tpotMs)


def pick_min_fit(rows: list[EvalResult]) -> EvalResult | None:
    """Smallest TP among configs that fit."""
    fitting = [r for r in rows if r.fits]
    if not fitting:
        return None
    return min(fitting, key=lambda r: r.tp)


def kv_capacity_tokens(result: EvalResult) -> float:
    """Max total KV tokens (across the TP group) that fit in the HBM left over
    after weights — the predicted analogue of mgpu_bench's measured
    kv_cache_tokens (num_gpu_blocks * block_size). Same quantity, same units,
    directly comparable for overlay."""
    available = result.budget - result.wPer
    if available <= 0 or result.kvPerTok <= 0:
        return 0.0
    return available * result.kvShards / result.kvPerTok
