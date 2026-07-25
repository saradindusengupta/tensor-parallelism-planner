"""Presets and HF config.json import — ported from docs/parallelism-planner.html's
MODELS/GPUS/LINKS dicts, plus a HuggingFace config.json -> ModelConfig importer that
the original HTML tool didn't have (its preset list was fixed at 6 models)."""
from __future__ import annotations

from dataclasses import dataclass

from tf_parallelism_planner.model import ModelConfig

MODELS: dict[str, ModelConfig | None] = {
    "Qwen3-8B": ModelConfig(pTotal=8.2, pActive=8.2, nLayers=36, hidden=4096, kvHeads=8, headDim=128, moe=None),
    "Qwen3-30B-A3B (MoE)": ModelConfig(pTotal=30.5, pActive=3.3, nLayers=48, hidden=2048, kvHeads=4, headDim=128,
                                        moe={"n": 128, "k": 8}),
    "Llama-3.1-8B": ModelConfig(pTotal=8.03, pActive=8.03, nLayers=32, hidden=4096, kvHeads=8, headDim=128, moe=None),
    "Llama-3.3-70B": ModelConfig(pTotal=70.6, pActive=70.6, nLayers=80, hidden=8192, kvHeads=8, headDim=128, moe=None),
    "Llama-3.1-405B": ModelConfig(pTotal=405, pActive=405, nLayers=126, hidden=16384, kvHeads=8, headDim=128, moe=None),
    "Mixtral-8x7B (MoE)": ModelConfig(pTotal=46.7, pActive=12.9, nLayers=32, hidden=4096, kvHeads=8, headDim=128,
                                       moe={"n": 8, "k": 2}),
    "Custom": None,
}


@dataclass
class GpuPreset:
    hbmGb: float
    hbmBw: float   # TB/s
    link: str      # key into LINKS


GPUS: dict[str, GpuPreset | None] = {
    "H100 SXM 80GB": GpuPreset(hbmGb=80, hbmBw=3.35, link="NVLink 4 (900 GB/s)"),
    "H200 SXM 141GB": GpuPreset(hbmGb=141, hbmBw=4.8, link="NVLink 4 (900 GB/s)"),
    "A100 SXM 80GB": GpuPreset(hbmGb=80, hbmBw=2.04, link="NVLink 3 (600 GB/s)"),
    "B200 192GB": GpuPreset(hbmGb=192, hbmBw=8.0, link="NVLink 5 (1800 GB/s)"),
    "L40S 48GB": GpuPreset(hbmGb=48, hbmBw=0.864, link="PCIe Gen4 x16 (64 GB/s)"),
    "A10G 24GB": GpuPreset(hbmGb=24, hbmBw=0.6, link="PCIe Gen4 x16 (64 GB/s)"),
    "Custom": None,
}

LINKS: dict[str, float | None] = {
    "NVLink 5 (1800 GB/s)": 1800,
    "NVLink 4 (900 GB/s)": 900,
    "NVLink 3 (600 GB/s)": 600,
    "PCIe Gen5 x16 (128 GB/s)": 128,
    "PCIe Gen4 x16 (64 GB/s)": 64,
    "InfiniBand NDR (50 GB/s)": 50,
    "Ethernet 100G (12.5 GB/s)": 12.5,
    "Custom": None,
}


def parse_hf_config(config: dict) -> ModelConfig:
    """Derive a ModelConfig from a HuggingFace config.json.

    config.json does not carry total/active parameter counts, so pTotal/pActive
    come back as 0.0 — the caller must fill those in (e.g. from the model card).
    """
    hidden = config["hidden_size"]
    n_heads = config.get("num_attention_heads")
    head_dim = config.get("head_dim") or (hidden // n_heads if n_heads else None)
    kv_heads = config.get("num_key_value_heads", n_heads)

    n_experts = config.get("num_local_experts") or config.get("num_experts")
    experts_per_tok = config.get("num_experts_per_tok")
    moe = {"n": n_experts, "k": experts_per_tok} if n_experts and experts_per_tok else None

    return ModelConfig(
        pTotal=0.0,
        pActive=0.0,
        nLayers=config["num_hidden_layers"],
        hidden=hidden,
        kvHeads=kv_heads,
        headDim=head_dim,
        moe=moe,
    )
