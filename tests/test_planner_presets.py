import json
from pathlib import Path

from tf_parallelism_planner.presets import MODELS, parse_hf_config

FIXTURES = Path(__file__).parent / "fixtures"


def test_parse_hf_config_matches_qwen3_8b_preset():
    cfg = json.loads((FIXTURES / "hf_config_sample.json").read_text())
    parsed = parse_hf_config(cfg)
    preset = MODELS["Qwen3-8B"]

    assert parsed.nLayers == preset.nLayers
    assert parsed.hidden == preset.hidden
    assert parsed.kvHeads == preset.kvHeads
    assert parsed.headDim == preset.headDim
    assert parsed.moe is None


def test_parse_hf_config_leaves_param_counts_for_caller():
    cfg = json.loads((FIXTURES / "hf_config_sample.json").read_text())
    parsed = parse_hf_config(cfg)
    assert parsed.pTotal == 0.0
    assert parsed.pActive == 0.0


def test_parse_hf_config_derives_head_dim_when_absent():
    cfg = {"hidden_size": 4096, "num_hidden_layers": 32, "num_attention_heads": 32}
    parsed = parse_hf_config(cfg)
    assert parsed.headDim == 4096 // 32
    assert parsed.kvHeads == 32  # falls back to num_attention_heads (no GQA)


def test_parse_hf_config_detects_moe():
    cfg = {
        "hidden_size": 2048, "num_hidden_layers": 48, "num_attention_heads": 32,
        "num_key_value_heads": 4, "head_dim": 128,
        "num_experts": 128, "num_experts_per_tok": 8,
    }
    parsed = parse_hf_config(cfg)
    assert parsed.moe == {"n": 128, "k": 8}
