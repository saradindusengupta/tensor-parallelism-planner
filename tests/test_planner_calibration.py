import json
import math
from pathlib import Path

import pytest

from tf_parallelism_planner.calibration import (
    CalibrationRun,
    closest_run_index,
    describe_run,
    discover_kv_cliff_runs,
    discover_runs,
    discover_tp_sweep_runs,
    filter_by_model,
    fit_alpha_from_nccl,
    fit_bandwidth_from_nccl,
    load_kv_cliff_points,
    load_tp_sweep_points,
    models_match,
    normalize_model_name,
    workload_distance,
)

FIXTURES = Path(__file__).parent / "fixtures"
REPO_RESULTS = Path(__file__).parent.parent / "results"


@pytest.fixture
def nccl_data():
    return json.loads((FIXTURES / "nccl_sample.json").read_text())


def test_fit_alpha_from_nccl_ring(nccl_data):
    # Flat region (<=64KB) times: 12.34,12.41,12.5,12.61,12.78,13.02,13.55 -> median 12.61
    # Ring steps at N=8: 2*(8-1) = 14
    assert fit_alpha_from_nccl(nccl_data, n=8, algo="ring") == pytest.approx(12.61 / 14, abs=1e-6)


def test_fit_alpha_from_nccl_tree(nccl_data):
    # Tree steps at N=8: 2*log2(8) = 6
    assert fit_alpha_from_nccl(nccl_data, n=8, algo="tree") == pytest.approx(12.61 / 6, abs=1e-6)


def test_fit_bandwidth_from_nccl(nccl_data):
    # busbw at the largest measured size (268435456 B) on the nvlink run
    assert fit_bandwidth_from_nccl(nccl_data) == pytest.approx(105.79, abs=1e-6)


def test_fit_alpha_returns_none_without_nvlink_run():
    assert fit_alpha_from_nccl({"runs": []}) is None


def test_load_tp_sweep_points_from_fixture():
    points = load_tp_sweep_points(FIXTURES / "tp_sweep_sample.json")
    assert points is not None
    assert len(points) == 4
    assert points[0]["tp"] == 1


def test_load_kv_cliff_points_from_fixture():
    points = load_kv_cliff_points(FIXTURES / "kv_cliff_sample.json")
    assert points is not None
    assert len(points) == 3
    assert points[-1]["tp"] == 8


def test_load_tp_sweep_points_missing_file_returns_none(tmp_path):
    assert load_tp_sweep_points(tmp_path / "does_not_exist.json") is None


def test_load_tp_sweep_points_empty_points_returns_none(tmp_path):
    p = tmp_path / "tp_sweep.json"
    p.write_text(json.dumps({"model": "x", "points": []}))
    assert load_tp_sweep_points(p) is None


def test_load_kv_cliff_points_empty_points_returns_none(tmp_path):
    p = tmp_path / "kv_cliff.json"
    p.write_text(json.dumps({"model": "x", "points": []}))
    assert load_kv_cliff_points(p) is None


# ---------------- model name normalization / matching ----------------

def test_normalize_model_name_strips_org_prefix_and_moe_suffix():
    assert normalize_model_name("Qwen/Qwen3-8B") == normalize_model_name("Qwen3-8B") == "qwen3-8b"
    assert normalize_model_name("Qwen3-30B-A3B (MoE)") == normalize_model_name("Qwen/Qwen3-30B-A3B") == "qwen3-30b-a3b"


def test_normalize_model_name_empty_for_falsy_input():
    assert normalize_model_name(None) == ""
    assert normalize_model_name("") == ""


def test_models_match_true_for_hf_repo_id_vs_preset_display_name():
    assert models_match("Qwen3-8B", "Qwen/Qwen3-8B") is True
    assert models_match("Qwen3-30B-A3B (MoE)", "Qwen/Qwen3-30B-A3B") is True


def test_models_match_false_for_different_model():
    assert models_match("Llama-3.3-70B", "Qwen/Qwen3-8B") is False


def test_models_match_false_for_empty_input_never_raises():
    assert models_match(None, "Qwen/Qwen3-8B") is False
    assert models_match("Qwen3-8B", None) is False
    assert models_match("", "") is False


# ---------------- discover_runs ----------------

def _write(tmp_path, name, model="Qwen/Qwen3-8B", config=None, points=None):
    p = tmp_path / name
    p.write_text(json.dumps({
        "model": model,
        "config": config or {"batch_size": 8, "input_len": 512, "output_len": 256},
        "points": points if points is not None else [{"tp": 1, "per_output_token_ms": 1.0}],
    }))
    return p


def test_discover_runs_skips_malformed_and_empty_points(tmp_path):
    _write(tmp_path, "tp_sweep_ok.json")
    (tmp_path / "tp_sweep_bad.json").write_text("{not valid json")
    _write(tmp_path, "tp_sweep_empty.json", points=[])
    runs = discover_runs(tmp_path, "tp_sweep*.json")
    assert len(runs) == 1
    assert runs[0].path.name == "tp_sweep_ok.json"


def test_discover_runs_dedupes_identical_content_even_when_non_adjacent(tmp_path):
    # Mirrors the real repo: two byte-identical files with distinct-content
    # files sorting between them. A dedup pass that only merges *adjacent*
    # sorted entries (e.g. itertools.groupby) would miss this pair.
    _write(tmp_path, "a_dup.json", config={"batch_size": 8, "input_len": 512, "output_len": 256})
    _write(tmp_path, "m_middle.json", config={"batch_size": 32, "input_len": 512, "output_len": 256})
    _write(tmp_path, "z_dup.json", config={"batch_size": 8, "input_len": 512, "output_len": 256})

    runs = discover_runs(tmp_path, "*.json")
    assert len(runs) == 2
    dup_run = next(r for r in runs if r.path.name == "a_dup.json")
    assert [p.name for p in dup_run.aliases] == ["z_dup.json"]
    middle_run = next(r for r in runs if r.path.name == "m_middle.json")
    assert middle_run.aliases == []


def test_discover_tp_sweep_runs_and_kv_cliff_runs_glob_only_their_pattern(tmp_path):
    _write(tmp_path, "tp_sweep.json")
    _write(tmp_path, "tp_sweep_batch32.json", config={"batch_size": 32, "input_len": 512, "output_len": 256})
    (tmp_path / "kv_cliff.json").write_text(json.dumps({
        "model": "Qwen/Qwen3-30B-A3B", "num_kv_heads": 4,
        "points": [{"tp": 2, "kv_cache_tokens": 100}],
    }))
    assert len(discover_tp_sweep_runs(tmp_path)) == 2
    assert len(discover_kv_cliff_runs(tmp_path)) == 1


# ---------------- filter_by_model ----------------

def test_filter_by_model_returns_only_matching_runs():
    runs = [
        CalibrationRun(path=Path("a.json"), model="Qwen/Qwen3-8B"),
        CalibrationRun(path=Path("b.json"), model="meta-llama/Llama-3.3-70B"),
    ]
    matched = filter_by_model(runs, "Qwen3-8B")
    assert [r.path.name for r in matched] == ["a.json"]


def test_filter_by_model_empty_for_custom_none():
    runs = [CalibrationRun(path=Path("a.json"), model="Qwen/Qwen3-8B")]
    assert filter_by_model(runs, None) == []


# ---------------- workload_distance / closest_run_index ----------------

def test_workload_distance_zero_for_exact_match():
    config = {"batch_size": 32, "input_len": 512, "output_len": 256}
    assert workload_distance(config, ctx_len=768, conc=32) == pytest.approx(0.0)


def test_workload_distance_increases_with_mismatch():
    config = {"batch_size": 32, "input_len": 512, "output_len": 256}
    near = workload_distance(config, ctx_len=768, conc=32)
    far = workload_distance(config, ctx_len=8192, conc=8)
    assert far > near


def test_workload_distance_inf_on_missing_or_invalid_input():
    assert workload_distance(None, 8192, 32) == math.inf
    assert workload_distance({}, 8192, 32) == math.inf
    config = {"batch_size": 32, "input_len": 512, "output_len": 256}
    assert workload_distance(config, ctx_len=0, conc=32) == math.inf
    assert workload_distance(config, ctx_len=8192, conc=0) == math.inf


def test_closest_run_index_picks_nearest_workload(tmp_path):
    path32 = _write(tmp_path, "tp_sweep_batch32.json", config={"batch_size": 32, "input_len": 512, "output_len": 256})
    path8 = _write(tmp_path, "tp_sweep_batch8.json", config={"batch_size": 8, "input_len": 512, "output_len": 256})
    runs = [
        CalibrationRun(path=path8, config={"batch_size": 8, "input_len": 512, "output_len": 256}),
        CalibrationRun(path=path32, config={"batch_size": 32, "input_len": 512, "output_len": 256}),
    ]
    idx = closest_run_index(runs, ctx_len=768, conc=32)
    assert runs[idx].path.name == "tp_sweep_batch32.json"


# ---------------- describe_run ----------------

def test_describe_run_notes_aliases_and_config():
    run = CalibrationRun(path=Path("tp_sweep.json"), aliases=[Path("tp_sweep_batch8.json")],
                          config={"batch_size": 8, "input_len": 512, "output_len": 256})
    label = describe_run(run)
    assert "tp_sweep.json" in label
    assert "(+1 identical)" in label
    assert "batch=8" in label
    assert "ctx=768" in label


# ---------------- integration against the real results/ directory ----------------

def test_discover_tp_sweep_runs_against_real_results_dir():
    runs = discover_tp_sweep_runs(REPO_RESULTS)
    names = {r.path.name for r in runs}
    all_aliases = {a.name for r in runs for a in r.aliases}
    # tp_sweep.json and tp_sweep_batch8.json are byte-identical in this repo —
    # one collapses into the other's aliases rather than appearing separately.
    assert len(runs) == 3
    assert "tp_sweep_batch8.json" in all_aliases
    assert names == {"tp_sweep.json", "tp_sweep_batch32.json", "tp_sweep_batch4_singleshot.json"}


def test_filter_by_model_against_real_results_dir():
    runs = discover_tp_sweep_runs(REPO_RESULTS)
    assert len(filter_by_model(runs, "Qwen3-8B")) == 3
    assert filter_by_model(runs, "Llama-3.3-70B") == []


def test_closest_run_index_against_real_results_dir_picks_batch32_for_default_sidebar():
    runs = discover_tp_sweep_runs(REPO_RESULTS)
    idx = closest_run_index(runs, ctx_len=8192, conc=32)
    assert runs[idx].path.name == "tp_sweep_batch32.json"
