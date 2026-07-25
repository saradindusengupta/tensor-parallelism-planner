import pytest

from tf_parallelism_planner.model import (
    HardwareConfig,
    ModelConfig,
    WorkloadConfig,
    evaluate,
    kv_capacity_tokens,
    pick_best,
    pick_min_fit,
)

# Qwen3-8B / H100 NVLink / ring / alpha=2us, ctxLen=2048 (max_model_len from the
# D1-lite worker), conc=32 (batch_size) — reproduces the verified table in
# docs/demo-build-spec.md:381-389.
MODEL = ModelConfig(pTotal=8.2, pActive=8.2, nLayers=36, hidden=4096, kvHeads=8, headDim=128, moe=None)
HW = HardwareConfig(hbmGb=80, hbmBw=3.35, linkBw=900, nGpus=16)
WORKLOAD = WorkloadConfig(ctxLen=2048, conc=32, algo="ring", alpha=2.0, wB=2.0, kvB=2.0)

# tp -> (t_hbm_ms, t_comm_ms, tpot_ms)
VERIFIED_TABLE = {
    1: (7.78, 0.00, 7.78),
    2: (3.89, 0.31, 4.20),
    4: (1.95, 0.90, 2.84),
    8: (0.97, 2.05, 3.03),
    16: (0.67, 4.36, 5.03),
}


@pytest.mark.parametrize("tp,expected", VERIFIED_TABLE.items())
def test_evaluate_matches_verified_table(tp, expected):
    r = evaluate(MODEL, HW, WORKLOAD, tp)
    exp_hbm, exp_comm, exp_tpot = expected
    assert r.tHbmUs / 1000 == pytest.approx(exp_hbm, abs=0.01)
    assert r.tCommUs / 1000 == pytest.approx(exp_comm, abs=0.01)
    assert r.tpotMs == pytest.approx(exp_tpot, abs=0.01)


def test_kv_shards_up_to_kv_heads_then_replicates():
    r4 = evaluate(MODEL, HW, WORKLOAD, 4)
    assert r4.kvShards == 4
    assert r4.replicated is False

    r8 = evaluate(MODEL, HW, WORKLOAD, 8)
    assert r8.kvShards == 8
    assert r8.replicated is False

    r16 = evaluate(MODEL, HW, WORKLOAD, 16)
    assert r16.kvShards == 8  # capped at kvHeads
    assert r16.replicated is True


def test_recommended_tp_is_the_knee():
    rows = [evaluate(MODEL, HW, WORKLOAD, tp) for tp in (1, 2, 4, 8, 16)]
    best = pick_best(rows)
    assert best.tp == 4  # lowest TPOT per the verified table above


def test_does_not_fit_when_budget_too_small():
    tiny_hw = HardwareConfig(hbmGb=1, hbmBw=3.35, linkBw=900, nGpus=8)
    r = evaluate(MODEL, tiny_hw, WORKLOAD, 1)
    assert r.fits is False
    rows = [evaluate(MODEL, tiny_hw, WORKLOAD, tp) for tp in (1, 2, 4, 8)]
    assert pick_best(rows) is None
    assert pick_min_fit(rows) is None


def test_kv_capacity_tokens_is_zero_when_weights_exceed_budget():
    tiny_hw = HardwareConfig(hbmGb=1, hbmBw=3.35, linkBw=900, nGpus=8)
    r = evaluate(MODEL, tiny_hw, WORKLOAD, 1)
    assert kv_capacity_tokens(r) == 0.0


def test_kv_capacity_tokens_positive_when_it_fits():
    r = evaluate(MODEL, HW, WORKLOAD, 8)
    assert kv_capacity_tokens(r) > 0
