"""Streamlit port of docs/parallelism-planner.html (D4) — memory footprint,
KV-head ceiling, and communication tax across TP, now with optional calibration
against real mgpu_bench output (results/nccl.json, tp_sweep.json, kv_cliff.json)."""
from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

from tf_parallelism_planner import calibration, charts, presets
from tf_parallelism_planner.model import (
    HardwareConfig,
    ModelConfig,
    WorkloadConfig,
    pick_best,
    pick_min_fit,
    sweep,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = REPO_ROOT / "results"

WEIGHT_DTYPES = {"BF16 / FP16": 2.0, "FP8": 1.0, "FP4 / INT4": 0.5}
KV_DTYPES = {"BF16 / FP16": 2.0, "FP8": 1.0}

st.set_page_config(page_title="LLM Inference Parallelism Planner", layout="wide")


def init_state():
    if st.session_state.get("_initialized"):
        return
    model = presets.MODELS["Llama-3.3-70B"]
    for k in ("pTotal", "pActive", "nLayers", "hidden", "kvHeads", "headDim"):
        st.session_state[k] = getattr(model, k)
    st.session_state["moe"] = model.moe

    gpu = presets.GPUS["H100 SXM 80GB"]
    st.session_state["hbmGb"] = gpu.hbmGb
    st.session_state["hbmBw"] = gpu.hbmBw
    st.session_state["linkSel"] = gpu.link
    st.session_state["linkBw"] = presets.LINKS[gpu.link]

    st.session_state["nGpus"] = 8
    st.session_state["ctxLen"] = 8192
    st.session_state["conc"] = 32
    st.session_state["alpha"] = 2.0
    st.session_state["_initialized"] = True


def on_model_change():
    sel = st.session_state["modelSel"]
    model = presets.MODELS.get(sel)
    if model is None:
        return
    for k in ("pTotal", "pActive", "nLayers", "hidden", "kvHeads", "headDim"):
        st.session_state[k] = getattr(model, k)
    st.session_state["moe"] = model.moe


def on_gpu_change():
    sel = st.session_state["gpuSel"]
    gpu = presets.GPUS.get(sel)
    if gpu is None:
        return
    st.session_state["hbmGb"] = gpu.hbmGb
    st.session_state["hbmBw"] = gpu.hbmBw
    st.session_state["linkSel"] = gpu.link
    on_link_change()


def on_link_change():
    sel = st.session_state["linkSel"]
    bw = presets.LINKS.get(sel)
    if bw is not None:
        st.session_state["linkBw"] = bw


def on_sync_workload(conc: int, ctx_len: int):
    st.session_state["conc"] = conc
    st.session_state["ctxLen"] = ctx_len


def on_hf_config_import():
    raw = st.session_state.get("hfConfigRaw", "").strip()
    if not raw:
        return
    try:
        cfg = json.loads(raw)
        model = presets.parse_hf_config(cfg)
    except (json.JSONDecodeError, KeyError) as e:
        st.session_state["hfConfigError"] = str(e)
        return
    st.session_state["hfConfigError"] = None
    st.session_state["modelSel"] = "Custom"
    for k in ("nLayers", "hidden", "kvHeads", "headDim"):
        st.session_state[k] = getattr(model, k)
    st.session_state["moe"] = model.moe
    # pTotal/pActive aren't in config.json — leave whatever was there, flag it.
    st.session_state["hfConfigImported"] = True


def select_calibration_run(all_runs, matched_runs, current_model_name, ctx_len, conc, key, kind_label):
    """Returns (chosen_run_or_None, status) where status is one of:
    'none-found', 'unverified', 'no-match-for-model', 'matched'.

    The `current_model_name is None` branch is checked before the
    `not matched_runs` branch — that's what keeps Custom/HF-import ("no name
    to check") distinct from a named preset with genuinely no measured data
    ("checked and rejected")."""
    if not all_runs:
        return None, "none-found"
    if current_model_name is None:
        candidates, status = all_runs, "unverified"
    elif not matched_runs:
        return None, "no-match-for-model"
    else:
        candidates, status = matched_runs, "matched"

    default_idx = calibration.closest_run_index(candidates, ctx_len, conc)
    if len(candidates) > 1:
        idx = st.selectbox(f"Measured {kind_label} run to overlay", range(len(candidates)),
                            index=default_idx, format_func=lambda i: calibration.describe_run(candidates[i]),
                            key=key)
    else:
        idx = default_idx
    return candidates[idx], status


init_state()

st.title("LLM Inference Parallelism Planner")
st.caption("Memory footprint, KV-head ceiling, and the communication tax — for a given model, GPU, and workload")

with st.expander("First-order model — read before trusting the numbers", expanded=False):
    st.markdown(
        "**First-order model.** Assumes no compute/communication overlap, an idealised collective, "
        "and perfect HBM bandwidth utilisation. It ignores kernel launch overhead and the GEMM efficiency "
        "loss at small per-GPU slices, both of which make real hardware *worse* at high TP than shown here. "
        "Real TPOT is typically 1.3–2× these figures and the knee is usually sharper. "
        "Use it for *relative* comparisons across TP — not as an absolute predictor.\n\n"
        "**Sanity check it yourself:** Llama-3.3-70B on 8×H100 at 8k context resolves to TP=8, "
        "which is what production deployments actually run. Qwen3-30B-A3B resolves to TP=4, "
        "which is its KV head count."
    )

# ---------------- Sidebar inputs ----------------
with st.sidebar:
    st.header("Model")
    st.selectbox("Preset", list(presets.MODELS.keys()), key="modelSel",
                 index=list(presets.MODELS.keys()).index("Llama-3.3-70B"), on_change=on_model_change)

    with st.expander("Import HuggingFace config.json"):
        st.text_area("Paste config.json", key="hfConfigRaw", height=120)
        st.button("Import", on_click=on_hf_config_import)
        if st.session_state.get("hfConfigError"):
            st.error(st.session_state["hfConfigError"])
        if st.session_state.get("hfConfigImported"):
            st.warning("config.json has no parameter counts — set Total/Active params below manually.")

    c1, c2 = st.columns(2)
    c1.number_input("Total params (B)", key="pTotal", step=0.1, format="%.2f")
    c2.number_input("Active params (B)", key="pActive", step=0.1, format="%.2f")
    c1, c2 = st.columns(2)
    c1.number_input("Layers", key="nLayers", step=1)
    c2.number_input("Hidden size", key="hidden", step=1)
    c1, c2 = st.columns(2)
    c1.number_input("KV heads", key="kvHeads", step=1)
    c2.number_input("Head dim", key="headDim", step=1)

    moe = st.session_state.get("moe")
    if moe:
        st.caption(f"MoE: {moe['n']} experts, {moe['k']} active per token. "
                   "All experts must be resident (footprint uses total params) but only "
                   "active params are read per token (latency uses active).")

    st.header("Precision")
    c1, c2 = st.columns(2)
    w_label = c1.selectbox("Weights", list(WEIGHT_DTYPES.keys()), key="wLabel")
    kv_label = c2.selectbox("KV cache", list(KV_DTYPES.keys()), key="kvLabel")

    st.header("Hardware")
    st.selectbox("GPU", list(presets.GPUS.keys()), key="gpuSel",
                 index=list(presets.GPUS.keys()).index("H100 SXM 80GB"), on_change=on_gpu_change)
    c1, c2 = st.columns(2)
    c1.number_input("HBM per GPU (GB)", key="hbmGb", step=1.0)
    c2.number_input("HBM BW (TB/s)", key="hbmBw", step=0.01, format="%.2f")
    st.selectbox("Interconnect", list(presets.LINKS.keys()), key="linkSel", on_change=on_link_change)
    c1, c2 = st.columns(2)
    c1.number_input("Link BW (GB/s)", key="linkBw", step=1.0)
    c2.number_input("GPUs available", key="nGpus", step=1, min_value=1)

    st.header("Workload")
    c1, c2 = st.columns(2)
    c1.number_input("Context length", key="ctxLen", step=256)
    c2.number_input("Concurrency", key="conc", step=1, min_value=1)
    st.selectbox("All-reduce algorithm", ["ring", "tree"], key="algo",
                 format_func=lambda a: "Ring — latency 2(N−1)·α" if a == "ring"
                 else "Tree / NVLS — latency 2·log₂(N)·α")

    nccl_path = RESULTS_DIR / "nccl.json"
    nccl_data = calibration.load_json(nccl_path)
    alpha_source = "Manual"
    if nccl_data:
        alpha_source = st.radio("Per-hop latency α source", ["Manual", "Calibrated (results/nccl.json)"],
                                 key="alphaSource")
    if alpha_source == "Manual":
        st.number_input("Per-hop latency α (µs)", key="alpha", step=0.5)
    else:
        fitted = calibration.fit_alpha_from_nccl(nccl_data, n=8, algo=st.session_state["algo"])
        if fitted is not None:
            st.session_state["alpha"] = fitted
            st.metric("Calibrated α (µs)", f"{fitted:.2f}")
            st.caption("Flat-region small-message time at N=8, divided by the algorithm's step count.")
        else:
            st.warning("Could not fit α from results/nccl.json (no nvlink run found).")

    st.markdown(
        "<span style='font-size:13px;color:gray'>"
        "<strong>This is the parameter that creates the knee.</strong> Ring all-reduce takes "
        "2(N−1) sequential steps, so collective latency grows with TP. Default 2 µs/hop is a "
        "reasonable NVLink guess — the calibrated option above uses your own measurement instead."
        "</span>", unsafe_allow_html=True)

# ---------------- Build configs ----------------
model = ModelConfig(
    pTotal=st.session_state["pTotal"], pActive=st.session_state["pActive"],
    nLayers=int(st.session_state["nLayers"]), hidden=int(st.session_state["hidden"]),
    kvHeads=int(st.session_state["kvHeads"]), headDim=int(st.session_state["headDim"]),
    moe=st.session_state.get("moe"),
)
hw = HardwareConfig(
    hbmGb=st.session_state["hbmGb"], hbmBw=st.session_state["hbmBw"],
    linkBw=st.session_state["linkBw"], nGpus=int(st.session_state["nGpus"]),
)
workload = WorkloadConfig(
    ctxLen=int(st.session_state["ctxLen"]), conc=int(st.session_state["conc"]),
    algo=st.session_state["algo"], alpha=st.session_state["alpha"],
    wB=WEIGHT_DTYPES[st.session_state["wLabel"]], kvB=KV_DTYPES[st.session_state["kvLabel"]],
)
# None for "Custom" (explicit pick, or set by on_hf_config_import on any successful
# import) — there's no preset display name to match measured data against.
current_model_name = None if st.session_state["modelSel"] == "Custom" else st.session_state["modelSel"]

rows = sweep(model, hw, workload)
best = pick_best(rows)
min_fit = pick_min_fit(rows)

# ---------------- Cards ----------------
c1, c2, c3, c4 = st.columns(4)
c1.metric("Max TP before KV replicates", model.kvHeads, help="= num_kv_heads")
if min_fit:
    c2.metric("Min GPUs to fit", min_fit.tp, f"{min_fit.totPer / 1e9:.1f} GB / GPU")
else:
    c2.metric("Min GPUs to fit", "—", f"does not fit in {hw.nGpus} × {hw.hbmGb:.0f} GB")
c3.metric("Barriers per token", 2 * model.nLayers, help="2 all-reduces × layers")
if best:
    c4.metric("Recommended TP", best.tp,
              f"{best.tpotMs:.2f} ms/token · {'KV REPLICATED' if best.replicated else 'KV sharded cleanly'}")
else:
    c4.metric("Recommended TP", "—", "no viable configuration")

st.divider()

# ---------------- Memory ----------------
st.subheader("Memory footprint")
r0 = rows[0]
st.table({
    "": ["Weights (all ranks)", f"KV cache (all ranks, {workload.ctxLen} tok × {workload.conc} seq)",
         "KV per token", "Total", f"Cluster HBM ({hw.nGpus} × {hw.hbmGb:.0f} GB)"],
    "Value": [f"{r0.wBytes / 1e9:.1f} GB", f"{r0.kvTotal / 1e9:.1f} GB", f"{r0.kvPerTok:.0f} B",
              f"{(r0.wBytes + r0.kvTotal) / 1e9:.1f} GB", f"{hw.nGpus * hw.hbmGb:.0f} GB"],
})
st.plotly_chart(charts.memory_bar_fig(rows, best.tp if best else None), width="stretch")

# ---------------- TP sweep ----------------
st.subheader("TP sweep — where the knee is")

tp_all = calibration.discover_tp_sweep_runs(RESULTS_DIR)
tp_matched = calibration.filter_by_model(tp_all, current_model_name)
chosen_tp, tp_status = select_calibration_run(
    tp_all, tp_matched, current_model_name, workload.ctxLen, workload.conc,
    key=f"tpSweepRunSel_{current_model_name or 'custom'}", kind_label="TP-sweep")
measured_tp = chosen_tp.points if chosen_tp else None
measured_tp_label = "Measured TPOT (vLLM)"

if tp_status == "none-found":
    st.caption("No tp_sweep*.json files found in results/ yet — showing the predicted curve only.")
elif tp_status == "no-match-for-model":
    st.caption(f"No measured TP sweep data for '{current_model_name}' in results/tp_sweep*.json — showing predicted curve only.")
elif tp_status == "unverified":
    st.info(f"Model is Custom/imported — can't verify measured data matches it. "
            f"Showing unverified overlay: {calibration.describe_run(chosen_tp)}.")
    measured_tp_label = "Measured TPOT (unverified)"

if chosen_tp:
    tp_dist = calibration.workload_distance(chosen_tp.config, workload.ctxLen, workload.conc)
    if tp_dist == 0.0:
        st.caption(f"✓ Measured at the exact sidebar workload (concurrency={workload.conc}, context={workload.ctxLen}).")
    elif chosen_tp.config:
        file_ctx = chosen_tp.config["input_len"] + chosen_tp.config["output_len"]
        st.warning(f"Measured at concurrency={chosen_tp.config['batch_size']}, context={file_ctx} — "
                   f"sidebar is concurrency={workload.conc}, context={workload.ctxLen}. "
                   "Not an apples-to-apples comparison.")
        st.button("Sync workload to measured config", key=f"syncTp_{chosen_tp.path.name}",
                  on_click=on_sync_workload, args=(chosen_tp.config["batch_size"], file_ctx))

sweep_table = {
    "TP": [r.tp for r in rows],
    "Weights/GPU (GB)": [f"{r.wPer / 1e9:.1f}" for r in rows],
    "KV/GPU (GB)": [f"{r.kvPer / 1e9:.1f}" for r in rows],
    "Total/GPU (GB)": [f"{r.totPer / 1e9:.1f}" for r in rows],
    "Fits": ["yes" if r.fits else "no" for r in rows],
    "t_hbm (ms)": [f"{r.tHbmUs / 1000:.2f}" for r in rows],
    "t_comm (ms)": [f"{r.tCommUs / 1000:.2f}" for r in rows],
    "TPOT (ms)": [f"{r.tpotMs:.2f}" for r in rows],
    "KV shard": [f"×{r.tp / model.kvHeads:.0f} replicated" if r.replicated else f"1/{r.kvShards}" for r in rows],
}
st.dataframe(sweep_table, width="stretch", hide_index=True)
st.plotly_chart(charts.tp_sweep_fig(rows, measured_tp, measured_label=measured_tp_label), width="stretch")

if best and best.tp < max(r.tp for r in rows):
    worse = [r for r in rows if r.fits and r.tp > best.tp]
    if worse:
        w = worse[-1]
        st.caption(
            f"Past TP={best.tp}, communication grows faster than per-GPU compute falls. "
            f"TP={w.tp} is {w.tpotMs / best.tpotMs:.2f}× slower than the knee despite "
            f"{w.tp / best.tp:.0f}× the hardware."
        )
if best and best.tp == 1:
    st.caption("Communication dominates at every TP > 1 for this workload. "
               "The model fits on one GPU — replicate instead of partitioning.")

csv_lines = ["tp,weights_gb,kv_gb,total_gb,fits,t_hbm_ms,t_comm_ms,tpot_ms"]
for r in rows:
    csv_lines.append(f"{r.tp},{r.wPer/1e9:.3f},{r.kvPer/1e9:.3f},{r.totPer/1e9:.3f},{r.fits},"
                      f"{r.tHbmUs/1000:.3f},{r.tCommUs/1000:.3f},{r.tpotMs:.3f}")
st.download_button("Download sweep table (CSV)", "\n".join(csv_lines), file_name="tp_sweep.csv", mime="text/csv")

# ---------------- KV capacity ----------------
st.subheader("KV cache capacity vs TP")

kv_all = calibration.discover_kv_cliff_runs(RESULTS_DIR)
kv_matched = calibration.filter_by_model(kv_all, current_model_name)
chosen_kv, kv_status = select_calibration_run(
    kv_all, kv_matched, current_model_name, workload.ctxLen, workload.conc,
    key=f"kvCliffRunSel_{current_model_name or 'custom'}", kind_label="KV-capacity")
measured_kv = chosen_kv.points if chosen_kv else None
measured_kv_label = "Measured KV capacity (vLLM)"

if kv_status == "none-found":
    st.caption("No kv_cliff*.json files found in results/ yet — showing the predicted curve only.")
elif kv_status == "no-match-for-model":
    st.caption(f"No measured KV cliff data for '{current_model_name}' in results/kv_cliff*.json — showing predicted curve only.")
elif kv_status == "unverified":
    st.info(f"Model is Custom/imported — can't verify measured data matches it. "
            f"Showing unverified overlay: {calibration.describe_run(chosen_kv)}.")
    measured_kv_label = "Measured KV capacity (unverified)"

if chosen_kv:
    measured_kv_heads = chosen_kv.raw.get("num_kv_heads")
    if measured_kv_heads is not None and measured_kv_heads != model.kvHeads:
        st.caption(f"Measured file has num_kv_heads={measured_kv_heads}, sidebar model has "
                   f"kvHeads={model.kvHeads} — treat as illustrative.")

st.plotly_chart(charts.kv_capacity_fig(rows, measured_kv, measured_label=measured_kv_label), width="stretch")

# ---------------- Comms ----------------
st.subheader("Communication breakdown")
b = best or rows[-1]
lat_pct = b.tLatUs / b.tArUs * 100 if b.tArUs > 0 else 0
st.table({
    "": ["All-reduce payload", f"Time per all-reduce (TP={b.tp})", "Latency share of each collective",
         "Barriers per token", "Total comm per token", "Comm share of TPOT"],
    "Value": [f"{b.arBytes:,.0f} B", f"{b.tArUs:.1f} µs",
              f"{lat_pct:.0f}% {'(latency-bound)' if lat_pct > 60 else '(bandwidth-bound)'}",
              str(b.barriers), f"{b.tCommUs / 1000:.2f} ms", f"{b.tCommUs / 1000 / b.tpotMs * 100:.0f}%"],
})
st.plotly_chart(charts.comms_breakdown_fig(rows), width="stretch")

if alpha_source != "Manual" and nccl_data:
    with st.expander("Measured NCCL calibration curve"):
        st.plotly_chart(charts.nccl_calibration_fig(nccl_data), width="stretch")

# ---------------- vLLM launch ----------------
st.subheader("vLLM launch")
if best:
    node_size = 8
    pp = -(-best.tp // node_size) if best.tp > node_size else 1
    tp_eff = node_size if pp > 1 else best.tp
    quant = " \\\n  --quantization fp8" if workload.wB == 1 else " \\\n  --quantization awq" if workload.wB == 0.5 else ""
    kvq = " \\\n  --kv-cache-dtype fp8" if workload.kvB == 1 else ""
    ep = " \\\n  --enable-expert-parallel" if model.moe else ""
    ppf = f" \\\n  --pipeline-parallel-size {pp}" if pp > 1 else ""
    model_name = "<model>" if st.session_state["modelSel"] == "Custom" else st.session_state["modelSel"].replace(" (MoE)", "")
    flags = (f"vllm serve {model_name} \\\n"
             f"  --tensor-parallel-size {tp_eff}{ppf}{ep}{quant}{kvq} \\\n"
             f"  --max-model-len {workload.ctxLen} \\\n"
             f"  --max-num-seqs {workload.conc} \\\n"
             f"  --gpu-memory-utilization 0.90")
    st.code(flags, language="bash")

    notes = []
    if best.replicated:
        notes.append(f"TP={best.tp} exceeds {model.kvHeads} KV heads — KV cache is replicated "
                     f"×{best.tp / model.kvHeads:.0f}. Consider TP={model.kvHeads}.")
    if pp > 1:
        notes.append(f"TP={best.tp} spans nodes. Split into TP={node_size} within node + PP={pp} across — "
                     "keep synchronous collectives inside the NVLink domain.")
    if model.moe:
        notes.append("MoE: vLLM pairs data-parallel attention with expert-parallel MoE. "
                     "Consider --data-parallel-size for the attention path.")
    if best.tp == 1:
        notes.append("Fits on one GPU — run N replicas behind a load balancer instead of partitioning.")
    if notes:
        st.caption("  ".join(notes))
else:
    st.warning("No configuration fits. Quantise the weights, shorten context, reduce concurrency, or add GPUs.")

# ---------------- Formulas ----------------
with st.expander("Formulas used"):
    st.table({
        "": ["KV bytes / token", "KV shards", "All-reduce payload", "Ring all-reduce time",
             "Tree / NVLS all-reduce", "Barriers / token", "HBM read / step", "TPOT"],
        "Formula": ["2 × layers × kv_heads × head_dim × dtype", "min(TP, kv_heads) — past that, replication",
                    "concurrency × hidden × 2 B (decode)", "2(TP−1)·α + 2(TP−1)/TP × bytes / link_BW",
                    "2·log₂(TP)·α + 2 × bytes / link_BW", "2 × layers", "(active_params × dtype)/TP + KV_per_GPU",
                    "t_hbm + barriers × t_allreduce"],
    })
