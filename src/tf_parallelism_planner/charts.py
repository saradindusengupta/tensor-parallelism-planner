"""Plotly figure builders for the Streamlit app. Each chart accepts an optional
`measured=` overlay of real mgpu_bench data — when None (no results/*.json for
this run) the chart still renders, just without the overlay."""
from __future__ import annotations

import plotly.graph_objects as go

from tf_parallelism_planner.model import EvalResult, kv_capacity_tokens

GB = 1e9


def memory_bar_fig(rows: list[EvalResult], best_tp: int | None = None) -> go.Figure:
    tps = [r.tp for r in rows]
    weights_gb = [r.wPer / GB for r in rows]
    kv_gb = [r.kvPer / GB for r in rows]
    budget_gb = [r.budget / GB for r in rows]

    fig = go.Figure()
    fig.add_bar(name="Weights", x=tps, y=weights_gb, marker_color="#1f6feb")
    fig.add_bar(name="KV cache", x=tps, y=kv_gb, marker_color="#b45309")
    fig.add_trace(go.Scatter(name="HBM budget", x=tps, y=budget_gb, mode="lines+markers",
                              line=dict(color="#b91c1c", dash="dash")))
    if best_tp is not None:
        fig.add_vline(x=best_tp, line_dash="dot", line_color="#0f7b3e",
                       annotation_text="recommended")
    fig.update_layout(barmode="stack", xaxis_title="TP", yaxis_title="GB / GPU",
                       xaxis=dict(type="category"), legend_title=None,
                       title="Memory footprint per GPU vs TP")
    return fig


def tp_sweep_fig(rows: list[EvalResult], measured: list[dict] | None = None,
                  measured_label: str = "Measured TPOT (vLLM)") -> go.Figure:
    tps = [r.tp for r in rows]
    tpot = [r.tpotMs for r in rows]
    unverified = "unverified" in measured_label.lower()

    fig = go.Figure()
    fig.add_trace(go.Scatter(name="Predicted TPOT", x=tps, y=tpot, mode="lines+markers",
                              line=dict(color="#1f6feb")))
    if measured:
        m_tps = [p["tp"] for p in measured]
        m_tpot = [p["per_output_token_ms"] for p in measured]
        m_thr = [p.get("output_tok_per_s") for p in measured]
        marker_symbol = "diamond-open" if unverified else "diamond"
        fig.add_trace(go.Scatter(name=measured_label, x=m_tps, y=m_tpot,
                                  mode="markers", marker=dict(size=11, symbol=marker_symbol,
                                                               color="#0f7b3e")))
        fig.add_trace(go.Scatter(name="Measured throughput", x=m_tps, y=m_thr,
                                  mode="lines+markers", yaxis="y2",
                                  line=dict(color="#b45309", dash="dot")))
        fig.update_layout(yaxis2=dict(title="tok/s (measured)", overlaying="y", side="right"))

    fig.update_layout(xaxis_title="TP", yaxis_title="ms / token",
                       xaxis=dict(type="category"), title="TP sweep — predicted vs measured")
    return fig


def comms_breakdown_fig(rows: list[EvalResult]) -> go.Figure:
    tps = [r.tp for r in rows]
    lat_us = [r.tLatUs for r in rows]
    bw_us = [r.tBwUs for r in rows]

    fig = go.Figure()
    fig.add_bar(name="Latency term", x=tps, y=lat_us, marker_color="#b91c1c")
    fig.add_bar(name="Bandwidth term", x=tps, y=bw_us, marker_color="#1f6feb")
    fig.update_layout(barmode="stack", xaxis_title="TP", yaxis_title="µs / all-reduce",
                       xaxis=dict(type="category"), title="Communication breakdown per all-reduce")
    return fig


def nccl_calibration_fig(nccl_data: dict, label: str = "nvlink") -> go.Figure:
    """Log-log latency curve from a measured NCCL all-reduce sweep, so the user
    can see the flat region the alpha calibration is fit from."""
    fig = go.Figure()
    for run in nccl_data.get("runs", []):
        sizes = [p["size_bytes"] for p in run["points"]]
        times = [p["time_us"] for p in run["points"]]
        dash = "solid" if run["label"] == label else "dot"
        fig.add_trace(go.Scatter(name=run["label"], x=sizes, y=times, mode="lines+markers",
                                  line=dict(dash=dash)))
    fig.update_layout(xaxis_type="log", yaxis_type="log", xaxis_title="message size (bytes)",
                       yaxis_title="time (µs)", title="Measured NCCL all-reduce latency")
    return fig


def kv_capacity_fig(rows: list[EvalResult], measured: list[dict] | None = None,
                     measured_label: str = "Measured KV capacity (vLLM)") -> go.Figure:
    tps = [r.tp for r in rows]
    predicted = [kv_capacity_tokens(r) for r in rows]
    unverified = "unverified" in measured_label.lower()

    fig = go.Figure()
    fig.add_bar(name="Predicted KV capacity", x=tps, y=predicted, marker_color="#1f6feb")
    if measured:
        m_tps = [p["tp"] for p in measured]
        m_tokens = [p["kv_cache_tokens"] for p in measured]
        marker_symbol = "diamond-open" if unverified else "diamond"
        fig.add_trace(go.Scatter(name=measured_label, x=m_tps, y=m_tokens,
                                  mode="markers", marker=dict(size=13, symbol=marker_symbol,
                                                               color="#0f7b3e")))
    fig.update_layout(xaxis_title="TP", yaxis_title="KV cache tokens (cluster total)",
                       xaxis=dict(type="category"), title="KV cache capacity vs TP — the replication cliff")
    return fig
