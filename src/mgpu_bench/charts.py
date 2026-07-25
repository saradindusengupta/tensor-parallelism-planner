import argparse
import json
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

matplotlib.use("Agg")

# Palette: bundled dataviz skill's validated categorical slots 1 (blue) and 2
# (orange) — passes CVD/normal-vision separation and contrast checks together.
BLUE = "#2a78d6"
ORANGE = "#eb6834"
INK = "#0b0b0b"
MUTED = "#898781"
GRID = "#e1e0d9"
SURFACE = "#fcfcfb"

FIGSIZE = (16, 9)
DPI = 100
FONT_SIZE = 16

plt.rcParams.update(
    {
        "font.size": FONT_SIZE,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "grid.color": GRID,
    }
)


def load_json(path: Path) -> dict | None:
    if not path.exists():
        print(f"WARNING: {path} not found, skipping", file=sys.stderr)
        return None
    return json.loads(path.read_text())


KNEE_MARGINAL_GAIN_PCT = 3.0  # a next-TP step below this is diminishing returns, not a real win


def _find_knee_idx(latency: list) -> int:
    """The knee is where marginal latency gain from doubling TP collapses,
    not necessarily the fastest point overall — a 1% win from 2x the
    hardware isn't the story, even when it's technically the minimum."""
    for i in range(len(latency) - 1):
        gain_pct = (latency[i] - latency[i + 1]) / latency[i] * 100
        if gain_pct < KNEE_MARGINAL_GAIN_PCT:
            return i
    return min(range(len(latency)), key=lambda i: latency[i])


def chart_d2_nccl(indir: Path, outdir: Path) -> None:
    data = load_json(indir / "nccl.json")
    if data is None:
        return

    fig, ax = plt.subplots(figsize=FIGSIZE, dpi=DPI)

    styles = {"nvlink": (BLUE, "-"), "p2p_disabled": (ORANGE, "--")}
    for run in data["runs"]:
        label = run["label"]
        points = sorted(run["points"], key=lambda p: p["size_bytes"])
        if not points:
            continue
        color, linestyle = styles.get(label, (INK, "-"))
        xs = [p["size_bytes"] for p in points]
        ys = [p["time_us"] for p in points]
        ax.plot(
            xs, ys, color=color, linestyle=linestyle, linewidth=2,
            marker="o", markersize=8, markeredgecolor=SURFACE,
            markeredgewidth=2, label=label,
        )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Message size (bytes)")
    ax.set_ylabel("Latency (µs)")
    ax.set_title(f"NCCL all-reduce latency — {data.get('gpu', 'H100:8')}", fontsize=FONT_SIZE + 4)
    ax.grid(True, which="major", linewidth=1)
    ax.legend(loc="upper left", frameon=False)

    # Flat latency-floor region: below ~1 MB, time is dominated by fixed cost.
    ax.axvspan(1024, 1e6, color=BLUE, alpha=0.08, zorder=0)
    ymin, ymax = ax.get_ylim()
    floor_label_y = ymin * (ymax / ymin) ** 0.35  # well above the flat curve, still inside the shaded band
    ax.text(
        3.2e4, floor_label_y, "latency floor — bandwidth irrelevant here",
        color=MUTED, fontsize=FONT_SIZE - 2, ha="center",
    )

    for size_bytes, label in [(1.05e6, "decode all-reduce\n(1.05 MB)"), (268e6, "prefill all-reduce\n(268 MB)")]:
        ax.axvline(size_bytes, color=MUTED, linewidth=1, linestyle=":")
        ax.annotate(
            label, xy=(size_bytes, ymax), xytext=(size_bytes, ymax * 0.5),
            ha="center", fontsize=FONT_SIZE - 3, color=INK,
            arrowprops=dict(arrowstyle="-", color=MUTED, linewidth=1),
        )

    fig.tight_layout()
    outdir.mkdir(parents=True, exist_ok=True)
    fig.savefig(outdir / "d2_nccl.png")
    plt.close(fig)


def chart_d1_tp_sweep(indir: Path, outdir: Path) -> None:
    data = load_json(indir / "tp_sweep.json")
    if data is None:
        return

    points = sorted(data["points"], key=lambda p: p["tp"])
    if not points:
        print("WARNING: tp_sweep.json has no points, skipping chart", file=sys.stderr)
        return

    tps = [p["tp"] for p in points]
    latency = [p["per_output_token_ms"] for p in points]
    throughput = [p["output_tok_per_s"] for p in points]

    fig, ax1 = plt.subplots(figsize=FIGSIZE, dpi=DPI)

    ax1.plot(
        tps, latency, color=BLUE, linewidth=2, marker="o", markersize=8,
        markeredgecolor=SURFACE, markeredgewidth=2, label="Per-output-token latency (ms)",
    )
    ax1.set_xscale("log", base=2)
    ax1.set_xticks(tps)
    ax1.get_xaxis().set_major_formatter(mticker.ScalarFormatter())
    ax1.set_xlabel("Tensor-parallel size")
    ax1.set_ylabel("Per-output-token latency (ms)", color=BLUE)
    ax1.tick_params(axis="y", labelcolor=BLUE)
    ax1.grid(True, which="major", linewidth=1)

    # Second axis is a deliberate exception here, not a default: the spec calls
    # for latency and throughput read together on the same TP x-axis (§11).
    ax2 = ax1.twinx()
    ax2.plot(
        tps, throughput, color=ORANGE, linewidth=2, marker="s", markersize=8,
        markeredgecolor=SURFACE, markeredgewidth=2, label="Output tok/s",
    )
    ax2.set_ylabel("Output tok/s", color=ORANGE)
    ax2.tick_params(axis="y", labelcolor=ORANGE)

    tp1_latency = latency[0]
    ax1.axhline(tp1_latency, color=MUTED, linewidth=1, linestyle=":")
    ax1.text(
        tps[0], tp1_latency, f"TP=1: {tp1_latency:.2f} ms  ",
        color=MUTED, fontsize=FONT_SIZE - 3, va="bottom", ha="left",
    )

    knee_idx = _find_knee_idx(latency)
    global_min_idx = min(range(len(latency)), key=lambda i: latency[i])
    knee_label = (
        f"the knee\nTP={tps[knee_idx]}: {latency[knee_idx]:.2f} ms"
        if knee_idx == global_min_idx
        else f"the knee — diminishing returns beyond here\nTP={tps[knee_idx]}: {latency[knee_idx]:.2f} ms"
    )
    ax1.annotate(
        knee_label,
        xy=(tps[knee_idx], latency[knee_idx]),
        xytext=(tps[knee_idx], latency[knee_idx] + (max(latency) - min(latency)) * 0.3),
        ha="center", fontsize=FONT_SIZE - 2, color=INK,
        arrowprops=dict(arrowstyle="->", color=INK, linewidth=1.5),
    )

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper center", frameon=False)

    cfg = data.get("config", {})
    ax1.set_title(f"TP sweep — {data.get('model', 'model')}", fontsize=FONT_SIZE + 4)
    fig.text(
        0.5, 0.94,
        f"batch={cfg.get('batch_size', '?')}  in_len={cfg.get('input_len', '?')}  "
        f"out_len={cfg.get('output_len', '?')}  trials={cfg.get('trials', 1)}  "
        f"vLLM {data.get('vllm_version', '?')}",
        ha="center", fontsize=FONT_SIZE - 3, color=MUTED,
    )

    fig.tight_layout(rect=(0, 0, 1, 0.93))
    outdir.mkdir(parents=True, exist_ok=True)
    fig.savefig(outdir / "d1_tp_sweep.png")
    plt.close(fig)


def chart_d3_kv_cliff(indir: Path, outdir: Path) -> None:
    path = indir / "kv_cliff.json"
    if not path.exists():
        print(f"NOTE: {path} not found — D3 is conditional, skipping chart", file=sys.stderr)
        return
    data = load_json(path)
    if data is None:
        return

    kv_heads = data.get("num_kv_heads")
    points = []
    for p in sorted(data["points"], key=lambda p: p["tp"]):
        if p.get("kv_cache_tokens") is None:
            print(f"WARNING: TP={p['tp']} has no kv_cache_tokens, skipping point", file=sys.stderr)
            continue
        points.append(p)
    if not points:
        print("WARNING: kv_cliff.json has no usable points, skipping chart", file=sys.stderr)
        return

    tps = [p["tp"] for p in points]
    tokens = [p["kv_cache_tokens"] for p in points]

    fig, ax = plt.subplots(figsize=FIGSIZE, dpi=DPI)
    x = range(len(tps))
    ax.bar(x, tokens, width=0.5, color=BLUE)
    ax.set_xticks(list(x))
    ax.set_xticklabels([f"TP={tp}" for tp in tps])
    ax.set_ylabel("KV cache capacity (tokens)")
    ax.set_title(f"KV cache replication cliff — {data.get('model', 'model')}", fontsize=FONT_SIZE + 4)
    ax.grid(True, axis="y", linewidth=1)
    ax.set_ylim(top=max(tokens) * 1.22)  # headroom for the two-line bar-top labels

    for xi, tp, tok in zip(x, tps, tokens):
        heads_per_rank = kv_heads // tp if kv_heads and tp <= kv_heads else 1
        replicated = bool(kv_heads) and tp > kv_heads
        tag = f"{heads_per_rank} (replicated)" if replicated else str(heads_per_rank)
        ax.text(
            xi, tok, f"{tok:,}\n{tag} KV heads/rank", ha="center", va="bottom",
            fontsize=FONT_SIZE - 3, color=INK,
        )

    tp4_idx = next((i for i, tp in enumerate(tps) if tp == 4), None)
    if tp4_idx is not None:
        ax.axhline(tokens[tp4_idx], color=MUTED, linewidth=1, linestyle=":")
        ax.text(
            len(tps) - 0.4, tokens[tp4_idx], "  flat past TP=4",
            color=MUTED, fontsize=FONT_SIZE - 3, va="bottom",
        )

    fig.tight_layout()
    outdir.mkdir(parents=True, exist_ok=True)
    fig.savefig(outdir / "d3_kv_cliff.png")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Render slide charts from demo results JSON.")
    parser.add_argument("--indir", type=Path, default=Path("results"))
    parser.add_argument("--outdir", type=Path, default=Path("figures"))
    args = parser.parse_args()

    chart_d2_nccl(args.indir, args.outdir)
    chart_d1_tp_sweep(args.indir, args.outdir)
    chart_d3_kv_cliff(args.indir, args.outdir)


if __name__ == "__main__":
    main()
