"""Latency comparison: ONNX Runtime vs raw XGBoost predict, grouped bars per
percentile -- the measured "ONNX benefit" the README's headline table
summarizes as numbers."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

matplotlib.use("Agg")

COLOR_ONNX = "#2a78d6"
COLOR_RAW = "#eb6834"
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID = "#e4e2dc"
SURFACE = "#fcfcfb"


def plot_latency(report: dict, out_path: Path) -> None:
    stages = report["stages"]
    onnx = stages["onnx_inference_and_gate"]
    raw = stages["raw_predict_inference_and_gate"]
    percentiles = ["p50_ns", "p95_ns", "p99_ns"]
    labels = ["p50", "p95", "p99"]

    onnx_us = [onnx[p] / 1000 for p in percentiles]
    raw_us = [raw[p] / 1000 for p in percentiles]

    fig, ax = plt.subplots(figsize=(8.5, 4.5), facecolor=SURFACE)
    x = np.arange(len(labels))
    width = 0.35

    b1 = ax.bar(x - width / 2, onnx_us, width, color=COLOR_ONNX,
                label="ONNX Runtime", zorder=3)
    b2 = ax.bar(x + width / 2, raw_us, width, color=COLOR_RAW,
                label="Raw XGBoost predict", zorder=3)

    for bars, values in ((b1, onnx_us), (b2, raw_us)):
        for bar, v in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, v + max(raw_us) * 0.02,
                     f"{v:.0f}µs", ha="center", va="bottom", fontsize=8.5,
                     color=TEXT_PRIMARY)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, color=TEXT_PRIMARY, fontsize=10)
    ax.set_ylabel("Latency (µs, lower is better)", color=TEXT_PRIMARY,
                   fontsize=9.5)
    ax.set_title(
        f"Inference-only latency: ONNX Runtime vs raw predict\n"
        f"({report['horizon']} horizon model, n={report['n_runs']:,} runs)",
        color=TEXT_PRIMARY, fontsize=11, fontweight="bold", loc="left")
    ax.set_facecolor(SURFACE)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(GRID)
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=9)
    ax.grid(True, axis="y", color=GRID, linewidth=1, zorder=0)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=9.5, labelcolor=TEXT_PRIMARY)

    fig.tight_layout()
    fig.savefig(out_path, dpi=180, facecolor=SURFACE)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--latency", type=Path,
                     default=Path("models/latency_500ms.json"))
    ap.add_argument("--out", type=Path,
                     default=Path("docs/latency_comparison.png"))
    args = ap.parse_args()
    with open(args.latency) as f:
        report = json.load(f)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    plot_latency(report, args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
