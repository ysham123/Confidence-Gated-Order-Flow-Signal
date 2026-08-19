"""Risk-coverage curve: precision (and realized edge) vs. coverage, one line
per horizon, colors from the validated categorical palette used across this
project's charts (docs: dataviz skill reference palette, slots 1-3, which
validate all-pairs together)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt

matplotlib.use("Agg")

COLORS = {"100ms": "#2a78d6", "500ms": "#eb6834", "1s": "#1baf7a"}
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID = "#e4e2dc"
SURFACE = "#fcfcfb"


def _style_axes(ax) -> None:
    ax.set_facecolor(SURFACE)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(GRID)
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=9)
    ax.grid(True, axis="y", color=GRID, linewidth=1, zorder=0)
    ax.set_axisbelow(True)


def plot_risk_coverage(results: dict, out_path: Path,
                        horizons: list[str]) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2),
                                    facecolor=SURFACE)
    fig.suptitle("Risk-coverage: precision and realized edge vs. "
                  "opportunities acted on", color=TEXT_PRIMARY, fontsize=12,
                  fontweight="bold", x=0.02, ha="left")

    for horizon in horizons:
        r = results.get(horizon, {})
        curve = r.get("risk_coverage_curve")
        if not curve:
            continue
        color = COLORS.get(horizon, "#888888")
        cov = [p["coverage"] * 100 for p in curve if p["precision"] == p[
            "precision"]]
        prec = [p["precision"] * 100 for p in curve if p["precision"] == p[
            "precision"]]
        edge = [p["mean_realized_edge"] * 1e4 for p in curve
                if p["mean_realized_edge"] is not None]
        cov_edge = [p["coverage"] * 100 for p in curve
                    if p["mean_realized_edge"] is not None]
        order1 = sorted(range(len(cov)), key=lambda i: cov[i])
        ax1.plot([cov[i] for i in order1], [prec[i] for i in order1],
                  color=color, linewidth=2, marker="o", markersize=4,
                  label=horizon, zorder=3)
        if cov_edge:
            order2 = sorted(range(len(cov_edge)), key=lambda i: cov_edge[i])
            ax2.plot([cov_edge[i] for i in order2],
                      [edge[i] for i in order2], color=color, linewidth=2,
                      marker="o", markersize=4, label=horizon, zorder=3)

    ax1.axhline(50, color=TEXT_SECONDARY, linewidth=1, linestyle=(0, (3, 3)),
                zorder=1)
    ax1.text(1, 51, "coin flip", color=TEXT_SECONDARY, fontsize=8, va="bottom")
    ax1.set_xlabel("Coverage: % of opportunities acted on", color=TEXT_PRIMARY,
                    fontsize=9.5)
    ax1.set_ylabel("Precision: % correct direction", color=TEXT_PRIMARY,
                    fontsize=9.5)
    ax1.set_ylim(45, 102)
    _style_axes(ax1)
    ax1.legend(frameon=False, fontsize=9, labelcolor=TEXT_PRIMARY,
               loc="lower right")

    ax2.axhline(0, color=TEXT_SECONDARY, linewidth=1, linestyle=(0, (3, 3)),
                zorder=1)
    ax2.set_xlabel("Coverage: % of opportunities acted on", color=TEXT_PRIMARY,
                    fontsize=9.5)
    ax2.set_ylabel("Mean realized edge (bps, gross of costs)",
                    color=TEXT_PRIMARY, fontsize=9.5)
    _style_axes(ax2)
    ax2.legend(frameon=False, fontsize=9, labelcolor=TEXT_PRIMARY,
               loc="upper right")

    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out_path, dpi=180, facecolor=SURFACE)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=Path("models/results.json"))
    ap.add_argument("--horizons", nargs="+", default=["100ms", "500ms", "1s"])
    ap.add_argument("--out", type=Path,
                     default=Path("docs/risk_coverage_curve.png"))
    args = ap.parse_args()
    with open(args.results) as f:
        results = json.load(f)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    plot_risk_coverage(results, args.out, args.horizons)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
