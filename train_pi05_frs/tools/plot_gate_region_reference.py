"""Reconstruct the supplied example using visually estimated bar heights.

These are illustrative estimates, NOT measured evaluation results. The sample
counts and the 2.5/14.5 annotations are transcribed from the supplied image.

Run: .venv/bin/python train_pi05_frs/tools/plot_gate_region_reference.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.ticker import FuncFormatter, StrMethodFormatter

# Edit these arrays to adjust the reconstructed bar heights.
BASE_VLA = [0.0080, 0.0230, 0.1240]
TACFRS = [0.0078, 0.0195, 0.0960]
# The first value only positions the approximately-zero marker near the baseline.
ACTION_MODIFICATION = [0.0002, 0.0025, 0.0145]
COUNTS = [425, 16, 2778]
BLUE, GRAY, EDGE = "#5295BC", "#BFBFBF", "#5A5A5A"
DEFAULT_OUTPUT = (
    Path(__file__).resolve().parents[1]
    / "outputs/pi05_frs_insert02_ablation_20260916/evaluation/train/best/plots/all10"
)


def draw_figure():
    """Reproduce the example's panel geometry, typography, colors, and labels."""
    font_manager.findfont("Arial", fallback_to_default=False)
    style = {
        "font.family": "Arial",
        "font.size": 14.5,
        "text.color": "#202020",
        "axes.labelcolor": "#202020",
        "xtick.color": "#202020",
        "ytick.color": "#202020",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "mathtext.fontset": "custom",
        "mathtext.rm": "Arial",
        "mathtext.it": "Arial:italic",
        "mathtext.bf": "Arial:bold",
    }
    with plt.rc_context(style):
        fig = plt.figure(figsize=(12.84, 4.76), dpi=100)
        axes = [
            fig.add_axes([left / 1284, 84 / 476, 487 / 1284, 252 / 476])
            for left in (120, 780)
        ]
        x = np.arange(3)
        titles = ("(a) Ground-truth error", "(b) Action modification")
        for ax, left, title in zip(axes, (120, 780), titles, strict=True):
            fig.text(
                left / 1284, 1 - 72 / 476, title,
                fontsize=18.5, fontweight="bold", ha="left", va="center",
            )
            ax.set_xlim(-0.5, 2.47)
            ax.set_xticks(x, ["Low gate", "Mid gate", "High gate"])
            ax.tick_params(axis="x", length=0, pad=12, labelsize=16)
            ax.tick_params(axis="y", length=4, width=0.8, pad=5, labelsize=14.5)
            ax.spines[["top", "right"]].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_color(EDGE)
                ax.spines[side].set_linewidth(1)
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#E8E8E8", linewidth=0.8)
            for center, count in zip(x, COUNTS, strict=True):
                ax.text(
                    center, -0.195, f"n = {count}", transform=ax.get_xaxis_transform(),
                    ha="center", va="top", fontsize=12.5, color=EDGE, clip_on=False,
                )

        ax = axes[0]
        ax.bar(x - 0.167, BASE_VLA, width=0.27, color=GRAY, edgecolor=EDGE,
               linewidth=0.85, label="Base VLA")
        ax.bar(x + 0.167, TACFRS, width=0.27, color=BLUE, edgecolor=EDGE,
               linewidth=0.85, label="TacFRS")
        ax.set_ylim(0, 0.14)
        ax.set_yticks([0, 0.04, 0.08, 0.12])
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:.2f}"))
        ax.set_ylabel("MSE to ground truth", fontsize=16, labelpad=13)
        ax.legend(
            loc="lower center", bbox_to_anchor=(0.57, 1.065), ncol=2, frameon=False,
            fontsize=14.5, handlelength=1.15, handleheight=0.75, handletextpad=0.5,
            columnspacing=3.2, borderaxespad=0,
        )

        ax = axes[1]
        ax.bar(x[1:], ACTION_MODIFICATION[1:], width=0.415,
               color=BLUE, edgecolor=EDGE, linewidth=0.85)
        ax.plot(x[0], ACTION_MODIFICATION[0], "o", markersize=7.5,
                markerfacecolor="white", markeredgecolor=BLUE, markeredgewidth=1.6,
                clip_on=False, zorder=3)
        for center, height, label in zip(x, ACTION_MODIFICATION, ("≈ 0", "2.5", "14.5"), strict=True):
            ax.annotate(
                label, (center, height), xytext=(0, 7), textcoords="offset points",
                ha="center", va="bottom", fontsize=14.5,
            )
        ax.set_ylim(0, 0.018)
        ax.set_yticks([0, 0.005, 0.010, 0.015])
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value * 1000:g}"))
        ax.set_ylabel("MSE to base VLA", fontsize=16, labelpad=24)
        ax.text(0, 1.035, r"$\times\,10^{-3}$", transform=ax.transAxes,
                ha="left", va="bottom", fontsize=14)
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--dpi", type=int, default=100, help="100 matches the 1284x476 reference; use 300 for print.")
    args = parser.parse_args()
    if args.dpi <= 0:
        parser.error("--dpi must be positive")
    output = args.output_dir.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    stem = output / "gate_region_reference_approx"
    fig = draw_figure()
    with plt.rc_context({"pdf.fonttype": 42, "svg.fonttype": "none"}):
        for extension in ("png", "svg", "pdf"):
            path = stem.with_suffix(f".{extension}")
            fig.savefig(path, dpi=args.dpi, facecolor="white")
            print(path)
    plt.close(fig)
    metadata = {
        "source": "user-supplied reference image; no evaluation data used",
        "data_status": "illustrative reconstruction, NOT measured experimental results",
        "regions": ["low", "mid", "high"],
        "estimated_mse_gt_base_vla": BASE_VLA,
        "estimated_mse_gt_tacfrs": TACFRS,
        "mse_to_base_vla": ACTION_MODIFICATION,
        "action_modification_source": "mid/high transcribed; low is a schematic near-zero marker position",
        "sample_counts_transcribed_from_image": COUNTS,
    }
    stem.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
