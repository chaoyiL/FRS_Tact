"""Redraw the first two gate-region panels in the supplied gray/blue figure style.

Run from the repository root:
    .venv/bin/python train_pi05_frs/tools/plot_gate_region_paper.py

The bars use the same episode means as gate_region_comparison.png. The n labels
count action windows, not episodes. No values are estimated from image pixels.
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
from matplotlib.ticker import MultipleLocator, StrMethodFormatter

DEFAULT_ROOT = (
    Path(__file__).resolve().parents[1]
    / "outputs/pi05_frs_insert02_ablation_20260916/evaluation/train/best"
)
REGIONS = ("low", "mid", "high")
VARIANTS = ("full", "no_decode", "gt_endpoint")
LEGEND_LABELS = {
    "full": "full",
    "no_decode": "w/o Endpoint Reconstruction",
    "gt_endpoint": "w/o Tactile-adaptive Supervision",
}
BLUE = "#5295BC"
GRAY = "#BFBFBF"
EDGE = "#5A5A5A"
# A hatch distinguishes the third model while keeping the reference's two colors.
STYLES = ((BLUE, None), (GRAY, None), (BLUE, "//"))
VLA_LABEL = "Base VLA"
VLA_STYLE = (GRAY, "..")


def load_data(root: Path, scope: str = "all10") -> tuple[dict[str, np.ndarray], list[int]]:
    """Read the exact aggregation used by the original three-panel figure."""
    values = {key: [] for key in ("mse_gt", "mse_vla")}
    counts = None
    baseline = None
    for variant in VARIANTS:
        path = root / variant / f"metrics_{scope}/groups.json"
        groups = {group["region"]: group for group in json.loads(path.read_text())}
        ordered = [groups[region] for region in REGIONS]
        current_counts = [int(group["samples"]) for group in ordered]
        if any(count <= 0 for count in current_counts):
            raise ValueError(f"Cannot plot an empty gate region: {path}")
        if counts is not None and current_counts != counts:
            raise ValueError(f"Models have different gate-region sample counts: {path}")
        counts = current_counts
        current_baseline = np.asarray([group["episode_mean_vla_mse_gt"] for group in ordered])
        if current_baseline.dtype.kind not in "fi" or not np.isfinite(current_baseline).all() or np.any(current_baseline < 0):
            raise ValueError(f"Missing or invalid VLA–GT MSE: {path}")
        if baseline is not None and not np.allclose(current_baseline, baseline, rtol=1e-7, atol=1e-10):
            raise ValueError(f"Models have different VLA baselines: {path}")
        baseline = current_baseline
        for metric, rows in values.items():
            row = [group[f"episode_mean_{metric}"] for group in ordered]
            if any(value is None or not np.isfinite(value) or value < 0 for value in row):
                raise ValueError(f"Missing or invalid {metric}: {path}")
            rows.append(row)
    return {**{metric: np.asarray(rows) for metric, rows in values.items()},
            "vla_mse_gt": baseline}, counts


def style_axes(ax, counts: list[int]) -> None:
    """Match the reference's open axes, light horizontal grid, and two-line labels."""
    ax.set_xlim(-0.5, 2.5)
    ax.set_xticks(np.arange(3), [f"{region.title()} gate" for region in REGIONS])
    ax.tick_params(axis="x", length=0, pad=12, labelsize=16)
    ax.tick_params(axis="y", length=4, width=0.8, pad=5, labelsize=14.5)
    ax.yaxis.set_major_locator(MultipleLocator(0.02))
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:.2f}"))
    ax.spines[["top", "right"]].set_visible(False)
    for side in ("bottom", "left"):
        ax.spines[side].set_color(EDGE)
        ax.spines[side].set_linewidth(1.0)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#E8E8E8", linewidth=0.8)
    for x, count in enumerate(counts):
        ax.text(
            x, -0.195, f"n = {count}", transform=ax.get_xaxis_transform(),
            ha="center", va="top", fontsize=12.5, color=EDGE, clip_on=False,
        )


def draw_figure(values: dict[str, np.ndarray], counts: list[int]):
    """Use the reference's 1284:476 canvas and manually matched panel positions."""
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
        "hatch.linewidth": 0.7,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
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
        for left, title in zip(
            (120, 780), ("(a) Ground-truth error", "(b) Action modification"), strict=True,
        ):
            fig.text(
                left / 1284, 1 - 72 / 476, title,
                fontsize=18.5, fontweight="bold", ha="left", va="center",
            )

        for ax, metric in zip(axes, ("mse_gt", "mse_vla"), strict=True):
            style_axes(ax, counts)
            maximum = float(values[metric].max())
            if metric == "mse_gt":
                maximum = max(maximum, float(values["vla_mse_gt"].max()))
                ax.set_ylabel("MSE to ground truth", fontsize=16, labelpad=13)
                ax.set_ylim(0, max(maximum * 1.17, 0.001))
            else:
                ax.set_ylabel("MSE to base VLA", fontsize=16, labelpad=13)
                ax.set_ylim(0, max(maximum * 1.2, 0.001))

            series = [(LEGEND_LABELS[name], values[metric][index], style)
                      for index, (name, style) in enumerate(zip(VARIANTS, STYLES, strict=True))]
            if metric == "mse_gt":
                series.insert(0, (VLA_LABEL, values["vla_mse_gt"], VLA_STYLE))
            spacing, width = (0.205, 0.175) if len(series) == 4 else (0.27, 0.23)
            for index, (label, heights, (color, hatch)) in enumerate(series):
                centers = np.arange(3) + (index - (len(series) - 1) / 2) * spacing
                ax.bar(
                    centers, heights, width=width, label=label,
                    color=color, edgecolor=EDGE, linewidth=0.85, hatch=hatch,
                )

        # Keep long ablation names on one line, in the free space above both panels.
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(
            handles, labels, loc="upper center", bbox_to_anchor=(693.5 / 1284, 0.975), ncol=4,
            frameon=False, fontsize=14, handlelength=1.15, handleheight=0.75,
            handletextpad=0.5, columnspacing=1.1, borderaxespad=0,
        )
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--scope", choices=("arm9", "all10"), default="all10")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--dpi", type=int, default=300, help="PNG export DPI (100 matches the reference size).")
    args = parser.parse_args()
    if args.dpi <= 0:
        parser.error("--dpi must be positive")
    root = args.evaluation_root.expanduser().resolve()
    output = args.output_dir or root / "plots" / args.scope
    output = output.expanduser().resolve()
    values, counts = load_data(root, args.scope)
    fig = draw_figure(values, counts)
    output.mkdir(parents=True, exist_ok=True)
    stem = output / "gate_region_comparison_paper"
    # Do not use bbox_inches='tight': preserve the supplied canvas and whitespace.
    with plt.rc_context({"pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none"}):
        for extension in ("png", "svg", "pdf"):
            path = stem.with_suffix(f".{extension}")
            fig.savefig(path, dpi=args.dpi, facecolor="white")
            print(path)
    plt.close(fig)
    metadata = {
        "source": str(root),
        "source_figure": str(root / "plots" / args.scope / "gate_region_comparison.png"),
        "aggregation": "episode_mean; same as the original first two panels",
        "metric_scope": f"normalized {args.scope}, raw predictions, full horizon",
        "n_definition": "action windows per gate region; not the number of episodes",
        "gate_regions": {"low": "gate <= 0.3", "mid": "0.3 < gate < 0.7", "high": "gate >= 0.7"},
        "regions": list(REGIONS),
        "variants": list(VARIANTS),
        "left_series": ["base_vla", *VARIANTS],
        "right_series": list(VARIANTS),
        "legend_labels": LEGEND_LABELS,
        "baseline_legend": VLA_LABEL,
        "samples": counts,
        "mse_gt": values["mse_gt"].tolist(),
        "mse_vla": values["mse_vla"].tolist(),
        "vla_mse_gt": values["vla_mse_gt"].tolist(),
        "style": {
            "font": "Arial", "blue": BLUE, "gray": GRAY,
            "gt_endpoint_hatch": "//", "canvas_inches": [12.84, 4.76],
            "base_vla_hatch": VLA_STYLE[1],
        },
    }
    stem.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
