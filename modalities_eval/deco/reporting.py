"""Statistics and artifact writing for DECO likelihood contributions."""

from __future__ import annotations

import csv
import json
import math
import os
from collections import defaultdict
from collections.abc import Iterable, Mapping
from pathlib import Path

import numpy as np

PER_SAMPLE_COLUMNS = (
    "dataset_position",
    "source",
    "episode_index",
    "global_episode_index",
    "frame_index",
    "task_index",
    "modality",
    "full_log_likelihood",
    "ablated_log_likelihood",
    "contribution",
    "full_log_p_base",
    "ablated_log_p_base",
    "delta_log_p_base",
    "full_divergence_integral",
    "ablated_divergence_integral",
    "delta_divergence_integral",
)

PER_EPISODE_COLUMNS = (
    "source",
    "episode_index",
    "modality",
    "sample_count",
    "positive_count",
    "negative_count",
    "zero_count",
    "mean_full_log_likelihood",
    "mean_ablated_log_likelihood",
    "mean_contribution",
    "mean_positive_contribution",
    "mean_negative_contribution",
    "mean_positive_part",
    "mean_negative_part",
    "mean_absolute_contribution",
    "mean_delta_log_p_base",
    "mean_delta_divergence_integral",
)

SIGN_SUMMARY_COLUMNS = (
    "modality",
    "sample_count",
    "positive_count",
    "negative_count",
    "zero_count",
    "positive_fraction",
    "negative_fraction",
    "zero_fraction",
    "mean_positive_contribution",
    "mean_negative_contribution",
    "mean_positive_part",
    "mean_negative_part",
    "mean_contribution",
    "mean_absolute_contribution",
    "cancellation_fraction",
)

_MEAN_METRICS = (
    "full_log_likelihood",
    "ablated_log_likelihood",
    "contribution",
    "delta_log_p_base",
    "delta_divergence_integral",
)

_MODALITY_ORDER = ("vision", "tactile", "language_prompt", "state")


def _cluster_key(row: Mapping[str, object]) -> tuple[str, int]:
    return str(row.get("source", "")), int(row["episode_index"])


def _confidence_interval(values: np.ndarray) -> dict[str, float]:
    lower, upper = np.quantile(values, (0.025, 0.975))
    return {"lower": float(lower), "upper": float(upper)}


def _summarize_modality(
    rows: list[Mapping[str, object]],
    *,
    bootstrap_samples: int,
    rng: np.random.Generator,
) -> dict[str, object]:
    clusters: defaultdict[tuple[str, int], list[Mapping[str, object]]] = defaultdict(list)
    for row in rows:
        clusters[_cluster_key(row)].append(row)

    cluster_rows = tuple(clusters.values())
    counts = np.asarray([len(cluster) for cluster in cluster_rows], dtype=np.int64)
    sums = {
        metric: np.asarray(
            [sum(float(row[metric]) for row in cluster) for cluster in cluster_rows],
            dtype=np.float64,
        )
        for metric in _MEAN_METRICS
    }
    positive_sums = np.asarray(
        [sum(float(row["contribution"]) > 0.0 for row in cluster) for cluster in cluster_rows],
        dtype=np.float64,
    )
    negative_counts = np.asarray(
        [sum(float(row["contribution"]) < 0.0 for row in cluster) for cluster in cluster_rows],
        dtype=np.float64,
    )
    zero_counts = counts.astype(np.float64) - positive_sums - negative_counts
    positive_value_sums = np.asarray(
        [
            sum(max(float(row["contribution"]), 0.0) for row in cluster)
            for cluster in cluster_rows
        ],
        dtype=np.float64,
    )
    negative_value_sums = np.asarray(
        [
            sum(min(float(row["contribution"]), 0.0) for row in cluster)
            for cluster in cluster_rows
        ],
        dtype=np.float64,
    )
    absolute_value_sums = positive_value_sums - negative_value_sums
    draw_indices = rng.integers(
        0,
        len(cluster_rows),
        size=(bootstrap_samples, len(cluster_rows)),
    )
    draw_counts = counts[draw_indices].sum(axis=1)
    total_count = int(counts.sum())
    positive_count = int(positive_sums.sum())
    negative_count = int(negative_counts.sum())
    zero_count = total_count - positive_count - negative_count
    total_positive = float(positive_value_sums.sum())
    total_negative = float(negative_value_sums.sum())
    total_absolute = float(absolute_value_sums.sum())
    draw_positive_counts = positive_sums[draw_indices].sum(axis=1)
    draw_negative_counts = negative_counts[draw_indices].sum(axis=1)
    draw_zero_counts = zero_counts[draw_indices].sum(axis=1)
    draw_positive_values = positive_value_sums[draw_indices].sum(axis=1)
    draw_negative_values = negative_value_sums[draw_indices].sum(axis=1)
    draw_absolute_values = absolute_value_sums[draw_indices].sum(axis=1)

    def conditional_mean_and_ci(
        value_sum: float,
        value_count: int,
        draw_values: np.ndarray,
        draw_value_counts: np.ndarray,
    ) -> tuple[float | None, dict[str, float] | None]:
        if value_count == 0:
            return None, None
        valid = draw_value_counts > 0
        draws = draw_values[valid] / draw_value_counts[valid]
        return value_sum / value_count, _confidence_interval(draws)

    mean_positive, positive_mean_ci = conditional_mean_and_ci(
        total_positive,
        positive_count,
        draw_positive_values,
        draw_positive_counts,
    )
    mean_negative, negative_mean_ci = conditional_mean_and_ci(
        total_negative,
        negative_count,
        draw_negative_values,
        draw_negative_counts,
    )
    mean_absolute = total_absolute / total_count
    signed_mean = (total_positive + total_negative) / total_count
    cancellation_fraction = (
        0.0
        if mean_absolute == 0.0
        else 1.0 - min(abs(signed_mean) / mean_absolute, 1.0)
    )
    summary: dict[str, object] = {
        "sample_count": len(rows),
        "episode_count": len(cluster_rows),
        "positive_count": positive_count,
        "negative_count": negative_count,
        "zero_count": zero_count,
        "mean_positive_contribution": mean_positive,
        "mean_positive_contribution_ci": positive_mean_ci,
        "mean_negative_contribution": mean_negative,
        "mean_negative_contribution_ci": negative_mean_ci,
        "mean_positive_part": total_positive / total_count,
        "mean_positive_part_ci": _confidence_interval(
            draw_positive_values / draw_counts
        ),
        "mean_negative_part": total_negative / total_count,
        "mean_negative_part_ci": _confidence_interval(
            draw_negative_values / draw_counts
        ),
        "mean_absolute_contribution": mean_absolute,
        "mean_absolute_contribution_ci": _confidence_interval(
            draw_absolute_values / draw_counts
        ),
        "cancellation_fraction": cancellation_fraction,
        "median_contribution": float(
            np.median([float(row["contribution"]) for row in rows])
        ),
        "std_contribution": float(
            np.std([float(row["contribution"]) for row in rows], ddof=0)
        ),
        "positive_fraction": float(positive_sums.sum() / counts.sum()),
        "positive_fraction_ci": _confidence_interval(
            draw_positive_counts / draw_counts
        ),
        "negative_fraction": negative_count / total_count,
        "negative_fraction_ci": _confidence_interval(
            draw_negative_counts / draw_counts
        ),
        "zero_fraction": zero_count / total_count,
        "zero_fraction_ci": _confidence_interval(draw_zero_counts / draw_counts),
    }
    for metric in _MEAN_METRICS:
        mean = float(sums[metric].sum() / counts.sum())
        draws = sums[metric][draw_indices].sum(axis=1) / draw_counts
        summary[f"mean_{metric}"] = mean
        summary[f"mean_{metric}_ci"] = _confidence_interval(draws)
    return summary


def summarize_rows(
    rows: Iterable[Mapping[str, object]],
    *,
    bootstrap_samples: int = 1000,
    bootstrap_seed: int = 0,
) -> dict[str, dict[str, object]]:
    """Summarize paired logp differences with episode-cluster bootstrap CIs."""

    if bootstrap_samples < 1:
        raise ValueError("bootstrap_samples must be positive")
    grouped: defaultdict[str, list[Mapping[str, object]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["modality"])].append(row)
    rng = np.random.default_rng(bootstrap_seed)
    return {
        modality: _summarize_modality(
            modality_rows,
            bootstrap_samples=bootstrap_samples,
            rng=rng,
        )
        for modality, modality_rows in sorted(grouped.items())
    }


def aggregate_episode_rows(
    rows: Iterable[Mapping[str, object]],
) -> list[dict[str, object]]:
    """Average paired likelihood metrics within each source episode."""

    grouped: defaultdict[tuple[str, int, str], list[Mapping[str, object]]] = defaultdict(list)
    for row in rows:
        grouped[
            str(row.get("source", "")),
            int(row["episode_index"]),
            str(row["modality"]),
        ].append(row)
    result = []
    for (source, episode_index, modality), group in sorted(grouped.items()):
        contributions = np.asarray(
            [float(row["contribution"]) for row in group], dtype=np.float64
        )
        positive = contributions[contributions > 0.0]
        negative = contributions[contributions < 0.0]
        result.append(
            {
                "source": source,
                "episode_index": episode_index,
                "modality": modality,
                "sample_count": len(group),
                "positive_count": int(positive.size),
                "negative_count": int(negative.size),
                "zero_count": int(np.count_nonzero(contributions == 0.0)),
                "mean_positive_contribution": (
                    float(positive.mean()) if positive.size else None
                ),
                "mean_negative_contribution": (
                    float(negative.mean()) if negative.size else None
                ),
                "mean_positive_part": float(
                    np.maximum(contributions, 0.0).mean()
                ),
                "mean_negative_part": float(
                    np.minimum(contributions, 0.0).mean()
                ),
                "mean_absolute_contribution": float(
                    np.abs(contributions).mean()
                ),
                **{
                    f"mean_{metric}": float(
                        np.mean([float(row[metric]) for row in group])
                    )
                    for metric in _MEAN_METRICS
                },
            }
        )
    return result


def _write_csv(
    path: Path,
    *,
    fieldnames: tuple[str, ...],
    rows: Iterable[Mapping[str, object]],
) -> Path:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=fieldnames,
            extrasaction="ignore",
            lineterminator="\n",
        )
        writer.writeheader()
        for row in rows:
            writer.writerow({name: row.get(name) for name in fieldnames})
    return path


def _json_safe(value):
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    return value


def _pyplot():
    cache_dir = Path("/tmp/modalities_eval_deco_mpl")
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ["MPLBACKEND"] = "Agg"
    os.environ["MPLCONFIGDIR"] = str(cache_dir)
    import matplotlib

    matplotlib.use("Agg", force=True)
    from matplotlib import pyplot as plt

    return plt


def _ordered_modalities(rows: Iterable[Mapping[str, object]]) -> list[str]:
    present = {str(row["modality"]) for row in rows}
    known = [name for name in _MODALITY_ORDER if name in present]
    return known + sorted(present.difference(known))


_MODALITY_COLORS = {
    "tactile": "tab:blue", "state": "tab:orange",
    "vision": "tab:green", "language_prompt": "tab:purple",
}


def _curve_coordinates(
    rows: list[Mapping[str, object]],
) -> tuple[dict[int, int], str]:
    """Choose real frame coordinates for one episode, sample order otherwise."""

    positions = sorted({int(row["dataset_position"]) for row in rows})
    clusters = {
        (str(row.get("source", "")), int(row["episode_index"])) for row in rows
    }
    if len(clusters) == 1:
        frames_by_position = {
            int(row["dataset_position"]): int(row["frame_index"]) for row in rows
        }
        return frames_by_position, "Frame"
    return {position: index for index, position in enumerate(positions)}, (
        "Selected sample (ordered by dataset position)"
    )


def _plot_modality_series(
    axis,
    rows: list[Mapping[str, object]],
    *,
    modalities: list[str],
    x_by_position: Mapping[int, int],
    y_field: str,
) -> None:
    for modality in modalities:
        modality_rows = sorted(
            (row for row in rows if str(row["modality"]) == modality),
            key=lambda row: int(row["dataset_position"]),
        )
        axis.plot(
            [x_by_position[int(row["dataset_position"])] for row in modality_rows],
            [float(row[y_field]) for row in modality_rows],
            marker="o",
            markersize=3,
            linewidth=1.7,
            label=modality,
            color=_MODALITY_COLORS.get(modality),
        )


def write_contribution_curves(
    rows: Iterable[Mapping[str, object]],
    *,
    combined_path: Path,
    faceted_path: Path,
    model_label: str = "Model",
) -> tuple[Path, Path]:
    """Plot per-frame/sample modality curves in the SmolVLA evaluation style."""

    materialized = list(rows)
    modalities = _ordered_modalities(materialized)
    x_by_position, x_label = _curve_coordinates(materialized)
    plt = _pyplot()

    figure, axis = plt.subplots(figsize=(11, 6))
    _plot_modality_series(
        axis,
        materialized,
        modalities=modalities,
        x_by_position=x_by_position,
        y_field="contribution",
    )
    axis.axhline(0.0, color="black", linewidth=0.8)
    axis.set_xlabel(x_label)
    axis.set_ylabel("TOTAL contribution (nats / action chunk)")
    axis.set_title(f"{model_label}: TOTAL contribution per sample\nlog p(full) - log p(without modality)")
    axis.grid(True, alpha=0.3)
    axis.legend()
    figure.tight_layout()
    figure.savefig(combined_path, dpi=180)
    plt.close(figure)

    figure, axes = plt.subplots(
        len(modalities),
        1,
        figsize=(11, max(3.2, 2.8 * len(modalities))),
        sharex=True,
        squeeze=False,
    )
    for axis, modality in zip(axes[:, 0], modalities, strict=True):
        _plot_modality_series(
            axis,
            materialized,
            modalities=[modality],
            x_by_position=x_by_position,
            y_field="contribution",
        )
        axis.axhline(0.0, color="black", linewidth=0.8)
        axis.set_ylabel("TOTAL contribution (nats)")
        values = np.asarray([float(row["contribution"]) for row in materialized
                             if str(row["modality"]) == modality])
        axis.set_title(
            f"{modality}: mean={values.mean():.2f}; "
            f"positive={np.count_nonzero(values > 0)}, negative={np.count_nonzero(values < 0)}",
            loc="left", fontsize=10,
        )
        axis.grid(True, alpha=0.3)
        axis.legend()
    axes[-1, 0].set_xlabel(x_label)
    figure.suptitle(f"{model_label}: TOTAL contribution (same values as summary bars)", fontsize=12)
    figure.tight_layout()
    figure.savefig(faceted_path, dpi=180)
    plt.close(figure)
    return combined_path, faceted_path


def write_likelihood_curves(
    rows: Iterable[Mapping[str, object]], path: Path, *, model_label: str = "Model"
) -> Path:
    """Plot the full and each leave-one-modality-out action log likelihood."""

    materialized = list(rows)
    modalities = _ordered_modalities(materialized)
    x_by_position, x_label = _curve_coordinates(materialized)
    plt = _pyplot()
    figure, axis = plt.subplots(figsize=(11, 6))

    reference_rows = sorted(
        (row for row in materialized if str(row["modality"]) == modalities[0]),
        key=lambda row: int(row["dataset_position"]),
    )
    axis.plot(
        [x_by_position[int(row["dataset_position"])] for row in reference_rows],
        [float(row["full_log_likelihood"]) for row in reference_rows],
        marker="o",
        markersize=3,
        linewidth=1.9,
        label="full",
        color="black",
    )
    for modality in modalities:
        modality_rows = sorted(
            (row for row in materialized if str(row["modality"]) == modality),
            key=lambda row: int(row["dataset_position"]),
        )
        axis.plot(
            [x_by_position[int(row["dataset_position"])] for row in modality_rows],
            [float(row["ablated_log_likelihood"]) for row in modality_rows],
            marker="o",
            markersize=3,
            linewidth=1.7,
            label=f"without {modality}",
            color=_MODALITY_COLORS.get(modality),
        )
    axis.set_xlabel(x_label)
    axis.set_ylabel("Log likelihood (nats / action chunk)")
    axis.set_title(f"{model_label}: full / ablated log likelihood\nContribution is the difference: full minus ablated")
    axis.grid(True, alpha=0.3)
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)
    return path


def write_component_curves(
    rows: Iterable[Mapping[str, object]], path: Path, *, model_label: str = "Model"
) -> Path:
    """Plot the Gaussian-base and divergence parts of each contribution."""

    materialized = list(rows)
    modalities = _ordered_modalities(materialized)
    x_by_position, x_label = _curve_coordinates(materialized)
    plt = _pyplot()
    figure, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
    components = (
        ("delta_log_p_base", "A: Gaussian-base term"),
        ("delta_divergence_integral", "B: divergence term"),
    )
    for axis, (field, label) in zip(axes, components, strict=True):
        _plot_modality_series(
            axis,
            materialized,
            modalities=modalities,
            x_by_position=x_by_position,
            y_field=field,
        )
        axis.axhline(0.0, color="black", linewidth=0.8)
        axis.set_ylabel("Component difference (nats)")
        means = "; ".join(
            f"{modality} mean={np.mean([float(row[field]) for row in materialized if str(row['modality']) == modality]):+.2f}"
            for modality in modalities
        )
        axis.set_title(f"{label} (not the total)\n{means}", loc="left", fontsize=10)
        axis.grid(True, alpha=0.3)
        axis.legend()
    axes[-1].set_xlabel(x_label)
    figure.suptitle(f"{model_label}: COMPONENTS ONLY\nTOTAL contribution = A + B at each sample", fontsize=12)
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)
    return path


def write_curve_plots(
    rows: Iterable[Mapping[str, object]], output_dir: str | Path, *, model_label: str = "Model"
) -> dict[str, Path]:
    """Write all non-summary DECO curve visualizations."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    materialized = list(rows)
    combined, faceted = write_contribution_curves(
        materialized,
        combined_path=output_dir / "contribution_curves.png",
        faceted_path=output_dir / "contribution_curves_by_modality.png",
        model_label=model_label,
    )
    return {
        "contribution_curves": combined,
        "contribution_curves_by_modality": faceted,
        "log_likelihood_curves": write_likelihood_curves(
            materialized, output_dir / "log_likelihood_curves.png", model_label=model_label
        ),
        "contribution_component_curves": write_component_curves(
            materialized, output_dir / "contribution_component_curves.png", model_label=model_label
        ),
    }


def write_contribution_plot(
    summary: Mapping[str, Mapping[str, object]], path: Path, *, model_label: str = "DECO"
) -> Path:
    """Plot mean full-minus-ablated logp and its clustered 95% CI."""

    plt = _pyplot()
    modalities = [name for name in _MODALITY_ORDER if name in summary]
    modalities.extend(sorted(set(summary).difference(modalities)))
    means = [float(summary[name]["mean_contribution"]) for name in modalities]
    intervals = [summary[name]["mean_contribution_ci"] for name in modalities]
    lower = [
        mean - float(interval["lower"])
        for mean, interval in zip(means, intervals, strict=True)
    ]
    upper = [
        float(interval["upper"]) - mean
        for mean, interval in zip(means, intervals, strict=True)
    ]
    figure, axis = plt.subplots(
        figsize=(max(8.0, 1.4 * len(modalities)), 5.0), layout="constrained"
    )
    positions = np.arange(len(modalities))
    axis.bar(positions, means, yerr=[lower, upper], capsize=4)
    axis.set_xticks(positions, modalities)
    axis.axhline(0.0, color="black", linewidth=0.8)
    axis.set_ylabel("Mean TOTAL contribution (nats / action chunk)")
    axis.set_title(
        f"{model_label}: mean TOTAL contribution\nlog p(full) - log p(without modality); 95% episode-cluster bootstrap CI",
        fontsize=12,
        pad=12,
    )
    axis.set_axisbelow(True)
    axis.grid(True, axis="y", alpha=0.3)
    axis.margins(y=0.12)
    figure.savefig(path, dpi=180)
    plt.close(figure)
    return path


def write_contribution_sign_breakdown(
    summary: Mapping[str, Mapping[str, object]], path: Path, *, model_label: str = "DECO"
) -> Path:
    """Compare overall and conditional positive/negative means per modality."""

    plt = _pyplot()
    modalities = [name for name in _MODALITY_ORDER if name in summary]
    modalities.extend(sorted(set(summary).difference(modalities)))
    figure, axes = plt.subplots(
        len(modalities),
        1,
        figsize=(8.5, 0.6 + 3.2 * len(modalities)),
        squeeze=False,
        layout="constrained",
    )
    for axis, modality in zip(axes[:, 0], modalities, strict=True):
        values = summary[modality]
        overall = float(values["mean_contribution"])
        positive = values["mean_positive_contribution"]
        negative = values["mean_negative_contribution"]
        heights = [
            overall,
            0.0 if positive is None else float(positive),
            0.0 if negative is None else float(negative),
        ]
        bars = axis.bar(
            (0, 1, 2),
            heights,
            color=("tab:gray", "tab:blue", "tab:orange"),
            width=0.6,
        )
        labels = [
            "N/A" if value is None else f"{float(value):.3f}"
            for value in (overall, positive, negative)
        ]
        axis.bar_label(bars, labels=labels, padding=6, fontsize=10)
        axis.set_xticks(
            (0, 1, 2),
            (
                f"Overall\n(n={int(values['sample_count'])})",
                f"Positive samples only\n(n={int(values['positive_count'])})",
                f"Negative samples only\n(n={int(values['negative_count'])})",
            ),
        )
        axis.tick_params(axis="x", pad=8)
        axis.axhline(0.0, color="black", linewidth=0.8)
        axis.set_ylabel("Mean TOTAL contribution (nats)")
        axis.set_title(modality, loc="left", fontsize=12, pad=10)
        axis.set_axisbelow(True)
        axis.grid(True, axis="y", alpha=0.3)
        # Reserve room inside the axes for the single-line labels at both ends.
        lower = min(0.0, *heights)
        upper = max(0.0, *heights)
        span = max(upper - lower, 1.0)
        axis.set_ylim(lower - 0.22 * span, upper + 0.25 * span)
    figure.suptitle(
        f"{model_label}: TOTAL contribution by sample subset\n"
        "Overall = (n_positive x positive mean + n_negative x negative mean) / N",
        fontsize=11,
    )
    figure.savefig(path, dpi=180)
    plt.close(figure)
    return path


def write_contribution_dashboard(
    rows: Iterable[Mapping[str, object]],
    summary: Mapping[str, Mapping[str, object]],
    path: Path,
    *,
    model_label: str = "Model",
) -> Path:
    """Keep total-contribution curves and their summary bars in one figure."""
    materialized = list(rows)
    modalities = _ordered_modalities(materialized)
    x_by_position, x_label = _curve_coordinates(materialized)
    plt = _pyplot()
    figure, axes = plt.subplots(
        len(modalities), 2, figsize=(15, 1.5 + 3.0 * len(modalities)),
        gridspec_kw={"width_ratios": [2.1, 1.25]}, squeeze=False,
    )
    for (curve, bars_axis), modality in zip(axes, modalities, strict=True):
        values = summary[modality]
        overall = float(values["mean_contribution"])
        sample_values = [float(row["contribution"]) for row in materialized
                         if str(row["modality"]) == modality]
        if not np.isclose(np.mean(sample_values), overall, atol=1e-7, rtol=1e-7):
            plt.close(figure)
            raise ValueError(f"Curve and summary mean disagree for {modality}")
        _plot_modality_series(
            curve, materialized, modalities=[modality],
            x_by_position=x_by_position, y_field="contribution",
        )
        curve.axhline(0, color="black", linewidth=0.8)
        curve.axhline(overall, color="black", linestyle="--", linewidth=1.2,
                      label=f"overall mean = {overall:+.2f}")
        curve.set_title(f"{modality}: total contribution per sample", loc="left", fontsize=11)
        curve.set_ylabel("Contribution (nats / action chunk)")
        curve.set_xlabel(x_label)
        curve.legend(fontsize=9, loc="lower right")
        curve.grid(alpha=0.25)
        conditional = [values["mean_positive_contribution"], values["mean_negative_contribution"]]
        heights = [overall, *[0.0 if value is None else float(value) for value in conditional]]
        bars = bars_axis.bar([0, 1, 2], heights,
                            color=["tab:gray", "tab:green", "tab:red"], width=0.58)
        ci = values["mean_contribution_ci"]
        bars_axis.errorbar(0, overall,
            yerr=[[max(0.0, overall - float(ci["lower"]))],
                  [max(0.0, float(ci["upper"]) - overall)]],
            fmt="none", ecolor="black", capsize=4, linewidth=1.3)
        bars_axis.bar_label(bars, labels=[f"{overall:+.2f}", *[
            "N/A" if value is None else f"{float(value):+.2f}" for value in conditional]],
            padding=10, fontsize=10)
        bars_axis.set_xticks([0, 1, 2], [
            f"Overall\n(n={int(values['sample_count'])})",
            f"Positive only\n(n={int(values['positive_count'])})",
            f"Negative only\n(n={int(values['negative_count'])})",
        ], fontsize=10)
        bars_axis.axhline(0, color="black", linewidth=0.8)
        bars_axis.set_ylabel("Mean contribution (nats / action chunk)")
        bars_axis.set_title(f"{modality}: means of the same samples", loc="left", fontsize=11)
        low = min(0, *heights, float(ci["lower"]))
        high = max(0, *heights, float(ci["upper"]))
        span = max(high - low, 1.0)
        bars_axis.set_ylim(low - .25 * span, high + .25 * span)
        bars_axis.set_axisbelow(True)
        bars_axis.grid(axis="y", alpha=.25)
    count = len({int(row["dataset_position"]) for row in materialized})
    episodes = len({_cluster_key(row) for row in materialized})
    figure.suptitle(
        f"{model_label} | {count} samples, {episodes} episodes\n"
        "Total contribution = log p(full) - log p(without modality)", fontsize=13,
    )
    figure.text(.5, .025,
        "Overall averages ALL samples (95% episode-bootstrap CI). Positive/negative bars average only their own subsets.\n"
        "Overall = (positive count x positive mean + negative count x negative mean) / total count.",
        ha="center", fontsize=10,
    )
    figure.subplots_adjust(left=.065, right=.99, top=.87, bottom=.15, hspace=.48, wspace=.25)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=180)
    plt.close(figure)
    return path


def remove_separate_contribution_plots(output_dir: Path) -> None:
    """Remove only the named legacy figures superseded by contribution.png."""
    for name in (
        "contribution_sign_breakdown.png", "contribution_curves.png",
        "contribution_curves_by_modality.png", "log_likelihood_curves.png",
        "contribution_component_curves.png",
    ):
        (output_dir / name).unlink(missing_ok=True)


def write_report(
    rows: Iterable[Mapping[str, object]],
    *,
    output_dir: str | Path,
    bootstrap_samples: int,
    bootstrap_seed: int,
    provenance: Mapping[str, object],
    model_label: str = "DECO",
    additional_sample_columns: tuple[str, ...] = (),
) -> dict[str, Path]:
    """Write tables, JSON and one combined contribution figure."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    materialized = list(rows)
    if not materialized:
        raise ValueError("cannot write a modality report with no rows")
    summary = summarize_rows(
        materialized,
        bootstrap_samples=bootstrap_samples,
        bootstrap_seed=bootstrap_seed,
    )
    sources = sorted({str(row.get("source", "")) for row in materialized})
    task_indices = sorted({int(row["task_index"]) for row in materialized if row.get("task_index") is not None})
    by_source = {
        source: summarize_rows(
            [row for row in materialized if str(row.get("source", "")) == source],
            bootstrap_samples=bootstrap_samples,
            bootstrap_seed=bootstrap_seed,
        )
        for source in sources
    }
    by_task_index = {
        str(task_index): summarize_rows(
            [row for row in materialized if row.get("task_index") is not None and int(row["task_index"]) == task_index],
            bootstrap_samples=bootstrap_samples,
            bootstrap_seed=bootstrap_seed,
        )
        for task_index in task_indices
    }
    ranking = [
        {
            "rank": rank,
            "modality": modality,
            "mean_contribution": values["mean_contribution"],
            "mean_contribution_ci": values["mean_contribution_ci"],
        }
        for rank, (modality, values) in enumerate(
            sorted(
                summary.items(),
                key=lambda item: float(item[1]["mean_contribution"]),
                reverse=True,
            ),
            start=1,
        )
    ]
    per_sample_path = _write_csv(
        output_dir / "per_sample.csv",
        fieldnames=(*PER_SAMPLE_COLUMNS, *additional_sample_columns),
        rows=materialized,
    )
    per_episode_path = _write_csv(
        output_dir / "per_episode.csv",
        fieldnames=PER_EPISODE_COLUMNS,
        rows=aggregate_episode_rows(materialized),
    )
    sign_summary_path = _write_csv(
        output_dir / "contribution_sign_summary.csv",
        fieldnames=SIGN_SUMMARY_COLUMNS,
        rows=(
            {"modality": modality, **summary[modality]}
            for modality in [
                name for name in _MODALITY_ORDER if name in summary
            ]
        ),
    )
    summary_path = output_dir / "summary.json"
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(
            _json_safe(
                {
                    "modalities": summary,
                    "by_source": by_source,
                    "by_task_index": by_task_index,
                    "ranking_by_mean_contribution": ranking,
                    "provenance": dict(provenance),
                }
            ),
            handle,
            allow_nan=False,
            indent=2,
            sort_keys=True,
        )
        handle.write("\n")
    plot_path = write_contribution_dashboard(
        materialized, summary, output_dir / "contribution.png", model_label=model_label
    )
    remove_separate_contribution_plots(output_dir)
    return {
        "per_sample": per_sample_path,
        "per_episode": per_episode_path,
        "contribution_sign_summary": sign_summary_path,
        "summary": summary_path,
        "plot": plot_path,
    }
