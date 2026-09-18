"""Reproducible per-sample and per-episode analysis of matched open-loop actions."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

REGIONS = ("low", "mid", "high")
METRIC_SCOPES = {"all10": 10}
VARIANT_LABELS = {
    "full": "full",
    "no_decode": "w/o Endpoint Reconstruction",
    "gt_endpoint": "w/o Tactile-adaptive Supervision",
}


def metric_scopes(loss_action_dim: int | None = None) -> dict[str, int]:
    """Use precisely the trained coordinates for uniform-objective reports."""
    if loss_action_dim is None:
        return dict(METRIC_SCOPES)
    metric_scope_label(loss_action_dim)
    return {"arm9" if loss_action_dim == 9 else "all10": loss_action_dim}


def metric_scope_label(dimensions: int) -> str:
    if dimensions == 9:
        return "9D arm (dims 0-8; gripper excluded)"
    if dimensions == 10:
        return "10D action (dims 0-9; raw gripper included)"
    raise ValueError("metric dimensions must be 9 or 10")


def action_metrics(prediction, gt, vla, gate, *, dimensions: int = 10) -> dict[str, np.ndarray]:
    metric_scope_label(dimensions)
    prediction, gt, vla = (np.asarray(x) for x in (prediction, gt, vla))
    gate = np.asarray(gate)
    if prediction.shape != gt.shape or prediction.shape != vla.shape or prediction.ndim != 3:
        raise ValueError("actions must have matching [sample, horizon, 10] shapes")
    if prediction.shape[-1] != 10 or gate.shape != (len(prediction),):
        raise ValueError("expected 10D single-hand actions and one Gate per sample")
    if any(not np.isfinite(x).all() for x in (prediction, gt, vla, gate)):
        raise ValueError("non-finite actions or Gates")
    d_gt = np.mean(np.square(prediction[..., :dimensions] - gt[..., :dimensions]), axis=(1, 2))
    d_vla = np.mean(np.square(prediction[..., :dimensions] - vla[..., :dimensions]), axis=(1, 2))
    baseline = np.mean(np.square(vla[..., :dimensions] - gt[..., :dimensions]), axis=(1, 2))
    return {
        "gate": gate,
        "region": np.where(gate <= .3, "low", np.where(gate >= .7, "high", "mid")),
        "mse_gt": d_gt, "mse_vla": d_vla, "vla_mse_gt": baseline,
        # Negative means closer to GT; positive means closer to VLA.
        "preference_delta": d_gt - d_vla,
        "gt_gain": baseline - d_gt,
        "closer_to_gt": (d_gt < d_vla).astype(float),
        "closer_to_vla": (d_vla < d_gt).astype(float),
        "equal_distance": (d_gt == d_vla).astype(float),
        "low_unsafe": (d_vla > .03).astype(float),
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(metrics: dict[str, np.ndarray], episodes: np.ndarray) -> tuple[list[dict], list[dict]]:
    episode_rows, group_rows = [], []
    fields = [key for key in metrics if key not in ("region", "gate")]
    for region in REGIONS:
        mask = metrics["region"] == region
        present = np.unique(episodes[mask])
        local = []
        for episode in present:
            selected = mask & (episodes == episode)
            row = {"region": region, "episode": int(episode), "samples": int(selected.sum())}
            row.update({key: float(np.mean(metrics[key][selected])) for key in fields})
            episode_rows.append(row)
            local.append(row)
        group = {"region": region, "samples": int(mask.sum()), "episodes": len(present)}
        for key in fields:
            group[f"sample_mean_{key}"] = float(np.mean(metrics[key][mask])) if mask.any() else None
            group[f"episode_mean_{key}"] = float(np.mean([r[key] for r in local])) if local else None
        group_rows.append(group)
    return group_rows, episode_rows


def paired_episode_comparisons(rows_by_model: dict[str, list[dict]], *, seed: int = 42) -> list[dict]:
    """Bootstrap episodes, retaining pairing across models and overlapping chunks."""
    if "full" not in rows_by_model:
        return []
    reference = {(r["region"], r["episode"]): r for r in rows_by_model["full"]}
    rng = np.random.default_rng(seed)
    result = []
    for name, rows in rows_by_model.items():
        if name == "full":
            continue
        for region in REGIONS:
            matched = [r for r in rows if r["region"] == region and (region, r["episode"]) in reference]
            for metric in ("mse_gt", "mse_vla", "preference_delta", "gt_gain"):
                differences = np.asarray([
                    r[metric] - reference[(region, r["episode"])][metric] for r in matched
                ])
                row = {"variant": name, "region": region, "metric": metric, "episodes": len(matched),
                       "variant_minus_full": float(differences.mean()) if len(matched) else None,
                       "ci_low": None, "ci_high": None}
                if len(matched) >= 2:
                    means = rng.choice(differences, size=(2000, len(matched)), replace=True).mean(axis=1)
                    row["ci_low"], row["ci_high"] = map(float, np.quantile(means, [.025, .975]))
                result.append(row)
    return result


def plot_comparison(root: Path, names: list[str], *, fps: float = 30.0, dimensions: int = 10,
                    include_episode_plots: bool = True) -> None:
    """Plot every episode's first-step trace; retain all horizon predictions in NPY."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    label = metric_scope_label(dimensions)
    subset_path = root / "external_subset.json"
    subset = json.loads(subset_path.read_text()) if subset_path.exists() else None
    subset_label = ""
    context_path = root / "evaluation_context.json"
    context = json.loads(context_path.read_text()) if context_path.exists() else {}
    if context:
        subset_label = (f"\n{context['dataset_repo_id']} | {context['description']} | "
                        f"{context['sample_count']:,} windows, {context['episode_count']} episodes")
    if subset is not None and subset.get("selection") == "first_prepared_records":
        subset_label += (f"\nEvaluation subset: first {subset['requested_samples']:,} windows; "
                         f"{subset['episode_count']}/{subset['source_episode_count']} episodes")
    scope = next(iter(metric_scopes(dimensions)))
    inputs = root / "inputs"
    gt = np.load(inputs / "gt_physical.npy", mmap_mode="r")
    vla = np.load(inputs / "vla_physical.npy", mmap_mode="r")
    episodes = np.load(inputs / "episode_index.npy")
    frames = np.load(inputs / "frame_index.npy")
    gates = np.load(inputs / "gate.npy")
    predictions = {name: np.load(root / name / "raw_physical.npy", mmap_mode="r") for name in names}
    plots = root / "plots" / scope
    plots.mkdir(parents=True, exist_ok=False)
    episode_dir = plots / "episodes"
    episode_dir.mkdir()
    for episode in (np.unique(episodes) if include_episode_plots else ()):
        idx = np.flatnonzero(episodes == episode)
        idx = idx[np.argsort(frames[idx])]
        time = frames[idx] / fps
        fig, axes = plt.subplots(4, 3, figsize=(17, 12), layout="constrained")
        for dim, ax in enumerate(axes.flat[:dimensions]):
            ax.plot(time, gt[idx, 0, dim], label="GT", color="black", linewidth=1.2)
            ax.plot(time, vla[idx, 0, dim], label="VLA", color="gray", alpha=.8)
            for name in names:
                ax.plot(time, predictions[name][idx, 0, dim], label=VARIANT_LABELS.get(name, name), linewidth=.7)
            ax.set_title(f"action[{dim}] (dataset units)")
            ax.set_xlabel("episode time (s)")
        for ax in axes.flat[dimensions:10]:
            ax.axis("off")
        axes.flat[0].legend(fontsize=7)
        axes.flat[10].plot(time, gates[idx])
        axes.flat[10].axhline(.3, color="gray", linestyle="--")
        axes.flat[10].axhline(.7, color="gray", linestyle="--")
        axes.flat[10].set(title="Tactile Gate", xlabel="episode time (s)", ylim=(0, 1))
        axes.flat[11].axis("off")
        partial = ("; final episode may be partial" if subset is not None
                   and subset.get("last_episode_may_be_partial")
                   and int(episode) == subset.get("last_episode") else "")
        fig.suptitle(f"Episode {episode}: {label}\nRaw FRS output; open-loop first action of each observed chunk"
                     + subset_label + partial)
        fig.savefig(episode_dir / f"episode_{episode:06d}.png", dpi=130)
        plt.close(fig)
    plot_gate_region_summary(
        root, names, dimensions=dimensions,
        title=f"{label} | raw FRS output | full-horizon MSE" + subset_label,
    )


def plot_gate_region_summary(
    root: Path, names: list[str], *, dimensions: int = 10, title: str | None = None,
) -> None:
    """Redraw summary bars, including VLA–GT MSE in the left panel only."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    scope = next(iter(metric_scopes(dimensions)))
    plots = root / "plots" / scope
    plots.mkdir(parents=True, exist_ok=True)
    groups_by_model = {
        name: {group["region"]: group for group in json.loads(
            (root / name / f"metrics_{scope}" / "groups.json").read_text()
        )} for name in names
    }
    baseline = np.asarray([groups_by_model[names[0]][region]["episode_mean_vla_mse_gt"] for region in REGIONS], dtype=float)
    for name in names:
        candidate = np.asarray([groups_by_model[name][region]["episode_mean_vla_mse_gt"] for region in REGIONS], dtype=float)
        if not np.allclose(candidate, baseline, rtol=1e-7, atol=1e-10, equal_nan=True):
            raise ValueError(f"Models have different VLA baselines: {name}")
    if title is None:
        title = f"{metric_scope_label(dimensions)} | raw FRS output | full-horizon MSE"
        context_path = root / "evaluation_context.json"
        if context_path.exists():
            context = json.loads(context_path.read_text())
            title += (f"\n{context['dataset_repo_id']} | {context['description']} | "
                      f"{context['sample_count']:,} windows, {context['episode_count']} episodes")
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), layout="constrained")
    for ax, metric in zip(axes, ("mse_gt", "mse_vla", "preference_delta"), strict=True):
        count = len(names) + int(metric == "mse_gt")
        width = .19 if metric == "mse_gt" else .22
        if metric == "mse_gt":
            ax.bar(np.arange(3) - (count - 1) / 2 * width, baseline,
                   width=width, label="Base VLA", color="#BFBFBF", edgecolor="#5A5A5A", hatch="..")
        for i, name in enumerate(names):
            values = [groups_by_model[name][region][f"episode_mean_{metric}"] for region in REGIONS]
            index = i + int(metric == "mse_gt")
            ax.bar(np.arange(3) + (index - (count - 1) / 2) * width,
                   [np.nan if v is None else v for v in values], width=width,
                   label=VARIANT_LABELS.get(name, name), color=f"C{i}")
        ax.set_xticks(np.arange(3), REGIONS)
        ax.set_title(metric + f" (episode mean, normalized {dimensions}D)")
        ax.axhline(0, color="black", linewidth=.5)
        ax.legend(fontsize=7)
    fig.suptitle(title)
    fig.savefig(plots / "gate_region_comparison.png", dpi=160)
    fig.savefig(plots / "gate_region_comparison.svg")
    plt.close(fig)
