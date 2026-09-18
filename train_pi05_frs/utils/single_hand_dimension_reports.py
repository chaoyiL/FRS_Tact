"""Full 10D reports from retained predictions; never used for optimization or selection."""
from __future__ import annotations

import csv
import dataclasses
import json
from pathlib import Path

import numpy as np

from train_pi05_frs.utils.ablation_analysis import metric_scopes, metric_scope_label
from train_pi05_frs.utils.history_plot import plot_training_history
from train_pi05_frs.utils.metrics import EvaluationResult, gate_stratified_decode_metrics
from train_pi05_frs.utils.single_hand_visualize import _HISTORY_FIELDS, plot_single_hand_diagnostics


def project_endpoint_metrics(
    result: EvaluationResult, dimensions: int, *, low_safety_margin: float = .03,
    low_regression_margin: float = .005, rank_margin: float = 0., repair_margin: float = 0.,
) -> EvaluationResult:
    """Return a diagnostic copy with errors recomputed from the raw decoder output."""
    metric_scope_label(dimensions)
    if any(x is None for x in (result.predictions, result.gt_actions, result.vla_actions, result.sample_gate_w)):
        raise ValueError("dimension reports require retained raw predictions, GT, VLA and Gates")
    prediction, gt, vla = [np.asarray(x, dtype=np.float64) for x in
                           (result.predictions, result.gt_actions, result.vla_actions)]
    if prediction.ndim != 3 or prediction.shape[-1] != 10 or prediction.shape != gt.shape or prediction.shape != vla.shape:
        raise ValueError("dimension reports require matching [sample, horizon, 10] arrays")
    if any(not np.isfinite(x).all() for x in (prediction, gt, vla)):
        raise ValueError("non-finite diagnostic actions")
    delta_gt = prediction[..., :dimensions] - gt[..., :dimensions]
    delta_vla = prediction[..., :dimensions] - vla[..., :dimensions]
    mse_gt = np.mean(delta_gt ** 2, axis=(1, 2))
    mse_vla = np.mean(delta_vla ** 2, axis=(1, 2))
    baseline = np.mean((vla[..., :dimensions] - gt[..., :dimensions]) ** 2, axis=(1, 2))
    mae_gt, mae_vla = [np.mean(np.abs(x), axis=(1, 2)) for x in (delta_gt, delta_vla)]
    mse, mae = (mse_gt, mae_gt) if result.target == "gt" else (mse_vla, mae_vla)
    gates = np.asarray(result.sample_gate_w)
    low, high = gates <= result.gate_low_threshold, gates >= result.gate_high_threshold
    mean = lambda x: float(np.mean(x)) if len(x) else float("nan")
    return dataclasses.replace(
        result, mse=mean(mse), rmse=float(np.sqrt(mean(mse))), mae=mean(mae),
        mse_gt=mean(mse_gt), rmse_gt=float(np.sqrt(mean(mse_gt))), mae_gt=mean(mae_gt),
        mse_pred=mean(mse_vla), rmse_pred=float(np.sqrt(mean(mse_vla))), mae_pred=mean(mae_vla),
        sample_mse=mse, sample_rmse=np.sqrt(mse), sample_mae=mae,
        sample_mse_gt=mse_gt, sample_mse_pred=mse_vla, sample_mae_gt=mae_gt, sample_mae_pred=mae_vla,
        sample_mse_vla_gt=baseline, mse_vla_gt=mean(baseline),
        sample_gt_gain=baseline-mse_gt, gt_gain=mean(baseline-mse_gt),
        sample_relative_gt_error=mse_gt / np.maximum(baseline, 1e-8),
        relative_gt_error=mean(mse_gt) / max(mean(baseline), 1e-8),
        low_gate_unsafe_frac=mean((mse_vla[low] > low_safety_margin).astype(float)),
        low_gate_regression_frac=mean((mse_gt[low] > baseline[low] + low_regression_margin).astype(float)),
        high_gate_gain=mean((baseline-mse_gt)[high]),
        high_gate_harm_p95=float(np.quantile(np.maximum(mse_gt[high]-baseline[high], 0), .95)) if high.any() else float("nan"),
        high_gate_rank_satisfied_frac=mean((mse_gt[high]+rank_margin <= mse_vla[high]).astype(float)),
        high_gate_repair_satisfied_frac=mean((mse_gt[high]+repair_margin <= baseline[high]).astype(float)),
        **gate_stratified_decode_metrics(mse_gt, mse_vla, gates),
    )


_ENDPOINT_FIELDS = (
    "mse", "rmse", "mae", "mse_gt", "rmse_gt", "mae_gt", "mse_pred", "rmse_pred", "mae_pred",
    "mse_vla_gt", "gt_gain", "relative_gt_error", "mse_gt_high_w", "mse_gt_low_w",
    "mse_pred_high_w", "mse_pred_low_w", "low_gate_unsafe_frac", "low_gate_regression_frac",
    "high_gate_gain", "high_gate_harm_p95", "high_gate_rank_satisfied_frac", "high_gate_repair_satisfied_frac",
)
_DIMENSION_FIELDS = {"val_" + field for field in _ENDPOINT_FIELDS} | {"val_low_safe_frac"}
_REPORT_FIELDS = sorted(_HISTORY_FIELDS | _DIMENSION_FIELDS | {
    "train_flow_loss", "val_flow_loss", "val_n_high_w", "val_n_low_w",
})


def write_dimension_history(source: Path, output: Path, result: EvaluationResult | None, dimensions: int) -> int:
    """Keep training losses/shared Gates, and retain each scope's own validation history."""
    with source.open(newline="") as handle:
        rows = {int(row["epoch"]): row for row in csv.DictReader(handle) if row.get("epoch")}
    if not rows:
        raise ValueError("empty training history")
    previous = {}
    if output.exists():
        with output.open(newline="") as handle:
            previous = {int(row["epoch"]): row for row in csv.DictReader(handle)}
    epoch = max(rows)
    updates = {}
    if result is not None:
        updates = {"val_" + key: getattr(result, key) for key in _ENDPOINT_FIELDS}
        updates["val_low_safe_frac"] = 1.0 - result.low_gate_unsafe_frac
    projected = []
    for number, row in sorted(rows.items()):
        item = {key: row.get(key, "") for key in _REPORT_FIELDS}
        if dimensions == 10:
            # Never relabel historical 9D values as 10D when no 10D result was saved.
            for key in _DIMENSION_FIELDS:
                item[key] = previous.get(number, {}).get(key, "")
        if number == epoch:
            item.update(updates)
        projected.append({"epoch": number, "metric_dimensions": dimensions, **item})
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["epoch", "metric_dimensions", *_REPORT_FIELDS])
        writer.writeheader()
        writer.writerows(projected)
    temporary.replace(output)
    return epoch


def plot_single_hand_dimension_reports(
    history_path: Path, result: EvaluationResult, *, output_dir: Path, pairs=None,
    min_rank_satisfied: float = .8, min_low_safe: float = .9,
    low_safety_margin: float = .03, low_regression_margin: float = .005,
    rank_margin: float = 0., repair_margin: float = 0.,
    loss_action_dim: int | None = None,
) -> tuple[Path, ...]:
    paths = []
    for scope, dimensions in metric_scopes(loss_action_dim).items():
        projected = project_endpoint_metrics(
            result, dimensions, low_safety_margin=low_safety_margin,
            low_regression_margin=low_regression_margin, rank_margin=rank_margin, repair_margin=repair_margin,
        )
        root = Path(output_dir) / f"metrics_{scope}"
        history = root / "history.csv"
        epoch = write_dimension_history(Path(history_path), history, projected, dimensions)
        (root / "definition.json").write_text(json.dumps({
            "dimensions": dimensions, "label": metric_scope_label(dimensions), "units": "normalized",
            "prediction_source": "raw decoder output",
            "checkpoint_selection": "unchanged original arm9 criteria" if loss_action_dim is None
                else f"gate criteria evaluated on the same {loss_action_dim} loss dimensions",
            "training_loss": "legacy objective" if loss_action_dim is None
                else f"every enabled term uses first {loss_action_dim} dimensions",
        }, indent=2))
        np.savez_compressed(
            root / f"validation_samples_epoch_{epoch:04d}.npz",
            metric_dimensions=np.asarray(dimensions), cache_indices=projected.cache_indices,
            gate=projected.sample_gate_w, tactile_change=projected.sample_tactile_change,
            mse_gt=projected.sample_mse_gt, mse_vla=projected.sample_mse_pred,
            mse_vla_gt=projected.sample_mse_vla_gt, gt_gain=projected.sample_gt_gain,
            relative_gt_error=projected.sample_relative_gt_error,
        )
        paths.append(plot_training_history(history, output_path=root / "training_curves.png",
                                           metric_label=metric_scope_label(dimensions)))
        paths.extend(plot_single_hand_diagnostics(
            history, projected, output_dir=root, pairs=pairs,
            min_rank_satisfied=min_rank_satisfied, min_low_safe=min_low_safe,
            action_dimensions=dimensions,
        ))
    return tuple(paths)
