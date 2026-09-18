"""Train tactile-conditioned flow decoder.

IMPORTANT: keep module-level imports free of JAX/Flax/data loaders. Mp spawn workers
re-import this file as ``__main__`` under ``CUDA_VISIBLE_DEVICES=""``; eager ``import jax``
there causes ``CUDA_ERROR_NO_DEVICE`` spam and fails the light-import guard.
"""

from __future__ import annotations

import argparse
import math
import os
import pathlib
from collections.abc import Mapping, Sequence
from typing import Any, Literal

from train_pi05_frs.utils.bimanual_schema import BIMANUAL_LOSS_MODE
from train_pi05_frs.utils.bimanual_schema import bimanual_objective_metadata
from train_pi05_frs.utils.bimanual_schema import validate_bimanual_action_dim
from train_pi05_frs.utils.bimanual_schema import validate_bimanual_objective_metadata
from train_pi05_frs.utils.bimanual_schema import validate_bimanual_tactile_keys
from train_pi05_frs.utils.objective_schema import COMPOSITE_GATED_LOSS_MODE
from train_pi05_frs.utils.objective_schema import validate_uniform_objective
from train_pi05_frs.utils.objective_schema import composite_gated_objective_metadata
from train_pi05_frs.utils.objective_schema import LEARNED_RESIDUAL_GATED_LOSS_MODE
from train_pi05_frs.utils.objective_schema import learned_residual_gated_objective_metadata
from train_pi05_frs.utils.objective_schema import validate_learned_residual_gated_objective_metadata
from train_pi05_frs.utils.objective_schema import validate_composite_gated_objective_metadata

LossMode = Literal[
    "gt",
    "predicted",
    "gated",
    "composite_gated",
    "learned_residual_gated",
    "bimanual_gated",
]
SCALAR_GATED_LOSS_MODES = ("gated", COMPOSITE_GATED_LOSS_MODE)
ALL_GATED_LOSS_MODES = (
    *SCALAR_GATED_LOSS_MODES,
    LEARNED_RESIDUAL_GATED_LOSS_MODE,
    BIMANUAL_LOSS_MODE,
)


def _validate_bimanual_training_contract(
    *,
    loss_mode: LossMode,
    action_dim: int,
    tactile_keys: Sequence[object] | None,
) -> None:
    """Validate the fixed bimanual cache/key contract at the core API boundary."""

    if loss_mode != BIMANUAL_LOSS_MODE:
        return
    validate_bimanual_action_dim(
        action_dim, field_name="training action_dim"
    )
    if tactile_keys is None:
        raise ValueError("training tactile_keys are required for bimanual_gated")
    validate_bimanual_tactile_keys(tactile_keys, field_name="training tactile_keys")


def _validate_history_csv_header(
    history_path: pathlib.Path, expected_fields: Sequence[str]
) -> None:
    """Reject resume append when the existing CSV schema or order differs."""

    import csv

    with history_path.open(encoding="utf-8", newline="") as history_file:
        actual = next(csv.reader(history_file), None)
    expected = list(expected_fields)
    if actual != expected:
        raise ValueError(
            "existing history.csv header does not match the current training schema: "
            f"{actual!r} != {expected!r}"
        )


def _resolve_resume_dir(
    *,
    output_dir: pathlib.Path,
    resume: bool,
    resume_from: pathlib.Path | None,
) -> pathlib.Path | None:
    if resume_from is not None:
        return resume_from
    if resume:
        return output_dir / "last"
    return None


def _validate_resume_cache_provenance(
    checkpoint_metadata: Mapping[str, Any],
    current_cache_manifest: Mapping[str, Any],
) -> None:
    extra = checkpoint_metadata.get("extra_metadata")
    if not isinstance(extra, Mapping):
        extra = {}
    missing = [
        key
        for key in ("cache_records_sha256", "cache_configuration")
        if key not in extra
    ]
    if missing:
        raise ValueError(
            "Resume checkpoint is missing cache provenance fields: "
            f"{', '.join(missing)}. Resume is only for the exact original cache."
        )
    mismatches = [
        key
        for key in ("cache_records_sha256", "cache_configuration")
        if extra[key]
        != current_cache_manifest[
            "records_sha256" if key == "cache_records_sha256" else "configuration"
        ]
    ]
    if mismatches:
        raise ValueError(
            "Resume checkpoint cache provenance does not match the current cache: "
            f"{', '.join(mismatches)}. Resume cannot be used for fine-tuning; "
            "start a new output directory with an explicit fine-tune workflow."
        )


def _validate_resume_loss_objective(
    checkpoint_metadata: Mapping[str, Any],
    *,
    loss_mode: LossMode,
    action_dim: int,
    composite_fm_target: str = "gated",
    composite_decode_target: str = "gated",
    loss_action_dim: int | None = None,
    supervision_mode: str | None = None,
    aux_decode_weight: float | None = None,
    oracle_safe_mse_threshold: float | None = None,
    oracle_repair_mse_threshold: float | None = None,
    residual_bound: float | None = None,
) -> None:
    """Require exact objective metadata before resuming a versioned loss mode."""

    if loss_mode == COMPOSITE_GATED_LOSS_MODE:
        extra = checkpoint_metadata.get("extra_metadata")
        if not isinstance(extra, Mapping):
            raise ValueError("resume checkpoint is missing composite objective metadata")
        validate_composite_gated_objective_metadata(
            extra, fm_target=composite_fm_target, decode_target=composite_decode_target,
            loss_action_dim=loss_action_dim, supervision_mode=supervision_mode,
        )
        if aux_decode_weight is not None and extra.get("aux_decode_weight") != aux_decode_weight:
            raise ValueError("resume checkpoint aux_decode_weight differs from the training objective")
        return
    if loss_mode == LEARNED_RESIDUAL_GATED_LOSS_MODE:
        extra = checkpoint_metadata.get("extra_metadata")
        if not isinstance(extra, Mapping):
            raise ValueError(
                "resume checkpoint is missing learned residual objective metadata"
            )
        if extra.get("loss_mode") != LEARNED_RESIDUAL_GATED_LOSS_MODE:
            raise ValueError(
                "learned_residual_gated cannot resume a checkpoint from a "
                "different loss objective"
            )
        validate_learned_residual_gated_objective_metadata(
            extra,
            oracle_safe_mse_threshold=oracle_safe_mse_threshold,
            oracle_repair_mse_threshold=oracle_repair_mse_threshold,
            residual_bound=residual_bound,
        )
        return
    if loss_mode != BIMANUAL_LOSS_MODE:
        return
    extra = checkpoint_metadata.get("extra_metadata")
    if not isinstance(extra, Mapping):
        raise ValueError("resume checkpoint is missing bimanual objective metadata")
    validate_bimanual_objective_metadata(extra, action_dim=action_dim)


def checkpoint_selection_key(
    metrics: Mapping[str, Any],
    *,
    loss_mode: LossMode,
    max_low_gate_unsafe_frac: float,
    min_high_gate_gain: float,
    min_high_gate_rank_satisfied_frac: float,
    min_high_gate_repair_satisfied_frac: float = 0.8,
    max_high_gate_harm_p95: float = 0.03,
    max_low_gate_regression_frac: float = 0.05,
) -> tuple[float, ...]:
    """Return the lower-is-better checkpoint key for the active objective.

    Bimanual selection keeps the source-project contract: each wrist is first
    reduced across datasets, then the worst wrist controls the five-element key.
    Legacy modes retain the previous two-element key. Scalar-Gated checkpoints
    must satisfy all safety/repair constraints before deterministic quality sorting.
    """

    aggregate_mse = float(metrics.get("val_mse", float("inf")))
    if loss_mode == BIMANUAL_LOSS_MODE:
        aggregate_gt_mse = float(metrics.get("val_mse_gt", float("inf")))
        if not math.isfinite(aggregate_gt_mse):
            aggregate_gt_mse = float("inf")
        wrist_values: list[tuple[float, float, float]] = []
        total_violation = 0.0
        for wrist in ("left", "right"):
            low_unsafe = float(
                metrics.get(
                    f"val_worst_dataset_low_unsafe_frac_{wrist}",
                    metrics.get(f"val_low_unsafe_frac_{wrist}", float("nan")),
                )
            )
            high_gain = float(
                metrics.get(
                    f"val_min_dataset_gt_gain_high_w_{wrist}",
                    metrics.get(f"val_gt_gain_high_w_{wrist}", float("nan")),
                )
            )
            rank_satisfied = float(
                metrics.get(
                    f"val_min_dataset_rank_satisfied_high_frac_{wrist}",
                    metrics.get(
                        f"val_rank_satisfied_high_frac_{wrist}", float("nan")
                    ),
                )
            )
            if not all(
                math.isfinite(value)
                for value in (
                    low_unsafe,
                    high_gain,
                    rank_satisfied,
                    aggregate_gt_mse,
                )
            ):
                return (float("inf"),) * 5
            total_violation += max(
                0.0, low_unsafe - float(max_low_gate_unsafe_frac)
            )
            total_violation += max(0.0, float(min_high_gate_gain) - high_gain)
            total_violation += max(
                0.0,
                float(min_high_gate_rank_satisfied_frac) - rank_satisfied,
            )
            wrist_values.append((high_gain, rank_satisfied, low_unsafe))
        return (
            total_violation,
            -min(value[0] for value in wrist_values),
            -min(value[1] for value in wrist_values),
            max(value[2] for value in wrist_values),
            aggregate_gt_mse,
        )
    if loss_mode == LEARNED_RESIDUAL_GATED_LOSS_MODE:
        key_values = (
            float(metrics.get("val_gate_classification_accuracy", float("nan"))),
            float(metrics.get("val_gate_repair_accuracy", float("nan"))),
            float(metrics.get("val_gate_safe_accuracy", float("nan"))),
            float(metrics.get("val_execute_arm9_mse", float("nan"))),
            float(metrics.get("val_preserve_arm9_mse", float("nan"))),
            float(metrics.get("val_residual_tail_p95", float("nan"))),
        )
        if not all(math.isfinite(value) for value in key_values):
            return (float("inf"),) * 6
        (
            classification_accuracy,
            repair_accuracy,
            safe_accuracy,
            execute_mse,
            preserve_mse,
            tail_p95,
        ) = key_values
        return (
            0.0,
            -min(repair_accuracy, safe_accuracy),
            -classification_accuracy,
            execute_mse,
            preserve_mse,
            tail_p95,
        )
    if loss_mode not in SCALAR_GATED_LOSS_MODES:
        return (0.0, aggregate_mse)

    low_unsafe = float(metrics.get("val_low_gate_unsafe_frac", float("nan")))
    high_gain = float(metrics.get("val_high_gate_gain", float("nan")))
    high_rank = float(
        metrics.get("val_high_gate_rank_satisfied_frac", float("nan"))
    )
    high_repair = float(
        metrics.get("val_high_gate_repair_satisfied_frac", float("nan"))
    )
    high_harm = float(metrics.get("val_high_gate_harm_p95", float("nan")))
    low_regression = float(
        metrics.get("val_low_gate_regression_frac", float("nan"))
    )
    required_values = (
        low_unsafe,
        high_gain,
        high_repair,
        high_harm,
        low_regression,
        aggregate_mse,
    )
    if loss_mode == "gated":
        required_values = (*required_values, high_rank)
    if not all(math.isfinite(value) for value in required_values):
        return (float("inf"),) * 6
    violation = (
        max(0.0, low_unsafe - max_low_gate_unsafe_frac)
        / max(max_low_gate_unsafe_frac, 1e-8)
        + max(0.0, min_high_gate_gain - high_gain)
        + (
            max(0.0, min_high_gate_rank_satisfied_frac - high_rank)
            / max(min_high_gate_rank_satisfied_frac, 1e-8)
            if loss_mode == "gated"
            else 0.0
        )
        + max(0.0, min_high_gate_repair_satisfied_frac - high_repair)
        / max(min_high_gate_repair_satisfied_frac, 1e-8)
        + max(0.0, high_harm - max_high_gate_harm_p95)
        / max(max_high_gate_harm_p95, 1e-8)
        + max(0.0, low_regression - max_low_gate_regression_frac)
        / max(max_low_gate_regression_frac, 1e-8)
    )
    return (
        violation,
        -high_repair,
        high_harm,
        low_unsafe,
        -high_gain,
        aggregate_mse,
    )


def _validate_training_path_boundaries(
    *,
    cache_dir: pathlib.Path | None,
    cache_dirs: Sequence[pathlib.Path] | None,
    tactile_encoder_dir: pathlib.Path,
    output_dir: pathlib.Path,
    dataset_root: pathlib.Path | None,
    dataset_sources: Sequence[Mapping[str, Any]] | None,
    tactile_embedding_cache_root: pathlib.Path | None,
    resume: bool,
    resume_from: pathlib.Path | None,
) -> None:
    """Validate direct decoder read/write roots before importing heavy runtimes."""

    from train_pi05_frs.utils.path_safety import validate_fresh_output_root
    from train_pi05_frs.utils.path_safety import validate_implicit_resume_root
    from train_pi05_frs.utils.path_safety import validate_output_roots

    read_only_roots: dict[str, pathlib.Path] = {
        "tactile_encoder": tactile_encoder_dir,
    }
    if cache_dir is not None:
        read_only_roots["action_cache"] = cache_dir
    if cache_dirs is not None:
        read_only_roots.update(
            {f"action_cache[{index}]": path for index, path in enumerate(cache_dirs)}
        )
    if dataset_root is not None:
        read_only_roots["dataset"] = dataset_root
    if dataset_sources is not None:
        for index, source in enumerate(dataset_sources):
            root = source.get("root")
            if root is not None:
                read_only_roots[f"dataset[{index}]"] = pathlib.Path(str(root))
    if tactile_embedding_cache_root is not None:
        read_only_roots["tactile_embedding_cache"] = tactile_embedding_cache_root
    resolved_resume = _resolve_resume_dir(
        output_dir=output_dir, resume=resume, resume_from=resume_from
    )
    if resume_from is not None:
        read_only_roots["resume_checkpoint"] = resolved_resume
    elif resume:
        validate_implicit_resume_root(output_dir)
    validate_output_roots(
        {"frs_training.output": output_dir}, read_only_roots=read_only_roots
    )
    if resolved_resume is None:
        pipeline_log = (
            os.environ.get("FRS_PIPELINE_LOG")
            if os.environ.get("FRS_PIPELINE_STAGE") == "train-frs"
            else None
        )
        validate_fresh_output_root(
            output_dir,
            owned_pipeline_log=pipeline_log,
        )


def train_decoder(
    *,
    cache_dir: pathlib.Path | None,
    tactile_encoder_dir: pathlib.Path,
    output_dir: pathlib.Path,
    dataset_repo_id: str | None,
    dataset_root: pathlib.Path | None,
    tactile_window_divisor: int,
    history_stride: int,
    loss_mode: LossMode,
    composite_fm_target: str = "gated",
    composite_decode_target: str = "gated",
    loss_action_dim: int | None = None,
    supervision_mode: str | None = None,
    save_training_raw: bool = False,
    gate_tau: float,
    gate_temperature: float,
    gate_lambda: float,
    aux_decode_weight: float,
    aux_decode_steps: int,
    aux_decode_solver: str,
    low_gate_safety_weight: float,
    low_gate_safety_margin: float,
    low_gate_regression_margin: float = 0.005,
    oracle_safe_mse_threshold: float = 0.01,
    oracle_repair_mse_threshold: float = 0.03,
    gate_classification_weight: float = 1.0,
    residual_loss_weight: float = 1.0,
    execute_loss_weight: float = 4.0,
    preserve_loss_weight: float = 4.0,
    residual_bound: float = 0.25,
    rank_weight: float,
    rank_margin: float,
    repair_weight: float,
    repair_margin: float,
    low_gate_threshold: float,
    high_gate_threshold: float,
    state_conditioning: bool,
    state_dropout_rate: float,
    best_max_low_gate_unsafe_frac: float,
    best_min_high_gate_gain: float,
    best_min_high_gate_rank_satisfied_frac: float,
    best_min_high_gate_repair_satisfied_frac: float = 0.8,
    best_max_high_gate_harm_p95: float = 0.03,
    best_max_low_gate_regression_frac: float = 0.05,
    model_dim: int,
    depth: int,
    num_heads: int,
    mlp_ratio: int,
    learning_rate: float,
    weight_decay: float,
    grad_clip_norm: float | None,
    warmup_epochs: int,
    lr_reference_dim: int | None,
    min_learning_rate_ratio: float,
    cosine_decay: bool,
    batch_size: int,
    epochs: int,
    validation_steps: int,
    eval_every: int,
    seed: int,
    write_plots: bool,
    num_workers: int,
    prefetch_batches: int,
    load_threads: int,
    pipeline_prefetch: int,
    image_cache_size: int,
    encode_batch_size: int,
    resume: bool = False,
    resume_from: pathlib.Path | None = None,
    cache_dirs: Sequence[pathlib.Path] | None = None,
    dataset_sources: Sequence[Mapping[str, Any]] | None = None,
    tactile_embedding_cache_root: pathlib.Path | None = None,
    tactile_keys: Sequence[str] | None = None,
    tactile_embedding_dim: int = 512,
    tactile_image_size: int = 224,
    tactile_num_tokens: int = 4,
) -> None:
    _validate_training_path_boundaries(
        cache_dir=cache_dir,
        cache_dirs=cache_dirs,
        tactile_encoder_dir=tactile_encoder_dir,
        output_dir=output_dir,
        dataset_root=dataset_root,
        dataset_sources=dataset_sources,
        tactile_embedding_cache_root=tactile_embedding_cache_root,
        resume=resume,
        resume_from=resume_from,
    )

    import csv
    import json

    import jax
    import jax.numpy as jnp
    import numpy as np
    from flax import nnx

    from train_pi05_frs.utils.checkpoint import (
        CHECKPOINT_NAME,
        load_checkpoint,
        load_optimizer_state,
        resolve_checkpoint_snapshot,
        restore_optimizer_state,
        save_checkpoint,
    )
    from train_pi05_frs.utils.data import (
        CachedTactileEmbeddingBatches,
        TactileConditionedBatches,
        gate_weights_from_change,
        resolve_tactile_window,
    )
    from train_pi05_frs.utils.history_plot import plot_training_history
    from train_pi05_frs.utils.bimanual_visualize import plot_bimanual_diagnostics
    from train_pi05_frs.utils.single_hand_visualize import plot_single_hand_diagnostics
    from train_pi05_frs.utils.single_hand_dimension_reports import plot_single_hand_dimension_reports, write_dimension_history
    from train_pi05_frs.utils.bimanual_metrics import (
        flatten_bimanual_quadrant_metrics,
    )
    from train_pi05_frs.utils.metrics import (
        bimanual_source_decode_metrics,
        evaluate_split,
    )
    from train_pi05_frs.utils.model import (
        DEFAULT_GRU_HIDDEN_DIM,
        DecoderConfig,
        TactileConditionedFlowDecoder,
        make_optimizer,
        resolve_peak_learning_rate,
        train_step,
    )
    from train_pi05_frs.utils.window_io import TACTILE_KEYS
    from train_pi05_frs.pi05_cache.cache import CachedPairs, MultiCachedPairs

    history_fields = [
        "epoch",
        "train_loss_total",
        "train_loss_gt_fm",
        "train_loss_vla_fm",
        "train_loss_low_safety",
        "train_loss_decode",
        "train_loss_rank",
        "train_loss_repair",
        "train_flow_loss",
        "val_flow_loss",
        "val_mse",
        "val_rmse",
        "val_mae",
        "val_flow_loss_gt",
        "val_mse_gt",
        "val_rmse_gt",
        "val_mae_gt",
        "val_flow_loss_pred",
        "val_mse_pred",
        "val_rmse_pred",
        "val_mae_pred",
        "eval_target",
        "val_mse_gt_high_w",
        "val_mse_gt_low_w",
        "val_mse_pred_high_w",
        "val_mse_pred_low_w",
        "val_n_high_w",
        "val_n_low_w",
        "val_low_gate_unsafe_frac",
        "val_low_gate_regression_frac",
        "val_high_gate_gain",
        "val_high_gate_harm_p95",
        "val_high_gate_rank_satisfied_frac",
        "val_high_gate_repair_satisfied_frac",
    ]
    bimanual_validation_metric_names = (
        "mse_gt_high_w",
        "mse_vla_high_w",
        "mse_vla_gt_high_w",
        "gt_gain_high_w",
        "rank_penalty_high_w",
        "rank_satisfied_high_frac",
        "repair_penalty_high_w",
        "repair_satisfied_high_frac",
        "low_nearest_endpoint_mse",
        "low_safety_penalty",
        "low_safe_frac",
        "low_unsafe_frac",
        "n_high_w",
        "n_low_w",
        "n_mid_w",
    )
    bimanual_distribution_metric_names = (
        "gate_w",
        "gate_w_p10",
        "gate_w_p25",
        "gate_w_p50",
        "gate_w_p75",
        "gate_w_p90",
        "tactile_change",
        "tactile_change_p10",
        "tactile_change_p25",
        "tactile_change_p50",
        "tactile_change_p75",
        "tactile_change_p90",
    )
    bimanual_source_metric_names = (
        *bimanual_validation_metric_names,
        "rank_gap_high_w",
    )
    bimanual_rollup_metric_names = (
        "worst_dataset_low_safety_penalty",
        "worst_dataset_low_unsafe_frac",
        "min_dataset_gt_gain_high_w",
        "worst_dataset_rank_violation_high_w",
        "worst_dataset_rank_gap_high_w",
        "min_dataset_rank_satisfied_high_frac",
        "worst_dataset_repair_penalty_high_w",
        "min_dataset_repair_satisfied_high_frac",
    )
    if loss_mode in (
        COMPOSITE_GATED_LOSS_MODE,
        LEARNED_RESIDUAL_GATED_LOSS_MODE,
        BIMANUAL_LOSS_MODE,
    ):
        history_fields.insert(4, "train_loss_composite_fm")
        history_fields.extend(
            ("val_composite_fm", "val_mse_vla_gt", "val_gt_gain", "val_relative_gt_error")
        )
    if loss_mode in (
        COMPOSITE_GATED_LOSS_MODE,
        LEARNED_RESIDUAL_GATED_LOSS_MODE,
    ):
        history_fields.extend(
            (
                "val_gate_w_mean",
                "val_gate_w_p10",
                "val_gate_w_p50",
                "val_gate_w_p90",
                "val_tactile_change_mean",
                "val_tactile_change_p10",
                "val_tactile_change_p50",
                "val_tactile_change_p90",
                "val_gate_n_low",
                "val_gate_n_mid",
                "val_gate_n_high",
                "val_low_safe_frac",
                "checkpoint_selection_feasible",
            )
        )
    if loss_mode == LEARNED_RESIDUAL_GATED_LOSS_MODE:
        history_fields.extend(
            (
                "train_loss_gate_classification",
                "train_loss_residual",
                "train_loss_execute",
                "train_loss_preserve",
                "val_gate_classification_accuracy",
                "val_gate_safe_accuracy",
                "val_gate_repair_accuracy",
                "val_execute_arm9_mse",
                "val_preserve_arm9_mse",
                "val_residual_tail_p95",
                "val_residual_tail_max",
            )
        )
    if loss_mode == BIMANUAL_LOSS_MODE:
        gate_history_at = history_fields.index("train_flow_loss")
        history_fields[gate_history_at:gate_history_at] = [
            "train_gate_w_left",
            "train_gate_w_right",
        ]
        for wrist in ("left", "right"):
            history_fields.extend(
                f"val_{metric_name}_{wrist}"
                for metric_name in bimanual_validation_metric_names
            )
            history_fields.extend(
                f"val_{metric_name}_{wrist}"
                for metric_name in bimanual_distribution_metric_names
            )
            history_fields.extend(
                f"val_{metric_name}_{wrist}"
                for metric_name in bimanual_rollup_metric_names
            )
        validation_source_count = len(dataset_sources or ()) if cache_dirs is not None else 1
        for source_index in range(validation_source_count):
            for wrist in ("left", "right"):
                history_fields.extend(
                    f"val_source_{source_index}_{metric_name}_{wrist}"
                    for metric_name in bimanual_source_metric_names
                )
        history_fields.append("checkpoint_selection_feasible")
        history_fields.extend(
            f"val_quadrant_{quadrant}_n"
            for quadrant in ("low_low", "high_low", "low_high", "high_high")
        )
        history_fields.extend(
            f"val_quadrant_{quadrant}_{metric_name}_{wrist}"
            for quadrant in ("low_low", "high_low", "low_high", "high_high")
            for wrist in ("left", "right")
            for metric_name in (
                "mse_gt",
                "mse_vla",
                "mse_vla_gt",
                "gt_gain",
                "relative_gt_error",
                "vla_preserve_ratio",
                "rank_satisfied_frac",
            )
        )

    def _blank_history_row(epoch: int, **filled: float | int | str) -> dict[str, float | int | str]:
        row: dict[str, float | int | str] = dict.fromkeys(history_fields, "")
        row["epoch"] = epoch
        row.update(filled)
        return row

    if epochs <= 0 or batch_size <= 0:
        raise ValueError("epochs and batch_size must be positive.")
    if warmup_epochs < 0:
        raise ValueError("warmup_epochs must be non-negative.")
    if not 0.0 <= min_learning_rate_ratio <= 1.0:
        raise ValueError("min_learning_rate_ratio must be in [0, 1].")
    if loss_mode not in ("gt", "predicted", *ALL_GATED_LOSS_MODES):
        raise ValueError(
            "loss_mode must be 'gt', 'predicted', 'gated', "
            f"'{COMPOSITE_GATED_LOSS_MODE}', "
            f"'{LEARNED_RESIDUAL_GATED_LOSS_MODE}', or '{BIMANUAL_LOSS_MODE}', "
            f"got {loss_mode!r}."
        )
    validate_uniform_objective(
        loss_action_dim, supervision_mode, low_gate_safety_weight=low_gate_safety_weight,
        rank_weight=rank_weight, repair_weight=repair_weight,
    )
    if loss_action_dim is not None:
        if loss_mode != COMPOSITE_GATED_LOSS_MODE:
            raise ValueError("uniform supervision requires composite_gated")
        composite_gated_objective_metadata(
            fm_target=composite_fm_target, decode_target=composite_decode_target,
            loss_action_dim=loss_action_dim, supervision_mode=supervision_mode,
        )
    if composite_fm_target not in ("gated", "gt"):
        raise ValueError(f"unsupported composite FM target: {composite_fm_target!r}")
    if composite_fm_target != "gated" and loss_mode != COMPOSITE_GATED_LOSS_MODE:
        raise ValueError("composite_fm_target=gt requires composite_gated")
    if composite_decode_target not in ("gated", "gt"):
        raise ValueError(f"unsupported composite decode target: {composite_decode_target!r}")
    if composite_decode_target == "gt" and composite_fm_target != "gt":
        raise ValueError("composite_decode_target=gt requires composite_fm_target=gt")
    eval_target = "predicted" if loss_mode == "predicted" else "gt"
    if not 0.0 <= gate_tau <= 1.0:
        raise ValueError(f"gate_tau must be in [0, 1], got {gate_tau}.")
    if gate_temperature <= 0:
        raise ValueError(f"gate_temperature must be positive, got {gate_temperature}.")
    if gate_lambda < 0:
        raise ValueError(f"gate_lambda must be non-negative, got {gate_lambda}.")
    if tactile_num_tokens <= 0:
        raise ValueError(
            f"tactile_num_tokens must be positive, got {tactile_num_tokens}."
        )
    if eval_every <= 0:
        raise ValueError(f"eval_every must be positive, got {eval_every}.")
    if aux_decode_solver not in ("euler", "fireflow"):
        raise ValueError(f"aux_decode_solver must be 'euler' or 'fireflow', got {aux_decode_solver!r}.")
    if not 0.0 <= state_dropout_rate < 1.0:
        raise ValueError(f"state_dropout_rate must be in [0, 1), got {state_dropout_rate}.")
    if not 0.0 <= low_gate_threshold < high_gate_threshold <= 1.0:
        raise ValueError("Gate thresholds must satisfy 0 <= low < high <= 1.")
    if not 0.0 <= best_max_low_gate_unsafe_frac <= 1.0:
        raise ValueError("best_max_low_gate_unsafe_frac must be in [0, 1].")
    if not 0.0 <= best_min_high_gate_rank_satisfied_frac <= 1.0:
        raise ValueError("best_min_high_gate_rank_satisfied_frac must be in [0, 1].")
    if not 0.0 <= best_min_high_gate_repair_satisfied_frac <= 1.0:
        raise ValueError(
            "best_min_high_gate_repair_satisfied_frac must be in [0, 1]."
        )
    if best_max_high_gate_harm_p95 < 0.0:
        raise ValueError("best_max_high_gate_harm_p95 must be non-negative.")
    if not 0.0 <= best_max_low_gate_regression_frac <= 1.0:
        raise ValueError("best_max_low_gate_regression_frac must be in [0, 1].")
    if not 0.0 <= oracle_safe_mse_threshold < oracle_repair_mse_threshold:
        raise ValueError(
            "oracle thresholds must satisfy 0 <= safe < repair."
        )
    for name, value in (
        ("gate_classification_weight", gate_classification_weight),
        ("residual_loss_weight", residual_loss_weight),
        ("execute_loss_weight", execute_loss_weight),
        ("preserve_loss_weight", preserve_loss_weight),
    ):
        if value < 0.0:
            raise ValueError(f"{name} must be non-negative, got {value}.")
    if residual_bound <= 0.0:
        raise ValueError("residual_bound must be positive.")

    resume_dir = _resolve_resume_dir(output_dir=output_dir, resume=resume, resume_from=resume_from)
    start_epoch = 1
    resume_metadata: dict | None = None
    resumed_opt_state = None
    resumed_opt_step: int | None = None
    if resume_dir is not None:
        resume_dir = resolve_checkpoint_snapshot(resume_dir)
        if not (resume_dir / CHECKPOINT_NAME).exists():
            raise FileNotFoundError(f"Resume checkpoint not found: {resume_dir}")

    print(f"jax_devices={jax.devices()}", flush=True)
    if not any(d.platform == "gpu" for d in jax.devices()):
        print(
            "WARNING: no JAX GPU device visible; ResNet encode + training will run on CPU "
            "(very slow). Check nvidia-smi / CUDA_VISIBLE_DEVICES.",
            flush=True,
        )

    use_cached_embeddings = cache_dirs is not None
    if use_cached_embeddings:
        if not cache_dirs:
            raise ValueError("cache_dirs must be non-empty when provided")
        if dataset_sources is None or len(dataset_sources) != len(cache_dirs):
            raise ValueError("dataset_sources must have one entry per cache_dirs entry")
        if tactile_embedding_cache_root is None:
            raise ValueError("tactile_embedding_cache_root is required for multi-source FRS")
        if not tactile_keys:
            raise ValueError("tactile_keys is required for multi-source FRS")
        if len(tactile_keys) != tactile_num_tokens:
            raise ValueError(
                "tactile_num_tokens must equal the number of tactile_keys: "
                f"{tactile_num_tokens} != {len(tactile_keys)}."
            )
        source_names = [str(source["repo_id"]) for source in dataset_sources]
        pairs = MultiCachedPairs(cache_dirs, source_names=source_names)
    else:
        if cache_dir is None:
            raise ValueError("cache_dir is required when cache_dirs is not provided")
        if tactile_num_tokens != len(TACTILE_KEYS):
            raise ValueError(
                "legacy image-loading training uses the fixed tactile key set and "
                f"requires tactile_num_tokens={len(TACTILE_KEYS)}."
            )
        pairs = CachedPairs(cache_dir)
    _validate_bimanual_training_contract(
        loss_mode=loss_mode,
        action_dim=int(pairs.manifest["action_dim"]),
        tactile_keys=tactile_keys if use_cached_embeddings else TACTILE_KEYS,
    )
    if resume_dir is not None:
        model, resume_metadata = load_checkpoint(resume_dir)
        _validate_resume_cache_provenance(resume_metadata, pairs.manifest)
        _validate_resume_loss_objective(
            resume_metadata,
            loss_mode=loss_mode,
            action_dim=int(pairs.manifest["action_dim"]),
            composite_fm_target=composite_fm_target,
            composite_decode_target=composite_decode_target,
            loss_action_dim=loss_action_dim, supervision_mode=supervision_mode,
            aux_decode_weight=aux_decode_weight,
            oracle_safe_mse_threshold=oracle_safe_mse_threshold,
            oracle_repair_mse_threshold=oracle_repair_mse_threshold,
            residual_bound=residual_bound,
        )
        start_epoch = int(resume_metadata["epoch"]) + 1
    action_horizon = int(pairs.manifest["action_horizon"])
    tactile_window = resolve_tactile_window(
        action_horizon=action_horizon,
        window_divisor=tactile_window_divisor,
    )
    if use_cached_embeddings:
        assert dataset_sources is not None
        assert tactile_embedding_cache_root is not None
        assert tactile_keys is not None
        conditioner = CachedTactileEmbeddingBatches(
            pairs,
            sources=dataset_sources,
            tactile_cache_root=tactile_embedding_cache_root,
            tactile_encoder_dir=tactile_encoder_dir,
            tactile_keys=tactile_keys,
            tactile_window=tactile_window,
            history_stride=history_stride,
            embedding_dim=tactile_embedding_dim,
            image_size=tactile_image_size,
            build_episode_baselines=(loss_mode in ALL_GATED_LOSS_MODES),
        )
    else:
        conditioner = TactileConditionedBatches(
            pairs,
            tactile_encoder_dir=tactile_encoder_dir,
            tactile_window=tactile_window,
            dataset_repo_id=dataset_repo_id,
            dataset_root=dataset_root,
            history_stride=history_stride,
            build_episode_baselines=(loss_mode in ALL_GATED_LOSS_MODES),
            num_workers=num_workers,
            prefetch_batches=prefetch_batches,
            load_threads=load_threads,
            pipeline_prefetch=pipeline_prefetch,
            image_cache_size=image_cache_size,
            encode_batch_size=encode_batch_size,
        )
    decoder_config = DecoderConfig(
        action_dim=int(pairs.manifest["action_dim"]),
        action_horizon=action_horizon,
        tactile_window=tactile_window,
        gru_hidden_dim=DEFAULT_GRU_HIDDEN_DIM,
        resnet_embedding_dim=conditioner.resnet_embedding_dim,
        model_dim=model_dim,
        depth=depth,
        num_heads=num_heads,
        mlp_ratio=mlp_ratio,
        state_conditioning=state_conditioning,
        state_dim=int(pairs.manifest["state_dim"]) if state_conditioning else 0,
        num_tactile_tokens=tactile_num_tokens,
        output_mode=(
            "learned_residual_gate"
            if loss_mode == LEARNED_RESIDUAL_GATED_LOSS_MODE
            else "flow"
        ),
        residual_bound=(
            residual_bound
            if loss_mode == LEARNED_RESIDUAL_GATED_LOSS_MODE
            else 0.5
        ),
    )
    if resume_metadata is None:
        model = TactileConditionedFlowDecoder(decoder_config, rngs=nnx.Rngs(seed))
    else:
        ckpt_config = DecoderConfig(**resume_metadata["decoder_config"])
        if dataclasses_asdict_mismatch := _config_diff(ckpt_config, decoder_config):
            raise ValueError(
                "Resume checkpoint decoder config does not match the requested model: "
                f"{dataclasses_asdict_mismatch}. Start a new output directory for the "
                "state-conditioned decoder."
            )
        # ``model`` already loaded above.
        if start_epoch > epochs:
            conditioner.close()
            print(
                f"already finished: last epoch {resume_metadata['epoch']} >= --epochs {epochs}",
                flush=True,
            )
            return
        assert resume_dir is not None
        resumed_opt_state, resumed_opt_step = load_optimizer_state(resume_dir)
        print(
            f"resuming from {resume_dir} epoch={resume_metadata['epoch']} "
            f"next_epoch={start_epoch} has_opt_state={resumed_opt_state is not None}",
            flush=True,
        )
    train_samples = len(pairs.indices("train"))
    steps_per_epoch = max(1, (train_samples + batch_size - 1) // batch_size)
    warmup_steps = min(warmup_epochs, epochs) * steps_per_epoch
    total_steps = epochs * steps_per_epoch
    peak_learning_rate = resolve_peak_learning_rate(
        learning_rate,
        model_dim=int(model.config.model_dim),
        lr_reference_dim=lr_reference_dim,
    )
    optimizer = make_optimizer(
        model,
        learning_rate=peak_learning_rate,
        weight_decay=weight_decay,
        grad_clip_norm=grad_clip_norm,
        warmup_steps=warmup_steps,
        total_steps=total_steps,
        min_learning_rate_ratio=min_learning_rate_ratio,
        cosine_decay=cosine_decay,
    )
    if resumed_opt_state is not None:
        restore_optimizer_state(optimizer, opt_state=resumed_opt_state, step=resumed_opt_step)
    elif resume_dir is not None:
        print(
            "warning: optimizer state missing in checkpoint; reinitialized Adam state.",
            flush=True,
        )
    if lr_reference_dim is not None:
        print(
            f"learning_rate={learning_rate:g} scaled by sqrt({lr_reference_dim}/{model.config.model_dim}) "
            f"-> peak={peak_learning_rate:g}"
        )
    else:
        print(f"learning_rate peak={peak_learning_rate:g}")
    print(
        f"tactile_window={tactile_window} "
        f"(action_horizon={action_horizon} / divisor={tactile_window_divisor}) "
        f"gru_hidden_dim={DEFAULT_GRU_HIDDEN_DIM} resnet_dim={conditioner.resnet_embedding_dim} "
        f"state_conditioning={state_conditioning} state_dim={decoder_config.state_dim} "
        f"state_dropout={state_dropout_rate:g} (frozen ResNet + trainable shared GRU)"
    )
    if use_cached_embeddings:
        print(
            f"dataloader=precomputed_tactile_embeddings sources={len(dataset_sources or ())} "
            f"cache_root={tactile_embedding_cache_root} "
            f"eval_every={eval_every} start_epoch={start_epoch} epochs={epochs}"
        )
    else:
        print(
            f"dataloader=num_workers={num_workers} prefetch_batches={prefetch_batches} "
            f"load_threads={load_threads} pipeline_prefetch={pipeline_prefetch} "
            f"image_cache_size={image_cache_size} encode_batch_size={encode_batch_size} "
            f"eval_every={eval_every} start_epoch={start_epoch} epochs={epochs}"
        )
    if aux_decode_weight < 0:
        raise ValueError(f"aux_decode_weight must be >= 0, got {aux_decode_weight}.")
    for name, value in (
        ("low_gate_safety_weight", low_gate_safety_weight),
        ("rank_weight", rank_weight),
        ("repair_weight", repair_weight),
    ):
        if value < 0:
            raise ValueError(f"{name} must be non-negative, got {value}.")
    for name, value in (
        ("low_gate_safety_margin", low_gate_safety_margin),
        ("low_gate_regression_margin", low_gate_regression_margin),
        ("rank_margin", rank_margin),
        ("repair_margin", repair_margin),
    ):
        if value < 0:
            raise ValueError(f"{name} must be non-negative, got {value}.")
    if aux_decode_steps <= 0:
        raise ValueError(f"aux_decode_steps must be positive, got {aux_decode_steps}.")
    if loss_mode == "gt":
        print(
            "loss_mode=gt L=FM(gt)+aux*MSE(decode,gt) "
            f"(aux={aux_decode_weight:g}, decode_steps={aux_decode_steps}; "
            "primary eval vs gt; also log vs predicted)"
        )
    elif loss_mode == "predicted":
        print(
            "loss_mode=predicted (train/eval primary target=predicted_actions; also log vs gt; "
            "no aux decode MSE)"
        )
    elif loss_mode == "gated":
        print(
            "loss_mode=gated gated-v7 six-term objective "
            f"tau={gate_tau:g} T={gate_temperature:g} lambda={gate_lambda:g} "
            f"aux={aux_decode_weight:g} decode_steps={aux_decode_steps} "
            f"decode_solver={aux_decode_solver} low_safety={low_gate_safety_weight:g} "
            f"rank={rank_weight:g} repair={repair_weight:g} "
            f"gate_regions=[{low_gate_threshold:g},{high_gate_threshold:g}] "
            f"(primary eval=gt; also log vs predicted)"
        )
    elif loss_mode == COMPOSITE_GATED_LOSS_MODE:
        print(
            "loss_mode=composite_gated " +
            (f"uniform_dimensions={loss_action_dim} supervision={supervision_mode} "
             if loss_action_dim is not None else
             f"fm_target={composite_fm_target} decode_target={composite_decode_target} ") +
            f"tau={gate_tau:g} T={gate_temperature:g} "
            f"aux={aux_decode_weight:g} decode_steps={aux_decode_steps} "
            f"decode_solver={aux_decode_solver} low_safety={low_gate_safety_weight:g} "
            f"rank={rank_weight:g} repair={repair_weight:g} "
            f"gate_regions=[{low_gate_threshold:g},{high_gate_threshold:g}] "
            "(primary eval=gt)"
        )
    elif loss_mode == LEARNED_RESIDUAL_GATED_LOSS_MODE:
        print(
            "loss_mode=learned_residual_gated learned execute gate + bounded arm9 "
            "residual; dim9 gripper preserved from VLA "
            f"oracle=[safe<={oracle_safe_mse_threshold:g},"
            f"repair>={oracle_repair_mse_threshold:g}] "
            f"residual_bound={residual_bound:g}"
        )
    else:
        print(
            "loss_mode=bimanual_gated objective-v2 masked composite FM "
            f"tau={gate_tau:g} T={gate_temperature:g} "
            f"aux={aux_decode_weight:g} decode_steps={aux_decode_steps} "
            f"decode_solver={aux_decode_solver} low_safety={low_gate_safety_weight:g} "
            f"rank={rank_weight:g} repair={repair_weight:g} "
            f"gate_regions=[{low_gate_threshold:g},{high_gate_threshold:g}] "
            "(primary eval=gt; also log vs predicted)"
        )
    if cosine_decay:
        print(
            f"lr_schedule=warmup({warmup_steps} steps)+cosine "
            f"min_ratio={min_learning_rate_ratio:g} total_steps={total_steps}"
        )
    elif warmup_steps > 0:
        print(f"lr_schedule=warmup({warmup_steps} steps)+constant total_steps={total_steps}")

    output_dir.mkdir(parents=True, exist_ok=True)
    history_path = output_dir / "history.csv"
    metric_scope = "arm9" if loss_action_dim == 9 else "all10"
    plot_path = (output_dir / f"metrics_{metric_scope}" if loss_mode == COMPOSITE_GATED_LOSS_MODE else output_dir) / "training_curves.png"
    def _best_key(metrics: Mapping[str, Any]) -> tuple[float, ...]:
        return checkpoint_selection_key(
            metrics,
            loss_mode=loss_mode,
            max_low_gate_unsafe_frac=best_max_low_gate_unsafe_frac,
            min_high_gate_gain=best_min_high_gate_gain,
            min_high_gate_rank_satisfied_frac=(
                best_min_high_gate_rank_satisfied_frac
            ),
            min_high_gate_repair_satisfied_frac=(
                best_min_high_gate_repair_satisfied_frac
            ),
            max_high_gate_harm_p95=best_max_high_gate_harm_p95,
            max_low_gate_regression_frac=best_max_low_gate_regression_frac,
        )

    if loss_mode == BIMANUAL_LOSS_MODE:
        best_key = (float("inf"),) * 5
    elif loss_mode in (
        *SCALAR_GATED_LOSS_MODES,
        LEARNED_RESIDUAL_GATED_LOSS_MODE,
    ):
        best_key = (float("inf"),) * 6
    else:
        best_key = (float("inf"), float("inf"))
    best_path = output_dir / "best" / CHECKPOINT_NAME
    if best_path.exists():
        with best_path.open(encoding="utf-8") as file:
            best_meta = json.load(file)
        best_key = _best_key(best_meta.get("metrics", {}))
    base_key = jax.random.key(seed)
    history_exists = history_path.exists() and history_path.stat().st_size > 0
    history_mode = "a" if resume_dir is not None and history_exists else "w"
    if history_mode == "a":
        _validate_history_csv_header(history_path, history_fields)

    def _refresh_training_plot(*, announce: bool = False) -> None:
        if not write_plots:
            return
        try:
            plot_history_path = history_path
            plot_kwargs = {}
            if loss_mode == COMPOSITE_GATED_LOSS_MODE:
                plot_history_path = plot_path.with_name("history.csv")
                write_dimension_history(history_path, plot_history_path, None, loss_action_dim or 10)
                from train_pi05_frs.utils.ablation_analysis import metric_scope_label
                plot_kwargs = {"metric_label": metric_scope_label(loss_action_dim or 10)}
            written = plot_training_history(plot_history_path, output_path=plot_path, **plot_kwargs)
        except Exception as exc:
            print(f"warning: could not refresh training plot: {exc}", flush=True)
            return
        if announce:
            print(f"plot={written}", flush=True)

    try:
        with history_path.open(history_mode, newline="", encoding="utf-8") as history_file:
            writer = csv.DictWriter(history_file, fieldnames=history_fields)
            if history_mode == "w":
                writer.writeheader()

            for epoch in range(start_epoch, epochs + 1):
                losses: list[float] = []
                weights: list[int] = []
                component_names = (
                    (
                        "gate_classification",
                        "residual",
                        "execute",
                        "preserve",
                    )
                    if loss_mode == LEARNED_RESIDUAL_GATED_LOSS_MODE
                    else
                    (
                        "gt_fm",
                        "vla_fm",
                        "composite_fm",
                        "low_safety",
                        "decode",
                        "rank",
                        "repair",
                    )
                    if loss_mode in (COMPOSITE_GATED_LOSS_MODE, BIMANUAL_LOSS_MODE)
                    else (
                        "gt_fm",
                        "vla_fm",
                        "low_safety",
                        "decode",
                        "rank",
                        "repair",
                    )
                )
                component_values: dict[str, list[float]] = {
                    name: [] for name in component_names
                }
                gate_w_left_values: list[float] = []
                gate_w_right_values: list[float] = []
                for batch_number, (
                    indices,
                    x_base_np,
                    predicted_np,
                    gt_action_np,
                    state_np,
                    tactile_seq,
                ) in enumerate(
                    conditioner.batches(
                        "train", batch_size=batch_size, shuffle=True, seed=seed + epoch
                    )
                ):
                    step_key = jax.random.fold_in(base_key, epoch * 1_000_000 + batch_number)
                    batch_n = len(x_base_np)
                    if loss_mode == BIMANUAL_LOSS_MODE:
                        gate_token_fn = getattr(conditioner, "gate_current_tokens", None)
                        current_tokens = (
                            gate_token_fn(indices, tactile_seq)
                            if gate_token_fn is not None
                            else np.asarray(
                                tactile_seq[:, -1, :, :], dtype=np.float32
                            )
                        )
                        change = conditioner.tactile_change_per_wrist_for_cache_indices(
                            indices, current_tokens
                        )
                        gate_w = gate_weights_from_change(
                            change, tau=gate_tau, temperature=gate_temperature
                        )
                        batch_gate_w_left = float(np.mean(gate_w[:, 0]))
                        batch_gate_w_right = float(np.mean(gate_w[:, 1]))
                        batch_gate_w = 0.5 * (
                            batch_gate_w_left + batch_gate_w_right
                        )
                    elif loss_mode in SCALAR_GATED_LOSS_MODES:
                        current_tokens = np.asarray(tactile_seq[:, -1, :, :], dtype=np.float32)
                        gate_w = conditioner.gate_weights_for_cache_indices(
                            indices,
                            current_tokens,
                            tau=gate_tau,
                            temperature=gate_temperature,
                        )
                        batch_gate_w = float(np.mean(gate_w))
                        batch_gate_w_left = 0.0
                        batch_gate_w_right = 0.0
                    elif loss_mode == LEARNED_RESIDUAL_GATED_LOSS_MODE:
                        baseline_tokens = (
                            conditioner.baseline_tokens_for_cache_indices(indices)
                        )
                        gate_w = np.zeros((batch_n,), dtype=np.float32)
                        batch_gate_w = 0.0
                        batch_gate_w_left = 0.0
                        batch_gate_w_right = 0.0
                    else:
                        baseline_tokens = None
                        gate_w = np.ones((batch_n,), dtype=np.float32)
                        batch_gate_w = 1.0
                        batch_gate_w_left = 0.0
                        batch_gate_w_right = 0.0
                    if isinstance(pairs, MultiCachedPairs):
                        batch_source_indices, _ = pairs.source_and_local_indices(
                            indices
                        )
                    else:
                        batch_source_indices = np.zeros((batch_n,), dtype=np.int32)
                    v3_train_kwargs: dict[str, Any] = {}
                    if loss_mode == LEARNED_RESIDUAL_GATED_LOSS_MODE:
                        v3_train_kwargs = {
                            "baseline_tokens": jnp.asarray(baseline_tokens),
                            "oracle_safe_mse_threshold": oracle_safe_mse_threshold,
                            "oracle_repair_mse_threshold": oracle_repair_mse_threshold,
                            "gate_classification_weight": gate_classification_weight,
                            "residual_loss_weight": residual_loss_weight,
                            "execute_loss_weight": execute_loss_weight,
                            "preserve_loss_weight": preserve_loss_weight,
                            "residual_bound": residual_bound,
                        }
                    loss, batch_components = train_step(
                        model,
                        optimizer,
                        jnp.asarray(x_base_np),
                        jnp.asarray(gt_action_np),
                        jnp.asarray(predicted_np),
                        tactile_seq,
                        jnp.asarray(gate_w),
                        step_key,
                        source_indices=jnp.asarray(batch_source_indices),
                        state=jnp.asarray(state_np),
                        state_dropout_rate=state_dropout_rate,
                        loss_mode=loss_mode,
                        composite_fm_target=composite_fm_target,
                        composite_decode_target=composite_decode_target,
                        loss_action_dim=loss_action_dim, supervision_mode=supervision_mode,
                        gate_lambda=gate_lambda,
                        aux_decode_weight=aux_decode_weight,
                        aux_decode_steps=aux_decode_steps,
                        aux_decode_solver=aux_decode_solver,
                        low_gate_safety_weight=low_gate_safety_weight,
                        low_gate_safety_margin=low_gate_safety_margin,
                        rank_weight=rank_weight,
                        rank_margin=rank_margin,
                        repair_weight=repair_weight,
                        repair_margin=repair_margin,
                        low_gate_threshold=low_gate_threshold,
                        high_gate_threshold=high_gate_threshold,
                        **v3_train_kwargs,
                    )
                    losses.append(float(jax.device_get(loss)))
                    if save_training_raw:
                        with (output_dir / "training_batches.jsonl").open(
                            "a", encoding="utf-8"
                        ) as raw_file:
                            raw_file.write(json.dumps({
                                "epoch": epoch,
                                "batch": len(losses) - 1,
                                "cache_indices": np.asarray(indices).tolist(),
                                "source_indices": np.asarray(batch_source_indices).tolist(),
                                "step_key": np.asarray(jax.random.key_data(step_key)).tolist(),
                                "gate_weights": np.asarray(gate_w).tolist(),
                                "loss_total": losses[-1],
                                "weighted_components": {
                                    name: float(jax.device_get(value))
                                    for name, value in batch_components.items()
                                },
                            }, allow_nan=False) + "\n")
                    for name, value in batch_components.items():
                        component_values[name].append(float(jax.device_get(value)))
                    weights.append(batch_n)
                    gate_w_left_values.append(batch_gate_w_left)
                    gate_w_right_values.append(batch_gate_w_right)
                    if batch_number == 0 or (batch_number + 1) % 20 == 0:
                        if loss_mode in SCALAR_GATED_LOSS_MODES:
                            extra = f" gate_w={batch_gate_w:.4f}"
                        elif loss_mode == BIMANUAL_LOSS_MODE:
                            extra = (
                                f" gate_w_left={batch_gate_w_left:.4f}"
                                f" gate_w_right={batch_gate_w_right:.4f}"
                            )
                        elif loss_mode == LEARNED_RESIDUAL_GATED_LOSS_MODE:
                            extra = " learned_gate=online"
                        else:
                            extra = ""
                        print(
                            f"epoch={epoch}/{epochs} batch={batch_number + 1}/{steps_per_epoch} "
                            f"loss={losses[-1]:.6f}{extra}",
                            flush=True,
                        )
                train_loss = float(np.average(losses, weights=weights))
                train_components = {
                    name: float(np.average(values, weights=weights))
                    for name, values in component_values.items()
                }
                train_gate_metrics: dict[str, float] = {}
                if loss_mode == BIMANUAL_LOSS_MODE:
                    train_gate_metrics = {
                        "train_gate_w_left": float(
                            np.average(gate_w_left_values, weights=weights)
                        ),
                        "train_gate_w_right": float(
                            np.average(gate_w_right_values, weights=weights)
                        ),
                    }
                run_eval = (epoch % eval_every == 0) or (epoch == epochs)
                checkpoint_extra = {
                    "cache_records_sha256": pairs.manifest["records_sha256"],
                    "cache_configuration": pairs.manifest["configuration"],
                    "tactile_encoder_dir": str(tactile_encoder_dir.resolve()),
                    "tactile_window_divisor": tactile_window_divisor,
                    "tactile_window": tactile_window,
                    "gru_hidden_dim": DEFAULT_GRU_HIDDEN_DIM,
                    "history_stride": history_stride,
                    "loss_mode": loss_mode,
                    "eval_target": eval_target,
                    "gate_tau": gate_tau,
                    "gate_temperature": gate_temperature,
                    "gate_lambda": gate_lambda,
                    "aux_decode_weight": aux_decode_weight,
                    "aux_decode_steps": aux_decode_steps,
                    "aux_decode_solver": aux_decode_solver,
                    "low_gate_safety_weight": low_gate_safety_weight,
                    "low_gate_safety_margin": low_gate_safety_margin,
                    "low_gate_regression_margin": low_gate_regression_margin,
                    "oracle_safe_mse_threshold": oracle_safe_mse_threshold,
                    "oracle_repair_mse_threshold": oracle_repair_mse_threshold,
                    "gate_classification_weight": gate_classification_weight,
                    "residual_loss_weight": residual_loss_weight,
                    "execute_loss_weight": execute_loss_weight,
                    "preserve_loss_weight": preserve_loss_weight,
                    "residual_bound": residual_bound,
                    "rank_weight": rank_weight,
                    "rank_margin": rank_margin,
                    "repair_weight": repair_weight,
                    "repair_margin": repair_margin,
                    "low_gate_threshold": low_gate_threshold,
                    "high_gate_threshold": high_gate_threshold,
                    "state_conditioning": state_conditioning,
                    "state_dropout_rate": state_dropout_rate,
                    "best_max_low_gate_unsafe_frac": best_max_low_gate_unsafe_frac,
                    "best_min_high_gate_gain": best_min_high_gate_gain,
                    "best_min_high_gate_rank_satisfied_frac": (
                        best_min_high_gate_rank_satisfied_frac
                    ),
                    "best_min_high_gate_repair_satisfied_frac": (
                        best_min_high_gate_repair_satisfied_frac
                    ),
                    "best_max_high_gate_harm_p95": best_max_high_gate_harm_p95,
                    "best_max_low_gate_regression_frac": (
                        best_max_low_gate_regression_frac
                    ),
                    "eval_every": eval_every,
                }
                if loss_mode in (
                    COMPOSITE_GATED_LOSS_MODE,
                    LEARNED_RESIDUAL_GATED_LOSS_MODE,
                    BIMANUAL_LOSS_MODE,
                ):
                    checkpoint_extra.pop("gate_lambda")
                if loss_mode == COMPOSITE_GATED_LOSS_MODE:
                    if loss_action_dim is None:
                        checkpoint_extra["composite_fm_target"] = composite_fm_target
                        checkpoint_extra["composite_decode_target"] = composite_decode_target
                    checkpoint_extra.update(
                        composite_gated_objective_metadata(
                            fm_target=composite_fm_target, decode_target=composite_decode_target,
                            loss_action_dim=loss_action_dim, supervision_mode=supervision_mode,
                        )
                    )
                if loss_mode == LEARNED_RESIDUAL_GATED_LOSS_MODE:
                    checkpoint_extra.update(
                        learned_residual_gated_objective_metadata(
                            oracle_safe_mse_threshold=oracle_safe_mse_threshold,
                            oracle_repair_mse_threshold=oracle_repair_mse_threshold,
                            residual_bound=residual_bound,
                        )
                    )
                if loss_mode == BIMANUAL_LOSS_MODE:
                    checkpoint_extra.update(
                        bimanual_objective_metadata(
                            action_dim=int(model.config.action_dim)
                        )
                    )
                if run_eval:
                    validation = evaluate_split(
                        model,
                        conditioner,
                        split="val",
                        batch_size=batch_size,
                        num_steps=validation_steps,
                        keep_predictions=(
                            loss_mode
                            in (
                                COMPOSITE_GATED_LOSS_MODE,
                                LEARNED_RESIDUAL_GATED_LOSS_MODE,
                                BIMANUAL_LOSS_MODE,
                            )
                            and write_plots
                        ),
                        solver=aux_decode_solver,
                        target=eval_target,
                        loss_mode=loss_mode,
                        composite_fm_target=composite_fm_target,
                        loss_action_dim=loss_action_dim, supervision_mode=supervision_mode,
                        gate_tau=(
                            gate_tau
                            if loss_mode in ALL_GATED_LOSS_MODES
                            else None
                        ),
                        gate_temperature=(
                            gate_temperature
                            if loss_mode in ALL_GATED_LOSS_MODES
                            else None
                        ),
                        low_gate_threshold=low_gate_threshold,
                        high_gate_threshold=high_gate_threshold,
                        low_gate_safety_margin=low_gate_safety_margin,
                        low_gate_regression_margin=low_gate_regression_margin,
                        rank_margin=rank_margin,
                        repair_margin=repair_margin,
                        oracle_safe_mse_threshold=oracle_safe_mse_threshold,
                        oracle_repair_mse_threshold=oracle_repair_mse_threshold,
                        residual_bound=residual_bound,
                    )
                    metrics: dict[str, float | str | int] = {
                        "train_loss_total": train_loss,
                        **train_gate_metrics,
                        **{
                            f"train_loss_{name}": value
                            for name, value in train_components.items()
                        },
                        "train_flow_loss": train_loss,
                        "val_flow_loss": validation.flow_loss,
                        "val_mse": validation.mse,
                        "val_rmse": validation.rmse,
                        "val_mae": validation.mae,
                        "val_flow_loss_gt": validation.flow_loss_gt,
                        "val_mse_gt": validation.mse_gt,
                        "val_rmse_gt": validation.rmse_gt,
                        "val_mae_gt": validation.mae_gt,
                        "val_flow_loss_pred": validation.flow_loss_pred,
                        "val_mse_pred": validation.mse_pred,
                        "val_rmse_pred": validation.rmse_pred,
                        "val_mae_pred": validation.mae_pred,
                        "eval_target": validation.target,
                    }
                    if validation.n_high_w is not None:
                        metrics.update(
                            {
                                "val_mse_gt_high_w": float(validation.mse_gt_high_w),
                                "val_mse_gt_low_w": float(validation.mse_gt_low_w),
                                "val_mse_pred_high_w": float(validation.mse_pred_high_w),
                                "val_mse_pred_low_w": float(validation.mse_pred_low_w),
                                "val_n_high_w": int(validation.n_high_w),
                                "val_n_low_w": int(validation.n_low_w),
                                "val_low_gate_unsafe_frac": float(
                                    validation.low_gate_unsafe_frac
                                ),
                                "val_low_gate_regression_frac": float(
                                    validation.low_gate_regression_frac
                                ),
                                "val_high_gate_gain": float(validation.high_gate_gain),
                                "val_high_gate_harm_p95": float(
                                    validation.high_gate_harm_p95
                                ),
                                "val_high_gate_rank_satisfied_frac": float(
                                    validation.high_gate_rank_satisfied_frac
                                ),
                                "val_high_gate_repair_satisfied_frac": float(
                                    validation.high_gate_repair_satisfied_frac
                                ),
                            }
                        )
                    if loss_mode == LEARNED_RESIDUAL_GATED_LOSS_MODE:
                        if (
                            validation.sample_gate_w is None
                            or validation.sample_tactile_change is None
                        ):
                            raise ValueError(
                                "learned residual validation is missing Gate diagnostics"
                            )
                        gate_values = np.asarray(validation.sample_gate_w)
                        change_values = np.asarray(validation.sample_tactile_change)
                        low_gate = gate_values <= low_gate_threshold
                        high_gate = gate_values >= high_gate_threshold
                        mid_gate = ~(low_gate | high_gate)
                        metrics.update(
                            {
                                "val_gate_classification_accuracy": float(
                                    validation.gate_classification_accuracy
                                ),
                                "val_gate_safe_accuracy": float(
                                    validation.gate_safe_accuracy
                                ),
                                "val_gate_repair_accuracy": float(
                                    validation.gate_repair_accuracy
                                ),
                                "val_execute_arm9_mse": float(
                                    validation.execute_arm9_mse
                                ),
                                "val_preserve_arm9_mse": float(
                                    validation.preserve_arm9_mse
                                ),
                                "val_residual_tail_p95": float(
                                    validation.residual_tail_p95
                                ),
                                "val_residual_tail_max": float(
                                    validation.residual_tail_max
                                ),
                                "val_mse_vla_gt": float(validation.mse_vla_gt),
                                "val_gt_gain": float(validation.gt_gain),
                                "val_relative_gt_error": float(
                                    validation.relative_gt_error
                                ),
                                "val_gate_w_mean": float(np.mean(gate_values)),
                                "val_gate_w_p10": float(np.quantile(gate_values, 0.1)),
                                "val_gate_w_p50": float(np.quantile(gate_values, 0.5)),
                                "val_gate_w_p90": float(np.quantile(gate_values, 0.9)),
                                "val_tactile_change_mean": float(
                                    np.mean(change_values)
                                ),
                                "val_tactile_change_p10": float(
                                    np.quantile(change_values, 0.1)
                                ),
                                "val_tactile_change_p50": float(
                                    np.quantile(change_values, 0.5)
                                ),
                                "val_tactile_change_p90": float(
                                    np.quantile(change_values, 0.9)
                                ),
                                "val_gate_n_low": int(np.count_nonzero(low_gate)),
                                "val_gate_n_mid": int(np.count_nonzero(mid_gate)),
                                "val_gate_n_high": int(np.count_nonzero(high_gate)),
                                "val_low_safe_frac": 1.0
                                - float(validation.low_gate_unsafe_frac),
                            }
                        )
                        metrics["checkpoint_selection_feasible"] = int(
                            _best_key(metrics)[0] == 0.0
                        )
                    if loss_mode == COMPOSITE_GATED_LOSS_MODE:
                        if (
                            validation.sample_gate_w is None
                            or validation.sample_tactile_change is None
                            or validation.composite_fm is None
                        ):
                            raise ValueError(
                                "single-hand composite validation is missing Gate diagnostics"
                            )
                        gate_values = np.asarray(validation.sample_gate_w)
                        change_values = np.asarray(validation.sample_tactile_change)
                        low_gate = gate_values <= low_gate_threshold
                        high_gate = gate_values >= high_gate_threshold
                        mid_gate = ~(low_gate | high_gate)
                        metrics.update(
                            {
                                "val_composite_fm": float(validation.composite_fm),
                                "val_mse_vla_gt": float(validation.mse_vla_gt),
                                "val_gt_gain": float(validation.gt_gain),
                                "val_relative_gt_error": float(
                                    validation.relative_gt_error
                                ),
                                "val_gate_w_mean": float(np.mean(gate_values)),
                                "val_gate_w_p10": float(np.quantile(gate_values, 0.1)),
                                "val_gate_w_p50": float(np.quantile(gate_values, 0.5)),
                                "val_gate_w_p90": float(np.quantile(gate_values, 0.9)),
                                "val_tactile_change_mean": float(
                                    np.mean(change_values)
                                ),
                                "val_tactile_change_p10": float(
                                    np.quantile(change_values, 0.1)
                                ),
                                "val_tactile_change_p50": float(
                                    np.quantile(change_values, 0.5)
                                ),
                                "val_tactile_change_p90": float(
                                    np.quantile(change_values, 0.9)
                                ),
                                "val_gate_n_low": int(np.count_nonzero(low_gate)),
                                "val_gate_n_mid": int(np.count_nonzero(mid_gate)),
                                "val_gate_n_high": int(np.count_nonzero(high_gate)),
                                "val_low_safe_frac": 1.0
                                - float(validation.low_gate_unsafe_frac),
                            }
                        )
                        metrics["checkpoint_selection_feasible"] = int(
                            _best_key(metrics)[0] == 0.0
                        )
                    if validation.n_high_w_left is not None:
                        metrics.update(
                            {
                                "val_composite_fm": float(validation.composite_fm),
                                "val_mse_vla_gt": float(validation.mse_vla_gt),
                                "val_gt_gain": float(validation.gt_gain),
                                "val_relative_gt_error": float(
                                    validation.relative_gt_error
                                ),
                            }
                        )
                        for wrist in ("left", "right"):
                            for metric_name in bimanual_distribution_metric_names:
                                metrics[f"val_{metric_name}_{wrist}"] = float(
                                    getattr(validation, f"{metric_name}_{wrist}")
                                )
                            for metric_name in bimanual_validation_metric_names:
                                value = getattr(validation, f"{metric_name}_{wrist}")
                                metrics[f"val_{metric_name}_{wrist}"] = (
                                    int(value)
                                    if metric_name.startswith("n_")
                                    else float(value)
                                )
                        if isinstance(pairs, MultiCachedPairs):
                            validation_source_indices, _ = (
                                pairs.source_and_local_indices(
                                    validation.cache_indices
                                )
                            )
                            validation_num_sources = len(pairs.sources)
                        else:
                            validation_source_indices = np.zeros(
                                len(validation.cache_indices), dtype=np.int32
                            )
                            validation_num_sources = 1
                        per_source_wrist, wrist_rollups = (
                            bimanual_source_decode_metrics(
                                sample_mse_gt_left=validation.sample_mse_gt_left,
                                sample_mse_gt_right=validation.sample_mse_gt_right,
                                sample_mse_vla_left=validation.sample_mse_vla_left,
                                sample_mse_vla_right=validation.sample_mse_vla_right,
                                sample_mse_vla_gt_left=(
                                    validation.sample_mse_vla_gt_left
                                ),
                                sample_mse_vla_gt_right=(
                                    validation.sample_mse_vla_gt_right
                                ),
                                sample_gate_w_left=validation.sample_gate_w_left,
                                sample_gate_w_right=validation.sample_gate_w_right,
                                source_indices=validation_source_indices,
                                num_sources=validation_num_sources,
                                low_w_threshold=low_gate_threshold,
                                high_w_threshold=high_gate_threshold,
                                ranking_margin=rank_margin,
                                repair_margin=repair_margin,
                                low_safety_margin=low_gate_safety_margin,
                            )
                        )
                        for source_index, source_metrics in per_source_wrist.items():
                            for metric_name, value in source_metrics.items():
                                metrics[
                                    f"val_source_{source_index}_{metric_name}"
                                ] = value
                        for metric_name, value in wrist_rollups.items():
                            metrics[f"val_{metric_name}"] = value
                    if loss_mode == BIMANUAL_LOSS_MODE:
                        if validation.bimanual_quadrants is None:
                            raise ValueError(
                                "bimanual validation is missing quadrant metrics"
                            )
                        metrics.update(
                            flatten_bimanual_quadrant_metrics(
                                validation.bimanual_quadrants
                            )
                        )
                        candidate_key = _best_key(metrics)
                        metrics["checkpoint_selection_feasible"] = int(
                            candidate_key[0] == 0.0
                        )
                    writer.writerow(_blank_history_row(epoch, **metrics))
                    history_file.flush()
                    _refresh_training_plot()
                    if loss_mode == BIMANUAL_LOSS_MODE and write_plots:
                        try:
                            bimanual_plots = plot_bimanual_diagnostics(
                                history_path,
                                validation,
                                output_dir=output_dir,
                                pairs=pairs,
                                min_rank_satisfied=(
                                    best_min_high_gate_rank_satisfied_frac
                                ),
                                min_low_safe=1.0 - best_max_low_gate_unsafe_frac,
                            )
                        except Exception as exc:
                            # Diagnostics are best-effort: a valid validation event
                            # must still be checkpointed when Matplotlib cannot render.
                            print(
                                f"warning: could not refresh bimanual diagnostics: {exc}",
                                flush=True,
                            )
                        else:
                            for path in bimanual_plots:
                                print(f"bimanual_plot={path}", flush=True)
                    if (
                        loss_mode
                        in (
                            COMPOSITE_GATED_LOSS_MODE,
                            LEARNED_RESIDUAL_GATED_LOSS_MODE,
                        )
                        and write_plots
                    ):
                        try:
                            plotter = plot_single_hand_diagnostics
                            dimension_kwargs = {}
                            if loss_mode == COMPOSITE_GATED_LOSS_MODE:
                                plotter = plot_single_hand_dimension_reports
                                dimension_kwargs = {
                                    "loss_action_dim": loss_action_dim,
                                    "low_safety_margin": low_gate_safety_margin,
                                    "low_regression_margin": low_gate_regression_margin,
                                    "rank_margin": rank_margin, "repair_margin": repair_margin,
                                }
                            single_hand_plots = plotter(
                                history_path,
                                validation,
                                output_dir=output_dir,
                                pairs=pairs,
                                min_rank_satisfied=(
                                    best_min_high_gate_rank_satisfied_frac
                                ),
                                min_low_safe=1.0 - best_max_low_gate_unsafe_frac,
                                **dimension_kwargs,
                            )
                        except Exception as exc:
                            print(
                                "warning: could not refresh single-hand "
                                f"diagnostics: {exc}",
                                flush=True,
                            )
                        else:
                            for path in single_hand_plots:
                                print(f"single_hand_plot={path}", flush=True)
                    save_checkpoint(
                        output_dir / "last",
                        model,
                        epoch=epoch,
                        metrics=metrics,
                        extra_metadata=checkpoint_extra,
                        optimizer=optimizer,
                    )
                    candidate_key = _best_key(metrics)
                    if candidate_key < best_key:
                        best_key = candidate_key
                        save_checkpoint(
                            output_dir / "best",
                            model,
                            epoch=epoch,
                            metrics=metrics,
                            extra_metadata=checkpoint_extra,
                            optimizer=optimizer,
                        )
                    stratified_msg = ""
                    if validation.n_high_w is not None:
                        stratified_msg = (
                            f" mse_gt(w>0.5)={validation.mse_gt_high_w:.4f}"
                            f" mse_gt(w<=0.5)={validation.mse_gt_low_w:.4f}"
                            f" mse_pred(w>0.5)={validation.mse_pred_high_w:.4f}"
                            f" mse_pred(w<=0.5)={validation.mse_pred_low_w:.4f}"
                            f" n_high={validation.n_high_w} n_low={validation.n_low_w}"
                            f" low_unsafe={validation.low_gate_unsafe_frac:.4f}"
                            f" high_gain={validation.high_gate_gain:.4f}"
                            f" high_rank_ok={validation.high_gate_rank_satisfied_frac:.4f}"
                        )
                    print(
                        f"epoch={epoch}/{epochs} train_flow_loss={train_loss:.8f} "
                        f"val_flow_loss={validation.flow_loss:.8f} "
                        f"val_mse={validation.mse:.8f} (target={validation.target}) "
                        f"val_mse_gt={validation.mse_gt:.8f} val_mse_pred={validation.mse_pred:.8f}"
                        f"{stratified_msg}",
                        flush=True,
                    )
                else:
                    metrics = {
                        "train_loss_total": train_loss,
                        **train_gate_metrics,
                        **{
                            f"train_loss_{name}": value
                            for name, value in train_components.items()
                        },
                        "train_flow_loss": train_loss,
                    }
                    writer.writerow(_blank_history_row(epoch, **metrics))
                    history_file.flush()
                    _refresh_training_plot()
                    save_checkpoint(
                        output_dir / "last",
                        model,
                        epoch=epoch,
                        metrics=metrics,
                        extra_metadata=checkpoint_extra,
                        optimizer=optimizer,
                    )
                    print(
                        f"epoch={epoch}/{epochs} train_flow_loss={train_loss:.8f} (skip val)",
                        flush=True,
                    )

        print(f"best_selection_key={best_key}")
        print(f"checkpoints={output_dir}")
        _refresh_training_plot(announce=True)
    finally:
        conditioner.close()


def _config_diff(left: object, right: object) -> dict[str, tuple[object, object]]:
    import dataclasses

    diffs: dict[str, tuple[object, object]] = {}
    left_dict = dataclasses.asdict(left)  # type: ignore[arg-type]
    right_dict = dataclasses.asdict(right)  # type: ignore[arg-type]
    for key, left_value in left_dict.items():
        right_value = right_dict.get(key)
        if left_value != right_value:
            diffs[key] = (left_value, right_value)
    return diffs


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Train tactile GRU + cross-attn flow decoder "
            "(frozen ResNet features; loss-mode gt / predicted / gated / "
            "composite_gated / bimanual_gated)."
        )
    )
    parser.add_argument("--cache-dir", type=pathlib.Path, required=True)
    parser.add_argument("--tactile-encoder-dir", type=pathlib.Path, required=True)
    parser.add_argument("--output-dir", type=pathlib.Path, required=True)
    parser.add_argument(
        "--dataset-repo-id",
        type=str,
        default=None,
        help="Override LeRobot dataset repo id (default: cache manifest configuration).",
    )
    parser.add_argument(
        "--dataset-root",
        type=pathlib.Path,
        default=None,
        help="Optional local dataset root hint (currently unused by image loader; reserved).",
    )
    parser.add_argument(
        "--tactile-window-divisor",
        type=int,
        default=1,
        help="tactile_window = action_horizon // divisor (must divide evenly). Default 1.",
    )
    parser.add_argument(
        "--history-stride",
        type=int,
        default=1,
        help="Frame stride when looking back for the tactile window (default 1 = contiguous).",
    )
    parser.add_argument(
        "--loss-mode",
        choices=(
            "gt",
            "predicted",
            "gated",
            COMPOSITE_GATED_LOSS_MODE,
            LEARNED_RESIDUAL_GATED_LOSS_MODE,
            BIMANUAL_LOSS_MODE,
        ),
        default="gt",
        help=(
            "gt: FM(gt)+aux*MSE(decode,gt) (primary eval vs GT). "
            "predicted: FM vs VLA predicted_actions only (no aux; sanity check). "
            "gated: FRS_Tact three-region six-term Gate objective. "
            "composite_gated: scalar Gate mixes one GT/VLA endpoint before FM. "
            "bimanual_gated: fixed per-wrist 20D objective (gate-lambda ignored). "
            "All modes always log both val_mse_gt and val_mse_pred."
        ),
    )
    parser.add_argument("--composite-fm-target", choices=("gated", "gt"), default="gated")
    parser.add_argument("--composite-decode-target", choices=("gated", "gt"), default="gated")
    parser.add_argument("--save-training-raw", action="store_true")
    parser.add_argument(
        "--gate-tau",
        type=float,
        default=0.4,
        help="Soft-gate midpoint tau for w=sigmoid((s-tau)/T). Default 0.4.",
    )
    parser.add_argument(
        "--gate-temperature",
        type=float,
        default=0.1,
        help="Soft-gate temperature T. Default 0.1.",
    )
    parser.add_argument(
        "--gate-lambda",
        type=float,
        default=0.25,
        help="Weight on the low-Gate VLA flow-matching term. Default 0.25.",
    )
    parser.add_argument(
        "--aux-decode-weight",
        type=float,
        default=4.0,
        help=(
            "Weight on MSE(decode(x_base), gt) added inside every GT loss term "
            "(gt mode and gated high-Gate decode). Set 0 to disable. Default 4.0."
        ),
    )
    parser.add_argument(
        "--aux-decode-steps",
        type=int,
        default=None,
        help=(
            "Integration steps used for aux decode MSE during training "
            "(default: same as --validation-steps)."
        ),
    )
    parser.add_argument("--aux-decode-solver", choices=("euler", "fireflow"), default="fireflow")
    parser.add_argument("--low-gate-safety-weight", type=float, default=0.5)
    parser.add_argument("--low-gate-safety-margin", type=float, default=0.03)
    parser.add_argument("--low-gate-regression-margin", type=float, default=0.005)
    parser.add_argument("--oracle-safe-mse-threshold", type=float, default=0.01)
    parser.add_argument("--oracle-repair-mse-threshold", type=float, default=0.03)
    parser.add_argument("--gate-classification-weight", type=float, default=1.0)
    parser.add_argument("--residual-loss-weight", type=float, default=1.0)
    parser.add_argument("--execute-loss-weight", type=float, default=4.0)
    parser.add_argument("--preserve-loss-weight", type=float, default=4.0)
    parser.add_argument("--residual-bound", type=float, default=0.25)
    parser.add_argument("--rank-weight", type=float, default=2.0)
    parser.add_argument("--rank-margin", type=float, default=0.0)
    parser.add_argument("--repair-weight", type=float, default=2.0)
    parser.add_argument("--repair-margin", type=float, default=0.0)
    parser.add_argument("--low-gate-threshold", type=float, default=0.3)
    parser.add_argument("--high-gate-threshold", type=float, default=0.7)
    parser.add_argument("--state-conditioning", action="store_true")
    parser.add_argument("--state-dropout-rate", type=float, default=0.1)
    parser.add_argument("--best-max-low-gate-unsafe-frac", type=float, default=0.1)
    parser.add_argument("--best-min-high-gate-gain", type=float, default=0.0)
    parser.add_argument(
        "--best-min-high-gate-rank-satisfied-frac", type=float, default=0.8
    )
    parser.add_argument(
        "--best-min-high-gate-repair-satisfied-frac", type=float, default=0.8
    )
    parser.add_argument("--best-max-high-gate-harm-p95", type=float, default=0.03)
    parser.add_argument(
        "--best-max-low-gate-regression-frac", type=float, default=0.05
    )

    parser.add_argument("--model-dim", type=int, default=256)
    parser.add_argument("--depth", type=int, default=6)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--mlp-ratio", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)

    parser.add_argument("--grad-clip-norm", type=float, default=1.0)
    parser.add_argument("--warmup-epochs", type=int, default=10)
    parser.add_argument("--lr-reference-dim", type=int, default=256)
    parser.add_argument("--min-lr-ratio", type=float, default=0.1)
    parser.add_argument("--lr-schedule", choices=("cosine", "constant"), default="cosine")

    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--validation-steps", type=int, default=10)
    parser.add_argument(
        "--eval-every",
        type=int,
        default=5,
        help="Run full validation every N epochs (also always on the final epoch). Default 5.",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from output-dir/last (params + optimizer state if present).",
    )
    parser.add_argument(
        "--resume-from",
        type=pathlib.Path,
        help="Resume from an explicit checkpoint directory (overrides --resume).",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=8,
        help="Spawn process workers for video/parquet decode (0/1 = in-process threads only).",
    )
    parser.add_argument(
        "--prefetch-batches",
        type=int,
        default=8,
        help="In-flight mp decode batches queued ahead of the trainer.",
    )
    parser.add_argument(
        "--load-threads",
        type=int,
        default=16,
        help="Per-process threads for unique-frame decode within a batch.",
    )
    parser.add_argument(
        "--pipeline-prefetch",
        type=int,
        default=4,
        help="Decoded image batches buffered while parent runs ResNet/train step.",
    )
    parser.add_argument(
        "--image-cache-size",
        type=int,
        default=8192,
        help="Total LRU decoded-frame budget (split across mp workers).",
    )
    parser.add_argument(
        "--encode-batch-size",
        type=int,
        default=256,
        help="Frozen ResNet microbatch size on the parent process/GPU.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    parser.add_argument("--loss-action-dim", type=int, choices=(9, 10))
    parser.add_argument("--supervision-mode", choices=("tactile_adaptive", "gt"))
    args = parser.parse_args(argv)
    train_decoder(
        cache_dir=args.cache_dir,
        tactile_encoder_dir=args.tactile_encoder_dir,
        output_dir=args.output_dir,
        dataset_repo_id=args.dataset_repo_id,
        dataset_root=args.dataset_root,
        tactile_window_divisor=args.tactile_window_divisor,
        history_stride=args.history_stride,
        loss_mode=args.loss_mode,
        composite_fm_target=args.composite_fm_target,
        composite_decode_target=args.composite_decode_target,
        loss_action_dim=args.loss_action_dim, supervision_mode=args.supervision_mode,
        save_training_raw=args.save_training_raw,
        gate_tau=args.gate_tau,
        gate_temperature=args.gate_temperature,
        gate_lambda=(
            0.0
            if args.loss_mode
            in (
                COMPOSITE_GATED_LOSS_MODE,
                LEARNED_RESIDUAL_GATED_LOSS_MODE,
                BIMANUAL_LOSS_MODE,
            )
            else args.gate_lambda
        ),
        aux_decode_weight=args.aux_decode_weight,
        aux_decode_steps=(
            args.validation_steps if args.aux_decode_steps is None else args.aux_decode_steps
        ),
        aux_decode_solver=args.aux_decode_solver,
        low_gate_safety_weight=args.low_gate_safety_weight,
        low_gate_safety_margin=args.low_gate_safety_margin,
        low_gate_regression_margin=args.low_gate_regression_margin,
        oracle_safe_mse_threshold=args.oracle_safe_mse_threshold,
        oracle_repair_mse_threshold=args.oracle_repair_mse_threshold,
        gate_classification_weight=args.gate_classification_weight,
        residual_loss_weight=args.residual_loss_weight,
        execute_loss_weight=args.execute_loss_weight,
        preserve_loss_weight=args.preserve_loss_weight,
        residual_bound=args.residual_bound,
        rank_weight=args.rank_weight,
        rank_margin=args.rank_margin,
        repair_weight=args.repair_weight,
        repair_margin=args.repair_margin,
        low_gate_threshold=args.low_gate_threshold,
        high_gate_threshold=args.high_gate_threshold,
        state_conditioning=args.state_conditioning,
        state_dropout_rate=args.state_dropout_rate,
        best_max_low_gate_unsafe_frac=args.best_max_low_gate_unsafe_frac,
        best_min_high_gate_gain=args.best_min_high_gate_gain,
        best_min_high_gate_rank_satisfied_frac=(
            args.best_min_high_gate_rank_satisfied_frac
        ),
        best_min_high_gate_repair_satisfied_frac=(
            args.best_min_high_gate_repair_satisfied_frac
        ),
        best_max_high_gate_harm_p95=args.best_max_high_gate_harm_p95,
        best_max_low_gate_regression_frac=(
            args.best_max_low_gate_regression_frac
        ),
        model_dim=args.model_dim,
        depth=args.depth,
        num_heads=args.num_heads,
        mlp_ratio=args.mlp_ratio,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        grad_clip_norm=args.grad_clip_norm if args.grad_clip_norm > 0 else None,
        warmup_epochs=args.warmup_epochs,
        lr_reference_dim=args.lr_reference_dim if args.lr_reference_dim > 0 else None,
        min_learning_rate_ratio=args.min_lr_ratio,
        cosine_decay=args.lr_schedule == "cosine",
        batch_size=args.batch_size,
        epochs=args.epochs,
        validation_steps=args.validation_steps,
        eval_every=args.eval_every,
        seed=args.seed,
        write_plots=not args.no_plots,
        num_workers=args.num_workers,
        prefetch_batches=args.prefetch_batches,
        load_threads=args.load_threads,
        pipeline_prefetch=args.pipeline_prefetch,
        image_cache_size=args.image_cache_size,
        encode_batch_size=args.encode_batch_size,
        resume=args.resume,
        resume_from=args.resume_from,
    )


if __name__ == "__main__":
    main()
