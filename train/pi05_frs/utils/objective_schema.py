"""FRS 训练目标的配置约束与元数据。"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from utils.tacfrs import TRSpec

COMPOSITE_GATED_LOSS_MODE = "composite_gated"
COMPOSITE_GATED_OBJECTIVE_VERSION = 2
COMPOSITE_GATED_ENDPOINT_POLICY = "scalar_three_region_arm9_vla_gripper"
COMPOSITE_GATED_DECODE_POLICY = "scalar_three_region_arm9_vla_gripper"
UNIFORM_OBJECTIVE_VERSION = 4


def live_supervision(spec: TRSpec | None, training: Mapping[str, Any]) -> str:
    """实时反馈仍取自执行行 k，监督范围可选该行或整块。"""
    if "live_supervision" not in training:
        return "row"
    if spec is None or not spec.aligned:
        raise ValueError("live_supervision 仅适用于两版 TR-07")
    mode = training["live_supervision"]
    if mode not in ("row", "all"):
        raise ValueError("frs_training.live_supervision 必须为 row 或 all")
    if mode == "all":
        if not spec.predicts_delta or spec.tr_variant != "full":
            raise ValueError("live_supervision=all 仅适用于 TR-07-residual 的 full 变体")
        if training.get("aux_decode_weight", 4.0) == 0:
            raise ValueError("live_supervision=all 不可与 aux_decode_weight=0 叠加")
    return mode


def validate_uniform_objective(
    loss_action_dim: int | None,
    supervision_mode: str | None,
    *,
    low_gate_safety_weight: float = 0.0,
    rank_weight: float = 0.0,
    repair_weight: float = 0.0,
) -> None:
    """One dimension and one supervision policy for every enabled loss term."""
    if loss_action_dim is None and supervision_mode is None:
        return  # Explicit compatibility path for historical experiments.
    if type(loss_action_dim) is not int or loss_action_dim not in (9, 10):
        raise ValueError("uniform supervision requires loss_action_dim=9 or 10")
    if supervision_mode not in ("tactile_adaptive", "gt"):
        raise ValueError("supervision_mode must be tactile_adaptive or gt")
    if supervision_mode == "gt" and any(
        weight != 0.0 for weight in (low_gate_safety_weight, rank_weight, repair_weight)
    ):
        raise ValueError("GT-only supervision requires safety/rank/repair weights all zero")

LEARNED_RESIDUAL_GATED_LOSS_MODE = "learned_residual_gated"
LEARNED_RESIDUAL_GATED_OBJECTIVE_VERSION = 3
LEARNED_RESIDUAL_GATED_ARCHITECTURE = "single_arm_vla_residual_gate_v1"


def composite_gated_objective_metadata(
    *, fm_target: str = "gated", decode_target: str = "gated",
    loss_action_dim: int | None = None, supervision_mode: str | None = None,
) -> dict[str, Any]:
    validate_uniform_objective(loss_action_dim, supervision_mode)
    if loss_action_dim is not None:
        if fm_target != "gated" or decode_target != "gated":
            raise ValueError("uniform supervision cannot use independent legacy target switches")
        policy = f"{supervision_mode}_all{loss_action_dim}"
        return {
            "loss_objective_version": UNIFORM_OBJECTIVE_VERSION,
            "loss_action_dim": loss_action_dim,
            "supervision_mode": supervision_mode,
            "endpoint_policy": policy,
            "decode_policy": policy,
            "action_dim": 10,
            "steered_action_dim": loss_action_dim,
            "gripper_index": 9,
            "gripper_policy": "excluded_zero_flow_tail" if loss_action_dim == 9 else "supervised",
            "loss_reduction": f"mean_over_horizon_and_first_{loss_action_dim}_dimensions",
            "checkpoint_selection_dimensions": loss_action_dim,
        }
    if fm_target not in ("gated", "gt"):
        raise ValueError(f"unsupported composite FM target: {fm_target!r}")
    if decode_target not in ("gated", "gt"):
        raise ValueError(f"unsupported composite decode target: {decode_target!r}")
    if decode_target == "gt" and fm_target != "gt":
        raise ValueError("composite_decode_target=gt requires composite_fm_target=gt")
    return {
        "loss_objective_version": COMPOSITE_GATED_OBJECTIVE_VERSION,
        "endpoint_policy": (
            COMPOSITE_GATED_ENDPOINT_POLICY if fm_target == "gated" else "gt_all10"
        ),
        "decode_policy": COMPOSITE_GATED_DECODE_POLICY if decode_target == "gated" else "gt_all10",
        "action_dim": 10,
        "steered_action_dim": 9,
        "gripper_index": 9,
        "gripper_policy": (
            "vla_endpoint_preserved" if fm_target == "gated" else "vla_runtime_preserved"
        ),
    }


def validate_composite_gated_objective_metadata(
    extra: Mapping[str, Any], *, fm_target: str = "gated", decode_target: str = "gated",
    loss_action_dim: int | None = None, supervision_mode: str | None = None,
) -> None:
    expected = {
        "loss_mode": COMPOSITE_GATED_LOSS_MODE,
        **composite_gated_objective_metadata(
            fm_target=fm_target, decode_target=decode_target,
            loss_action_dim=loss_action_dim, supervision_mode=supervision_mode,
        ),
    }
    for field, value in expected.items():
        if extra.get(field) != value:
            raise ValueError(
                f"composite_gated checkpoint metadata {field} mismatch: "
                f"{extra.get(field)!r} != {value!r}"
            )


def learned_residual_gated_objective_metadata(
    *,
    oracle_safe_mse_threshold: float,
    oracle_repair_mse_threshold: float,
    residual_bound: float,
) -> dict[str, Any]:
    safe = float(oracle_safe_mse_threshold)
    repair = float(oracle_repair_mse_threshold)
    bound = float(residual_bound)
    if not 0.0 <= safe < repair:
        raise ValueError(
            "oracle thresholds must satisfy 0 <= safe < repair, got "
            f"{safe}, {repair}"
        )
    if not math.isfinite(bound) or bound <= 0.0:
        raise ValueError(f"residual_bound must be finite and positive, got {bound}")
    return {
        "loss_objective_version": LEARNED_RESIDUAL_GATED_OBJECTIVE_VERSION,
        "model_architecture": LEARNED_RESIDUAL_GATED_ARCHITECTURE,
        "action_dim": 10,
        "steered_action_dim": 9,
        "gripper_index": 9,
        "gripper_policy": "vla_runtime_preserved",
        "gate_granularity": "chunk",
        "residual_parameterization": "bounded_normalized_vla_additive",
        "gate_label_policy": "arm9_chunk_mse_two_threshold",
        "oracle_safe_mse_threshold": safe,
        "oracle_repair_mse_threshold": repair,
        "residual_bound": bound,
    }


def validate_learned_residual_gated_objective_metadata(
    extra: Mapping[str, Any],
    *,
    oracle_safe_mse_threshold: float | None = None,
    oracle_repair_mse_threshold: float | None = None,
    residual_bound: float | None = None,
) -> None:
    def value(field: str, override: float | None) -> float:
        raw = extra.get(field) if override is None else override
        if raw is None:
            raise ValueError(
                f"learned_residual_gated checkpoint metadata missing {field}"
            )
        try:
            return float(raw)
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"learned_residual_gated checkpoint metadata {field} "
                f"must be numeric, got {raw!r}"
            ) from error

    safe = value("oracle_safe_mse_threshold", oracle_safe_mse_threshold)
    repair = value("oracle_repair_mse_threshold", oracle_repair_mse_threshold)
    bound = value("residual_bound", residual_bound)
    expected = {
        "loss_mode": LEARNED_RESIDUAL_GATED_LOSS_MODE,
        **learned_residual_gated_objective_metadata(
            oracle_safe_mse_threshold=safe,
            oracle_repair_mse_threshold=repair,
            residual_bound=bound,
        ),
    }
    for field, value in expected.items():
        if extra.get(field) != value:
            raise ValueError(
                f"learned_residual_gated checkpoint metadata {field} mismatch: "
                f"{extra.get(field)!r} != {value!r}"
            )
