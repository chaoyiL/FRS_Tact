"""Tactile-conditioned flow matching decoder with shared trainable GRU + cross-attention."""

from __future__ import annotations

import inspect
import math
from functools import partial
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx

from utils.tr_decoder import (
    DEFAULT_GRU_HIDDEN_DIM as DEFAULT_GRU_HIDDEN_DIM,
    DEFAULT_RESNET_EMBEDDING_DIM as DEFAULT_RESNET_EMBEDDING_DIM,
    DECODER_INPUT_VERSION as DECODER_INPUT_VERSION,
    DecoderConfig as DecoderConfig,
    TactileConditionedFlowDecoder,
    apply_learned_residual_gate,
    infer_learned_residual_gate,
)
from train.pi05_frs.utils.bimanual_schema import (
    LEFT_ACTION_SLICE,
    RIGHT_ACTION_SLICE,
    STEERED_ACTION_DIM,
    validate_bimanual_action_dim,
)
from train.pi05_frs.utils.integration import fireflow_integrate_velocity
from train.pi05_frs.utils.objective_schema import COMPOSITE_GATED_LOSS_MODE
from train.pi05_frs.utils.objective_schema import LEARNED_RESIDUAL_GATED_LOSS_MODE
from train.pi05_frs.utils.objective_schema import validate_uniform_objective

Array = jax.Array
FlowSolver = Literal["euler", "fireflow"]
_OPTIMIZER_UPDATE_REQUIRES_MODEL = (
    "model" in inspect.signature(nnx.Optimizer.update).parameters
)
LOSS_COMPONENT_NAMES = ("gt_fm", "vla_fm", "low_safety", "decode", "rank", "repair")
TRAIN_LOSS_COMPONENT_NAMES = (
    "gt_fm",
    "vla_fm",
    "composite_fm",
    "low_safety",
    "decode",
    "rank",
    "repair",
)


def learned_residual_gate_labels(
    vla_action: Array,
    gt_action: Array,
    *,
    oracle_safe_mse_threshold: float,
    oracle_repair_mse_threshold: float,
) -> tuple[Array, Array, Array]:
    """Return binary Gate labels, supervised mask, and selected-coordinate chunk error."""

    if vla_action.ndim != 3 or vla_action.shape != gt_action.shape:
        raise ValueError("VLA and GT actions must have matching [B, T, A] shapes")
    if vla_action.shape[-1] not in (9, 10, 18, 20):
        raise ValueError("learned residual Gate labels require compact actions")
    safe_threshold = float(oracle_safe_mse_threshold)
    repair_threshold = float(oracle_repair_mse_threshold)
    if not 0.0 <= safe_threshold < repair_threshold:
        raise ValueError(
            "oracle thresholds must satisfy 0 <= safe < repair, got "
            f"{safe_threshold}, {repair_threshold}"
        )
    error = jnp.mean(
        jnp.square(vla_action - gt_action), axis=(1, 2)
    )
    safe = error <= safe_threshold
    repair = error >= repair_threshold
    labels = repair.astype(error.dtype)
    return labels, safe | repair, error


def decode_learned_residual_actions(
    model: "TactileConditionedFlowDecoder",
    predicted_action: Array,
    tactile_seq: Array,
    baseline_tokens: Array,
    *,
    state: Array | None = None,
) -> tuple[Array, Array, Array]:
    """Decode v3 actions as execution, chunk Gate probability, and arm residual."""

    executed, residual, gate_logits = infer_learned_residual_gate(
        model,
        predicted_action,
        tactile_seq,
        baseline_tokens,
        state=state,
    )
    return executed, jax.nn.sigmoid(gate_logits[:, 0]), residual


def learned_residual_gate_loss_components_per_sample(
    residual: Array,
    gate_logits: Array,
    vla_action: Array,
    gt_action: Array,
    *,
    oracle_safe_mse_threshold: float,
    oracle_repair_mse_threshold: float,
) -> dict[str, Array]:
    """Return unweighted residual losses, leaving weighting to the training loop."""

    labels, gate_mask, _ = learned_residual_gate_labels(
        vla_action,
        gt_action,
        oracle_safe_mse_threshold=oracle_safe_mse_threshold,
        oracle_repair_mse_threshold=oracle_repair_mse_threshold,
    )
    expected_residual = vla_action.shape
    if residual.shape != expected_residual:
        raise ValueError(
            f"Expected residual shape {expected_residual}, got {residual.shape}."
        )
    if gate_logits.shape != (vla_action.shape[0], 1):
        raise ValueError("gate_logits must have shape [B, 1]")
    target_residual = gt_action - vla_action
    residual_error = residual - target_residual
    absolute_residual_error = jnp.abs(residual_error)
    residual_huber = jnp.where(
        absolute_residual_error <= 1.0,
        0.5 * jnp.square(residual_error),
        absolute_residual_error - 0.5,
    )
    residual_loss = jnp.mean(residual_huber, axis=(1, 2))
    gate_loss = optax.sigmoid_binary_cross_entropy(
        gate_logits[:, 0], labels
    )
    safe = (~labels.astype(bool)) & gate_mask
    repair = labels.astype(bool) & gate_mask
    safe_count = jnp.sum(safe.astype(gate_loss.dtype))
    repair_count = jnp.sum(repair.astype(gate_loss.dtype))
    batch_size = jnp.asarray(gate_loss.shape[0], dtype=gate_loss.dtype)
    both_classes = (safe_count > 0.0) & (repair_count > 0.0)
    safe_scale = jnp.where(
        safe_count > 0.0,
        jnp.where(both_classes, 0.5, 1.0)
        * batch_size
        / jnp.maximum(safe_count, 1.0),
        0.0,
    )
    repair_scale = jnp.where(
        repair_count > 0.0,
        jnp.where(both_classes, 0.5, 1.0)
        * batch_size
        / jnp.maximum(repair_count, 1.0),
        0.0,
    )
    gate_loss = gate_loss * (
        safe.astype(gate_loss.dtype) * safe_scale
        + repair.astype(gate_loss.dtype) * repair_scale
    )
    executed = apply_learned_residual_gate(vla_action, residual, gate_logits)
    executed_gt_mse = jnp.mean(
        jnp.square(executed - gt_action), axis=(1, 2)
    )
    executed_vla_mse = jnp.mean(
        jnp.square(executed - vla_action), axis=(1, 2)
    )
    return {
        "gate_classification": gate_loss,
        "residual": residual_loss,
        # Keep these weights independent of the safe/repair prevalence in a
        # minibatch: their batch means become the corresponding group means.
        "execute": _active_group_normalized_per_sample(
            executed_gt_mse, repair.astype(executed_gt_mse.dtype)
        ),
        "preserve": _active_group_normalized_per_sample(
            executed_vla_mse, safe.astype(executed_vla_mse.dtype)
        ),
    }


def project_action_dimensions(action: Array, dimensions: int | None) -> Array:
    """Remove excluded coordinates from both the flow input and its velocity."""
    if dimensions is None:
        return action
    if dimensions not in (9, 10) or action.shape[-1] != 10:
        raise ValueError("uniform action projection requires 10D actions and dimensions=9 or 10")
    return jnp.concatenate((action[..., :dimensions], jnp.zeros_like(action[..., dimensions:])), axis=-1)


def flow_matching_loss_per_sample(
    model: TactileConditionedFlowDecoder,
    x_base: Array,
    target: Array,
    t: Array,
    tactile_seq: Array,
    *,
    state: Array | None = None,
    state_keep_mask: Array | None = None,
    action_dimensions: int | None = None,
    plan: Array | None = None,
) -> Array:
    x_base = project_action_dimensions(x_base, action_dimensions)
    target = project_action_dimensions(target, action_dimensions)
    t_view = t[:, None, None]
    x_t = (1.0 - t_view) * x_base + t_view * target
    target_velocity = target - x_base
    predicted_velocity = model(
        x_t,
        t,
        tactile_seq,
        state=state,
        state_keep_mask=state_keep_mask,
        **({"plan": plan} if plan is not None else {}),
    )
    residual = (predicted_velocity - target_velocity)[..., :action_dimensions]
    return jnp.mean(jnp.square(residual), axis=(1, 2))


def project_bimanual_action_for_model(action: Array) -> Array:
    """Return the canonical decoder input with a zeroed non-physical tail."""

    validate_bimanual_action_dim(
        action.shape[-1], field_name="bimanual model input action_dim"
    )
    if action.shape[-1] == STEERED_ACTION_DIM:
        return action
    return jnp.concatenate(
        (
            action[..., :STEERED_ACTION_DIM],
            jnp.zeros_like(action[..., STEERED_ACTION_DIM:]),
        ),
        axis=-1,
    )


def masked_flow_matching_loss_per_sample(
    model: TactileConditionedFlowDecoder,
    x_base: Array,
    target: Array,
    t: Array,
    tactile_seq: Array,
    *,
    state: Array | None = None,
    state_keep_mask: Array | None = None,
) -> Array:
    """Flow-matching loss normalized over only the 20 physical action dimensions."""

    if x_base.shape != target.shape:
        raise ValueError("masked flow matching requires matching actions")
    validate_bimanual_action_dim(
        x_base.shape[-1], field_name="masked flow matching action_dim"
    )
    canonical_x_base = project_bimanual_action_for_model(x_base)
    canonical_target = project_bimanual_action_for_model(target)
    t_view = t[:, None, None]
    x_t = (1.0 - t_view) * canonical_x_base + t_view * canonical_target
    target_velocity = canonical_target - canonical_x_base
    predicted_velocity = model(
        x_t,
        t,
        tactile_seq,
        state=state,
        state_keep_mask=state_keep_mask,
    )
    residual = predicted_velocity - target_velocity
    return jnp.mean(jnp.square(residual[..., :STEERED_ACTION_DIM]), axis=(1, 2))


def decode_mse_per_sample(
    model: TactileConditionedFlowDecoder,
    x_base: Array,
    target: Array,
    tactile_seq: Array,
    *,
    num_steps: int,
    solver: FlowSolver = "euler",
    state: Array | None = None,
    state_keep_mask: Array | None = None,
) -> Array:
    """Per-sample MSE between integrated decode(x_base) and ``target``."""

    decoded = decode_actions(
        model,
        x_base,
        tactile_seq,
        num_steps=num_steps,
        solver=solver,
        state=state,
        state_keep_mask=state_keep_mask,
    )
    return jnp.mean(jnp.square(decoded - target), axis=(1, 2))


def gt_supervised_loss_per_sample(
    model: TactileConditionedFlowDecoder,
    x_base: Array,
    gt_action: Array,
    t: Array,
    tactile_seq: Array,
    *,
    aux_decode_weight: float,
    aux_decode_steps: int,
    aux_decode_solver: FlowSolver = "euler",
    state: Array | None = None,
    state_keep_mask: Array | None = None,
) -> Array:
    """Per-sample ``FM(gt) + λ_aux MSE(decode, gt)``."""

    flow = flow_matching_loss_per_sample(
        model,
        x_base,
        gt_action,
        t,
        tactile_seq,
        state=state,
        state_keep_mask=state_keep_mask,
    )
    if aux_decode_weight == 0.0:
        return flow
    decode_mse = decode_mse_per_sample(
        model,
        x_base,
        gt_action,
        tactile_seq,
        num_steps=aux_decode_steps,
        solver=aux_decode_solver,
        state=state,
        state_keep_mask=state_keep_mask,
    )
    return flow + float(aux_decode_weight) * decode_mse


def three_region_effective_gate_weights(
    gate_weights: Array,
    *,
    low_gate_threshold: float = 0.3,
    high_gate_threshold: float = 0.7,
) -> Array:
    """Saturate confident low/high Gate regions and interpolate only between them."""
    if not 0.0 <= low_gate_threshold < high_gate_threshold <= 1.0:
        raise ValueError(
            "gate thresholds must satisfy 0 <= low < high <= 1, got "
            f"{low_gate_threshold}, {high_gate_threshold}."
        )
    weights = jnp.clip(jax.lax.stop_gradient(gate_weights), 0.0, 1.0)
    return jnp.clip(
        (weights - float(low_gate_threshold))
        / float(high_gate_threshold - low_gate_threshold),
        0.0,
        1.0,
    )


def composite_endpoint(
    gt_action: Array,
    predicted_action: Array,
    gate_weights: Array,
    *,
    low_gate_threshold: float = 0.3,
    high_gate_threshold: float = 0.7,
    steered_action_dim: int | None = None,
) -> tuple[Array, Array]:
    """Return one scalar-Gate endpoint between the frozen VLA action and GT."""

    if gt_action.ndim != 3 or gt_action.shape != predicted_action.shape:
        raise ValueError("composite endpoint requires matching [B, T, A] actions")
    if gate_weights.shape != (gt_action.shape[0],):
        raise ValueError("scalar gate_weights must have shape [B]")
    effective = three_region_effective_gate_weights(
        gate_weights,
        low_gate_threshold=low_gate_threshold,
        high_gate_threshold=high_gate_threshold,
    )
    weights = effective[:, None, None]
    target = weights * gt_action + (1.0 - weights) * predicted_action
    if steered_action_dim is not None:
        width = int(steered_action_dim)
        if not 0 < width <= gt_action.shape[-1]:
            raise ValueError(
                f"steered_action_dim must be in [1, {gt_action.shape[-1]}], got {width}"
            )
        target = jnp.concatenate(
            [target[..., :width], predicted_action[..., width:]], axis=-1
        )
    return target, effective


def bimanual_composite_endpoint(
    gt_action: Array,
    predicted_action: Array,
    gate_weights: Array,
    *,
    low_gate_threshold: float = 0.3,
    high_gate_threshold: float = 0.7,
) -> tuple[Array, Array]:
    """Steer the two physical wrists independently and preserve the VLA padding tail."""

    if gt_action.ndim != 3 or gt_action.shape != predicted_action.shape:
        raise ValueError("bimanual composite endpoint requires matching actions")
    validate_bimanual_action_dim(
        gt_action.shape[-1], field_name="bimanual composite endpoint action_dim"
    )
    if gate_weights.shape != (gt_action.shape[0], 2):
        raise ValueError("bimanual gate_weights must have shape [B, 2]")
    if not isinstance(gate_weights, jax.core.Tracer) and not bool(
        jnp.all(jnp.isfinite(gate_weights))
    ):
        raise ValueError("bimanual gate_weights must be finite")
    effective = three_region_effective_gate_weights(
        gate_weights,
        low_gate_threshold=low_gate_threshold,
        high_gate_threshold=high_gate_threshold,
    )
    physical_weights = jnp.concatenate(
        [
            jnp.repeat(effective[:, :1], LEFT_ACTION_SLICE.stop, axis=1),
            jnp.repeat(
                effective[:, 1:],
                RIGHT_ACTION_SLICE.stop - RIGHT_ACTION_SLICE.start,
                axis=1,
            ),
        ],
        axis=1,
    )[:, None, :]
    physical = physical_weights * gt_action[..., :STEERED_ACTION_DIM] + (
        1.0 - physical_weights
    ) * predicted_action[..., :STEERED_ACTION_DIM]
    target = jnp.concatenate(
        [physical, predicted_action[..., STEERED_ACTION_DIM:]], axis=-1
    )
    return target, effective


def bimanual_mse_per_sample(left: Array, right: Array) -> Array:
    """Return physical endpoint MSE independently for the fixed left and right wrists."""

    if left.ndim != 3 or left.shape != right.shape:
        raise ValueError("bimanual MSE requires matching actions")
    validate_bimanual_action_dim(
        left.shape[-1], field_name="bimanual MSE action_dim"
    )
    squared = jnp.square(
        left[..., :STEERED_ACTION_DIM] - right[..., :STEERED_ACTION_DIM]
    )
    return jnp.stack(
        [
            jnp.mean(squared[..., LEFT_ACTION_SLICE], axis=(1, 2)),
            jnp.mean(squared[..., RIGHT_ACTION_SLICE], axis=(1, 2)),
        ],
        axis=1,
    )


def _average_active_wrist_terms(
    left_term: Array,
    left_active: Array,
    right_term: Array,
    right_active: Array,
) -> Array:
    """Average wrist terms without counting a globally inactive wrist."""

    left_active = jnp.asarray(left_active)
    right_active = jnp.asarray(right_active)
    active_count = left_active.astype(left_term.dtype) + right_active.astype(
        left_term.dtype
    )
    total = jnp.where(left_active, left_term, 0.0) + jnp.where(
        right_active, right_term, 0.0
    )
    return total / jnp.maximum(active_count, 1.0)


def _bimanual_active_group_normalized_per_sample(
    penalty: Array, strength: Array
) -> tuple[Array, Array]:
    """Return a vector whose batch mean is the active group's weighted mean."""

    total_strength = jnp.sum(strength)
    active = total_strength > 0.0
    batch_size = jnp.asarray(penalty.shape[0], dtype=penalty.dtype)
    scale = jnp.where(
        active,
        batch_size / jnp.maximum(total_strength, jnp.finfo(penalty.dtype).tiny),
        0.0,
    )
    return strength * penalty * scale, active


def _bimanual_source_group_normalized_per_sample(
    penalty: Array,
    strength: Array,
    source_indices: Array,
) -> tuple[Array, Array]:
    """Normalize an active wrist group independently inside each present source."""

    source_indices = jnp.asarray(source_indices, dtype=jnp.int32)
    if source_indices.shape != (penalty.shape[0],):
        raise ValueError("source_indices must have shape [B]")
    same_source = source_indices[:, None] == source_indices[None, :]
    totals = jnp.sum(same_source * strength[None, :], axis=1)
    active_for_sample = totals > 0.0

    positions = jnp.arange(penalty.shape[0])
    first_position = jnp.min(
        jnp.where(same_source, positions[None, :], penalty.shape[0]), axis=1
    )
    first_in_source = positions == first_position
    active_sources = jnp.sum(
        (first_in_source & active_for_sample).astype(penalty.dtype)
    )
    batch_size = jnp.asarray(penalty.shape[0], dtype=penalty.dtype)
    normalized = (
        strength
        * penalty
        * batch_size
        / jnp.maximum(totals, jnp.finfo(penalty.dtype).tiny)
        / jnp.maximum(active_sources, 1.0)
    )
    return jnp.where(active_for_sample, normalized, 0.0), active_sources > 0.0


def _active_group_normalized_per_sample(penalty: Array, strength: Array) -> Array:
    """Scale an active Gate group so its batch mean equals its weighted group mean."""
    total_strength = jnp.sum(strength)
    batch_size = jnp.asarray(penalty.shape[0], dtype=penalty.dtype)
    scale = jnp.where(
        total_strength > 0.0,
        batch_size / jnp.maximum(total_strength, jnp.finfo(penalty.dtype).tiny),
        0.0,
    )
    return strength * penalty * scale


def gate_preference_ranking_loss_per_sample(
    decoded_action: Array,
    gt_action: Array,
    predicted_action: Array,
    gate_weights: Array,
    *,
    margin: float,
    high_gate_threshold: float = 0.7,
) -> Array:
    """Require confident high-Gate decodes to be closer to GT than pi0.5."""
    if margin < 0:
        raise ValueError(f"ranking margin must be non-negative, got {margin}.")
    mse_gt = jnp.mean(jnp.square(decoded_action - gt_action), axis=(1, 2))
    mse_pred = jnp.mean(jnp.square(decoded_action - predicted_action), axis=(1, 2))
    weights = jnp.clip(jax.lax.stop_gradient(gate_weights), 0.0, 1.0)
    penalty = jax.nn.relu(mse_gt - mse_pred + float(margin))
    strength = weights * (weights >= float(high_gate_threshold))
    return _active_group_normalized_per_sample(penalty, strength)


def low_gate_safety_loss_per_sample(
    decoded_action: Array,
    gt_action: Array,
    predicted_action: Array,
    gate_weights: Array,
    *,
    tolerance: float,
    low_gate_threshold: float = 0.3,
) -> Array:
    """Penalize low-Gate decodes that drift away from the frozen VLA endpoint."""
    if tolerance < 0:
        raise ValueError(f"low-gate safety tolerance must be non-negative, got {tolerance}.")
    del gt_action
    mse_pred = jnp.mean(jnp.square(decoded_action - predicted_action), axis=(1, 2))
    penalty = jax.nn.relu(mse_pred - float(tolerance))
    weights = jnp.clip(jax.lax.stop_gradient(gate_weights), 0.0, 1.0)
    strength = (1.0 - weights) * (weights <= float(low_gate_threshold))
    return _active_group_normalized_per_sample(penalty, strength)


def high_gate_repair_loss_per_sample(
    decoded_action: Array,
    gt_action: Array,
    predicted_action: Array,
    gate_weights: Array,
    *,
    margin: float,
    high_gate_threshold: float = 0.7,
) -> Array:
    """Require confident high-Gate decodes to beat the frozen pi0.5 baseline."""
    if margin < 0:
        raise ValueError(f"repair margin must be non-negative, got {margin}.")
    mse_gt = jnp.mean(jnp.square(decoded_action - gt_action), axis=(1, 2))
    mse_pi05_gt = jnp.mean(jnp.square(predicted_action - gt_action), axis=(1, 2))
    weights = jnp.clip(jax.lax.stop_gradient(gate_weights), 0.0, 1.0)
    penalty = jax.nn.relu(mse_gt - mse_pi05_gt + float(margin))
    strength = weights * (weights >= float(high_gate_threshold))
    return _active_group_normalized_per_sample(penalty, strength)


def gated_loss_components_per_sample(
    model: TactileConditionedFlowDecoder,
    x_base: Array,
    gt_action: Array,
    predicted_action: Array,
    t: Array,
    tactile_seq: Array,
    gate_weights: Array,
    *,
    state: Array | None = None,
    state_keep_mask: Array | None = None,
    gate_lambda: float,
    aux_decode_weight: float = 1.0,
    aux_decode_steps: int = 10,
    aux_decode_solver: FlowSolver = "euler",
    low_gate_safety_weight: float = 0.0,
    low_gate_safety_margin: float = 0.0,
    rank_weight: float = 0.0,
    rank_margin: float = 0.0,
    repair_weight: float = 0.0,
    repair_margin: float = 0.0,
    low_gate_threshold: float = 0.3,
    high_gate_threshold: float = 0.7,
    use_composite_endpoint: bool = False,
    composite_fm_target: str = "gated",
    composite_decode_target: str = "gated",
    loss_action_dim: int | None = None,
    supervision_mode: str | None = None,
) -> dict[str, Array]:
    validate_uniform_objective(
        loss_action_dim, supervision_mode,
        low_gate_safety_weight=low_gate_safety_weight,
        rank_weight=rank_weight, repair_weight=repair_weight,
    )
    if loss_action_dim is not None:
        if not use_composite_endpoint:
            raise ValueError("uniform supervision requires a composite objective")
        if composite_fm_target != "gated" or composite_decode_target != "gated":
            raise ValueError("uniform supervision cannot use independent legacy target switches")
        composite_fm_target = composite_decode_target = (
            "gated" if supervision_mode == "tactile_adaptive" else "gt"
        )
    if composite_fm_target not in ("gated", "gt"):
        raise ValueError(f"unsupported composite FM target: {composite_fm_target!r}")
    if composite_fm_target != "gated" and not use_composite_endpoint:
        raise ValueError("composite_fm_target requires a composite endpoint")
    if composite_decode_target not in ("gated", "gt"):
        raise ValueError(f"unsupported composite decode target: {composite_decode_target!r}")
    if composite_decode_target == "gt" and composite_fm_target != "gt":
        raise ValueError("composite_decode_target=gt requires composite_fm_target=gt")
    if low_gate_safety_weight < 0:
        raise ValueError(
            f"low-gate safety weight must be non-negative, got {low_gate_safety_weight}."
        )
    if low_gate_safety_margin < 0:
        raise ValueError(
            f"low-gate safety margin must be non-negative, got {low_gate_safety_margin}."
        )
    if rank_weight < 0:
        raise ValueError(f"ranking weight must be non-negative, got {rank_weight}.")
    if repair_weight < 0:
        raise ValueError(f"repair weight must be non-negative, got {repair_weight}.")

    effective_weights = three_region_effective_gate_weights(
        gate_weights,
        low_gate_threshold=low_gate_threshold,
        high_gate_threshold=high_gate_threshold,
    )
    steered_action_dim = (
        loss_action_dim if loss_action_dim is not None
        else (9 if use_composite_endpoint and gt_action.shape[-1] == 10 else None)
    )
    if use_composite_endpoint:
        target, _ = composite_endpoint(
            gt_action,
            predicted_action,
            gate_weights,
            low_gate_threshold=low_gate_threshold,
            high_gate_threshold=high_gate_threshold,
            steered_action_dim=steered_action_dim,
        )
        if composite_fm_target == "gt":
            # Uniform objectives set FM and decode together above. Historical
            # configs retain their independent FM endpoint for compatibility.
            target = gt_action
        composite_flow = flow_matching_loss_per_sample(
            model,
            x_base,
            target,
            t,
            tactile_seq,
            state=state,
            state_keep_mask=state_keep_mask,
            action_dimensions=loss_action_dim,
        )
        zeros = jnp.zeros_like(composite_flow)
        components = {
            "gt_fm": zeros,
            "vla_fm": zeros,
            "composite_fm": composite_flow,
            "low_safety": zeros,
            "decode": zeros,
            "rank": zeros,
            "repair": zeros,
        }
    else:
        flow_gt = flow_matching_loss_per_sample(
            model,
            x_base,
            gt_action,
            t,
            tactile_seq,
            state=state,
            state_keep_mask=state_keep_mask,
        )
        flow_pi05 = flow_matching_loss_per_sample(
            model,
            x_base,
            predicted_action,
            t,
            tactile_seq,
            state=state,
            state_keep_mask=state_keep_mask,
        )
        zeros = jnp.zeros_like(flow_gt)
        components = {
            "gt_fm": effective_weights * flow_gt,
            "vla_fm": float(gate_lambda) * (1.0 - effective_weights) * flow_pi05,
            "low_safety": zeros,
            "decode": zeros,
            "rank": zeros,
            "repair": zeros,
        }

    decoded = None
    if any(
        weight != 0.0
        for weight in (
            aux_decode_weight,
            low_gate_safety_weight,
            rank_weight,
            repair_weight,
        )
    ):
        decoded = decode_actions(
            model,
            x_base,
            tactile_seq,
            num_steps=aux_decode_steps,
            solver=aux_decode_solver,
            state=state,
            state_keep_mask=state_keep_mask,
            action_dimensions=loss_action_dim,
        )
    raw_weights = jnp.clip(jax.lax.stop_gradient(gate_weights), 0.0, 1.0)
    high_strength = raw_weights * (raw_weights >= float(high_gate_threshold))
    decoded_for_aux = (
        None
        if decoded is None
        else (
            decoded[..., :steered_action_dim]
            if steered_action_dim is not None
            else decoded
        )
    )
    gt_for_aux = (
        gt_action[..., :steered_action_dim]
        if steered_action_dim is not None
        else gt_action
    )
    predicted_for_aux = (
        predicted_action[..., :steered_action_dim]
        if steered_action_dim is not None
        else predicted_action
    )
    if aux_decode_weight != 0.0:
        assert decoded_for_aux is not None
        mse_gt = jnp.mean(jnp.square(decoded_for_aux - gt_for_aux), axis=(1, 2))
        if composite_decode_target == "gt":
            # GT-only supervision uses the same selected dimensions as FM;
            # historical all-GT checkpoints used all ten decode dimensions.
            components["decode"] = float(aux_decode_weight) * jnp.mean(
                jnp.square(decoded_for_aux - gt_for_aux) if loss_action_dim is not None
                else jnp.square(decoded - gt_action), axis=(1, 2)
            )
        elif use_composite_endpoint:
            mse_pred = jnp.mean(
                jnp.square(decoded_for_aux - predicted_for_aux), axis=(1, 2)
            )
            components["decode"] = float(aux_decode_weight) * (
                effective_weights * mse_gt
                + (1.0 - effective_weights) * mse_pred
            )
        else:
            components["decode"] = float(
                aux_decode_weight
            ) * _active_group_normalized_per_sample(mse_gt, high_strength)
    if low_gate_safety_weight != 0.0:
        assert decoded_for_aux is not None
        components["low_safety"] = float(low_gate_safety_weight) * low_gate_safety_loss_per_sample(
            decoded_for_aux,
            gt_for_aux,
            predicted_for_aux,
            gate_weights,
            tolerance=low_gate_safety_margin,
            low_gate_threshold=low_gate_threshold,
        )
    if rank_weight != 0.0:
        assert decoded_for_aux is not None
        components["rank"] = float(rank_weight) * gate_preference_ranking_loss_per_sample(
            decoded_for_aux,
            gt_for_aux,
            predicted_for_aux,
            gate_weights,
            margin=rank_margin,
            high_gate_threshold=high_gate_threshold,
        )
    if repair_weight != 0.0:
        assert decoded_for_aux is not None
        components["repair"] = float(repair_weight) * high_gate_repair_loss_per_sample(
            decoded_for_aux,
            gt_for_aux,
            predicted_for_aux,
            gate_weights,
            margin=repair_margin,
            high_gate_threshold=high_gate_threshold,
        )
    return components


def mixed_endpoint_mse(effective: Array, mse_gt: Array, mse_vla: Array) -> Array:
    """每腕按门控加权端点误差，返回每条样本的平均值。"""
    return jnp.mean(effective * mse_gt + (1.0 - effective) * mse_vla, axis=1)


def wrist_constraints(
    mse_gt: Array, mse_vla: Array, baseline: Array, gate_weights: Array,
    source_indices: Array | None, *,
    low_gate_threshold: float, high_gate_threshold: float,
    low_gate_safety_weight: float, low_gate_safety_margin: float,
    rank_weight: float, rank_margin: float, repair_weight: float, repair_margin: float,
) -> tuple[Array, Array, Array]:
    """TR-04 与共享模型使用的最近端点约束，输入为 [B, 腕数]。"""
    raw = jnp.clip(jax.lax.stop_gradient(gate_weights), 0.0, 1.0)
    low = (1.0 - raw) * (raw <= low_gate_threshold)
    high = raw * (raw >= high_gate_threshold)

    def reduce(penalty, strength):
        def wrist(i):
            if source_indices is None:
                return _bimanual_active_group_normalized_per_sample(penalty[:, i], strength[:, i])
            return _bimanual_source_group_normalized_per_sample(penalty[:, i], strength[:, i], source_indices)

        left, active = wrist(0)
        if penalty.shape[1] == 1:
            return left
        return _average_active_wrist_terms(left, active, *wrist(1))

    return (
        low_gate_safety_weight * reduce(jax.nn.relu(jnp.minimum(mse_gt, mse_vla) - low_gate_safety_margin), low),
        rank_weight * reduce(jax.nn.relu(mse_gt - mse_vla + rank_margin), high),
        repair_weight * reduce(jax.nn.relu(mse_gt - baseline + repair_margin), high),
    )


def bimanual_loss_components_per_sample(
    model: TactileConditionedFlowDecoder,
    x_base: Array,
    gt_action: Array,
    predicted_action: Array,
    t: Array,
    tactile_seq: Array,
    gate_weights: Array,
    *,
    state: Array | None = None,
    state_keep_mask: Array | None = None,
    source_indices: Array | None = None,
    gate_lambda: float = 1.0,
    aux_decode_weight: float = 1.0,
    aux_decode_steps: int = 10,
    aux_decode_solver: FlowSolver = "euler",
    low_gate_safety_weight: float = 0.0,
    low_gate_safety_margin: float = 0.0,
    rank_weight: float = 0.0,
    rank_margin: float = 0.0,
    repair_weight: float = 0.0,
    repair_margin: float = 0.0,
    low_gate_threshold: float = 0.3,
    high_gate_threshold: float = 0.7,
) -> dict[str, Array]:
    """Return one masked composite FM call plus independently gated wrist auxiliaries."""

    del gate_lambda
    if low_gate_safety_weight < 0:
        raise ValueError(
            f"low-gate safety weight must be non-negative, got {low_gate_safety_weight}."
        )
    if low_gate_safety_margin < 0:
        raise ValueError(
            f"low-gate safety margin must be non-negative, got {low_gate_safety_margin}."
        )
    if rank_weight < 0:
        raise ValueError(f"ranking weight must be non-negative, got {rank_weight}.")
    if repair_weight < 0:
        raise ValueError(f"repair weight must be non-negative, got {repair_weight}.")

    target, effective = bimanual_composite_endpoint(
        gt_action,
        predicted_action,
        gate_weights,
        low_gate_threshold=low_gate_threshold,
        high_gate_threshold=high_gate_threshold,
    )
    flow = masked_flow_matching_loss_per_sample(
        model,
        x_base,
        target,
        t,
        tactile_seq,
        state=state,
        state_keep_mask=state_keep_mask,
    )
    zeros = jnp.zeros_like(flow)
    low_safety_term = zeros
    decode_term = zeros
    rank_term = zeros
    repair_term = zeros

    needs_decode = any(
        weight != 0.0
        for weight in (
            aux_decode_weight,
            low_gate_safety_weight,
            rank_weight,
            repair_weight,
        )
    )
    if needs_decode:
        decoded = decode_bimanual_actions(
            model,
            x_base,
            tactile_seq,
            frozen_endpoint=predicted_action,
            num_steps=aux_decode_steps,
            solver=aux_decode_solver,
            state=state,
            state_keep_mask=state_keep_mask,
        )
        mse_gt = bimanual_mse_per_sample(decoded, gt_action)
        mse_vla = bimanual_mse_per_sample(decoded, predicted_action)
        decode_term = float(aux_decode_weight) * mixed_endpoint_mse(effective, mse_gt, mse_vla)
        low_safety_term, rank_term, repair_term = wrist_constraints(
            mse_gt, mse_vla, bimanual_mse_per_sample(predicted_action, gt_action),
            gate_weights, source_indices,
            low_gate_threshold=low_gate_threshold, high_gate_threshold=high_gate_threshold,
            low_gate_safety_weight=low_gate_safety_weight, low_gate_safety_margin=low_gate_safety_margin,
            rank_weight=rank_weight, rank_margin=rank_margin,
            repair_weight=repair_weight, repair_margin=repair_margin,
        )

    return {
        "gt_fm": zeros,
        "vla_fm": zeros,
        "composite_fm": flow,
        "low_safety": low_safety_term,
        "decode": decode_term,
        "rank": rank_term,
        "repair": repair_term,
    }


def gated_flow_matching_loss_per_sample(
    model: TactileConditionedFlowDecoder,
    x_base: Array,
    gt_action: Array,
    predicted_action: Array,
    t: Array,
    tactile_seq: Array,
    gate_weights: Array,
    **kwargs,
) -> Array:
    """Return the per-sample sum of the six FRS_Tact gated-v7 loss terms."""
    return sum(
        gated_loss_components_per_sample(
            model,
            x_base,
            gt_action,
            predicted_action,
            t,
            tactile_seq,
            gate_weights,
            **kwargs,
        ).values()
    )


@partial(
    nnx.jit,
    static_argnames=(
        "loss_mode",
        "composite_fm_target",
        "composite_decode_target",
        "loss_action_dim",
        "supervision_mode",
        "gate_lambda",
        "aux_decode_weight",
        "aux_decode_steps",
        "aux_decode_solver",
        "low_gate_safety_weight",
        "low_gate_safety_margin",
        "rank_weight",
        "rank_margin",
        "repair_weight",
        "repair_margin",
        "low_gate_threshold",
        "high_gate_threshold",
        "state_dropout_rate",
        "oracle_safe_mse_threshold",
        "oracle_repair_mse_threshold",
        "gate_classification_weight",
        "residual_loss_weight",
        "execute_loss_weight",
        "preserve_loss_weight",
    ),
)
def _train_step_jit(
    model: TactileConditionedFlowDecoder,
    optimizer: nnx.Optimizer,
    x_base: Array,
    gt_action: Array,
    predicted_action: Array,
    tactile_seq: Array,
    gate_weights: Array,
    key: Array,
    source_indices: Array | None = None,
    *,
    state: Array | None = None,
    state_dropout_rate: float = 0.0,
    loss_mode: str = "gt",
    composite_fm_target: str = "gated",
    composite_decode_target: str = "gated",
    loss_action_dim: int | None = None,
    supervision_mode: str | None = None,
    gate_lambda: float = 1.0,
    aux_decode_weight: float = 1.0,
    aux_decode_steps: int = 10,
    aux_decode_solver: FlowSolver = "euler",
    low_gate_safety_weight: float = 0.0,
    low_gate_safety_margin: float = 0.0,
    rank_weight: float = 0.0,
    rank_margin: float = 0.0,
    repair_weight: float = 0.0,
    repair_margin: float = 0.0,
    low_gate_threshold: float = 0.3,
    high_gate_threshold: float = 0.7,
    baseline_tokens: Array | None = None,
    oracle_safe_mse_threshold: float = 0.01,
    oracle_repair_mse_threshold: float = 0.03,
    gate_classification_weight: float = 1.0,
    residual_loss_weight: float = 1.0,
    execute_loss_weight: float = 1.0,
    preserve_loss_weight: float = 1.0,
) -> tuple[Array, dict[str, Array]]:
    if not 0.0 <= state_dropout_rate < 1.0:
        raise ValueError(f"state_dropout_rate must be in [0, 1), got {state_dropout_rate}.")
    time_key, state_key = jax.random.split(key)
    t = jax.random.uniform(time_key, (x_base.shape[0],), minval=0.0, maxval=1.0)
    state_keep_mask = None
    if model.config.state_conditioning:
        if state is None:
            raise ValueError("state is required when state_conditioning is enabled.")
        state_keep_mask = jax.random.bernoulli(
            state_key,
            p=1.0 - float(state_dropout_rate),
            shape=(x_base.shape[0],),
        )

    def loss_fn(candidate: TactileConditionedFlowDecoder) -> tuple[Array, dict[str, Array]]:
        if loss_mode == "gt":
            flow = flow_matching_loss_per_sample(
                candidate,
                x_base,
                gt_action,
                t,
                tactile_seq,
                state=state,
                state_keep_mask=state_keep_mask,
            )
            decode = jnp.zeros_like(flow)
            if aux_decode_weight != 0.0:
                decode = float(aux_decode_weight) * decode_mse_per_sample(
                    candidate,
                    x_base,
                    gt_action,
                    tactile_seq,
                    num_steps=aux_decode_steps,
                    solver=aux_decode_solver,
                    state=state,
                    state_keep_mask=state_keep_mask,
                )
            components = {
                name: jnp.asarray(0.0, dtype=flow.dtype) for name in LOSS_COMPONENT_NAMES
            }
            components["gt_fm"] = jnp.mean(flow)
            components["decode"] = jnp.mean(decode)
        elif loss_mode == "predicted":
            total = flow_matching_loss_per_sample(
                candidate,
                x_base,
                predicted_action,
                t,
                tactile_seq,
                state=state,
                state_keep_mask=state_keep_mask,
            )
            components = {name: jnp.asarray(0.0, dtype=total.dtype) for name in LOSS_COMPONENT_NAMES}
            components["vla_fm"] = jnp.mean(total)
        elif loss_mode == "gated":
            per_sample = gated_loss_components_per_sample(
                candidate,
                x_base,
                gt_action,
                predicted_action,
                t,
                tactile_seq,
                gate_weights,
                state=state,
                state_keep_mask=state_keep_mask,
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
            )
            components = {name: jnp.mean(per_sample[name]) for name in LOSS_COMPONENT_NAMES}
        elif loss_mode == COMPOSITE_GATED_LOSS_MODE:
            per_sample = gated_loss_components_per_sample(
                candidate,
                x_base,
                gt_action,
                predicted_action,
                t,
                tactile_seq,
                gate_weights,
                state=state,
                state_keep_mask=state_keep_mask,
                gate_lambda=0.0,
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
                use_composite_endpoint=True,
                composite_fm_target=composite_fm_target,
                composite_decode_target=composite_decode_target,
                loss_action_dim=loss_action_dim, supervision_mode=supervision_mode,
            )
            components = {
                name: jnp.mean(per_sample[name])
                for name in TRAIN_LOSS_COMPONENT_NAMES
            }
        elif loss_mode == LEARNED_RESIDUAL_GATED_LOSS_MODE:
            if baseline_tokens is None:
                raise ValueError(
                    "baseline_tokens are required for learned_residual_gated"
                )
            residual, gate_logits = candidate.predict_residual_gate(
                predicted_action,
                tactile_seq,
                baseline_tokens,
                state=state,
                state_keep_mask=state_keep_mask,
            )
            per_sample = learned_residual_gate_loss_components_per_sample(
                residual,
                gate_logits,
                predicted_action,
                gt_action,
                oracle_safe_mse_threshold=oracle_safe_mse_threshold,
                oracle_repair_mse_threshold=oracle_repair_mse_threshold,
            )
            weights = {
                "gate_classification": float(gate_classification_weight),
                "residual": float(residual_loss_weight),
                "execute": float(execute_loss_weight),
                "preserve": float(preserve_loss_weight),
            }
            components = {
                name: weights[name] * jnp.mean(per_sample[name])
                for name in weights
            }
        elif loss_mode == "bimanual_gated":
            per_sample = bimanual_loss_components_per_sample(
                candidate,
                x_base,
                gt_action,
                predicted_action,
                t,
                tactile_seq,
                gate_weights,
                state=state,
                state_keep_mask=state_keep_mask,
                source_indices=source_indices,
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
            )
            components = {
                name: jnp.mean(per_sample[name])
                for name in TRAIN_LOSS_COMPONENT_NAMES
            }
        else:
            raise ValueError(
                "loss_mode must be 'gt', 'predicted', 'gated', "
                f"'{COMPOSITE_GATED_LOSS_MODE}', "
                f"'{LEARNED_RESIDUAL_GATED_LOSS_MODE}', or 'bimanual_gated', "
                f"got {loss_mode!r}."
            )
        loss = sum(components.values())
        return loss, components

    (loss, components), gradients = nnx.value_and_grad(loss_fn, has_aux=True)(model)
    if _OPTIMIZER_UPDATE_REQUIRES_MODEL:
        optimizer.update(model, gradients)
    else:
        optimizer.update(gradients)
    return loss, components


def train_step(
    model: TactileConditionedFlowDecoder,
    optimizer: nnx.Optimizer,
    x_base: Array,
    gt_action: Array,
    predicted_action: Array,
    tactile_seq: Array,
    gate_weights: Array,
    key: Array,
    source_indices: Array | None = None,
    *,
    state: Array | None = None,
    state_dropout_rate: float = 0.0,
    loss_mode: str = "gt",
    composite_fm_target: str = "gated",
    composite_decode_target: str = "gated",
    loss_action_dim: int | None = None,
    supervision_mode: str | None = None,
    gate_lambda: float = 1.0,
    aux_decode_weight: float = 1.0,
    aux_decode_steps: int = 10,
    aux_decode_solver: FlowSolver = "euler",
    low_gate_safety_weight: float = 0.0,
    low_gate_safety_margin: float = 0.0,
    rank_weight: float = 0.0,
    rank_margin: float = 0.0,
    repair_weight: float = 0.0,
    repair_margin: float = 0.0,
    low_gate_threshold: float = 0.3,
    high_gate_threshold: float = 0.7,
    baseline_tokens: Array | None = None,
    oracle_safe_mse_threshold: float = 0.01,
    oracle_repair_mse_threshold: float = 0.03,
    gate_classification_weight: float = 1.0,
    residual_loss_weight: float = 1.0,
    execute_loss_weight: float = 1.0,
    preserve_loss_weight: float = 1.0,
    residual_bound: float | None = None,
) -> tuple[Array, dict[str, Array]]:
    """Validate host-side Gate contracts before the compiled optimizer update."""

    validate_uniform_objective(
        loss_action_dim, supervision_mode, low_gate_safety_weight=low_gate_safety_weight,
        rank_weight=rank_weight, repair_weight=repair_weight,
    )
    if loss_action_dim is not None and loss_mode != COMPOSITE_GATED_LOSS_MODE:
        raise ValueError("uniform supervision requires composite_gated")
    if composite_fm_target not in ("gated", "gt"):
        raise ValueError(f"unsupported composite FM target: {composite_fm_target!r}")
    if composite_fm_target != "gated" and loss_mode != COMPOSITE_GATED_LOSS_MODE:
        raise ValueError("composite_fm_target=gt requires composite_gated")
    if composite_decode_target not in ("gated", "gt"):
        raise ValueError(f"unsupported composite decode target: {composite_decode_target!r}")
    if composite_decode_target == "gt" and composite_fm_target != "gt":
        raise ValueError("composite_decode_target=gt requires composite_fm_target=gt")
    if loss_mode in ("gated", COMPOSITE_GATED_LOSS_MODE):
        host_gates = np.asarray(jax.device_get(gate_weights))
        if host_gates.shape != (x_base.shape[0],):
            raise ValueError("scalar gate_weights must have shape [B]")
        if np.any(~np.isfinite(host_gates)):
            raise ValueError("scalar gate_weights must be finite before optimizer update")
    elif loss_mode == "bimanual_gated":
        host_gates = np.asarray(jax.device_get(gate_weights))
        if np.any(~np.isfinite(host_gates)):
            raise ValueError(
                "bimanual gate_weights must be finite before optimizer update"
            )
        if source_indices is not None and source_indices.shape != (x_base.shape[0],):
            raise ValueError("source_indices must have shape [B]")
    elif loss_mode == LEARNED_RESIDUAL_GATED_LOSS_MODE:
        if model.config.output_mode != "learned_residual_gate":
            raise ValueError(
                "learned_residual_gated requires output_mode='learned_residual_gate'"
            )
        if baseline_tokens is None:
            raise ValueError(
                "baseline_tokens are required for learned_residual_gated"
            )
        if residual_bound is not None and not math.isclose(
            float(residual_bound), float(model.config.residual_bound)
        ):
            raise ValueError(
                "residual_bound must match the model config: "
                f"{residual_bound} != {model.config.residual_bound}"
            )
    return _train_step_jit(
        model,
        optimizer,
        x_base,
        gt_action,
        predicted_action,
        tactile_seq,
        gate_weights,
        key,
        source_indices,
        state=state,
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
        baseline_tokens=baseline_tokens,
        oracle_safe_mse_threshold=oracle_safe_mse_threshold,
        oracle_repair_mse_threshold=oracle_repair_mse_threshold,
        gate_classification_weight=gate_classification_weight,
        residual_loss_weight=residual_loss_weight,
        execute_loss_weight=execute_loss_weight,
        preserve_loss_weight=preserve_loss_weight,
    )


@partial(nnx.jit, static_argnames=("num_steps", "action_dimensions"))
def decode_euler(
    model: TactileConditionedFlowDecoder,
    x_base: Array,
    tactile_seq: Array,
    *,
    num_steps: int,
    state: Array | None = None,
    state_keep_mask: Array | None = None,
    action_dimensions: int | None = None,
    plan: Array | None = None,
) -> Array:
    x_base = project_action_dimensions(x_base, action_dimensions)
    if num_steps <= 0:
        raise ValueError(f"num_steps must be positive, got {num_steps}.")
    batch_size = x_base.shape[0]
    dt = jnp.asarray(1.0 / num_steps, dtype=jnp.float32)
    condition = model.encode_condition(tactile_seq, state, state_keep_mask, **({"plan": plan} if plan is not None else {}))

    def body(step: int, x_t: Array) -> Array:
        t = jnp.full((batch_size,), step * dt, dtype=jnp.float32)
        return x_t + dt * project_action_dimensions(
            model.velocity_from_condition(x_t, t, condition), action_dimensions
        )

    return jax.lax.fori_loop(0, num_steps, body, jnp.asarray(x_base, dtype=jnp.float32))


@partial(nnx.jit, static_argnames=("num_steps", "action_dimensions"))
def decode_fireflow(
    model: TactileConditionedFlowDecoder,
    x_base: Array,
    tactile_seq: Array,
    *,
    num_steps: int,
    state: Array | None = None,
    state_keep_mask: Array | None = None,
    action_dimensions: int | None = None,
    plan: Array | None = None,
) -> Array:
    x_base = project_action_dimensions(x_base, action_dimensions)
    condition = model.encode_condition(tactile_seq, state, state_keep_mask, **({"plan": plan} if plan is not None else {}))
    return fireflow_integrate_velocity(
        lambda x, t: project_action_dimensions(
            model.velocity_from_condition(x, t, condition), action_dimensions
        ),
        x_base,
        num_steps=num_steps,
    )


def restore_bimanual_frozen_tail(
    decoded: Array,
    frozen_endpoint: Array,
) -> Array:
    """Restore the non-physical endpoint after physical-only integration."""

    if decoded.shape != frozen_endpoint.shape:
        raise ValueError("bimanual decoded and frozen endpoint shapes must match")
    validate_bimanual_action_dim(
        decoded.shape[-1], field_name="bimanual decoded action_dim"
    )
    if decoded.shape[-1] == STEERED_ACTION_DIM:
        return decoded
    return jnp.concatenate(
        (
            decoded[..., :STEERED_ACTION_DIM],
            frozen_endpoint[..., STEERED_ACTION_DIM:],
        ),
        axis=-1,
    )


def _bimanual_velocity_from_condition(
    model: TactileConditionedFlowDecoder,
    x_t: Array,
    t: Array,
    condition: Array,
) -> Array:
    canonical_input = project_bimanual_action_for_model(x_t)
    velocity = model.velocity_from_condition(canonical_input, t, condition)
    return project_bimanual_action_for_model(velocity)


@partial(nnx.jit, static_argnames=("num_steps",))
def decode_bimanual_euler(
    model: TactileConditionedFlowDecoder,
    x_base: Array,
    tactile_seq: Array,
    frozen_endpoint: Array,
    *,
    num_steps: int,
    state: Array | None = None,
    state_keep_mask: Array | None = None,
) -> Array:
    if num_steps <= 0:
        raise ValueError(f"num_steps must be positive, got {num_steps}.")
    canonical_base = project_bimanual_action_for_model(x_base)
    batch_size = canonical_base.shape[0]
    dt = jnp.asarray(1.0 / num_steps, dtype=jnp.float32)
    condition = model.encode_condition(tactile_seq, state, state_keep_mask)

    def body(step: int, x_t: Array) -> Array:
        t = jnp.full((batch_size,), step * dt, dtype=jnp.float32)
        velocity = _bimanual_velocity_from_condition(model, x_t, t, condition)
        return x_t + dt * velocity

    decoded = jax.lax.fori_loop(0, num_steps, body, canonical_base)
    return restore_bimanual_frozen_tail(decoded, frozen_endpoint)


@partial(nnx.jit, static_argnames=("num_steps",))
def decode_bimanual_fireflow(
    model: TactileConditionedFlowDecoder,
    x_base: Array,
    tactile_seq: Array,
    frozen_endpoint: Array,
    *,
    num_steps: int,
    state: Array | None = None,
    state_keep_mask: Array | None = None,
) -> Array:
    canonical_base = project_bimanual_action_for_model(x_base)
    condition = model.encode_condition(tactile_seq, state, state_keep_mask)
    decoded = fireflow_integrate_velocity(
        lambda x, t: _bimanual_velocity_from_condition(
            model, x, t, condition
        ),
        canonical_base,
        num_steps=num_steps,
    )
    return restore_bimanual_frozen_tail(decoded, frozen_endpoint)


def decode_bimanual_actions(
    model: TactileConditionedFlowDecoder,
    x_base: Array,
    tactile_seq: Array,
    *,
    frozen_endpoint: Array,
    num_steps: int,
    solver: FlowSolver = "euler",
    state: Array | None = None,
    state_keep_mask: Array | None = None,
) -> Array:
    """Decode only physical dimensions, then restore the frozen VLA tail."""

    if x_base.shape != frozen_endpoint.shape:
        raise ValueError("bimanual base and frozen endpoint shapes must match")
    if solver == "euler":
        return decode_bimanual_euler(
            model,
            x_base,
            tactile_seq,
            frozen_endpoint,
            num_steps=num_steps,
            state=state,
            state_keep_mask=state_keep_mask,
        )
    if solver == "fireflow":
        return decode_bimanual_fireflow(
            model,
            x_base,
            tactile_seq,
            frozen_endpoint,
            num_steps=num_steps,
            state=state,
            state_keep_mask=state_keep_mask,
        )
    raise ValueError(f"solver must be 'euler' or 'fireflow', got {solver!r}.")


def decode_actions(
    model: TactileConditionedFlowDecoder,
    x_base: Array,
    tactile_seq: Array,
    *,
    num_steps: int,
    solver: FlowSolver = "euler",
    state: Array | None = None,
    state_keep_mask: Array | None = None,
    action_dimensions: int | None = None,
    plan: Array | None = None,
) -> Array:
    if solver == "euler":
        return decode_euler(
            model,
            x_base,
            tactile_seq,
            num_steps=num_steps,
            state=state,
            state_keep_mask=state_keep_mask,
            action_dimensions=action_dimensions,
            plan=plan,
        )
    if solver == "fireflow":
        return decode_fireflow(
            model,
            x_base,
            tactile_seq,
            num_steps=num_steps,
            state=state,
            state_keep_mask=state_keep_mask,
            action_dimensions=action_dimensions,
            plan=plan,
        )
    raise ValueError(f"solver must be 'euler' or 'fireflow', got {solver!r}.")


def resolve_peak_learning_rate(
    learning_rate: float,
    *,
    model_dim: int,
    lr_reference_dim: int | None,
) -> float:
    if lr_reference_dim is None:
        return learning_rate
    if lr_reference_dim <= 0:
        raise ValueError(f"lr_reference_dim must be positive when set, got {lr_reference_dim}.")
    return learning_rate * math.sqrt(lr_reference_dim / model_dim)


def make_learning_rate_schedule(
    *,
    learning_rate: float,
    warmup_steps: int,
    total_steps: int,
    min_learning_rate_ratio: float = 0.1,
    cosine_decay: bool = True,
) -> optax.Schedule | float:
    if total_steps <= 0:
        raise ValueError(f"total_steps must be positive, got {total_steps}.")
    if warmup_steps < 0:
        raise ValueError(f"warmup_steps must be non-negative, got {warmup_steps}.")
    if not 0.0 <= min_learning_rate_ratio <= 1.0:
        raise ValueError(
            f"min_learning_rate_ratio must be in [0, 1], got {min_learning_rate_ratio}."
        )

    end_value = learning_rate * min_learning_rate_ratio
    if not cosine_decay:
        if warmup_steps <= 0:
            return learning_rate
        return optax.warmup_constant_schedule(
            init_value=0.0,
            peak_value=learning_rate,
            warmup_steps=warmup_steps,
        )

    if warmup_steps > 0:
        return optax.warmup_cosine_decay_schedule(
            init_value=0.0,
            peak_value=learning_rate,
            warmup_steps=warmup_steps,
            decay_steps=total_steps,
            end_value=end_value,
        )
    if min_learning_rate_ratio == 1.0:
        return learning_rate
    return optax.cosine_decay_schedule(
        init_value=learning_rate,
        decay_steps=total_steps,
        alpha=min_learning_rate_ratio,
    )


def make_optimizer(
    model: TactileConditionedFlowDecoder,
    *,
    learning_rate: float,
    weight_decay: float,
    grad_clip_norm: float | None = 1.0,
    warmup_steps: int = 0,
    total_steps: int = 1,
    min_learning_rate_ratio: float = 0.1,
    cosine_decay: bool = True,
) -> nnx.Optimizer:
    if grad_clip_norm is not None and grad_clip_norm <= 0:
        raise ValueError(f"grad_clip_norm must be positive when set, got {grad_clip_norm}.")
    lr = make_learning_rate_schedule(
        learning_rate=learning_rate,
        warmup_steps=warmup_steps,
        total_steps=total_steps,
        min_learning_rate_ratio=min_learning_rate_ratio,
        cosine_decay=cosine_decay,
    )
    adamw = optax.adamw(lr, weight_decay=weight_decay)
    transform = (
        optax.chain(optax.clip_by_global_norm(grad_clip_norm), adamw)
        if grad_clip_norm is not None
        else adamw
    )
    return nnx.Optimizer(model, transform, wrt=nnx.Param)
