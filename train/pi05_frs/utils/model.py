"""TR-07 系列与 shared-v1 共用的流匹配、积分和优化器。"""

from __future__ import annotations

import inspect
import math
from functools import partial
from typing import Literal

import jax
import jax.numpy as jnp
import optax
from flax import nnx

from utils.tr_decoder import (
    DEFAULT_GRU_HIDDEN_DIM as DEFAULT_GRU_HIDDEN_DIM,
    DEFAULT_RESNET_EMBEDDING_DIM as DEFAULT_RESNET_EMBEDDING_DIM,
    DECODER_INPUT_VERSION as DECODER_INPUT_VERSION,
    DecoderConfig as DecoderConfig,
    TactileConditionedFlowDecoder,
)
from train.pi05_frs.utils.bimanual_schema import (
    LEFT_ACTION_SLICE, RIGHT_ACTION_SLICE, STEERED_ACTION_DIM, validate_bimanual_action_dim,
)
from train.pi05_frs.utils.integration import fireflow_integrate_velocity

Array = jax.Array
FlowSolver = Literal["euler", "fireflow"]
_OPTIMIZER_UPDATE_REQUIRES_MODEL = "model" in inspect.signature(nnx.Optimizer.update).parameters


def flow_matching_loss_per_sample(
    model: TactileConditionedFlowDecoder,
    x_base: Array,
    target: Array,
    t: Array,
    tactile_seq: Array,
    *,
    state: Array | None = None,
    state_keep_mask: Array | None = None,
    plan: Array | None = None,
) -> Array:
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
    residual = predicted_velocity - target_velocity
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
    """共享模型使用的最近端点约束，输入为 [B, 腕数]。"""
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


@partial(nnx.jit, static_argnames=("num_steps",))
def decode_euler(
    model: TactileConditionedFlowDecoder,
    x_base: Array,
    tactile_seq: Array,
    *,
    num_steps: int,
    state: Array | None = None,
    state_keep_mask: Array | None = None,
    plan: Array | None = None,
) -> Array:
    if num_steps <= 0:
        raise ValueError(f"num_steps must be positive, got {num_steps}.")
    batch_size = x_base.shape[0]
    dt = jnp.asarray(1.0 / num_steps, dtype=jnp.float32)
    condition = model.encode_condition(tactile_seq, state, state_keep_mask, **({"plan": plan} if plan is not None else {}))

    def body(step: int, x_t: Array) -> Array:
        t = jnp.full((batch_size,), step * dt, dtype=jnp.float32)
        return x_t + dt * model.velocity_from_condition(x_t, t, condition)

    return jax.lax.fori_loop(0, num_steps, body, jnp.asarray(x_base, dtype=jnp.float32))


@partial(nnx.jit, static_argnames=("num_steps",))
def decode_fireflow(
    model: TactileConditionedFlowDecoder,
    x_base: Array,
    tactile_seq: Array,
    *,
    num_steps: int,
    state: Array | None = None,
    state_keep_mask: Array | None = None,
    plan: Array | None = None,
) -> Array:
    condition = model.encode_condition(tactile_seq, state, state_keep_mask, **({"plan": plan} if plan is not None else {}))
    return fireflow_integrate_velocity(
        lambda x, t: model.velocity_from_condition(x, t, condition),
        x_base,
        num_steps=num_steps,
        # 首步在 scan 外。仅对实测的 BF16 十步训练图展开其余步骤，控制编译规模。
        unroll=num_steps - 1 if num_steps == 10 and model.blocks[0].fc1.dtype == jnp.bfloat16 else 1,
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
