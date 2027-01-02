"""TacFRS 在所选动作通道上计算损失，不计 VLA 填充或空闲臂维度。"""

from collections.abc import Mapping
from typing import Any

import jax
import jax.numpy as jnp
from flax import nnx

from train.pi05_frs.utils import model as flow
from train.pi05_frs.utils.joint import MaskedResidual, active_mse
from train.pi05_frs.utils.objective_schema import endpoint_weight, time_alignment
from utils.tacfrs import TRSpec
from utils.tr_decoder import TactileConditionedFlowDecoder


def loss_components(
    model: TactileConditionedFlowDecoder,
    batch: Mapping[str, jax.Array],
    *,
    spec: TRSpec,
    training: Mapping[str, Any],
    u: jax.Array,
    keep: jax.Array,
) -> dict[str, jax.Array]:
    """每个样本仅用一个条件计算一次损失。u 是流时间，k 是对齐模式的执行位置。"""
    aligned = time_alignment(spec, training)
    a, gt = batch["vla"], batch["gt"]
    if gt.shape != a.shape or gt.shape[-1] != spec.action_dim:
        raise ValueError("示范和 VLA 必须匹配同一紧凑动作块")
    active = batch.get("action_mask")
    if active is not None:
        if not aligned or spec != TRSpec("TR-07-residual", 2, 10, "full") or active.shape != (len(a), 20):
            raise ValueError("共享掩码仅适用于时间对齐的双臂 20 维 residual full")
        model = MaskedResidual(model, active)

    def mse(error):
        return jnp.mean(jnp.square(error)) if active is None else active_mse(error, active)

    if aligned:
        selected = (jnp.arange(a.shape[0]), batch["k"])
        tactile = batch["live_tactile"] if spec.uses_tactile else None
        state = batch["live_state"]
    else:
        selected = slice(None)
        tactile, state = batch["tactile"], batch["state"]

    if spec.predicts_delta:
        target = gt - a
    else:
        # Gate 对照组仅从当前触觉相对轨迹首帧的变化计算逐腕权重。
        gate = batch["live_gate"]
        if gate.shape != (gt.shape[0], spec.num_arms):
            raise ValueError("门控维度与 TR 配置不一致")
        gate = flow.three_region_effective_gate_weights(
            gate, low_gate_threshold=training.get("rank_low_gate_threshold", 0.3),
            high_gate_threshold=training.get("rank_high_gate_threshold", 0.7),
        )
        w = jnp.repeat(gate, spec.output_dim_per_arm, axis=1)[:, None, :]
        target = w * gt + (1 - w) * a

    def endpoint(prediction):
        pred = prediction[selected]
        if spec.predicts_delta:
            return mse(pred - target[selected])

        def wrist_mse(reference):
            error = (pred - reference[selected]).reshape(-1, spec.num_arms, spec.output_dim_per_arm)
            return jnp.mean(jnp.square(error), axis=-1)

        return jnp.mean(flow.mixed_endpoint_mse(gate, wrist_mse(gt), wrist_mse(a)))

    if not spec.uses_flow:
        pred = model.predict_direct_residual(a, tactile, state, keep)
        return {f"row_{spec.output_target}": endpoint(pred)}

    base = batch["flow_base"]
    if gt.shape != base.shape:
        raise ValueError("TR-07 系列的初态必须匹配紧凑动作块")
    plan_args = {"plan": a} if spec.uses_plan_condition else {}
    t = u[:, None, None]
    x = (1 - t) * base + t * target
    velocity = model(x, u, tactile, state=state, state_keep_mask=keep, **plan_args)
    fm = mse(velocity[selected] - (target - base)[selected])
    weight = endpoint_weight(spec, training)
    decode = jnp.zeros_like(fm)
    if weight:
        decoded = flow.decode_actions(
            model, base, tactile, state=state, state_keep_mask=keep,
            num_steps=training.get("aux_decode_steps", 10),
            solver=training.get("aux_decode_solver", "fireflow"), **plan_args,
        )
        decode = weight * endpoint(decoded)
    if aligned:
        return {"row_fm": fm, "row_decode": decode}
    return {"fm": fm, "decode": decode}


def make_train_step(spec: TRSpec, training: Mapping[str, Any], state_dropout_rate: float):
    """构造由训练循环统一编译的更新。"""
    def step(model, optimizer, batch, key):
        time_key, state_key = jax.random.split(key)
        shape = (batch["vla"].shape[0],)
        u = jax.random.uniform(time_key, shape)
        keep = jax.random.bernoulli(state_key, 1.0 - state_dropout_rate, shape)

        def objective(candidate):
            parts = loss_components(candidate, batch, spec=spec, training=training, u=u, keep=keep)
            return sum(parts.values()), parts

        (total, parts), grads = nnx.value_and_grad(objective, has_aux=True)(model)
        if flow._OPTIMIZER_UPDATE_REQUIRES_MODEL:
            optimizer.update(model, grads)
        else:
            optimizer.update(grads)
        return {"total": total, **parts}

    return step
