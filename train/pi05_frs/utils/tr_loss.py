"""单任务 TacFRS 在所选动作通道上计算损失，不计 VLA 填充维度。"""

from collections.abc import Mapping
from typing import Any

import jax
import jax.numpy as jnp
from flax import nnx

from train.pi05_frs.utils import model as flow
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
    """返回已加权的各项均值。u 为流时间，k 是独立抽样的执行位置。"""
    a, gt = batch["vla"], batch["gt"]
    state, tactile = batch["state"], batch["tactile"]
    if spec.residual:
        delta, logits = model.predict_residual_gate(
            a, tactile, batch["baseline"], state=state, state_keep_mask=keep
        )
        terms = flow.learned_residual_gate_loss_components_per_sample(
            delta, logits, a, gt,
            oracle_safe_mse_threshold=training.get("oracle_safe_mse_threshold", 0.01),
            oracle_repair_mse_threshold=training.get("oracle_repair_mse_threshold", 0.03),
        )
        weights = {
            "gate_classification": training.get("gate_classification_weight", 1.0),
            "residual": training.get("residual_loss_weight", 1.0),
            "execute": training.get("execute_loss_weight", 4.0),
            "preserve": training.get("preserve_loss_weight", 4.0),
        }
        return {name: weights[name] * jnp.mean(value) for name, value in terms.items()}

    decode_weight = training.get("aux_decode_weight", 4.0)
    steps = training.get("aux_decode_steps", 10)
    solver = training.get("aux_decode_solver", "fireflow")
    if spec.aligned:
        # 整块和实时行共用同一初态、计划、流时间与状态丢弃掩码。
        target = gt - a
        beta = training.get("sampled_step_weight", 0.5)
        rows = jnp.arange(a.shape[0]), batch["k"]
        tactile = tactile if spec.uses_tactile else None
        live = batch["live_tactile"] if spec.uses_tactile else None
        live_state = batch["live_state"]
        if not spec.uses_flow:
            pred0 = model.predict_direct_residual(a, tactile, state, keep)
            predk = model.predict_direct_residual(a, live, live_state, keep)
            return {
                "residual": (1 - beta) * jnp.mean(jnp.square(pred0 - target)),
                "row_residual": beta * jnp.mean(jnp.square(predk[rows] - target[rows])),
            }
        base = batch["flow_base"]
        if gt.shape != a.shape or gt.shape != base.shape or gt.shape[-1] != spec.action_dim:
            raise ValueError("TR-07 的示范、VLA 和初态必须匹配同一紧凑动作块")
        plan_args = {"plan": a} if spec.uses_plan_condition else {}
        opts = dict(state_keep_mask=keep, num_steps=steps, solver=solver, **plan_args)
        fm = flow.flow_matching_loss_per_sample(
            model, base, target, u, tactile, state=state, state_keep_mask=keep, **plan_args,
        )
        end = flow.decode_actions(model, base, tactile, state=state, **opts)
        time = u[:, None, None]
        x = (1 - time) * base + time * target
        live_v = model(x, u, live, state=live_state, state_keep_mask=keep, **plan_args)[rows]
        live_end = flow.decode_actions(model, base, live, state=live_state, **opts)[rows]
        return {
            "fm": (1 - beta) * jnp.mean(fm),
            "decode": (1 - beta) * decode_weight * jnp.mean(jnp.square(end - target)),
            "row_fm": beta * jnp.mean(jnp.square(live_v - (target - base)[rows])),
            "row_decode": beta * decode_weight * jnp.mean(jnp.square(live_end - target[rows])),
        }

    z = batch["z"]
    if spec.tr_version == "TR-01":
        gt_loss = flow.gt_supervised_loss_per_sample(
            model, z, gt, u, tactile, state=state, state_keep_mask=keep,
            aux_decode_weight=decode_weight, aux_decode_steps=steps, aux_decode_solver=solver,
        )
        return {"gt_loss": jnp.mean(gt_loss)}
    if spec.tr_version == "TR-02":
        vla_loss = flow.flow_matching_loss_per_sample(
            model, z, a, u, tactile, state=state, state_keep_mask=keep,
        )
        return {"vla_fm": jnp.mean(vla_loss)}

    low = training.get("rank_low_gate_threshold", 0.3)
    high = training.get("rank_high_gate_threshold", 0.7)
    n, d = spec.num_arms, spec.output_dim_per_arm

    def wrist_mse(x, y):
        return jnp.mean(jnp.square(x - y).reshape(x.shape[0], -1, n, d), axis=(1, 3))

    gates = batch["gate"]
    if gates.shape != (gt.shape[0], n) or gt.shape[-1] != spec.action_dim:
        raise ValueError("门控和紧凑动作维度与 TR 配置不一致")
    g = flow.three_region_effective_gate_weights(
        gates, low_gate_threshold=low, high_gate_threshold=high,
    )
    w = jnp.repeat(g, d, axis=1)[:, None, :]
    target = w * gt + (1 - w) * a
    fm = flow.flow_matching_loss_per_sample(
        model, z, target, u, tactile, state=state, state_keep_mask=keep,
    )
    decoded = flow.decode_actions(
        model, z, tactile, state=state, state_keep_mask=keep, num_steps=steps, solver=solver,
    )
    e_gt, e_vla = wrist_mse(decoded, gt), wrist_mse(decoded, a)
    end = decode_weight * flow.mixed_endpoint_mse(g, e_gt, e_vla)
    safety, rank, repair = flow.wrist_constraints(
        e_gt, e_vla, wrist_mse(a, gt), gates, batch.get("source"),
        low_gate_threshold=low, high_gate_threshold=high,
        low_gate_safety_weight=training.get("low_gate_safety_weight", 0.5),
        low_gate_safety_margin=training.get("low_gate_safety_margin", 0.03),
        rank_weight=training.get("rank_weight", 4.0), rank_margin=training.get("rank_margin", 0.0),
        repair_weight=training.get("repair_weight", 2.0), repair_margin=training.get("repair_margin", 0.0),
    )
    terms = {"fm": fm, "decode": end, "low_safety": safety, "rank": rank, "repair": repair}
    return {key: jnp.mean(value) for key, value in terms.items()}


def make_train_step(spec: TRSpec, training: Mapping[str, Any], state_dropout_rate: float):
    """共享两个分支的流时间与状态丢弃掩码，位置抽样由数据端独立完成。"""
    @nnx.jit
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
