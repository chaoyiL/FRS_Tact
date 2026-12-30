"""单任务 TacFRS 在所选动作通道上计算损失，不计 VLA 填充维度。"""

from collections.abc import Mapping
from typing import Any

import jax
import jax.numpy as jnp
from flax import nnx

from train.pi05_frs.utils import model as flow
from train.pi05_frs.utils.objective_schema import live_supervision
from utils.tacfrs import TRSpec
from utils.tr_decoder import TactileConditionedFlowDecoder


def sampled_step_weight(spec: TRSpec, training: Mapping[str, Any]) -> float:
    """残差版默认只监督执行行，原版 TR-07 默认两路等权。"""
    if not spec.aligned:
        return 0.0
    return training.get("sampled_step_weight", 1.0 if spec.predicts_delta else 0.5)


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
    live_scope = live_supervision(spec, training)
    a, gt = batch["vla"], batch["gt"]
    beta = sampled_step_weight(spec, training)
    state, tactile = (batch["state"], batch["tactile"]) if beta < 1 else (None, None)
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

    if gt.shape != a.shape or gt.shape[-1] != spec.action_dim:
        raise ValueError("示范和 VLA 必须匹配同一紧凑动作块")
    low = training.get("rank_low_gate_threshold", 0.3)
    high = training.get("rank_high_gate_threshold", 0.7)
    n, d = spec.num_arms, spec.output_dim_per_arm

    def effective_gate(raw):
        if raw.shape != (gt.shape[0], n):
            raise ValueError("门控维度与 TR 配置不一致")
        return flow.three_region_effective_gate_weights(
            raw, low_gate_threshold=low, high_gate_threshold=high,
        )

    def wrist_mse(x, y):
        # 同时支持整块 [B,H,A] 和抽中行 [B,A]。
        return jnp.mean(jnp.square(x - y).reshape(x.shape[0], -1, n, d), axis=(1, 3))

    def flow_target(g):
        if spec.predicts_delta:
            return gt - a
        w = jnp.repeat(g, d, axis=1)[:, None, :]
        return w * gt + (1 - w) * a

    gate = effective_gate(batch["gate"]) if spec.uses_tactile_gate else None
    if spec.tr_version == "TR-04":
        z = batch["z"]
        target = flow_target(gate)
        fm = flow.flow_matching_loss_per_sample(
            model, z, target, u, tactile, state=state, state_keep_mask=keep,
        )
        decoded = flow.decode_actions(
            model, z, tactile, state=state, state_keep_mask=keep, num_steps=steps, solver=solver,
        )
        e_gt, e_vla = wrist_mse(decoded, gt), wrist_mse(decoded, a)
        end = decode_weight * flow.mixed_endpoint_mse(gate, e_gt, e_vla)
        safety, rank, repair = flow.wrist_constraints(
            e_gt, e_vla, wrist_mse(a, gt), batch["gate"], batch.get("source"),
            low_gate_threshold=low, high_gate_threshold=high,
            low_gate_safety_weight=training.get("low_gate_safety_weight", 0.5),
            low_gate_safety_margin=training.get("low_gate_safety_margin", 0.03),
            rank_weight=training.get("rank_weight", 4.0), rank_margin=training.get("rank_margin", 0.0),
            repair_weight=training.get("repair_weight", 2.0), repair_margin=training.get("repair_margin", 0.0),
        )
        terms = {"fm": fm, "decode": end, "low_safety": safety, "rank": rank, "repair": repair}
        return {key: jnp.mean(value) for key, value in terms.items()}

    # 两版 TR-07 共用时间对齐、初态和条件分派。Gate 仅用于原版的监督。
    rows = jnp.arange(a.shape[0]), batch["k"]
    if not spec.uses_tactile:
        tactile = None
    live = batch["live_tactile"] if spec.uses_tactile else None
    live_state = batch["live_state"]
    live_gate = effective_gate(batch["live_gate"]) if spec.uses_tactile_gate else None

    def endpoint(pred, demo, plan, g):
        if spec.predicts_delta:
            return jnp.mean(jnp.square(pred - (demo - plan)))
        return jnp.mean(flow.mixed_endpoint_mse(g, wrist_mse(pred, demo), wrist_mse(pred, plan)))

    terms = {}
    if not spec.uses_flow:
        key = spec.output_target
        if beta < 1:
            pred0 = model.predict_direct_residual(a, tactile, state, keep)
            terms[key] = (1 - beta) * endpoint(pred0, gt, a, gate)
        predk = model.predict_direct_residual(a, live, live_state, keep)
        terms[f"row_{key}"] = beta * endpoint(predk[rows], gt[rows], a[rows], live_gate)
        return terms

    base = batch["flow_base"]
    if gt.shape != base.shape:
        raise ValueError("TR-07 的初态必须匹配紧凑动作块")
    target = live_target = flow_target(gate)
    if spec.uses_tactile_gate:
        # 双向注意力会读取整块，所以实时 Gate 只替换抽中的行。
        wk = jnp.repeat(live_gate, d, axis=1)
        live_target = target.at[rows].set(wk * gt[rows] + (1 - wk) * a[rows])

    def predict(initial, goal, times, tokens, states, mask, plan):
        plan_args = {"plan": plan} if spec.uses_plan_condition else {}
        t = times[:, None, None]
        x = (1 - t) * initial + t * goal
        velocity = model(x, times, tokens, state=states, state_keep_mask=mask, **plan_args)
        decoded = None
        if decode_weight:
            decoded = flow.decode_actions(
                model, initial, tokens, state=states, state_keep_mask=mask,
                num_steps=steps, solver=solver, **plan_args,
            )
        return velocity, decoded

    if beta < 1 and training.get("bf16", False) and spec.predicts_delta and spec.uses_tactile:
        # 两路样本共用流时间、状态丢弃掩码与动作初态，按批次拼接后独立计算损失。
        velocity, decoded = predict(
            jnp.concatenate((base, base)), jnp.concatenate((target, live_target)),
            jnp.concatenate((u, u)), jnp.concatenate((tactile, live)),
            jnp.concatenate((state, live_state)), jnp.concatenate((keep, keep)),
            jnp.concatenate((a, a)) if spec.uses_plan_condition else None,
        )
        start_v, live_v = jnp.split(velocity, 2)
        if decode_weight:
            end, live_end = jnp.split(decoded, 2)
    else:
        if beta < 1:
            start_v, end = predict(base, target, u, tactile, state, keep, a)
        live_v, live_end = predict(base, live_target, u, live, live_state, keep, a)

    if beta < 1:
        fm = jnp.mean(jnp.square(start_v - (target - base)), axis=(1, 2))
        terms["fm"] = (1 - beta) * jnp.mean(fm)
        terms["decode"] = ((1 - beta) * decode_weight * endpoint(end, gt, a, gate)
                           if decode_weight else jnp.zeros_like(terms["fm"]))
    selected = rows if live_scope == "row" else slice(None)
    terms["row_fm"] = beta * jnp.mean(jnp.square(live_v[selected] - (live_target - base)[selected]))
    terms["row_decode"] = (
        beta * decode_weight * endpoint(live_end[selected], gt[selected], a[selected], live_gate)
        if decode_weight else jnp.zeros_like(terms["row_fm"])
    )
    return terms


def make_train_step(spec: TRSpec, training: Mapping[str, Any], state_dropout_rate: float):
    """构造由训练循环统一编译的更新。每个样本的两路监督共用流时间与状态丢弃掩码。"""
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
