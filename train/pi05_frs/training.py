"""单任务 TacFRS 训练及离线验证。仅消费冻结的 VLA 计划和逐帧观测。"""

from __future__ import annotations

import csv
import copy
import dataclasses
import json
import math
import os
from collections import deque
from collections.abc import Mapping
from functools import partial
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from train.pi05_frs.pi05_cache.cache import MultiCachedPairs
from train.pi05_frs.tools.train_frs import (
    resolve_local_path, resolve_url_or_local_path, resolved_dataset_sources, source_cache_dir,
)
from train.pi05_frs.utils import checkpoint, model as flow
from train.pi05_frs.utils.data import CachedTactileEmbeddingBatches, resolve_tactile_window
from train.pi05_frs.utils.objective_schema import live_supervision
from train.pi05_frs.utils.resident import ResidentInputs
from train.pi05_frs.utils.tactile_gate import (
    gate_weights_from_change, tactile_change_from_tokens, tactile_change_per_wrist_from_tokens,
)
from train.pi05_frs.utils.tr_loss import make_train_step, sampled_step_weight
from utils.tacfrs import TRSpec, checkpoint_extra
from utils.tr_decoder import DecoderConfig, TactileConditionedFlowDecoder, infer_learned_residual_gate


def _conditions(config, spec):
    sources = resolved_dataset_sources(config["datasets"])
    cache, model, hp = config["action_cache"], config["model"], config["frs_training"]
    names = [source["repo_id"] for source in sources]
    pairs = MultiCachedPairs([source_cache_dir(cache["root"], name) for name in names], source_names=names)
    stats = config["norm_stats"]
    for source, item in zip(sources, pairs.sources, strict=True):
        stored = item.manifest["configuration"]
        expected = {
            "dataset_repo_id": source["repo_id"],
            "dataset_root": source["root"],
            "rename_map": source.get("rename_map", {}),
            "checkpoint_dir": resolve_url_or_local_path(config["checkpoint"]),
            "norm_stats_asset_id": stats["asset_id"],
            "use_quantile_norm": stats["use_quantile_norm"],
            "camera_map": model["camera_map"],
            "paligemma_variant": model.get("paligemma_variant", "gemma_2b"),
            "action_expert_variant": model.get("action_expert_variant", "gemma_300m"),
            "base_model": "pi0.5",
        }
        if source.get("action_key") is not None:
            expected["action_key"] = source["action_key"]
        if source.get("revision") is not None:
            expected["dataset_revision"] = source["revision"]
        for key in ("model_sample_steps", "reverse_solver", "reverse_steps", "frame_stride", "split_seed",
                    "inference_seed", "val_fraction", "drop_tail_action_chunks", "num_train_episodes",
                    "num_val_episodes", "max_samples", "max_episodes"):
            if key in cache or key in ("num_train_episodes", "num_val_episodes", "max_samples", "max_episodes"):
                expected[key] = cache.get(key)
        for key, value in expected.items():
            if stored.get(key) != value:
                raise ValueError(f"{source['repo_id']} 动作缓存的 {key} 与配置不一致")
        source["norm_stats_dir"] = resolve_url_or_local_path(stats["dir"])
    for key, expected_dim in (("action_horizon", model["action_horizon"]),
                              ("action_dim", model["action_dim"]), ("state_dim", spec.state_dim)):
        if pairs.manifest[key] != expected_dim:
            raise ValueError(f"冻结计划的 {key} 与模型配置不一致")
    return CachedTactileEmbeddingBatches(
        pairs, sources=sources,
        tactile_cache_root=resolve_local_path(config["tactile_embedding_cache"]["root"]),
        tactile_encoder_dir=resolve_local_path(model["tactile_encoder_path"]),
        tactile_keys=model["tactile_keys"],
        tactile_window=resolve_tactile_window(
            action_horizon=model["action_horizon"], window_divisor=hp.get("tactile_window_divisor", 1),
        ),
        history_stride=hp.get("history_stride", 3), embedding_dim=model.get("tactile_embedding_dim", 512),
        image_size=model.get("tactile_image_size", 224),
        build_episode_baselines=spec.uses_tactile_gate or spec.residual,
    )


def batches(data, indices, spec: TRSpec, hp, *, rng=None, validation=False, epoch=0, tactile_refresh="live"):
    """验证用固定的 k。TR-07 训练每次访问重新抽 k，起点索引始终指向同一 A、Z 和 GT。"""
    pairs = data.pairs
    horizon = pairs.manifest["action_horizon"]
    use_start = not validation and sampled_step_weight(spec, hp) < 1
    for ix, z, a, gt, state in pairs.batches_for_indices(indices, batch_size=hp.get("batch_size", 64)):
        batch = {"vla": a[..., spec.indices], "gt": gt[..., spec.indices]}
        if not spec.residual and not spec.aligned:
            batch["z"] = z[..., spec.indices]
        if spec.aligned and spec.uses_flow:
            if spec.tr_variant == "random_action_cond":
                sources, _ = pairs.source_and_local_indices(ix)
                episodes = pairs.metadata_values(ix, "episode_index")
                frames = pairs.metadata_values(ix, "dataset_index")
                seed = int(hp.get("seed", 42))
                batch["flow_base"] = np.stack([
                    np.random.default_rng(np.random.SeedSequence(
                        [seed, 0 if validation else int(epoch), int(source), int(episode), int(frame)]
                    )).standard_normal(batch["vla"].shape[1:], dtype=np.float32)
                    for source, episode, frame in zip(sources, episodes, frames, strict=True)
                ])
            elif spec.tr_variant == "action_init":
                batch["flow_base"] = batch["vla"]
            else:
                batch["flow_base"] = z[..., spec.indices]
        if validation or spec.aligned:
            k = rng.integers(0, horizon, len(ix), dtype=np.int32)
            tactile_k = k if tactile_refresh == "live" else (
                np.zeros_like(k) if tactile_refresh == "frozen" else (k // 6) * 6
            )
            live_t, live_s = data.aligned_conditions(ix, k, tactile_offsets=tactile_k)
            batch.update(k=k, live_tactile=live_t, live_state=live_s)
        if spec.residual:
            batch["baseline"] = data.baseline_tokens_for_cache_indices(ix)
        if use_start:
            tactile = data.encode_cache_indices(ix)
            batch.update(state=state, tactile=tactile)
            if spec.uses_tactile_gate:
                baseline = data.baseline_tokens_for_cache_indices(ix)

                def gates(tokens):
                    if spec.num_arms == 1:
                        change = tactile_change_from_tokens(tokens, baseline)[:, None]
                    else:
                        change = tactile_change_per_wrist_from_tokens(tokens, baseline)
                    return gate_weights_from_change(
                        change, tau=hp.get("gate_tau", 0.5), temperature=hp.get("gate_temperature", 0.1)
                    )

                batch["gate"] = gates(np.asarray(tactile[:, -1]))
                if spec.aligned:
                    batch["live_gate"] = gates(live_t[:, -1])
                elif len(pairs.sources) > 1:
                    batch["source"] = pairs.source_and_local_indices(ix)[0]
        yield ix, batch


def _make_validator(data, indices, spec, hp, *, tactile_refresh="live"):
    @partial(jax.jit, static_argnums=0)
    def decode(graphdef, model_state, batch):
        model = nnx.merge(graphdef, model_state)
        tactile, state = (batch["live_tactile"] if spec.uses_tactile else None), batch["live_state"]
        if spec.residual:
            actions, _, _ = infer_learned_residual_gate(
                model, batch["vla"], tactile, batch["baseline"], state=state,
            )
        else:
            if spec.aligned and not spec.uses_flow:
                actions = model.predict_direct_residual(batch["vla"], tactile, state, None)
            else:
                base = batch["flow_base"] if spec.aligned else batch["z"]
                plan_args = {"plan": batch["vla"]} if spec.uses_plan_condition else {}
                actions = flow.decode_actions(
                    model, base, tactile, state=state, num_steps=hp.get("validation_steps", 10),
                    solver=hp.get("aux_decode_solver", "fireflow"), **plan_args,
                )
            if spec.predicts_delta:
                actions = batch["vla"] + actions
        return actions[jax.numpy.arange(actions.shape[0]), batch["k"]]

    def validate(model):
        # 固定独立随机流，让每轮以及不同模型评估同一批 (t, k)。
        rng = np.random.default_rng([hp.get("seed", 42), 0])
        graphdef, model_state = nnx.split(model)
        pending = deque()
        errors = []

        def collect():
            result, target, vla = pending.popleft()
            got = np.asarray(result)
            errors.append(np.stack([
                np.square(got - target), np.square(vla - target), np.square(got - vla),
            ]))

        for _, batch in batches(
            data, indices, spec, hp, rng=rng, validation=True, tactile_refresh=tactile_refresh,
        ):
            rows = np.arange(len(batch["k"])), batch["k"]
            result = decode(graphdef, model_state, batch)
            jax.copy_to_host_async(result)
            pending.append((result, batch["gt"][rows], batch["vla"][rows]))
            if len(pending) >= 2:
                collect()
        while pending:
            collect()

        values = np.concatenate(errors, axis=1).mean(axis=(1, 2), dtype=np.float64)
        if not np.isfinite(values).all():
            raise FloatingPointError("验证误差非有限值")
        return dict(zip(("val_mse_gt", "val_vla_mse_gt", "val_mse_vla"), values.tolist(), strict=True))

    return validate


def _enable_bf16(model):
    """只切换训练图中 Transformer 的矩阵乘和注意力计算，保留 FP32 主权重。"""
    for block in model.blocks:
        block.fc1.dtype = block.fc2.dtype = jax.numpy.bfloat16
        for attention in (block.self_attention, block.cross_attention):
            attention.dtype = jax.numpy.bfloat16
            for projection in (attention.query, attention.key, attention.value, attention.out):
                projection.dtype = jax.numpy.bfloat16


def _compile_train_step(graphdef, state_tree, update, *, bf16=False):
    """只在 JAX 追踪时构建 NNX 对象图。批间只传数组，避免反复分配数百个状态对象。"""
    @jax.jit
    def step(arrays, batch, key):
        model, optimizer = nnx.merge(graphdef, state_tree.unflatten(arrays))
        if bf16:
            _enable_bf16(model)
        values = update(model, optimizer, batch, key)
        return state_tree.flatten_up_to(nnx.state((model, optimizer))), values

    return step


def _record_batch(totals, values, epoch, i, size, raw_path, indices, k):
    if not np.isfinite(values["total"]):
        raise FloatingPointError(f"epoch {epoch} batch {i} 的损失非有限值")
    for name, value in values.items():
        totals[name] = totals.get(name, 0.0) + float(value) * size
    if raw_path is not None:
        with raw_path.open("a") as file:
            file.write(json.dumps({
                "epoch": epoch, "batch": i, "cache_indices": indices.tolist(),
                "k": k.tolist() if k is not None else None,
                "loss": float(values["total"]),
            }) + "\n")


_MAX_GROUP_SIZE = 16


@partial(jax.jit, static_argnames=("batch_size",))
def _slice_group(inputs, first, *, batch_size):
    # 将整轮缓冲留在循环外，避免 XLA 在 while 中另存一份完整触觉序列。
    rows = min(len(inputs["k"]) // batch_size, _MAX_GROUP_SIZE) * batch_size
    return jax.tree.map(lambda x: jax.lax.dynamic_slice_in_dim(x, first * batch_size, rows), inputs)


def _train_group(step, state, inputs, keys, start, stop, *, batch_size):
    # 最后一组的固定宽度切片向前对齐，循环只执行尚未处理的批次。
    first = min(start, max(0, len(inputs["k"]) // batch_size - _MAX_GROUP_SIZE))
    block = _slice_group(inputs, first, batch_size=batch_size)
    return _update_group(step, state, block, keys, start, stop, first, batch_size=batch_size)


@partial(jax.jit, static_argnames=("step", "batch_size"))
def _update_group(step, state, inputs, keys, start, stop, first, *, batch_size):
    """组内依次更新。动态边界让不满组的整批共用同一份编译结果。"""
    def batch_at(i):
        return jax.tree.map(lambda x: jax.lax.dynamic_slice_in_dim(x, i * batch_size, batch_size), inputs)

    _, shapes = jax.eval_shape(step, state, batch_at(0), keys[0])
    losses = {name: jnp.zeros((_MAX_GROUP_SIZE,), value.dtype) for name, value in shapes.items()}

    def more(carry):
        i, _, _, finite = carry
        return (i < stop) & finite

    def advance(carry):
        i, arrays, history, _ = carry
        arrays, values = step(arrays, batch_at(i - first), keys[i])
        history = {name: history[name].at[i - start].set(value) for name, value in values.items()}
        return i + 1, arrays, history, jnp.isfinite(values["total"])

    _, state, losses, _ = jax.lax.while_loop(more, advance, (start, state, losses, True))
    return state, losses


def _train_resident_epoch(step, state, inputs, *, batch_size, seed, epoch, steps, group_size,
                          raw_path=None, order=None):
    """输入整轮常驻设备，完整批次分组提交，尾批保留原始形状和损失权重。"""
    if not 1 <= group_size <= _MAX_GROUP_SIZE:
        raise ValueError(f"每组更新步数必须在 1 到 {_MAX_GROUP_SIZE} 之间")
    full, tail = divmod(len(inputs["k"]), batch_size)
    if steps != full + bool(tail):
        raise ValueError("整轮样本数与更新步数不匹配")
    seed_key = jax.random.key(seed)
    ids = jnp.arange(steps, dtype=jnp.uint32) + (epoch - 1) * steps
    keys = jax.vmap(lambda i: jax.random.fold_in(seed_key, i))(ids)
    totals = {}
    offsets = jax.device_get(inputs["k"]) if raw_path is not None else None

    def record(i, values, size):
        rows = slice(i * batch_size, i * batch_size + size)
        _record_batch(totals, values, epoch, i, size, raw_path,
                      order[rows] if raw_path is not None else None,
                      offsets[rows] if raw_path is not None else None)

    for start in range(0, full, group_size):
        stop = min(start + group_size, full)
        state, losses = _train_group(step, state, inputs, keys, start, stop, batch_size=batch_size)
        losses = jax.device_get(losses)
        for i in range(start, stop):
            record(i, {name: values[i - start] for name, values in losses.items()}, batch_size)
    if tail:
        batch = jax.tree.map(lambda x: x[full * batch_size:], inputs)
        state, values = step(state, batch, keys[full])
        record(full, jax.device_get(values), tail)
    return state, totals


def _train_epoch(step, state, epoch_batches, *, seed, epoch, steps, raw_path=None):
    """在当前步执行时准备下一批，检查本步损失后才提交下一次更新。"""
    seed_key = jax.random.key(seed)

    def prepare():
        for i, (indices, batch) in enumerate(epoch_batches):
            key = jax.random.fold_in(seed_key, (epoch - 1) * steps + i)
            yield i, indices, batch.get("k"), jax.device_put(batch), key

    totals = {}
    stream = prepare()
    current = next(stream, None)
    while current is not None:
        i, indices, k, batch, key = current
        state, values = step(state, batch, key)
        jax.copy_to_host_async(values)
        current = next(stream, None)
        values = jax.device_get(values)
        _record_batch(totals, values, epoch, i, len(indices), raw_path, indices, k)
    return state, totals


def _metadata(config, data, spec):
    hp = config["frs_training"]
    manifest = data.pairs.manifest
    extra = {
        **spec.metadata,
        "action_dim": manifest["action_dim"],
        "cache_records_sha256": manifest["records_sha256"],
        "cache_configuration": manifest["configuration"],
        "tactile_encoder_dir": str(resolve_local_path(config["model"]["tactile_encoder_path"])),
        "tactile_window": data.tactile_window,
        "tactile_window_divisor": hp.get("tactile_window_divisor", 1),
        "history_stride": data.history_stride,
        "aux_decode_steps": hp.get("aux_decode_steps", 10),
        "aux_decode_solver": hp.get("aux_decode_solver", "fireflow"),
        "sampled_step_weight": sampled_step_weight(spec, hp),
        "training_configuration": {
            **config,
            "frs_training": {k: v for k, v in hp.items() if k not in ("resume", "resume_from", "output")},
        },
    }
    if spec.aligned:
        extra.update(
            live_supervision=live_supervision(spec, hp),
            initial_state={"full": "reverse", "action_init": "action", "direct_residual": "none",
                           "state_only": "reverse", "random_action_cond": "independent_normal"}[spec.tr_variant],
            uses_reverse=spec.uses_reverse, uses_flow=spec.uses_flow,
            output_target=spec.output_target, condition_mode=spec.condition_mode,
            noise_seed_strategy="seed_epoch_source_episode_frame" if spec.uses_plan_condition else None,
        )
        if spec.uses_flow:
            extra["aux_decode_weight"] = hp.get("aux_decode_weight", 4.0)
    if not spec.predicts_delta:
        extra.update(
            gate_tau=hp.get("gate_tau", 0.5),
            gate_temperature=hp.get("gate_temperature", 0.1),
            low_gate_threshold=hp.get("rank_low_gate_threshold", 0.3),
            high_gate_threshold=hp.get("rank_high_gate_threshold", 0.7),
            residual_bound=hp.get("residual_bound", 0.25),
            oracle_safe_mse_threshold=hp.get("oracle_safe_mse_threshold", 0.01),
            oracle_repair_mse_threshold=hp.get("oracle_repair_mse_threshold", 0.03),
        )
    return extra


def _matches_checkpoint(saved, cfg, extra, spec, *, evaluate=False):
    """旧 Full 在已通过语义与参数校验后补齐新引入的默认元数据。"""
    decoder = copy.deepcopy(saved["decoder_config"])
    metadata = copy.deepcopy(checkpoint_extra(saved["extra_metadata"]))
    extra = copy.deepcopy(extra)
    for item in (metadata, extra):
        hp = item.get("training_configuration", {}).get("frs_training", {})
        # 精度只作用于训练计算，断点保留 FP32 权重和优化器，允许在轮次边界切换。
        hp.pop("bf16", None)
        if spec.aligned:
            # 旧快照均为行监督，端点系数仅保存在训练配置中。
            item.setdefault("live_supervision", "row")
            hp.setdefault("live_supervision", "row")
            if spec.uses_flow:
                hp.setdefault("aux_decode_weight", 4.0)
                item.setdefault("aux_decode_weight", hp["aux_decode_weight"])
            if spec.predicts_delta:
                # 顶层记录实际权重。续训必须相同，离线验证始终只取实时行。
                hp.pop("sampled_step_weight", None)
                if evaluate:
                    item.pop("sampled_step_weight", None)
    if spec.tr_variant == "full":
        decoder.setdefault("condition_mode", "tactile_state")
        metadata.setdefault("tr_variant", "full")
        nested = metadata.get("training_configuration")
        expected_nested = extra.get("training_configuration")
        if isinstance(nested, dict) and isinstance(expected_nested, dict):
            if "tr_variant" in expected_nested:
                nested.setdefault("tr_variant", "full")
        for key in ("initial_state", "uses_reverse", "uses_flow", "output_target", "condition_mode", "noise_seed_strategy"):
            if key in extra:
                metadata.setdefault(key, extra[key])
    return decoder == dataclasses.asdict(cfg) and metadata == extra


def train_or_evaluate(config: Mapping[str, Any], spec: TRSpec, *, evaluate: bool = False, tactile_refresh: str = "live") -> None:
    """从已校验配置训练或离线验证，只从相同实验的完整 epoch 恢复。"""
    data = _conditions(config, spec)
    try:
        _run(config, data, spec, evaluate=evaluate, tactile_refresh=tactile_refresh)
    finally:
        data.close()


def _run(config, data, spec, *, evaluate, tactile_refresh="live"):
    hp, model_cfg = config["frs_training"], config["model"]
    output = resolve_local_path(hp["output"])
    seed, epochs = hp.get("seed", 42), hp.get("epochs", 300)
    batch_size = hp.get("batch_size", 64)
    train, val = (data.complete_indices(data.pairs.indices(split)) for split in ("train", "val"))
    if not len(train) or not len(val):
        raise ValueError("训练集和验证集都必须包含完整历史和动作块")
    extra = _metadata(config, data, spec)
    cfg = DecoderConfig(
        action_dim=spec.action_dim, action_horizon=data.pairs.manifest["action_horizon"],
        tactile_window=data.tactile_window, resnet_embedding_dim=data.resnet_embedding_dim,
        model_dim=hp.get("model_dim", 256), depth=hp.get("depth", 6),
        num_heads=hp.get("num_heads", 4), mlp_ratio=hp.get("mlp_ratio", 4),
        state_conditioning=True, state_dim=spec.state_dim, num_tactile_tokens=2 * spec.num_arms,
        output_mode=spec.output_mode, condition_mode=spec.condition_mode,
        residual_bound=extra["residual_bound"] if spec.residual else 0.5,
    )
    validate = _make_validator(data, val, spec, hp, tactile_refresh=tactile_refresh)
    start, best = 1, math.inf
    resume = hp.get("resume_from") or hp.get("resume")
    if evaluate or resume:
        path = output / ("best" if evaluate else "last")
        if not evaluate and hp.get("resume_from"):
            path = resolve_local_path(hp["resume_from"])
        snapshot = checkpoint.resolve_checkpoint_snapshot(path)
        model, saved = checkpoint.load_checkpoint(snapshot)
        spec.validate_checkpoint(saved)
        if not _matches_checkpoint(saved, cfg, extra, spec, evaluate=evaluate):
            raise ValueError("checkpoint 训练配置或缓存来源与当前实验不一致")
        if evaluate:
            print(json.dumps({"epoch": saved["epoch"], "tr_version": spec.tr_version, "tr_variant": spec.tr_variant,
                              **{k: extra[k] for k in ("live_supervision", "aux_decode_weight") if k in extra},
                              "tactile_refresh": tactile_refresh, "checkpoint": str(snapshot),
                              "trainable_parameters": sum(x.size for x in jax.tree_util.tree_leaves(nnx.state(model, nnx.Param))),
                              **validate(model)}))
            return
        start = saved["epoch"] + 1
        if (output / "best").exists():
            _, previous = checkpoint.load_checkpoint(output / "best")
            spec.validate_checkpoint(previous)
            if not _matches_checkpoint(previous, cfg, extra, spec):
                raise ValueError("已有 best 来自其他实验")
            best = previous["metrics"]["selection_mse"]
    else:
        model = TactileConditionedFlowDecoder(cfg, rngs=nnx.Rngs(seed))

    steps = math.ceil(len(train) / batch_size)
    optimizer = flow.make_optimizer(
        model, learning_rate=flow.resolve_peak_learning_rate(
            hp.get("learning_rate", 3e-4), model_dim=cfg.model_dim, lr_reference_dim=hp.get("lr_reference_dim", 256)
        ),
        weight_decay=hp.get("weight_decay", 1e-4), grad_clip_norm=hp.get("grad_clip_norm", 1.0),
        warmup_steps=min(hp.get("warmup_epochs", 5), epochs - 1) * steps,
        total_steps=epochs * steps, min_learning_rate_ratio=hp.get("min_lr_ratio", 0.1),
        cosine_decay=hp.get("lr_schedule", "cosine") == "cosine",
    )
    if resume:
        state, count = checkpoint.load_optimizer_state(snapshot)
        if state is None or count != (start - 1) * steps:
            raise ValueError("恢复需要匹配完整 epoch 的优化器状态")
        checkpoint.restore_optimizer_state(optimizer, opt_state=state, step=count)

    # 一起拆分模型和优化器，保留共享引用及恢复后的完整优化器状态。
    graphdef, state = nnx.split((model, optimizer))
    arrays, state_tree = jax.tree.flatten(state)
    update = make_train_step(spec, hp, model_cfg.get("state_dropout_rate", 0.0))
    bf16 = hp.get("bf16", False)
    step = _compile_train_step(graphdef, state_tree, update, bf16=bf16)
    output.mkdir(parents=True, exist_ok=True)
    parameter_count = sum(x.size for x in jax.tree_util.tree_leaves(nnx.state(model, nnx.Param)))
    print(f"{spec} train={len(train)} val={len(val)} steps/epoch={steps} trainable_parameters={parameter_count}", flush=True)
    print(f"start_epoch={start} transformer_compute={'bf16' if bf16 else 'fp32'} validation=fp32", flush=True)
    history = output / "history.csv"
    raw_path = output / "training_batches.jsonl" if hp.get("save_training_raw") else None
    group_size = int(os.environ.get("FRS_DEVICE_STEPS_PER_CALL", "0"))
    if not 0 <= group_size <= _MAX_GROUP_SIZE:
        raise ValueError(f"FRS_DEVICE_STEPS_PER_CALL 必须为 0 到 {_MAX_GROUP_SIZE} 的整数")
    resident = ResidentInputs(data, train, spec, hp) if group_size else None
    print(f"device_steps_per_call={group_size}", flush=True)
    for epoch in range(start, epochs + 1):
        order, offsets = [np.random.default_rng(key) for key in np.random.SeedSequence([seed, epoch]).spawn(2)]
        indices = order.permutation(train)
        if resident is None:
            epoch_batches = batches(data, indices, spec, hp, rng=offsets, epoch=epoch)
            arrays, totals = _train_epoch(
                step, arrays, epoch_batches, seed=seed, epoch=epoch, steps=steps, raw_path=raw_path,
            )
        else:
            inputs = resident.prepare(indices, offsets)
            arrays, totals = _train_resident_epoch(
                step, arrays, inputs, batch_size=batch_size, seed=seed, epoch=epoch, steps=steps,
                group_size=group_size, raw_path=raw_path, order=indices,
            )
            del inputs
        model, optimizer = nnx.merge(graphdef, state_tree.unflatten(arrays))
        metrics = {f"train_loss_{k}": v / len(train) for k, v in totals.items()}
        if epoch % hp.get("eval_every", 5) == 0 or epoch == epochs:
            metrics.update(validate(model))
            score = metrics["val_mse_gt"]
            metrics["selection_mse"] = score
            if score < best:
                checkpoint.save_checkpoint(output / "best", model, epoch=epoch, metrics=metrics,
                                           extra_metadata=extra, optimizer=optimizer)
                best = score
        checkpoint.save_checkpoint(output / "last", model, epoch=epoch, metrics=metrics,
                                   extra_metadata=extra, optimizer=optimizer)
        fields = ["epoch", *(f"train_loss_{key}" for key in sorted(totals)),
                  "val_mse_gt", "val_vla_mse_gt", "val_mse_vla", "selection_mse"]
        with history.open("a", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            if file.tell() == 0:
                writer.writeheader()
            writer.writerow({"epoch": epoch, **metrics})
        print(json.dumps({"epoch": epoch, **metrics}), flush=True)
