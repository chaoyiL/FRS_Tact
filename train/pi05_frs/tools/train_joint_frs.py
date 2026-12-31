"""从四份单任务冻结缓存训练或评估同一个 TR-07-residual Full。"""

import argparse
import csv
from contextlib import ExitStack
import json
import math
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import yaml
from flax import nnx

from train.pi05_frs import training
from train.pi05_frs.tools.train_frs import normalize_config, resolve_local_path, validate_config
from train.pi05_frs.utils import checkpoint, model as flow
from train.pi05_frs.utils.joint import MaskedResidual, pack_batch
from train.pi05_frs.utils.tr_loss import make_train_step
from utils.reversal import require_reverse_steps
from utils.tacfrs import TRSpec
from utils.tr_decoder import DecoderConfig, TactileConditionedFlowDecoder


DEFAULT = Path(__file__).resolve().parents[1] / "configs/train_tr07_joint.yaml"
SPEC = TRSpec("TR-07-residual", 2, 10, "full")


def native_config(common, task):
    """展开单个冻结策略的路径和原生手臂布局，沿用单任务配置校验。"""
    root = Path(task["cache_dir"])
    train = {
        **common, "num_arms": task["num_arms"], "datasets": [task["dataset"]],
        "checkpoint": task["checkpoint"], "norm_stats": task["norm_stats"],
        "action_cache": {**common["action_cache"], "root": str(root / "actions")},
        "tactile_embedding_cache": {**common["tactile_embedding_cache"], "root": str(root / "tactile")},
    }
    config = normalize_config({"train": train})
    validate_config(config, check_paths=False)
    return config


def open_tasks(plan, stack):
    common, sources = plan["train"], plan["tasks"]
    hp = common["frs_training"]
    if (TRSpec.from_config({**common, "num_arms": 2}) != SPEC
            or hp["live_supervision"] != "row" or not 0 < hp["sampled_step_weight"] < 1
            or hp["aux_decode_weight"] <= 0 or not common["model"]["use_tactile_encoder"]
            or hp.get("resume") or hp.get("resume_from")):
        raise ValueError("要求每臂 10 维的残差 Full，保留触觉、时间对齐与端点损失。续训请用 --resume")
    if set(sources) != {"T1", "T2", "T3", "T4"} or len({s["dataset"]["repo_id"] for s in sources.values()}) != 4:
        raise ValueError("必须使用 T1 至 T4 的四份不同数据集")
    tasks, splits = {}, {}
    for name, task in sorted(sources.items()):
        config = native_config(common, task)
        spec = TRSpec.from_config(config)
        data = training._conditions(config, spec)
        stack.callback(data.close)
        pairs = data.pairs
        require_reverse_steps(pairs.sources[0].manifest["configuration"]["reverse_steps"])
        record = {"repo_id": task["dataset"]["repo_id"], "cache_records_sha256": pairs.manifest["records_sha256"]}
        samples = {}
        for split in ("train", "val"):
            indices = data.complete_indices(pairs.indices(split))
            ids = np.unique(pairs.metadata_values(indices, "episode_index")).tolist()
            if len(ids) != config["action_cache"][f"num_{split}_episodes"] or not len(indices):
                raise ValueError(f"{name} {split} 的有效轨迹数量不符合配置")
            samples[split] = indices
            record[split] = ids
            record[split + "_samples"] = len(indices)
        if set(record["train"]) & set(record["val"]):
            raise ValueError(f"{name} 训练与验证轨迹存在交集")
        tasks[name] = data, spec, samples
        splits[name] = record
        print(name, record["repo_id"], "episodes", len(record["train"]), len(record["val"]),
              "samples", len(samples["train"]), len(samples["val"]), flush=True)
    return tasks, splits


def mixed_batches(tasks, hp, *, epoch=0):
    """全局无放回洗牌。按源成块读取，恢复洗牌顺序后发送固定大小的混合批次。"""
    batch_size = hp["batch_size"]
    split = "train" if epoch else "val"
    order_rng, offsets = [np.random.default_rng(s) for s in np.random.SeedSequence([hp["seed"], epoch]).spawn(2)]
    lengths = [len(task[2][split]) for task in tasks.values()]
    bounds = np.cumsum([0, *lengths])
    order = order_rng.permutation(bounds[-1]) if epoch else np.arange(bounds[-1])
    if not epoch:
        offsets = np.random.default_rng([hp["seed"], 0])
    block_size = 8 * batch_size
    for start in range(0, len(order), block_size):
        block = order[start:start + block_size]
        size = math.ceil(len(block) / batch_size) * batch_size
        values = {}
        for i, (data, spec, samples) in enumerate(tasks.values()):
            positions = np.flatnonzero((block >= bounds[i]) & (block < bounds[i + 1]))
            if not len(positions):
                continue
            ix = samples[split][block[positions] - bounds[i]]
            # 逐帧缓存留在主存，避免把四份整轮触觉序列同时放入 GPU。
            with jax.default_device(jax.devices("cpu")[0]):
                original, native = next(training.batches(
                    data, ix, spec, {**hp, "batch_size": len(ix)}, rng=offsets,
                    validation=not epoch, epoch=epoch,
                ))
                packed = pack_batch(native, spec.num_arms)
            if not np.array_equal(original, ix):
                raise ValueError("读取顺序与训练索引不一致")
            for key, array in packed.items():
                if key not in values:
                    values[key] = np.zeros((size, *array.shape[1:]), dtype=array.dtype)
                values[key][positions] = array
        # 尾批额外行没有有效动作通道，因此不会贡献梯度或评估误差。
        for j in range(0, size, batch_size):
            rows = slice(j, j + batch_size)
            yield block[rows], {k: v[rows] for k, v in values.items()}


def make_validator(tasks, hp):
    @nnx.jit
    def decode(model, batch):
        view = MaskedResidual(model, batch["action_mask"])
        delta = flow.decode_actions(
            view, batch["flow_base"], batch["live_tactile"], state=batch["live_state"],
            num_steps=hp["validation_steps"], solver=hp["aux_decode_solver"],
        )
        return (batch["vla"] + delta)[jnp.arange(len(batch["k"])), batch["k"]]

    def validate(model):
        results = {}
        for name, task in tasks.items():
            errors = []
            for ix, batch in mixed_batches({name: task}, hp):
                rows = np.arange(len(ix)), batch["k"][:len(ix)]
                width = task[1].action_dim
                got = np.asarray(decode(model, batch))[:len(ix), -width:]
                target, vla = (batch[k][rows][:, -width:] for k in ("gt", "vla"))
                errors.append(np.stack([np.square(got - target), np.square(vla - target), np.square(got - vla)]))
            scores = np.concatenate(errors, axis=1).mean(axis=(1, 2), dtype=np.float64)
            if not np.isfinite(scores).all():
                raise FloatingPointError(f"{name} 验证指标非有限值")
            results[name] = dict(zip(("val_mse_gt", "val_vla_mse_gt", "val_mse_vla"), scores.tolist(), strict=True))
        return {"val_mse_gt": float(np.mean([r["val_mse_gt"] for r in results.values()])), "tasks": results}

    return validate


def train(plan, tasks, splits, *, resume=False, evaluate=False):
    common = plan["train"]
    hp = common["frs_training"]
    output = resolve_local_path(hp["output"])
    first = next(iter(tasks.values()))[0]
    cfg = DecoderConfig(
        action_dim=SPEC.action_dim, action_horizon=common["model"]["action_horizon"],
        tactile_window=first.tactile_window, resnet_embedding_dim=first.resnet_embedding_dim,
        model_dim=hp["model_dim"], depth=hp["depth"], num_heads=hp["num_heads"], mlp_ratio=hp["mlp_ratio"],
        state_conditioning=True, state_dim=SPEC.state_dim, num_tactile_tokens=4, tactile_token_identity=True,
        output_mode=SPEC.output_mode, condition_mode=SPEC.condition_mode,
    )
    extra = {
        **SPEC.metadata, "joint_residual_version": 1, "initial_state": "reverse", "output_target": SPEC.output_target,
        "condition_mode": SPEC.condition_mode, "live_supervision": hp["live_supervision"],
        "aux_decode_weight": hp["aux_decode_weight"], "sampled_step_weight": hp["sampled_step_weight"],
        "canonical_action_order": ["left_10d", "right_10d"], "right_state_slice": [7, 14],
        "training_configuration": plan, "episode_selection": splits,
        "selection_rule": "mean_task_val_mse_gt", "inactive_wrist_policy": "masked_velocity_attention_and_loss",
    }
    seed, epochs = hp["seed"], hp["epochs"]
    n = sum(t[2]["train"].size for t in tasks.values())
    steps = math.ceil(n / hp["batch_size"])
    validate = make_validator(tasks, hp)
    history = output / "history.csv"
    start, best = 1, math.inf

    def restore(name):
        snapshot = checkpoint.resolve_checkpoint_snapshot(output / name)
        model, saved = checkpoint.load_checkpoint(snapshot)
        if saved["extra_metadata"] != extra or model.config != cfg:
            raise ValueError("联合训练配置、划分或缓存与检查点不一致")
        return model, saved, snapshot

    if evaluate:
        model, saved, _ = restore("best")
        result = {"epoch": saved["epoch"], **SPEC.metadata, **validate(model)}
        (output / "validation.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(result))
        return
    if resume:
        model, saved, snapshot = restore("last")
        start = saved["epoch"] + 1
        with history.open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        if [int(r["epoch"]) for r in rows] != list(range(1, start)):
            raise ValueError("历史与 last 轮次不符")
        if (output / "best").exists():
            _, previous, _ = restore("best")
            best = previous["metrics"]["selection_mse"]
    else:
        if output.exists() and any(output.iterdir()):
            raise FileExistsError(f"{output} 非空，恢复完整轮次请用 --resume")
        output.mkdir(exist_ok=True, parents=True)
        (output / "train.yaml").write_text(yaml.safe_dump(plan, sort_keys=False), encoding="utf-8")
        (output / "splits.json").write_text(json.dumps(splits, indent=2) + "\n", encoding="utf-8")
        model = TactileConditionedFlowDecoder(cfg, rngs=nnx.Rngs(seed))
    optimizer = training.build_optimizer(model, hp, steps)
    if resume:
        state, count = checkpoint.load_optimizer_state(snapshot)
        if state is None or count != (start - 1) * steps:
            raise ValueError("优化器更新次数不匹配")
        checkpoint.restore_optimizer_state(optimizer, opt_state=state, step=count)
    graphdef, state = nnx.split((model, optimizer))
    arrays, tree = jax.tree.flatten(state)
    update = make_train_step(SPEC, hp, common["model"]["state_dropout_rate"])
    step = training._compile_train_step(graphdef, tree, update, bf16=hp["bf16"])
    print(f"TR-07-residual full shared=1 train={n} steps={steps} start={start} bf16={hp['bf16']}", flush=True)
    for epoch in range(start, epochs + 1):
        arrays, totals = training._train_epoch(
            step, arrays, mixed_batches(tasks, hp, epoch=epoch), seed=seed, epoch=epoch, steps=steps,
        )
        model, optimizer = nnx.merge(graphdef, tree.unflatten(arrays))
        metrics = {f"train_loss_{k}": v / n for k, v in totals.items()}
        validation_fields = [f"{name}_val_mse_gt" for name in tasks] + ["selection_mse"]
        if epoch % hp["eval_every"] == 0 or epoch == epochs:
            results = validate(model)
            metrics.update({f"{k}_val_mse_gt": v["val_mse_gt"] for k, v in results["tasks"].items()})
            score = metrics["selection_mse"] = results["val_mse_gt"]
            if score < best:
                checkpoint.save_checkpoint(output / "best", model, epoch=epoch, metrics=metrics,
                                           extra_metadata=extra, optimizer=optimizer)
                best = score
        checkpoint.save_checkpoint(output / "last", model, epoch=epoch, metrics=metrics,
                                   extra_metadata=extra, optimizer=optimizer)
        fields = ["epoch", *(f"train_loss_{key}" for key in sorted(totals)), *validation_fields]
        with history.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            if not f.tell():
                writer.writeheader()
            writer.writerow({"epoch": epoch, **metrics})
        print(json.dumps({"epoch": epoch, **metrics}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="只检查四个缓存、手臂布局及数据划分")
    mode.add_argument("--resume", action="store_true", help="接续相同配置的 last")
    mode.add_argument("--evaluate", action="store_true", help="用同一个 best 逐任务复评")
    args = parser.parse_args()
    plan = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    with ExitStack() as stack:
        tasks, splits = open_tasks(plan, stack)
        if not args.check:
            train(plan, tasks, splits, resume=args.resume, evaluate=args.evaluate)


if __name__ == "__main__":
    main()
