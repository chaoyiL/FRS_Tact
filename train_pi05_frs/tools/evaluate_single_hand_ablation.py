"""Evaluate matched FRS checkpoints on external data or original train/val splits."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np

from train_pi05_frs.tools.prepare_single_hand_ablation import VARIANTS
from train_pi05_frs.tools.train_frs import load_config, resolve_local_path, resolved_dataset_sources, source_cache_dir
from train_pi05_frs.utils.ablation_analysis import (
    metric_scopes, action_metrics, metric_scope_label, paired_episode_comparisons,
    plot_comparison, summarize, write_csv,
)
from train_pi05_frs.utils.objective_schema import validate_composite_gated_objective_metadata


def validate_external_provenance(extra: dict, config: dict, manifest: dict) -> None:
    """Allow new episodes/datasets, while requiring the same frozen VLA and action space."""
    sources = extra.get("cache_configuration", {}).get("sources", [])
    if not sources:
        raise ValueError("checkpoint lacks training cache provenance")
    external = manifest["configuration"]
    for source in sources:
        train = source["configuration"]
        if train.get("dataset_repo_id") == external.get("dataset_repo_id"):
            raise ValueError("external evaluation dataset was used to train this FRS checkpoint")
        for field in ("checkpoint_fingerprint", "norm_stats_asset_id", "use_quantile_norm",
                      "action_dim", "action_horizon", "camera_map", "model_sample_steps",
                      "reverse_solver", "reverse_steps"):
            if field not in train or field not in external or train[field] != external[field]:
                raise ValueError(f"incompatible training/evaluation VLA cache: {field}")
    training = config["frs_training"]
    for field in ("gate_tau", "gate_temperature", "tactile_window_divisor", "history_stride"):
        if extra.get(field) != training[field]:
            raise ValueError(f"evaluation setting differs from training: {field}")


def validate_training_provenance(extra: dict, config: dict, manifest: dict, *, records_sha256: str) -> None:
    """Training diagnostics must use the exact cache that trained the checkpoint."""
    if not records_sha256 or extra.get("cache_records_sha256") != records_sha256:
        raise ValueError("training evaluation cache records differ from the checkpoint")
    sources = extra.get("cache_configuration", {}).get("sources", [])
    if not any(source.get("configuration") == manifest.get("configuration") for source in sources):
        raise ValueError("training evaluation cache configuration differs from the checkpoint")
    for field in ("gate_tau", "gate_temperature", "tactile_window_divisor", "history_stride"):
        if extra.get(field) != config["frs_training"][field]:
            raise ValueError(f"evaluation setting differs from training: {field}")


def _array(root: Path, name: str, shape: tuple, dtype=np.float32):
    return np.lib.format.open_memmap(root / f"{name}.npy", mode="w+", dtype=dtype, shape=shape)


def evaluate(args: argparse.Namespace) -> Path:
    import jax
    import jax.numpy as jnp
    from train_pi05_frs.pi05_cache.cache import MultiCachedPairs
    from train_pi05_frs.utils.checkpoint import load_checkpoint, resolve_checkpoint_snapshot
    from train_pi05_frs.utils.data import CachedTactileEmbeddingBatches, gate_weights_from_change
    from train_pi05_frs.utils.model import decode_actions
    from lerobot.policies.pi05_jax.normalize import load as load_norm_stats
    from lerobot.policies.pi05_jax.transforms import Unnormalize

    experiment = args.experiment_root.resolve()
    evaluation_set = getattr(args, "evaluation_set", "external")
    if evaluation_set not in ("external", "train", "val"):
        raise ValueError(f"unsupported evaluation set: {evaluation_set}")
    config_path = experiment / "configs" / ("external.yaml" if evaluation_set == "external" else "full.yaml")
    config = load_config(config_path)
    sources = resolved_dataset_sources(config["datasets"])
    if len(sources) != 1:
        raise ValueError("this experiment requires one evaluation dataset")
    cache = source_cache_dir(config["action_cache"]["root"], sources[0]["repo_id"])
    pairs = MultiCachedPairs([cache], source_names=[sources[0]["repo_id"]])
    splits = ("train", "val") if evaluation_set == "external" else (evaluation_set,)
    selected_indices = (np.arange(len(pairs), dtype=np.int64) if evaluation_set == "external"
                        else pairs.indices(evaluation_set))
    count = len(selected_indices)
    if count == 0:
        raise ValueError("evaluation selection is empty")
    output_indices = np.full(len(pairs), -1, dtype=np.int64)
    output_indices[selected_indices] = np.arange(count)
    episode_count = len(np.unique(pairs.metadata_values(selected_indices, "episode_index")))
    context = {
        "evaluation_set": evaluation_set, "dataset_repo_id": sources[0]["repo_id"],
        "included_cache_splits": list(splits), "sample_count": count, "episode_count": episode_count,
        "cache_sample_count": len(pairs), "frame_stride": config["action_cache"].get("frame_stride"),
        "training_observations": evaluation_set == "train",
        "episode_plots": not getattr(args, "skip_episode_plots", False),
        "description": {"train": "TRAIN split; observations seen during training",
                        "val": "VAL split; held-out episodes used for checkpoint selection",
                        "external": "External evaluation"}[evaluation_set],
    }
    training, model_config = config["frs_training"], config["model"]
    scopes = metric_scopes(training.get("loss_action_dim"))
    context["metric_scopes"] = scopes
    norm_dir = resolve_local_path(config["norm_stats"]["dir"]) / config["norm_stats"]["asset_id"]
    stats = load_norm_stats(norm_dir)
    unnormalize = Unnormalize({"actions": stats["actions"]}, use_quantiles=config["norm_stats"]["use_quantile_norm"])
    default_output = (experiment / "evaluation" / args.snapshot if evaluation_set == "external"
                      else experiment / "evaluation" / evaluation_set / args.snapshot)
    root = args.output_dir.resolve() if args.output_dir else default_output
    if root.exists():
        raise FileExistsError(f"Keep existing results; choose a new --output-dir: {root}")
    root.mkdir(parents=True)
    shutil.copy2(config_path, root / "evaluation_config.yaml")
    shutil.copy2(norm_dir / "norm_stats.json", root / "norm_stats.json")
    (root / "cache_manifest.json").write_text(json.dumps(pairs.manifest, indent=2))
    (root / "evaluation_context.json").write_text(json.dumps(context, indent=2))
    subset = pairs.sources[0].manifest.get("subset")
    if subset is not None:
        (root / "external_subset.json").write_text(json.dumps(subset, indent=2))
    (root / "status.json").write_text(json.dumps({"status": "running", **context, "subset": subset}))
    input_root = root / "inputs"
    input_root.mkdir()
    horizon = int(pairs.manifest["action_horizon"])
    shape = (count, horizon, 10)
    inputs = {key: _array(input_root, key, shape) for key in
              ("gt", "vla", "x_base", "gt_physical", "vla_physical")}
    inputs.update({key: _array(input_root, key, (count,)) for key in ("gate", "tactile_change")})
    inputs.update({key: _array(input_root, key, (count,), np.int64) for key in
                   ("cache_index", "dataset_index", "episode_index", "frame_index")})
    inputs["cache_index"][:] = selected_indices
    inputs["state"] = _array(input_root, "state", (count, int(pairs.manifest["state_dim"])))
    conditioner = CachedTactileEmbeddingBatches(
        pairs, sources=sources,
        tactile_cache_root=resolve_local_path(config["tactile_embedding_cache"]["root"]),
        tactile_encoder_dir=resolve_local_path(model_config["tactile_encoder_path"]),
        tactile_keys=tuple(model_config["tactile_keys"]),
        tactile_window=horizon // training["tactile_window_divisor"],
        history_stride=training["history_stride"],
        embedding_dim=model_config["tactile_embedding_dim"],
        image_size=model_config["tactile_image_size"], build_episode_baselines=True,
    )
    checkpoints = {}
    rows_by_scope = {scope: {} for scope in scopes}
    try:
        for model_number, (name, intervention) in enumerate(VARIANTS.items()):
            checkpoint = resolve_checkpoint_snapshot(experiment / "runs" / name / args.snapshot)
            decoder, metadata = load_checkpoint(checkpoint)
            extra = metadata["extra_metadata"]
            variant_training = load_config(experiment / "configs" / f"{name}.yaml")["frs_training"]
            validate_composite_gated_objective_metadata(
                extra, fm_target=variant_training.get("composite_fm_target", "gated"),
                decode_target=variant_training.get("composite_decode_target", "gated"),
                loss_action_dim=variant_training.get("loss_action_dim"),
                supervision_mode=variant_training.get("supervision_mode"),
            )
            if extra["aux_decode_weight"] != intervention["aux_decode_weight"]:
                raise ValueError(f"{name}: incorrect decode loss weight")
            if variant_training.get("loss_action_dim") != training.get("loss_action_dim"):
                raise ValueError("all compared models must have the same loss dimensions")
            if (variant_training.get("composite_decode_target") == "gt"
                    or variant_training.get("supervision_mode") == "gt"):
                for field in ("low_gate_safety_weight", "rank_weight", "repair_weight"):
                    if variant_training.get(field) != 0.0 or extra.get(field) != 0.0:
                        raise ValueError(f"{name}: all-GT supervision requires {field}=0")
            if evaluation_set in ("train", "val"):
                validate_training_provenance(extra, config, pairs.sources[0].manifest,
                                             records_sha256=pairs.manifest["records_sha256"])
            else:
                validate_external_provenance(extra, config, pairs.sources[0].manifest)
            if (decoder.config.action_horizon, decoder.config.action_dim) != shape[1:]:
                raise ValueError(f"{name}: incompatible decoder shape")
            if args.snapshot == "last":
                expected_epoch = load_config(experiment / "configs" / f"{name}.yaml")["frs_training"]["epochs"]
                if metadata["epoch"] != expected_epoch:
                    raise ValueError(f"{name}: training unfinished ({metadata['epoch']}/{expected_epoch})")
            model_root = root / name
            model_root.mkdir()
            shutil.copy2(checkpoint / "checkpoint.json", model_root / "checkpoint.json")
            outputs = {key: _array(model_root, key, shape) for key in
                       ("raw_predictions", "executed_predictions", "raw_physical", "executed_physical")}
            seen = np.zeros(count, dtype=bool)
            for split in splits:
                for indices, x_base, vla, gt, state, tactile in conditioner.batches(
                    split, batch_size=args.batch_size, shuffle=False, seed=0,
                ):
                    positions = output_indices[indices]
                    if np.any(positions < 0) or np.any(seen[positions]):
                        raise ValueError("duplicate or unselected evaluation samples")
                    seen[positions] = True
                    raw = np.asarray(jax.device_get(decode_actions(
                        decoder, jnp.asarray(x_base), tactile,
                        num_steps=training["validation_steps"], solver=training["aux_decode_solver"],
                        state=jnp.asarray(state),
                        action_dimensions=variant_training.get("loss_action_dim"),
                    )), dtype=np.float32)
                    executed = raw.copy()
                    if variant_training.get("loss_action_dim") != 10:
                        executed[..., 9] = vla[..., 9]
                    outputs["raw_predictions"][positions] = raw
                    outputs["executed_predictions"][positions] = executed
                    outputs["raw_physical"][positions] = unnormalize({"actions": raw})["actions"]
                    outputs["executed_physical"][positions] = unnormalize({"actions": executed})["actions"]
                    if model_number == 0:
                        change = conditioner.tactile_change_for_cache_indices(indices, np.asarray(tactile[:, -1]))
                        gate = gate_weights_from_change(change, tau=training["gate_tau"], temperature=training["gate_temperature"])
                        dataset_indices = pairs.metadata_values(indices, "dataset_index")
                        episode_indices = pairs.metadata_values(indices, "episode_index")
                        for key, value in {
                            "gt": gt, "vla": vla, "x_base": x_base, "state": state,
                            "gt_physical": unnormalize({"actions": gt})["actions"],
                            "vla_physical": unnormalize({"actions": vla})["actions"],
                            "gate": gate, "tactile_change": change,
                            "dataset_index": dataset_indices, "episode_index": episode_indices,
                            "frame_index": dataset_indices - conditioner._episode_starts[0][episode_indices],
                        }.items():
                            inputs[key][positions] = value
                    for array in (*outputs.values(), *inputs.values()):
                        array.flush()
                    # Durable progress distinguishes partial arrays after an interruption.
                    (model_root / "progress.json").write_text(json.dumps({"completed": int(seen.sum()), "total": count}))
            if not seen.all():
                raise ValueError("selected evaluation sample coverage is incomplete")
            for scope, dimensions in scopes.items():
                metric_root = model_root / f"metrics_{scope}"
                metric_root.mkdir()
                definition = {"dimensions": dimensions, "label": metric_scope_label(dimensions),
                              "prediction_source": "raw_predictions.npy", "units": "normalized",
                              "aggregation": "mean squared error over horizon and selected dimensions"}
                (metric_root / "definition.json").write_text(json.dumps(definition, indent=2))
                metrics = action_metrics(outputs["raw_predictions"], inputs["gt"], inputs["vla"],
                                         inputs["gate"], dimensions=dimensions)
                metrics["tactile_change"] = np.asarray(inputs["tactile_change"])
                rows = [{"cache_index": int(selected_indices[i]), "dataset_index": int(inputs["dataset_index"][i]),
                         "episode": int(inputs["episode_index"][i]), "frame": int(inputs["frame_index"][i]),
                         "metric_dimensions": dimensions,
                         **{key: value[i].item() for key, value in metrics.items()}} for i in range(count)]
                write_csv(metric_root / "per_sample.csv", rows)
                groups, episode_rows = summarize(metrics, np.asarray(inputs["episode_index"]))
                (metric_root / "groups.json").write_text(json.dumps(groups, indent=2, allow_nan=False))
                write_csv(metric_root / "per_episode_region.csv", episode_rows)
                rows_by_scope[scope][name] = episode_rows
            checkpoints[name] = {"path": str(checkpoint), "epoch": metadata["epoch"],
                                 "metadata_sha256": hashlib.sha256((checkpoint / "checkpoint.json").read_bytes()).hexdigest()}
            (model_root / "progress.json").write_text(json.dumps({"status": "complete", "completed": count}))
            del decoder, outputs, rows, metrics
            gc.collect()
        dataset_info = json.loads((Path(sources[0]["root"]) / "meta" / "info.json").read_text())
        for scope, dimensions in scopes.items():
            metric_root = root / f"metrics_{scope}"
            metric_root.mkdir()
            write_csv(metric_root / "paired_episode_comparisons.csv", paired_episode_comparisons(rows_by_scope[scope]))
            plot_comparison(root, list(VARIANTS), fps=float(dataset_info["fps"]), dimensions=dimensions,
                            include_episode_plots=context["episode_plots"])
        (root / "status.json").write_text(json.dumps({
            "status": "complete", **context, "checkpoints": checkpoints,
            "subset": subset,
            "interpretation": "Open-loop observed-state predictions; not closed-loop robot rollouts",
            "metric_scopes": scopes,
            "metrics": "normalized raw FRS output, declared metric dimensions, full horizon; trajectory plots use dataset units and first action per chunk",
            "gate_regions": {"low": "w<=0.3", "mid": "0.3<w<0.7", "high": "w>=0.7"},
        }, indent=2))
    finally:
        conditioner.close()
    return root


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-root", type=Path, required=True)
    parser.add_argument("--snapshot", choices=("last", "best"), default="best")
    parser.add_argument("--evaluation-set", choices=("external", "train", "val"), default="external",
                        help="train/val use only that original cache split, with matching checkpoint provenance")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--skip-episode-plots", action="store_true",
                        help="retain all predictions and metrics; generate summary plots without per-episode trajectories")
    args = parser.parse_args()
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    print(evaluate(args))


if __name__ == "__main__":
    main()
