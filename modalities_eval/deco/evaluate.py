"""Evaluate visual, tactile, task and state contributions for a DECO checkpoint."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import torch

from modalities_eval.deco.likelihood import (
    DECO_MODALITIES,
    ODE_SOLVERS,
    build_condition_context,
    compute_modality_contributions,
    supported_modalities,
)
from modalities_eval.deco.reporting import write_report
from train_deco.checkpoint import load_checkpoint
from train_deco.input_adapter import (
    letterbox_and_normalize,
    letterbox_tactile_images,
    select_deco_observation,
)
from train_deco.lerobot_vision_dataset import (
    TACTILE_NAMES,
    build_lerobot_vision_datasets,
)
from train_deco.model_factory import (
    MODEL_TYPE,
    STAGE2_MODEL_TYPE,
    build_model,
    build_stage2_model,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Paired full-minus-ablated log-likelihood modality evaluation for DECO"
        )
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--dataset-source",
        type=Path,
        required=True,
        help="LeRobot v2.1 root or multi-root manifest used by train_deco",
    )
    parser.add_argument("--split", choices=("train", "val"), default="val")
    parser.add_argument(
        "--modalities",
        nargs="+",
        choices=DECO_MODALITIES,
        default=list(DECO_MODALITIES),
    )
    parser.add_argument(
        "--strict-modalities",
        action="store_true",
        help="Fail instead of skipping conditioning paths absent from the checkpoint",
    )
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--max-samples", type=int, default=100)
    parser.add_argument("--sample-stride", type=int, default=1)
    parser.add_argument("--sample-start", type=int, default=0)
    parser.add_argument(
        "--episode-index",
        type=int,
        help="Evaluate a temporal curve from one source episode instead of the split-wide sample.",
    )
    parser.add_argument(
        "--source-name",
        help="Disambiguate --episode-index when a multi-root dataset reuses episode IDs.",
    )
    parser.add_argument("--episode-start-frame", type=int, default=0)
    parser.add_argument("--episode-frame-stride", type=int, default=10)
    parser.add_argument("--num-steps", type=int, default=20)
    parser.add_argument("--ode-solver", choices=ODE_SOLVERS, default="fireflow")
    parser.add_argument("--hutchinson-samples", type=int, default=1)
    parser.add_argument("--hutchinson-seed", type=int, default=0)
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--bootstrap-seed", type=int, default=0)
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("eval_outputs/deco_modalities"))
    parser.add_argument(
        "--allow-dataset-mismatch",
        action="store_true",
        help="Permit evaluation when the rebuilt dataset ID differs from the checkpoint",
    )
    return parser


def _require_checkpoint_payload(payload: object) -> tuple[dict, Mapping[str, object]]:
    if not isinstance(payload, dict):
        raise ValueError("DECO checkpoint must contain a mapping")
    missing = sorted({"model", "config", "stats"} - set(payload))
    if missing:
        raise ValueError(f"DECO checkpoint is missing required keys: {missing}")
    config = payload["config"]
    stats = payload["stats"]
    if not isinstance(config, dict):
        raise ValueError("checkpoint config must be a mapping")
    if not isinstance(stats, Mapping):
        raise ValueError("checkpoint stats must be a mapping")
    model_type = config.get("model_type")
    if model_type not in (MODEL_TYPE, STAGE2_MODEL_TYPE):
        raise ValueError(
            f"unsupported DECO model_type {model_type!r}; expected {MODEL_TYPE!r} "
            f"or {STAGE2_MODEL_TYPE!r}"
        )
    required_config = {
        "action_dim",
        "chunk_size",
        "hidden_dim",
        "layers",
        "heads",
        "image_size",
        "inference_steps",
        "rope_height",
        "rope_width",
        "camera_names",
        "observation_indices",
    }
    missing_config = sorted(required_config - set(config))
    if missing_config:
        raise ValueError(f"checkpoint config is missing: {missing_config}")
    if model_type == STAGE2_MODEL_TYPE and len(config["camera_names"]) != 2:
        raise ValueError("DECO Stage2 likelihood evaluation expects exactly two cameras")
    source_obs_dim = int(config.get("source_obs_dim", config.get("obs_dim", 0)))
    observation_indices = [int(index) for index in config["observation_indices"]]
    if (
        not observation_indices
        or len(set(observation_indices)) != len(observation_indices)
        or any(index < 0 or index >= source_obs_dim for index in observation_indices)
    ):
        raise ValueError("checkpoint observation_indices are invalid")
    if len(observation_indices) != int(config.get("obs_dim", len(observation_indices))):
        raise ValueError("checkpoint obs_dim does not match observation_indices")
    if model_type == STAGE2_MODEL_TYPE:
        if payload.get("stage") != 2 or payload.get("model_type") != STAGE2_MODEL_TYPE:
            raise ValueError("Stage2 checkpoint top-level identity is missing or incompatible")
        if list(config.get("tactile_field_order", ())) != list(TACTILE_NAMES):
            raise ValueError("Stage2 checkpoint tactile field order is incompatible")
    return config, stats


def _build_checkpoint_model(payload: dict, config: dict, device: torch.device):
    stage2 = config["model_type"] == STAGE2_MODEL_TYPE
    if stage2:
        if payload.get("stage") not in (None, 2):
            raise ValueError("Stage2 model config is paired with a non-Stage2 checkpoint")
        model = build_stage2_model(config, load_backbone=False)
    else:
        model = build_model(config, load_backbone=False)
    model.load_state_dict(payload["model"], strict=True)
    model.to(device).eval().requires_grad_(False)
    return model


def _build_checkpoint_dataset(
    dataset_source: Path,
    config: dict,
    stats: Mapping[str, object],
    split: str,
    *,
    allow_dataset_mismatch: bool,
):
    stage2 = config["model_type"] == STAGE2_MODEL_TYPE
    train_dataset, val_dataset = build_lerobot_vision_datasets(
        dataset_source,
        action_chunk_size=int(config["chunk_size"]),
        validation_ratio=float(config.get("validation_ratio", 0.1)),
        split_seed=int(config.get("episode_split_seed", 42)),
        include_tactile=stage2,
        stats_override=stats,
        state_action_profile=config.get("state_action_profile"),
    )
    dataset = train_dataset if split == "train" else val_dataset
    saved_dataset_id = config.get("dataset_id")
    rebuilt_dataset_id = dataset.manifest["dataset_id"]
    if (
        saved_dataset_id is not None
        and saved_dataset_id != rebuilt_dataset_id
        and not allow_dataset_mismatch
    ):
        raise ValueError(
            "dataset/checkpoint identity mismatch: "
            f"checkpoint={saved_dataset_id!r}, rebuilt={rebuilt_dataset_id!r}; "
            "use --allow-dataset-mismatch only for an intentional transfer evaluation"
        )
    expected = {
        "action_dim": int(config["action_dim"]),
        "chunk_size": int(config["chunk_size"]),
        "camera_names": list(config["camera_names"]),
    }
    actual = {
        "action_dim": dataset.action_dim,
        "chunk_size": dataset.action_chunk_size,
        "camera_names": list(dataset.metadata["camera_names"]),
    }
    for name in expected:
        if expected[name] != actual[name]:
            raise ValueError(
                f"dataset/checkpoint {name} mismatch: "
                f"checkpoint={expected[name]!r}, dataset={actual[name]!r}"
            )
    source_obs_dim = int(config.get("source_obs_dim", dataset.state_dim))
    if dataset.state_dim != source_obs_dim:
        raise ValueError(
            "dataset/checkpoint state dimension mismatch: "
            f"checkpoint={source_obs_dim}, dataset={dataset.state_dim}"
        )
    saved_task_ids = config.get("task_ids")
    if saved_task_ids is not None and list(saved_task_ids) != list(dataset.task_ids):
        raise ValueError(
            "dataset/checkpoint task IDs differ; task embeddings cannot be aligned safely"
        )
    return dataset


def _select_positions(
    dataset,
    *,
    start: int,
    stride: int,
    max_samples: int,
) -> list[int]:
    if start < 0:
        raise ValueError("sample_start must be non-negative")
    if stride < 1:
        raise ValueError("sample_stride must be positive")
    if max_samples < 1:
        raise ValueError("max_samples must be positive")
    eligible = [
        position
        for position in range(start, len(dataset), stride)
        if bool(dataset.sample_metadata(position)["full_action_horizon"])
    ]
    if not eligible:
        raise ValueError(
            "no samples have a complete action horizon after applying start/stride"
        )
    if len(eligible) <= max_samples:
        return eligible
    if max_samples == 1:
        return [eligible[len(eligible) // 2]]
    # Cover the split instead of silently taking samples from only its first episode.
    return [
        eligible[index * (len(eligible) - 1) // (max_samples - 1)]
        for index in range(max_samples)
    ]


def _select_episode_positions(
    dataset,
    *,
    episode_index: int,
    source_name: str | None,
    start_frame: int,
    frame_stride: int,
    max_samples: int,
) -> list[int]:
    if episode_index < 0:
        raise ValueError("episode_index must be non-negative")
    if start_frame < 0:
        raise ValueError("episode_start_frame must be non-negative")
    if frame_stride < 1:
        raise ValueError("episode_frame_stride must be positive")
    if max_samples < 1:
        raise ValueError("max_samples must be positive")

    matching_sources = set()
    eligible = []
    for position in range(len(dataset)):
        metadata = dataset.sample_metadata(position)
        if int(metadata["episode_index"]) != episode_index:
            continue
        source = str(metadata["source"])
        matching_sources.add(source)
        if source_name is not None and source != source_name:
            continue
        frame = int(metadata["frame_index"])
        if (
            frame >= start_frame
            and (frame - start_frame) % frame_stride == 0
            and bool(metadata["full_action_horizon"])
        ):
            eligible.append(position)

    if source_name is None and len(matching_sources) > 1:
        raise ValueError(
            f"episode_index={episode_index} exists in multiple sources "
            f"{sorted(matching_sources)}; provide --source-name"
        )
    if not matching_sources or (
        source_name is not None and source_name not in matching_sources
    ):
        source_suffix = "" if source_name is None else f" in source {source_name!r}"
        raise ValueError(f"episode_index={episode_index} was not found{source_suffix}")
    if not eligible:
        raise ValueError(
            "no complete action horizons remain for the requested episode/frame sampling"
        )
    return eligible[:max_samples]


def _stack_batch(dataset, positions: Sequence[int]) -> tuple[dict[str, torch.Tensor], list[dict]]:
    samples = [dataset[position] for position in positions]
    keys = set(samples[0])
    if any(set(sample) != keys for sample in samples[1:]):
        raise ValueError("dataset samples have inconsistent keys")
    batch = {key: torch.stack([sample[key] for sample in samples]) for key in keys}
    metadata = [dataset.sample_metadata(position) for position in positions]
    return batch, metadata


def _float_list(value: torch.Tensor) -> list[float]:
    return [float(item) for item in value.detach().cpu().tolist()]


def _batch_rows(
    *,
    metadata: list[dict],
    task_index: torch.Tensor,
    modalities: Sequence[str],
    full,
    ablated: Mapping[str, object],
) -> list[dict[str, object]]:
    full_logp = _float_list(full.log_likelihood)
    full_base = _float_list(full.log_p_base)
    full_divergence = _float_list(full.divergence_integral)
    task_ids = [int(item) for item in task_index.detach().cpu().tolist()]
    rows = []
    for modality in modalities:
        removed = ablated[modality]
        removed_logp = _float_list(removed.log_likelihood)
        removed_base = _float_list(removed.log_p_base)
        removed_divergence = _float_list(removed.divergence_integral)
        for index, sample_metadata in enumerate(metadata):
            delta_base = full_base[index] - removed_base[index]
            delta_divergence = full_divergence[index] - removed_divergence[index]
            rows.append(
                {
                    **sample_metadata,
                    "task_index": task_ids[index],
                    "modality": modality,
                    "full_log_likelihood": full_logp[index],
                    "ablated_log_likelihood": removed_logp[index],
                    "contribution": full_logp[index] - removed_logp[index],
                    "full_log_p_base": full_base[index],
                    "ablated_log_p_base": removed_base[index],
                    "delta_log_p_base": delta_base,
                    "full_divergence_integral": full_divergence[index],
                    "ablated_divergence_integral": removed_divergence[index],
                    "delta_divergence_integral": delta_divergence,
                }
            )
    return rows


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def evaluate(args: argparse.Namespace) -> dict[str, Path]:
    """Run checkpoint-backed likelihood ablations and write all report artifacts."""

    if args.batch_size < 1:
        raise ValueError("batch_size must be positive")
    if args.num_steps < 1:
        raise ValueError("num_steps must be positive")
    if args.hutchinson_samples < 1:
        raise ValueError("hutchinson_samples must be positive")
    if args.bootstrap_samples < 1:
        raise ValueError("bootstrap_samples must be positive")
    checkpoint_path = args.checkpoint.expanduser().resolve()
    dataset_source = args.dataset_source.expanduser().resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"DECO checkpoint not found: {checkpoint_path}")
    if not dataset_source.exists():
        raise FileNotFoundError(f"DECO dataset source not found: {dataset_source}")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"requested CUDA device is unavailable: {device}")

    payload = load_checkpoint(checkpoint_path, map_location="cpu")
    config, stats = _require_checkpoint_payload(payload)
    model = _build_checkpoint_model(payload, config, device)
    available = supported_modalities(model)
    requested = tuple(dict.fromkeys(args.modalities))
    skipped = tuple(modality for modality in requested if modality not in available)
    if skipped and args.strict_modalities:
        raise ValueError(
            f"checkpoint does not implement requested conditioning paths: {skipped}; "
            f"available={available}"
        )
    modalities = tuple(modality for modality in requested if modality in available)
    if not modalities:
        raise ValueError(f"none of the requested modalities is available; available={available}")

    dataset = _build_checkpoint_dataset(
        dataset_source,
        config,
        stats,
        args.split,
        allow_dataset_mismatch=args.allow_dataset_mismatch,
    )
    if args.episode_index is None:
        positions = _select_positions(
            dataset,
            start=args.sample_start,
            stride=args.sample_stride,
            max_samples=args.max_samples,
        )
        selection = {
            "strategy": "uniform_across_complete_horizon_positions",
            "full_action_horizon_only": True,
            "start": args.sample_start,
            "stride": args.sample_stride,
            "max_samples": args.max_samples,
        }
    else:
        positions = _select_episode_positions(
            dataset,
            episode_index=args.episode_index,
            source_name=args.source_name,
            start_frame=args.episode_start_frame,
            frame_stride=args.episode_frame_stride,
            max_samples=args.max_samples,
        )
        selection = {
            "strategy": "single_episode_temporal_curve",
            "full_action_horizon_only": True,
            "episode_index": args.episode_index,
            "source_name": args.source_name,
            "start_frame": args.episode_start_frame,
            "frame_stride": args.episode_frame_stride,
            "max_samples": args.max_samples,
        }
    observation_index = torch.tensor(
        [int(index) for index in config["observation_indices"]],
        device=device,
        dtype=torch.long,
    )
    stage2 = config["model_type"] == STAGE2_MODEL_TYPE
    rows: list[dict[str, object]] = []
    for offset in range(0, len(positions), args.batch_size):
        batch_positions = positions[offset : offset + args.batch_size]
        batch, metadata = _stack_batch(dataset, batch_positions)
        source_observation = batch["observation"].to(device)
        observation = select_deco_observation(source_observation, observation_index)
        images = letterbox_and_normalize(
            batch["images"].to(device), int(config["image_size"])
        )
        tactile_images = None
        if stage2:
            tactile_images = letterbox_tactile_images(
                batch["tactile_images"].to(device), (224, 224)
            )
        task_index = batch["task_index"].to(device)
        context = build_condition_context(
            model,
            images,
            observation,
            tactile_images=tactile_images,
            task_index=(task_index if bool(config.get("use_task_condition", False)) else None),
        )
        full, ablated, _ = compute_modality_contributions(
            model,
            context,
            batch["action"].to(device),
            modalities=modalities,
            num_steps=args.num_steps,
            hutchinson_samples=args.hutchinson_samples,
            hutchinson_seed=args.hutchinson_seed + offset,
            ode_solver=args.ode_solver,
        )
        rows.extend(
            _batch_rows(
                metadata=metadata,
                task_index=task_index,
                modalities=modalities,
                full=full,
                ablated=ablated,
            )
        )
        print(f"evaluated {min(offset + args.batch_size, len(positions))}/{len(positions)} samples")

    provenance = {
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": _sha256(checkpoint_path),
        "checkpoint_epoch": payload.get("epoch"),
        "checkpoint_dataset_id": config.get("dataset_id"),
        "model_type": config["model_type"],
        "dataset_source": str(dataset_source),
        "dataset_id": dataset.manifest["dataset_id"],
        "dataset_identity_match": config.get("dataset_id")
        == dataset.manifest["dataset_id"],
        "allow_dataset_mismatch": bool(args.allow_dataset_mismatch),
        "split": args.split,
        "selected_sample_count": len(positions),
        "dataset_positions": positions,
        "batch_size": args.batch_size,
        "selection": selection,
        "requested_modalities": list(requested),
        "evaluated_modalities": list(modalities),
        "skipped_modalities": list(skipped),
        "skipped_modality_reasons": {
            modality: (
                "requires a Stage2 tactile-image checkpoint"
                if modality == "tactile"
                else (
                    "requires use_task_condition=true; DECO has no text encoder"
                    if modality == "language_prompt"
                    else "checkpoint has no active state-conditioning path"
                )
            )
            for modality in skipped
        },
        "language_prompt_semantics": (
            "discrete_task_embedding_proxy; DECO has no text encoder"
        ),
        "ablation_semantics": {
            "vision": "zero encoded visual tokens",
            "tactile": "skip gated tactile cross-attention",
            "language_prompt": "zero discrete task embedding",
            "state": "zero encoded state embedding",
        },
        "contribution_definition": "log_p_ground_truth_full_minus_without_modality",
        "action_space": "checkpoint-normalized action chunks",
        "base_distribution": "elementwise standard normal",
        "ode_direction": "ground_truth_t0_to_gaussian_t1",
        "ode_solver": args.ode_solver,
        "num_steps": args.num_steps,
        "divergence_estimator": "paired_rademacher_hutchinson_vjp",
        "hutchinson_samples": args.hutchinson_samples,
        "hutchinson_seed": args.hutchinson_seed,
        "hutchinson_batch_seed_scheme": "base_seed_plus_batch_start_offset",
        "device": str(device),
        "torch_version": torch.__version__,
        "bootstrap": "episode-cluster resampling",
        "bootstrap_samples": args.bootstrap_samples,
        "bootstrap_seed": args.bootstrap_seed,
    }
    return write_report(
        rows,
        output_dir=args.output_dir,
        bootstrap_samples=args.bootstrap_samples,
        bootstrap_seed=args.bootstrap_seed,
        provenance=provenance,
    )


def main() -> None:
    args = _parser().parse_args()
    artifacts = evaluate(args)
    summary = json.loads(artifacts["summary"].read_text(encoding="utf-8"))
    for row in summary["ranking_by_mean_contribution"]:
        interval = row["mean_contribution_ci"]
        print(
            f"rank={row['rank']} modality={row['modality']} "
            f"mean_contribution={row['mean_contribution']:.6f} "
            f"ci95=[{interval['lower']:.6f}, {interval['upper']:.6f}]"
        )
    print(json.dumps({name: str(path) for name, path in artifacts.items()}, indent=2))


if __name__ == "__main__":
    main()
