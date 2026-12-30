#!/usr/bin/env python
"""Validate configuration and train the multi-dataset tactile FRS decoder."""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import importlib.metadata
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tomllib
from typing import Any
import urllib.parse

from packaging.markers import default_environment
from packaging.requirements import Requirement
import yaml

from utils.reversal import REVERSE_STEPS, require_reverse_steps
from utils.tacfrs import TRSpec

from train.pi05_frs.utils.path_safety import validate_fresh_output_root
from train.pi05_frs.utils.path_safety import validate_implicit_resume_root
from train.pi05_frs.utils.path_safety import validate_output_roots
from train.pi05_frs.utils.bimanual_schema import BIMANUAL_LOSS_MODE
from train.pi05_frs.utils.bimanual_schema import validate_bimanual_action_dim
from train.pi05_frs.utils.bimanual_schema import validate_bimanual_tactile_keys
from train.pi05_frs.utils.objective_schema import COMPOSITE_GATED_LOSS_MODE
from train.pi05_frs.utils.objective_schema import LEARNED_RESIDUAL_GATED_LOSS_MODE
from train.pi05_frs.utils.objective_schema import live_supervision


TRAIN_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = TRAIN_ROOT.parent.parent
DEFAULT_CONFIG = REPO_ROOT / "configs" / "tacfrs.yaml"
train_decoder: Any = None

LEROBOT_V3_DEFAULT_FEATURES = {
    "timestamp": {"dtype": "float32", "shape": (1,), "names": None},
    "frame_index": {"dtype": "int64", "shape": (1,), "names": None},
    "episode_index": {"dtype": "int64", "shape": (1,), "names": None},
    "index": {"dtype": "int64", "shape": (1,), "names": None},
    "task_index": {"dtype": "int64", "shape": (1,), "names": None},
}

ROOT_KEYS = {
    "tr_version", "tr_variant", "num_arms", "output_dim_per_arm",
    "checkpoint",
    "allow_download",
    "datasets",
    "action_cache",
    "tactile_embedding_cache",
    "model",
    "norm_stats",
    "frs_training",
}
DATASET_KEYS = {"repo_id", "root", "revision", "action_key", "rename_map"}
ACTION_CACHE_KEYS = {
    "num_train_episodes",
    "num_val_episodes",
    "root",
    "model_sample_steps",
    "reverse_steps",
    "reverse_solver",
    "batch_size",
    "load_workers",
    "flush_every",
    "inference_seed",
    "split_seed",
    "val_fraction",
    "frame_stride",
    "drop_tail_action_chunks",
    "max_episodes",
    "max_samples",
}
TACTILE_CACHE_KEYS = {
    "enabled",
    "root",
    "dtype",
    "precompute_batch_size",
    "precompute_num_workers",
    "precompute_prefetch_factor",
    "precompute_video_backend",
    "precompute_flush_every",
}
MODEL_KEYS = {
    "state_action_profile",
    "state_dim",
    "robot_action_dim",
    "use_tactile_encoder",
    "tactile_encoder_path",
    "freeze_tactile_encoder",
    "tactile_keys",
    "tactile_embedding_dim",
    "tactile_num_tokens",
    "tactile_image_size",
    "state_conditioning",
    "state_dropout_rate",
    "camera_map",
    "action_dim",
    "action_horizon",
    "paligemma_variant",
    "action_expert_variant",
}
STATE_ACTION_PROFILES = {
    "dual-arm-20x20": {
        "state_dim": 20,
        "robot_action_dim": 20,
        "tactile_basenames": (
            "tactile_left_0",
            "tactile_right_0",
            "tactile_left_1",
            "tactile_right_1",
        ),
        "camera_slots": {"left_wrist_0_rgb", "right_wrist_0_rgb"},
    },
    "single-right-arm-7x10": {
        "state_dim": 7,
        "robot_action_dim": 10,
        "tactile_keys": (
            "observation.images.tactile_left_1",
            "observation.images.tactile_right_1",
        ),
        "camera_slots": {"right_wrist_0_rgb"},
    },
}
NORM_STATS_KEYS = {"dir", "asset_id", "use_quantile_norm"}
TRAINING_KEYS = {
    "bf16",
    "sampled_step_weight",
    "live_supervision",
    "output",
    "tactile_window_divisor",
    "history_stride",
    "loss_mode",
    "composite_fm_target",
    "composite_decode_target",
    "loss_action_dim",
    "supervision_mode",
    "save_training_raw",
    "gate_tau",
    "gate_temperature",
    "gate_lambda",
    "aux_decode_weight",
    "aux_decode_steps",
    "aux_decode_solver",
    "low_gate_safety_weight",
    "low_gate_safety_margin",
    "low_gate_regression_margin",
    "oracle_safe_mse_threshold",
    "oracle_repair_mse_threshold",
    "gate_classification_weight",
    "residual_loss_weight",
    "execute_loss_weight",
    "preserve_loss_weight",
    "residual_bound",
    "rank_low_gate_threshold",
    "rank_high_gate_threshold",
    "rank_weight",
    "rank_margin",
    "repair_weight",
    "repair_margin",
    "best_max_low_gate_unsafe_frac",
    "best_min_high_gate_gain",
    "best_min_high_gate_rank_satisfied_frac",
    "best_min_high_gate_repair_satisfied_frac",
    "best_max_high_gate_harm_p95",
    "best_max_low_gate_regression_frac",
    "model_dim",
    "depth",
    "num_heads",
    "mlp_ratio",
    "learning_rate",
    "weight_decay",
    "grad_clip_norm",
    "warmup_epochs",
    "lr_reference_dim",
    "min_lr_ratio",
    "lr_schedule",
    "batch_size",
    "epochs",
    "validation_steps",
    "eval_every",
    "seed",
    "write_plots",
    "resume",
    "resume_from",
}


def load_config(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as file:
        value = yaml.safe_load(file)
    if not isinstance(value, dict):
        raise ValueError(f"config root must be a mapping: {path}")
    if "train" in value or "deploy" in value:
        _reject_unknown_keys(value, {"train", "deploy"}, prefix="config")
        value = dict(_mapping(value.get("train"), "train"))
        spec = TRSpec.from_config(value)
        model = spec.model_config(_mapping(value.get("model"), "model"))
        model.setdefault("tactile_keys", list(spec.tactile_keys))
        model.setdefault("tactile_num_tokens", 2 * spec.num_arms)
        value["model"] = model
        value["norm_stats"] = {"use_quantile_norm": True, **_mapping(value.get("norm_stats"), "norm_stats")}
    elif "tr_version" in value:
        raise ValueError("单任务 TacFRS 参数必须放在 train 段")
    return value


def _mapping(value: object, field: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"config.{field} must be a mapping")
    return value


def _reject_unknown_keys(
    value: Mapping[str, Any], allowed: set[str], *, prefix: str
) -> None:
    unknown = sorted(set(value) - allowed)
    if unknown:
        raise ValueError(f"{prefix}.{unknown[0]} is an unknown configuration key")


def _nonempty_string(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"config.{field} must be a non-empty string")
    if any(character in value for character in ("\n", "\r", "\0")):
        raise ValueError(f"config.{field} contains an invalid path/string character")
    return value


def _boolean(section: Mapping[str, Any], key: str, *, prefix: str, default: bool) -> bool:
    value = section.get(key, default)
    if type(value) is not bool:
        raise ValueError(f"config.{prefix}{key} must be a boolean")
    return value


def _integer(
    section: Mapping[str, Any],
    key: str,
    *,
    prefix: str,
    default: int,
    minimum: int = 1,
) -> int:
    value = section.get(key, default)
    if type(value) is not int or value < minimum:
        raise ValueError(f"config.{prefix}{key} must be an integer >= {minimum}")
    return value


def _number(section: Mapping[str, Any], key: str, *, prefix: str, default: float) -> float:
    value = section.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"config.{prefix}{key} must be a number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"config.{prefix}{key} must be finite")
    return result


def _string_mapping(value: object, field: str, *, nonempty: bool) -> Mapping[str, str]:
    mapping = _mapping(value, field)
    if nonempty and not mapping:
        raise ValueError(f"config.{field} must not be empty")
    for key, item in mapping.items():
        _nonempty_string(key, f"{field} key")
        _nonempty_string(item, f"{field}.{key}")
    return mapping  # type: ignore[return-value]


def _is_url(value: str) -> bool:
    return bool(urllib.parse.urlparse(value).scheme)


def resolve_local_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return (path if path.is_absolute() else REPO_ROOT / path).resolve(strict=False)


def resolve_url_or_local_path(value: str) -> str:
    return value if _is_url(value) else str(resolve_local_path(value))


def _local_path(value: object, field: str) -> Path:
    text = _nonempty_string(value, field)
    if _is_url(text):
        raise ValueError(f"config.{field} must be a local filesystem path")
    return resolve_local_path(text)


def _output_target(value: object, field: str) -> Path:
    text = _nonempty_string(value, field)
    if _is_url(text):
        raise ValueError(f"config.{field} must be a local filesystem path")
    candidate = Path(text).expanduser()
    path = candidate if candidate.is_absolute() else REPO_ROOT / candidate
    return validate_output_roots({f"config.{field}": path})[f"config.{field}"]


def _json_mapping(path: Path, label: str) -> Mapping[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"{label} is missing: {path}")
    try:
        with path.open(encoding="utf-8") as file:
            value = json.load(file)
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read {label} {path}: {error}") from error
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must contain a JSON mapping: {path}")
    return value


def _probe_nvidia_gpu() -> list[str]:
    executable = os.environ.get("FRS_NVIDIA_SMI") or shutil.which("nvidia-smi")
    if not executable:
        raise RuntimeError("GPU preflight failed: nvidia-smi is not available")
    try:
        result = subprocess.run(
            [executable, "-L"],
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError) as error:
        raise RuntimeError(f"GPU preflight failed while running nvidia-smi: {error}") from error
    gpu_lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    if result.returncode != 0 or not gpu_lines:
        detail = result.stderr.strip() or "no NVIDIA GPU was reported"
        raise RuntimeError(f"GPU preflight failed: {detail}")
    return gpu_lines


def _owned_pipeline_log() -> str | None:
    if os.environ.get("FRS_PIPELINE_STAGE") not in {
        "checkpoint-smoke",
        "precompute-tactile",
        "prepare-pi05-cache",
        "train-frs",
    }:
        return None
    return os.environ.get("FRS_PIPELINE_LOG")


def production_runtime_requirements(
    *,
    pyproject_path: Path = TRAIN_ROOT / "pyproject.toml",
    marker_environment: Mapping[str, str] | None = None,
) -> tuple[Requirement, ...]:
    """Return applicable production requirements without importing their modules."""

    with pyproject_path.open("rb") as file:
        project = tomllib.load(file).get("project")
    if not isinstance(project, Mapping):
        raise RuntimeError(f"project metadata is missing from {pyproject_path}")
    dependencies = project.get("dependencies")
    if not isinstance(dependencies, list) or not dependencies:
        raise RuntimeError(f"project.dependencies is missing from {pyproject_path}")
    environment = dict(default_environment())
    if marker_environment is not None:
        environment.update(marker_environment)
    applicable: list[Requirement] = []
    for value in dependencies:
        if not isinstance(value, str):
            raise RuntimeError(f"project dependency must be a string: {value!r}")
        requirement = Requirement(value)
        if requirement.marker is None or requirement.marker.evaluate(environment):
            applicable.append(requirement)
    return tuple(applicable)


def preflight_environment(
    *,
    version_getter: Any = importlib.metadata.version,
    gpu_probe: Any = _probe_nvidia_gpu,
    python_version: tuple[int, int] = sys.version_info[:2],
) -> None:
    """Check the locked runtime and accelerator without importing JAX or a model."""
    if tuple(python_version) != (3, 12):
        raise RuntimeError(
            "training requires exactly Python 3.12; "
            f"found {python_version[0]}.{python_version[1]}"
        )
    for requirement in production_runtime_requirements():
        distribution = requirement.name
        try:
            actual = version_getter(distribution)
        except importlib.metadata.PackageNotFoundError as error:
            raise RuntimeError(
                f"required dependency {distribution!r} is not installed"
            ) from error
        if requirement.specifier and not requirement.specifier.contains(
            actual, prereleases=True
        ):
            raise RuntimeError(
                f"required dependency {distribution} must satisfy "
                f"{requirement.specifier}, found {actual}"
            )
    if not gpu_probe():
        raise RuntimeError("GPU preflight failed: no NVIDIA GPU was reported")


def _validate_encoder_checkpoint(
    path: Path, *, expected_embedding_dim: int, expected_image_size: int
) -> None:
    metadata = _json_mapping(path / "checkpoint.json", "tactile encoder checkpoint metadata")
    params_name = _nonempty_string(
        metadata.get("params_file", "params.npz"), "model.tactile_encoder params_file"
    )
    encoder_dir = path.resolve()
    relative_params_path = Path(params_name)
    if relative_params_path.is_absolute():
        raise ValueError(
            "tactile encoder params_file must remain within the checkpoint directory"
        )
    params_path = (encoder_dir / relative_params_path).resolve(strict=False)
    try:
        params_path.relative_to(encoder_dir)
    except ValueError as error:
        raise ValueError(
            "tactile encoder params_file must remain within the checkpoint directory"
        ) from error
    if not params_path.exists():
        raise FileNotFoundError(f"tactile encoder params_file is missing: {params_path}")
    if not params_path.is_file():
        raise ValueError(f"tactile encoder params_file must be a regular file: {params_path}")
    parameter_paths = metadata.get("parameter_paths")
    if not isinstance(parameter_paths, list) or not parameter_paths:
        raise ValueError("tactile encoder checkpoint parameter_paths must be a non-empty list")
    try:
        import numpy as np

        with np.load(params_path, allow_pickle=False) as archive:
            expected_names = {f"p{index:05d}" for index in range(len(parameter_paths))}
            actual_names = set(archive.files)
            if actual_names != expected_names:
                raise ValueError(
                    "array names do not match checkpoint parameter_paths: "
                    f"{sorted(actual_names)} != {sorted(expected_names)}"
                )
            for name in sorted(actual_names):
                array = archive[name]
                if array.dtype.hasobject or array.dtype.fields is not None:
                    raise ValueError(f"array {name} has an unsafe dtype")
                if array.size == 0:
                    raise ValueError(f"array {name} is empty")
    except (OSError, KeyError, ValueError) as error:
        raise ValueError(
            f"tactile encoder params_file is not a valid npz array archive: {params_path}: {error}"
        ) from error
    if not any(str(value).startswith("tactile_resnet/") for value in parameter_paths):
        raise ValueError("tactile encoder checkpoint is missing tactile_resnet parameters")
    clip_config = metadata.get("tactile_clip_config")
    if not isinstance(clip_config, Mapping):
        raise ValueError("tactile encoder checkpoint is missing tactile_clip_config")
    embedding_dim = clip_config.get("embedding_dim")
    if type(embedding_dim) is not int or embedding_dim != expected_embedding_dim:
        raise ValueError(
            "tactile encoder embedding_dim does not match "
            f"config.model.tactile_embedding_dim: {embedding_dim!r} != {expected_embedding_dim}"
        )
    image_size = clip_config.get("tactile_image_size")
    if type(image_size) is not int or image_size != expected_image_size:
        raise ValueError(
            "tactile encoder tactile_image_size does not match "
            f"config.model.tactile_image_size: {image_size!r} != {expected_image_size}"
        )


def _stat_width(value: object, *, label: str) -> int:
    try:
        import numpy as np

        array = np.asarray(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{label} must be a numeric array") from error
    if array.ndim < 1 or array.size == 0 or array.dtype.kind not in "fiu":
        raise ValueError(f"{label} must be a non-empty numeric array")
    if not np.isfinite(array).all():
        raise ValueError(f"{label} must contain only finite values")
    return int(array.shape[-1])


def _stat_vector(value: object, *, label: str, expected_width: int) -> Any:
    try:
        import numpy as np

        array = np.asarray(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{label} must be a numeric array") from error
    if array.ndim != 1:
        raise ValueError(f"{label} must be a one-dimensional numeric array")
    if array.size == 0 or array.dtype.kind not in "fiu":
        raise ValueError(f"{label} must be a non-empty numeric array")
    if not np.isfinite(array).all():
        raise ValueError(f"{label} must contain only finite values")
    if array.shape != (expected_width,):
        raise ValueError(
            f"{label} width {array.shape[0]} does not match "
            f"dataset feature width {expected_width}"
        )
    return array


def _validate_norm_stats(
    path: Path,
    *,
    use_quantile_norm: bool,
    expected_widths: Mapping[str, int],
) -> None:
    payload = _json_mapping(path / "norm_stats.json", "norm stats")
    stats = payload.get("norm_stats")
    if not isinstance(stats, Mapping):
        raise ValueError("norm stats JSON must contain a norm_stats mapping")
    for name in ("state", "actions"):
        values = stats.get(name)
        if not isinstance(values, Mapping):
            raise ValueError(f"norm stats are missing {name}")
        required = {"mean", "std"}
        if use_quantile_norm:
            required.update(("q01", "q99"))
        present_quantiles = {"q01", "q99"} & set(values)
        if present_quantiles and present_quantiles != {"q01", "q99"}:
            raise ValueError(f"norm stats {name} must provide q01 and q99 together")
        required.update(present_quantiles)
        missing = required - set(values)
        if missing:
            raise ValueError(f"norm stats {name} are missing {sorted(missing)}")
        expected_width = expected_widths[name]
        vectors: dict[str, Any] = {}
        for field in sorted(required):
            vectors[field] = _stat_vector(
                values[field],
                label=f"norm stats {name}.{field}",
                expected_width=expected_width,
            )
        if (vectors["std"] < 0).any():
            raise ValueError(f"norm stats {name}.std must be non-negative")
        if {"q01", "q99"} <= set(vectors) and not (
            vectors["q99"] > vectors["q01"]
        ).all():
            raise ValueError(
                f"norm stats {name}.q99 must be greater than q01 at every position"
            )


def _feature_width(features: Mapping[str, Any], key: str, *, label: str) -> int:
    feature = features.get(key)
    if not isinstance(feature, Mapping):
        raise ValueError(f"{label} feature {key!r} is missing")
    shape = feature.get("shape")
    if (
        not isinstance(shape, list)
        or len(shape) != 1
        or type(shape[0]) is not int
        or shape[0] < 1
    ):
        raise ValueError(f"{label} feature {key!r} must have a one-dimensional shape")
    return int(shape[0])


def _dataset_asset_path(
    dataset_root: Path,
    template: str,
    *,
    label: str,
    format_values: Mapping[str, Any],
) -> Path:
    try:
        relative = Path(template.format(**format_values))
    except (KeyError, ValueError) as error:
        raise ValueError(f"dataset {label} path template is invalid: {error}") from error
    if relative.is_absolute():
        raise ValueError(f"dataset {label} path must be relative: {relative}")
    resolved = (dataset_root / relative).resolve(strict=False)
    try:
        resolved.relative_to(dataset_root.resolve())
    except ValueError as error:
        raise ValueError(f"dataset {label} path escapes its root: {relative}") from error
    return resolved


def _nonnegative_index(value: object, *, label: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{label} must be a non-negative integer")
    return value


def _nonnegative_number(value: object, *, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a non-negative finite number")
    result = float(value)
    if not math.isfinite(result) or result < 0:
        raise ValueError(f"{label} must be a non-negative finite number")
    return result


def _validate_dataset_metadata(
    dataset_root: Path,
    *,
    index: int,
    source: Mapping[str, Any],
    camera_map: Mapping[str, str],
    tactile_keys: Sequence[str],
) -> dict[str, int]:
    meta = dataset_root / "meta"
    info = _json_mapping(meta / "info.json", f"dataset {index} metadata")
    if info.get("codebase_version") != "v3.0":
        raise ValueError(f"dataset must be LeRobot v3.0: {dataset_root}")
    fps = info.get("fps")
    if isinstance(fps, bool) or not isinstance(fps, (int, float)) or fps <= 0:
        raise ValueError(f"dataset info fps must be positive: {dataset_root}")
    for field in ("total_episodes", "total_frames", "total_tasks"):
        value = info.get(field)
        if type(value) is not int or value <= 0:
            raise ValueError(f"dataset info {field} must be a positive integer: {dataset_root}")
    features = info.get("features")
    if not isinstance(features, Mapping):
        raise ValueError(f"dataset features must be a mapping: {dataset_root}")
    for key, expected in LEROBOT_V3_DEFAULT_FEATURES.items():
        feature = features.get(key)
        if not isinstance(feature, Mapping):
            raise ValueError(f"dataset default feature {key!r} is missing")
        shape = feature.get("shape")
        if (
            type(feature.get("dtype")) is not str
            or feature["dtype"] != expected["dtype"]
        ):
            raise ValueError(
                f"dataset default feature {key!r} dtype must be {expected['dtype']!r}"
            )
        if (
            not isinstance(shape, (list, tuple))
            or len(shape) != 1
            or type(shape[0]) is not int
            or shape[0] != 1
        ):
            raise ValueError(f"dataset default feature {key!r} shape must be [1]")
        if "names" not in feature or feature["names"] is not None:
            raise ValueError(
                f"dataset default feature {key!r} names must be explicitly null"
            )
    visual_keys = {
        str(key)
        for key, feature in features.items()
        if isinstance(feature, Mapping) and feature.get("dtype") in ("image", "video")
    }
    video_keys = {
        str(key)
        for key, feature in features.items()
        if isinstance(feature, Mapping) and feature.get("dtype") == "video"
    }
    non_video_keys = {
        str(key)
        for key, feature in features.items()
        if isinstance(feature, Mapping) and feature.get("dtype") != "video"
    }
    rename_map = source.get("rename_map", {})
    post_rename_visual_keys = {str(rename_map.get(key, key)) for key in visual_keys}
    required_visual_keys = set(camera_map.values()) | set(tactile_keys)
    missing_visual_keys = required_visual_keys - post_rename_visual_keys
    if missing_visual_keys:
        raise ValueError(
            "config.model.camera_map/tactile_keys reference missing dataset features "
            f"after rename for {source['repo_id']}: {sorted(missing_visual_keys)}"
        )
    action_key = str(source.get("action_key") or "action")
    widths = {
        "state": _feature_width(
            features, "observation.state", label=f"dataset {index}"
        ),
        "actions": _feature_width(features, action_key, label=f"dataset {index}"),
    }

    stats = _json_mapping(meta / "stats.json", f"dataset {index} stats")
    for stat_name, feature_key in (
        ("state", "observation.state"),
        ("actions", action_key),
    ):
        feature_stats = stats.get(feature_key)
        if not isinstance(feature_stats, Mapping):
            raise ValueError(f"dataset stats are missing {feature_key}: {dataset_root}")
        for field in ("min", "max", "mean", "std", "count"):
            if field not in feature_stats:
                raise ValueError(
                    f"dataset stats {feature_key} are missing {field}: {dataset_root}"
                )
        for field in ("min", "max", "mean", "std"):
            actual = _stat_width(
                feature_stats[field], label=f"dataset stats {feature_key}.{field}"
            )
            if actual != widths[stat_name]:
                raise ValueError(
                    f"dataset stats {feature_key}.{field} width {actual} does not match "
                    f"feature width {widths[stat_name]}"
                )

    tasks_path = meta / "tasks.parquet"
    episode_paths = sorted((meta / "episodes").glob("**/*.parquet"))
    if not tasks_path.is_file():
        raise FileNotFoundError(f"dataset tasks metadata is missing: {tasks_path}")
    if not episode_paths:
        raise FileNotFoundError(f"dataset episodes metadata is missing: {meta / 'episodes'}")
    try:
        import pyarrow.parquet as pq

        tasks_file = pq.ParquetFile(tasks_path)
        if not {"task", "task_index"}.issubset(tasks_file.schema_arrow.names):
            raise ValueError("tasks schema must contain task and task_index")
        if tasks_file.metadata.num_rows != int(info["total_tasks"]):
            raise ValueError("tasks row count does not match info.total_tasks")
        episode_columns: dict[str, list[Any]] = {}
        for episode_path in episode_paths:
            episode_file = pq.ParquetFile(episode_path)
            required = {
                "episode_index",
                "dataset_from_index",
                "dataset_to_index",
                "data/chunk_index",
                "data/file_index",
            }
            for video_key in video_keys:
                required.update(
                    (
                        f"videos/{video_key}/chunk_index",
                        f"videos/{video_key}/file_index",
                        f"videos/{video_key}/from_timestamp",
                        f"videos/{video_key}/to_timestamp",
                    )
                )
            if not required.issubset(episode_file.schema_arrow.names):
                missing = sorted(required - set(episode_file.schema_arrow.names))
                raise ValueError(
                    f"episodes schema is missing asset location fields: {missing}"
                )
            table = episode_file.read(columns=sorted(required))
            for name in required:
                episode_columns.setdefault(name, []).extend(table[name].to_pylist())
        episode_rows = len(episode_columns["episode_index"])
        if episode_rows != info["total_episodes"]:
            raise ValueError("episodes row count does not match info.total_episodes")

        episode_indices = [
            _nonnegative_index(value, label="episode_index")
            for value in episode_columns["episode_index"]
        ]
        if episode_indices != list(range(info["total_episodes"])):
            raise ValueError("episode_index values must be contiguous from zero")
        expected_start = 0
        data_references: set[tuple[int, int]] = set()
        video_references: set[tuple[str, int, int]] = set()
        for row in range(episode_rows):
            start = _nonnegative_index(
                episode_columns["dataset_from_index"][row],
                label="dataset_from_index",
            )
            stop = _nonnegative_index(
                episode_columns["dataset_to_index"][row],
                label="dataset_to_index",
            )
            if start != expected_start or stop <= start:
                raise ValueError(
                    "episode dataset_from_index/dataset_to_index ranges must be "
                    "contiguous and non-empty"
                )
            expected_start = stop
            data_references.add(
                (
                    _nonnegative_index(
                        episode_columns["data/chunk_index"][row],
                        label="data/chunk_index",
                    ),
                    _nonnegative_index(
                        episode_columns["data/file_index"][row],
                        label="data/file_index",
                    ),
                )
            )
            for video_key in video_keys:
                from_timestamp = _nonnegative_number(
                    episode_columns[f"videos/{video_key}/from_timestamp"][row],
                    label=f"videos/{video_key}/from_timestamp",
                )
                to_timestamp = _nonnegative_number(
                    episode_columns[f"videos/{video_key}/to_timestamp"][row],
                    label=f"videos/{video_key}/to_timestamp",
                )
                if to_timestamp < from_timestamp:
                    raise ValueError(
                        f"videos/{video_key}/to_timestamp must not precede from_timestamp"
                    )
                video_references.add(
                    (
                        video_key,
                        _nonnegative_index(
                            episode_columns[f"videos/{video_key}/chunk_index"][row],
                            label=f"videos/{video_key}/chunk_index",
                        ),
                        _nonnegative_index(
                            episode_columns[f"videos/{video_key}/file_index"][row],
                            label=f"videos/{video_key}/file_index",
                        ),
                    )
                )
        if expected_start != info["total_frames"]:
            raise ValueError("episode frame ranges do not match info.total_frames")

        data_template = info.get(
            "data_path", "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"
        )
        if not isinstance(data_template, str) or not data_template:
            raise ValueError("dataset info data_path must be a non-empty string")
        data_rows = 0
        required_data_columns = {
            "episode_index",
            "frame_index",
            "timestamp",
            "task_index",
            "observation.state",
            action_key,
        } | non_video_keys
        for chunk_index, file_index in sorted(data_references):
            data_path = _dataset_asset_path(
                dataset_root,
                data_template,
                label="data parquet",
                format_values={
                    "chunk_index": chunk_index,
                    "file_index": file_index,
                },
            )
            if not data_path.is_file():
                raise FileNotFoundError(f"dataset data parquet is missing: {data_path}")
            data_file = pq.ParquetFile(data_path)
            missing_columns = required_data_columns - set(data_file.schema_arrow.names)
            if missing_columns:
                raise ValueError(
                    f"dataset data parquet is missing columns: {sorted(missing_columns)}"
                )
            data_rows += data_file.metadata.num_rows
        if data_rows != info["total_frames"]:
            raise ValueError("data parquet row count does not match info.total_frames")

        if video_keys:
            video_template = info.get(
                "video_path",
                "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
            )
            if not isinstance(video_template, str) or not video_template:
                raise ValueError("dataset info video_path must be a non-empty string")
            for video_key, chunk_index, file_index in sorted(video_references):
                video_path = _dataset_asset_path(
                    dataset_root,
                    video_template,
                    label=f"video assets {video_key}",
                    format_values={
                        "video_key": video_key,
                        "chunk_index": chunk_index,
                        "file_index": file_index,
                    },
                )
                if not video_path.is_file() or video_path.stat().st_size == 0:
                    raise FileNotFoundError(f"dataset video asset is missing: {video_path}")
    except (OSError, ValueError) as error:
        raise ValueError(f"invalid dataset tasks/episodes metadata: {error}") from error
    return widths


def source_cache_dir(cache_root: str | Path, repo_id: str) -> Path:
    parts = [part for part in repo_id.replace("\\", "/").split("/") if part not in ("", ".", "..")]
    if not parts:
        raise ValueError(f"invalid repo id: {repo_id!r}")
    return resolve_local_path(cache_root).joinpath(*parts)


def resolved_dataset_sources(
    datasets: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    return [
        {**source, "root": str(resolve_local_path(str(source["root"])))}
        for source in datasets
    ]


def validate_config(config: Mapping[str, Any], *, check_paths: bool) -> Mapping[str, Any]:
    if not isinstance(config, Mapping):
        raise ValueError("config root must be a mapping")
    _reject_unknown_keys(config, ROOT_KEYS, prefix="config")

    checkpoint = _nonempty_string(config.get("checkpoint"), "checkpoint")
    allow_download = _boolean(config, "allow_download", prefix="", default=True)
    datasets_value = config.get("datasets")
    if not isinstance(datasets_value, list) or not datasets_value:
        raise ValueError("config.datasets must be a non-empty list")
    datasets: list[Mapping[str, Any]] = []
    for index, source_value in enumerate(datasets_value):
        if not isinstance(source_value, Mapping):
            raise ValueError(f"config.datasets[{index}] must be a mapping")
        source = source_value
        for ignored_key in ("episodes", "weight"):
            if ignored_key in source:
                raise ValueError(
                    f"config.datasets[{index}].{ignored_key} is not supported by the "
                    "complete pipeline and would be ignored"
                )
        _reject_unknown_keys(source, DATASET_KEYS, prefix=f"config.datasets[{index}]")
        _nonempty_string(source.get("repo_id"), f"datasets[{index}].repo_id")
        _nonempty_string(source.get("root"), f"datasets[{index}].root")
        if source.get("revision") is not None:
            _nonempty_string(source["revision"], f"datasets[{index}].revision")
        if source.get("action_key") is not None:
            _nonempty_string(source["action_key"], f"datasets[{index}].action_key")
        _string_mapping(source.get("rename_map", {}), f"datasets[{index}].rename_map", nonempty=False)
        datasets.append(source)

    action_cache = _mapping(config.get("action_cache"), "action_cache")
    tactile_cache = _mapping(config.get("tactile_embedding_cache"), "tactile_embedding_cache")
    model = _mapping(config.get("model"), "model")
    norm_stats = _mapping(config.get("norm_stats"), "norm_stats")
    training = _mapping(config.get("frs_training"), "frs_training")
    for section, allowed, prefix in (
        (action_cache, ACTION_CACHE_KEYS, "config.action_cache"),
        (tactile_cache, TACTILE_CACHE_KEYS, "config.tactile_embedding_cache"),
        (model, MODEL_KEYS, "config.model"),
        (norm_stats, NORM_STATS_KEYS, "config.norm_stats"),
        (training, TRAINING_KEYS, "config.frs_training"),
    ):
        _reject_unknown_keys(section, allowed, prefix=prefix)

    spec = None
    if any(key in config for key in ("tr_version", "num_arms", "output_dim_per_arm")):
        spec = TRSpec.from_config(config)
        legacy_keys = {
            "loss_mode", "loss_action_dim", "supervision_mode", "gate_lambda",
            "composite_fm_target", "composite_decode_target", "low_gate_regression_margin",
            "write_plots",
        }
        conflicts = sorted(k for k in training if k in legacy_keys or k.startswith("best_"))
        if conflicts:
            raise ValueError(f"新版 TacFRS 不接受旧训练参数 {conflicts}")
        if model.get("state_action_profile") != spec.profile or model.get("state_conditioning") is not True:
            raise ValueError("num_arms 与 model.state_action_profile 必须一致，且需开启 state_conditioning")
        if model.get("tactile_keys") != list(spec.tactile_keys):
            raise ValueError("触觉通道顺序与 num_arms 不匹配，源字段差异请用 rename_map")
        if not spec.aligned and "sampled_step_weight" in training:
            raise ValueError("sampled_step_weight 仅适用于 TR-07 和 TR-07-residual")
        if spec.aligned and "sampled_step_weight" in training:
            weight = _number(training, "sampled_step_weight", prefix="frs_training.", default=0.5)
            if not (0 < weight < 1 or (spec.predicts_delta and weight == 1)):
                interval = "(0, 1]" if spec.predicts_delta else "(0, 1)"
                raise ValueError(f"{spec.tr_version} 的 sampled_step_weight 必须在 {interval} 内")
    if _boolean(training, "bf16", prefix="frs_training.", default=False) and spec is None:
        raise ValueError("frs_training.bf16 仅用于单任务 TacFRS 训练")
    live_supervision(spec, training)
    loss_mode = training.get("loss_mode", "gt")
    from train.pi05_frs.utils.objective_schema import validate_uniform_objective
    validate_uniform_objective(
        training.get("loss_action_dim"), training.get("supervision_mode"),
        **{key: training.get(key, 0.0) for key in
           ("low_gate_safety_weight", "rank_weight", "repair_weight")},
    )
    if training.get("loss_action_dim") is not None:
        if loss_mode != COMPOSITE_GATED_LOSS_MODE:
            raise ValueError("uniform supervision requires composite_gated")
        if any(key in training for key in ("composite_fm_target", "composite_decode_target")):
            raise ValueError("use supervision_mode only; independent FM/decode switches are forbidden")
    fm_target = training.get("composite_fm_target", "gated")
    if fm_target not in ("gated", "gt"):
        raise ValueError("config.frs_training.composite_fm_target must be gated or gt")
    if fm_target != "gated" and loss_mode != COMPOSITE_GATED_LOSS_MODE:
        raise ValueError("composite_fm_target=gt requires composite_gated")
    decode_target = training.get("composite_decode_target", "gated")
    if decode_target not in ("gated", "gt"):
        raise ValueError("config.frs_training.composite_decode_target must be gated or gt")
    if decode_target == "gt" and fm_target != "gt":
        raise ValueError("composite_decode_target=gt requires composite_fm_target=gt")
    _boolean(training, "save_training_raw", prefix="frs_training.", default=False)
    if loss_mode not in (
        "gt",
        "predicted",
        "gated",
        COMPOSITE_GATED_LOSS_MODE,
        LEARNED_RESIDUAL_GATED_LOSS_MODE,
        BIMANUAL_LOSS_MODE,
    ):
        raise ValueError("config.frs_training.loss_mode is invalid")
    if (
        loss_mode
        in (
            COMPOSITE_GATED_LOSS_MODE,
            LEARNED_RESIDUAL_GATED_LOSS_MODE,
            BIMANUAL_LOSS_MODE,
        )
        and "gate_lambda" in training
    ):
        raise ValueError(
            f"config.frs_training.gate_lambda is not supported for {loss_mode}"
        )

    sanitized_cache_dirs = [
        source_cache_dir(str(action_cache.get("root", "")), str(source["repo_id"]))
        for source in datasets
    ]
    if len(set(sanitized_cache_dirs)) != len(sanitized_cache_dirs):
        raise ValueError(
            "config.datasets entries resolve to the same sanitized action-cache directory"
        )

    for section, key in (
        (action_cache, "root"),
        (tactile_cache, "root"),
        (model, "tactile_encoder_path"),
        (norm_stats, "dir"),
        (norm_stats, "asset_id"),
        (training, "output"),
    ):
        _nonempty_string(section.get(key), key)

    tactile_enabled = _boolean(
        tactile_cache, "enabled", prefix="tactile_embedding_cache.", default=True
    )
    use_tactile_encoder = _boolean(
        model, "use_tactile_encoder", prefix="model.", default=True
    )
    freeze_tactile_encoder = _boolean(
        model, "freeze_tactile_encoder", prefix="model.", default=True
    )
    if not tactile_enabled or not use_tactile_encoder or not freeze_tactile_encoder:
        raise ValueError(
            "the pipeline requires tactile_embedding_cache.enabled, "
            "model.use_tactile_encoder, and model.freeze_tactile_encoder to be true"
        )
    _boolean(model, "state_conditioning", prefix="model.", default=False)
    _boolean(norm_stats, "use_quantile_norm", prefix="norm_stats.", default=True)
    _boolean(training, "write_plots", prefix="frs_training.", default=True)
    _boolean(training, "resume", prefix="frs_training.", default=False)

    tactile_keys = model.get("tactile_keys")
    if not isinstance(tactile_keys, list) or not tactile_keys:
        raise ValueError("config.model.tactile_keys must be a non-empty list")
    for index, key in enumerate(tactile_keys):
        _nonempty_string(key, f"model.tactile_keys[{index}]")
    if loss_mode == BIMANUAL_LOSS_MODE:
        validate_bimanual_tactile_keys(tactile_keys)
    camera_map = _string_mapping(model.get("camera_map"), "model.camera_map", nonempty=True)
    allowed_cameras = {"base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb"}
    unknown_cameras = set(camera_map) - allowed_cameras
    if unknown_cameras:
        raise ValueError(
            f"config.model.camera_map has unknown keys: {sorted(unknown_cameras)}"
        )
    profile_name: str | None = None
    profile: Mapping[str, Any] | None = None
    state_dim: int | None = None
    robot_action_dim: int | None = None
    if model.get("state_action_profile") is not None:
        profile_name = _nonempty_string(
            model["state_action_profile"], "model.state_action_profile"
        )
        if profile_name not in STATE_ACTION_PROFILES:
            raise ValueError(
                "config.model.state_action_profile must be dual-arm-20x20 or "
                "single-right-arm-7x10"
            )
        profile = STATE_ACTION_PROFILES[profile_name]
        state_dim = _integer(
            model,
            "state_dim",
            prefix="model.",
            default=int(profile["state_dim"]),
        )
        robot_action_dim = _integer(
            model,
            "robot_action_dim",
            prefix="model.",
            default=int(profile["robot_action_dim"]),
        )
        if state_dim != profile["state_dim"] or robot_action_dim != profile["robot_action_dim"]:
            raise ValueError(
                f"config.model dimensions do not match profile {profile_name}: "
                f"state={state_dim}, robot_action={robot_action_dim}"
            )
        if "tactile_keys" in profile:
            expected_tactile_keys = tuple(profile["tactile_keys"])
            if tuple(tactile_keys) != expected_tactile_keys:
                raise ValueError(
                    f"config.model.tactile_keys must use the canonical tactile keys "
                    f"for profile {profile_name}: {expected_tactile_keys!r}"
                )
        else:
            tactile_basenames = tuple(
                str(key).rsplit(".", 1)[-1] for key in tactile_keys
            )
            if tactile_basenames != profile["tactile_basenames"]:
                raise ValueError(
                    f"config.model.tactile_keys do not match profile {profile_name}: "
                    f"{tactile_basenames!r} != {profile['tactile_basenames']!r}"
                )
        if set(camera_map) != profile["camera_slots"]:
            raise ValueError(
                f"config.model.camera_map slots do not match profile {profile_name}: "
                f"{sorted(camera_map)!r} != {sorted(profile['camera_slots'])!r}"
            )

    require_reverse_steps(action_cache.get("reverse_steps", REVERSE_STEPS))
    for key, default in (
        ("model_sample_steps", 10),
        ("batch_size", 16),
        ("load_workers", 4),
        ("flush_every", 8),
        ("frame_stride", 3),
    ):
        _integer(action_cache, key, prefix="action_cache.", default=default)
    _integer(action_cache, "inference_seed", prefix="action_cache.", default=0, minimum=0)
    _integer(action_cache, "split_seed", prefix="action_cache.", default=42, minimum=0)
    _integer(action_cache, "drop_tail_action_chunks", prefix="action_cache.", default=1, minimum=0)
    for key in ("max_episodes", "max_samples"):
        if action_cache.get(key) is not None:
            _integer(action_cache, key, prefix="action_cache.", default=1)
    reverse_solver = _nonempty_string(action_cache.get("reverse_solver", "fireflow"), "action_cache.reverse_solver")
    if action_cache.get("num_train_episodes") is not None or action_cache.get("num_val_episodes") is not None:
        for key in ("num_train_episodes", "num_val_episodes"):
            if action_cache.get(key) is None:
                raise ValueError("Both num_train_episodes and num_val_episodes are required")
            _integer(action_cache, key, prefix="action_cache.", default=1)
        if action_cache.get("max_episodes") is not None or action_cache.get("max_samples") is not None:
            raise ValueError("Exact episode budgets cannot be combined with max_episodes/max_samples")
    if reverse_solver not in ("euler", "fireflow", "slerpflow"):
        raise ValueError("config.action_cache.reverse_solver is invalid")
    val_fraction = _number(action_cache, "val_fraction", prefix="action_cache.", default=0.1)
    if not 0.0 < val_fraction < 1.0:
        raise ValueError("config.action_cache.val_fraction must be in (0, 1)")

    for key, default, minimum in (
        ("precompute_batch_size", 128, 1),
        ("precompute_num_workers", 4, 0),
        ("precompute_prefetch_factor", 2, 1),
        ("precompute_flush_every", 20, 1),
    ):
        _integer(tactile_cache, key, prefix="tactile_embedding_cache.", default=default, minimum=minimum)
    if tactile_cache.get("dtype", "float16") not in ("float16", "float32"):
        raise ValueError("config.tactile_embedding_cache.dtype must be float16 or float32")
    if tactile_cache.get("precompute_video_backend") is not None:
        _nonempty_string(
            tactile_cache["precompute_video_backend"],
            "tactile_embedding_cache.precompute_video_backend",
        )

    model_integers = {
        key: _integer(model, key, prefix="model.", default=default)
        for key, default in (
        ("tactile_embedding_dim", 512),
        ("tactile_num_tokens", 4),
        ("tactile_image_size", 224),
        ("action_dim", 32),
        ("action_horizon", 50),
        )
    }
    if loss_mode == BIMANUAL_LOSS_MODE or (spec is not None and spec.num_arms == 2):
        validate_bimanual_action_dim(
            model_integers["action_dim"], field_name="config.model.action_dim"
        )
    if profile_name is None and (
        len(tactile_keys) != 4 or model_integers["tactile_num_tokens"] != 4
    ):
        raise ValueError(
            "config.model.tactile_keys and tactile_num_tokens must each be exactly 4"
        )
    if profile_name is not None and len(tactile_keys) != model_integers["tactile_num_tokens"]:
        raise ValueError(
            "config.model.tactile_num_tokens must equal the number of tactile_keys"
        )
    if robot_action_dim is not None and model_integers["action_dim"] < robot_action_dim:
        raise ValueError(
            "config.model.action_dim cannot be smaller than model.robot_action_dim"
        )
    if profile_name == "single-right-arm-7x10" and model_integers["action_dim"] != 10:
        raise ValueError("single-right-arm-7x10 requires config.model.action_dim=10")
    state_dropout_rate = _number(
        model, "state_dropout_rate", prefix="model.", default=0.0
    )
    if not 0.0 <= state_dropout_rate < 1.0:
        raise ValueError("config.model.state_dropout_rate must be in [0, 1)")
    allowed_variants = {
        "dummy",
        "gemma_300m",
        "gemma_2b",
        "gemma_300m_lora",
        "gemma_2b_lora",
    }
    for key, default in (
        ("paligemma_variant", "gemma_2b"),
        ("action_expert_variant", "gemma_300m"),
    ):
        variant = _nonempty_string(model.get(key, default), f"model.{key}")
        if variant not in allowed_variants:
            raise ValueError(f"config.model.{key} is not a supported Gemma variant")

    training_integers = {
        key: _integer(training, key, prefix="frs_training.", default=default)
        for key, default in (
        ("tactile_window_divisor", 1),
        ("history_stride", 3),
        ("aux_decode_steps", 10),
        ("model_dim", 256),
        ("depth", 6),
        ("num_heads", 4),
        ("mlp_ratio", 4),
        ("batch_size", 64),
        ("epochs", 300),
        ("validation_steps", 10),
        ("eval_every", 5),
        )
    }
    _integer(training, "warmup_epochs", prefix="frs_training.", default=5, minimum=0)
    _integer(training, "lr_reference_dim", prefix="frs_training.", default=256)
    _integer(training, "seed", prefix="frs_training.", default=42, minimum=0)
    if (
        model_integers["action_horizon"]
        % training_integers["tactile_window_divisor"]
        != 0
    ):
        raise ValueError(
            "config.model.action_horizon must be divisible by "
            "config.frs_training.tactile_window_divisor"
        )
    if training_integers["model_dim"] % training_integers["num_heads"] != 0:
        raise ValueError(
            "config.frs_training.model_dim must be divisible by "
            "config.frs_training.num_heads"
        )
    numeric_defaults = {
        "gate_tau": 0.5,
        "gate_temperature": 0.1,
        "gate_lambda": 1.0,
        "aux_decode_weight": 1.0,
        "low_gate_safety_weight": 0.0,
        "low_gate_safety_margin": 0.03,
        "low_gate_regression_margin": 0.005,
        "oracle_safe_mse_threshold": 0.01,
        "oracle_repair_mse_threshold": 0.03,
        "gate_classification_weight": 1.0,
        "residual_loss_weight": 1.0,
        "execute_loss_weight": 4.0,
        "preserve_loss_weight": 4.0,
        "residual_bound": 0.25,
        "rank_low_gate_threshold": 0.3,
        "rank_high_gate_threshold": 0.7,
        "rank_weight": 0.0,
        "rank_margin": 0.0,
        "repair_weight": 0.0,
        "repair_margin": 0.0,
        "best_max_low_gate_unsafe_frac": 0.1,
        "best_min_high_gate_gain": 0.0,
        "best_min_high_gate_rank_satisfied_frac": 0.8,
        "best_min_high_gate_repair_satisfied_frac": 0.8,
        "best_max_high_gate_harm_p95": 0.03,
        "best_max_low_gate_regression_frac": 0.05,
        "learning_rate": 3e-4,
        "weight_decay": 1e-4,
        "grad_clip_norm": 1.0,
        "min_lr_ratio": 0.1,
    }
    numbers = {
        key: _number(training, key, prefix="frs_training.", default=default)
        for key, default in numeric_defaults.items()
    }
    if not 0.0 <= numbers["gate_tau"] <= 1.0:
        raise ValueError("config.frs_training.gate_tau must be in [0, 1]")
    if numbers["gate_temperature"] <= 0.0:
        raise ValueError("config.frs_training.gate_temperature must be positive")
    if numbers["learning_rate"] <= 0.0 or numbers["grad_clip_norm"] <= 0.0:
        raise ValueError("config.frs_training learning_rate and grad_clip_norm must be positive")
    if numbers["residual_bound"] <= 0.0:
        raise ValueError("config.frs_training.residual_bound must be positive")
    for key in (
        "gate_lambda",
        "aux_decode_weight",
        "low_gate_safety_weight",
        "low_gate_safety_margin",
        "low_gate_regression_margin",
        "oracle_safe_mse_threshold",
        "oracle_repair_mse_threshold",
        "gate_classification_weight",
        "residual_loss_weight",
        "execute_loss_weight",
        "preserve_loss_weight",
        "rank_weight",
        "rank_margin",
        "repair_weight",
        "repair_margin",
        "best_max_high_gate_harm_p95",
        "weight_decay",
    ):
        if numbers[key] < 0.0:
            raise ValueError(f"config.frs_training.{key} must be non-negative")
    low = numbers["rank_low_gate_threshold"]
    high = numbers["rank_high_gate_threshold"]
    if not 0.0 <= low < high <= 1.0:
        raise ValueError("config.frs_training gate thresholds must satisfy 0 <= low < high <= 1")
    if not (
        0.0
        <= numbers["oracle_safe_mse_threshold"]
        < numbers["oracle_repair_mse_threshold"]
    ):
        raise ValueError(
            "config.frs_training oracle thresholds must satisfy 0 <= safe < repair"
        )
    for key in (
        "best_max_low_gate_unsafe_frac",
        "best_min_high_gate_rank_satisfied_frac",
        "best_min_high_gate_repair_satisfied_frac",
        "best_max_low_gate_regression_frac",
        "min_lr_ratio",
    ):
        if not 0.0 <= numbers[key] <= 1.0:
            raise ValueError(f"config.frs_training.{key} must be in [0, 1]")
    if training.get("resume_from") not in (None, ""):
        _nonempty_string(training["resume_from"], "frs_training.resume_from")
    if training.get("aux_decode_solver", "fireflow") not in ("euler", "fireflow"):
        raise ValueError("config.frs_training.aux_decode_solver is invalid")
    if training.get("lr_schedule", "cosine") not in ("cosine", "constant"):
        raise ValueError("config.frs_training.lr_schedule is invalid")

    if _is_url(checkpoint) and not allow_download:
        raise ValueError("config.allow_download must be true for a URL checkpoint")

    output_roots = {
        "config.action_cache.root": _output_target(
            action_cache["root"], "action_cache.root"
        ),
        "config.tactile_embedding_cache.root": _output_target(
            tactile_cache["root"], "tactile_embedding_cache.root"
        ),
        "config.frs_training.output": _output_target(
            training["output"], "frs_training.output"
        ),
    }
    read_only_roots: dict[str, Path] = {
        "config.model.tactile_encoder_path": _local_path(
            model["tactile_encoder_path"], "model.tactile_encoder_path"
        ),
    }
    if not _is_url(checkpoint):
        read_only_roots["config.checkpoint"] = resolve_local_path(checkpoint)
    for index, source in enumerate(datasets):
        read_only_roots[f"config.datasets[{index}].root"] = _local_path(
            source["root"], f"datasets[{index}].root"
        )
    norm_dir_value = str(norm_stats["dir"])
    if not _is_url(norm_dir_value):
        read_only_roots["config.norm_stats asset"] = (
            resolve_local_path(norm_dir_value) / str(norm_stats["asset_id"])
        )
    resume_from = training.get("resume_from")
    if resume_from not in (None, ""):
        read_only_roots["config.frs_training.resume_from"] = resolve_local_path(
            str(resume_from)
        )
    validate_output_roots(output_roots, read_only_roots=read_only_roots)

    if not check_paths:
        return config

    if _is_url(checkpoint):
        pass
    else:
        checkpoint_path = resolve_local_path(checkpoint)
        if not checkpoint_path.is_dir():
            raise FileNotFoundError(f"checkpoint does not exist: {checkpoint_path}")
        if not (checkpoint_path / "params").is_dir():
            raise FileNotFoundError(f"checkpoint is missing params/: {checkpoint_path}")

    encoder = _local_path(model["tactile_encoder_path"], "model.tactile_encoder_path")
    if not encoder.is_dir():
        raise FileNotFoundError(f"tactile encoder does not exist: {encoder}")
    _validate_encoder_checkpoint(
        encoder,
        expected_embedding_dim=model_integers["tactile_embedding_dim"],
        expected_image_size=model_integers["tactile_image_size"],
    )
    dataset_widths: list[dict[str, int]] = []
    for index, source in enumerate(datasets):
        dataset_root = _local_path(source["root"], f"datasets[{index}].root")
        if not dataset_root.is_dir():
            raise FileNotFoundError(f"dataset does not exist: {dataset_root}")
        dataset_widths.append(
            _validate_dataset_metadata(
                dataset_root,
                index=index,
                source=source,
                camera_map=camera_map,
                tactile_keys=tactile_keys,
            )
        )
    expected_widths = dataset_widths[0]
    for index, widths in enumerate(dataset_widths[1:], start=1):
        if widths != expected_widths:
            raise ValueError(
                f"dataset {index} state/action feature widths {widths} do not match "
                f"dataset 0 {expected_widths}"
            )
    required_widths = (
        None
        if state_dim is None or robot_action_dim is None
        else {"state": state_dim, "actions": robot_action_dim}
    )
    if required_widths is not None and expected_widths != required_widths:
        raise ValueError(
            f"dataset state/action widths do not match profile {profile_name}: "
            f"{expected_widths} != {required_widths}"
        )
    norm_dir = str(norm_stats["dir"])
    if not _is_url(norm_dir):
        asset_dir = resolve_local_path(norm_dir) / str(norm_stats["asset_id"])
        if not asset_dir.is_dir():
            raise FileNotFoundError(f"norm stats asset does not exist: {asset_dir}")
        _validate_norm_stats(
            asset_dir,
            use_quantile_norm=bool(norm_stats["use_quantile_norm"]),
            expected_widths=expected_widths,
        )
    if resume_from not in (None, "") and not resolve_local_path(str(resume_from)).is_dir():
        raise FileNotFoundError(f"resume checkpoint does not exist: {resume_from}")
    if training.get("resume", False) and resume_from in (None, ""):
        last = _output_target(training["output"], "frs_training.output") / "last"
        validate_implicit_resume_root(output_roots["config.frs_training.output"])
        if not last.is_dir():
            raise FileNotFoundError(f"resume checkpoint does not exist: {last}")
    output_target = output_roots["config.frs_training.output"]
    is_resume = bool(training.get("resume", False) or resume_from not in (None, ""))
    if not is_resume:
        validate_fresh_output_root(
            output_target,
            owned_pipeline_log=_owned_pipeline_log(),
        )
    for value, field in (
        (action_cache["root"], "action_cache.root"),
        (tactile_cache["root"], "tactile_embedding_cache.root"),
        (training["output"], "frs_training.output"),
    ):
        target = _output_target(value, field)
        ancestor = target
        while not ancestor.exists() and ancestor != ancestor.parent:
            ancestor = ancestor.parent
        if not ancestor.is_dir() or not os.access(ancestor, os.W_OK):
            raise PermissionError(f"config.{field} has no writable parent: {ancestor}")
    return config


def _positive_int(config: Mapping[str, Any], key: str, default: int) -> int:
    return _integer(config, key, prefix="frs_training.", default=default)


def train_from_config(config: Mapping[str, Any], *, ablation: bool = False, evaluate: bool = False, tactile_refresh: str = "live") -> None:
    """历史单臂配方需显式启用 ablation，单任务版本直接按配置训练或评估。"""
    if "tr_version" not in config:
        if not ablation or config["frs_training"].get("loss_mode") != COMPOSITE_GATED_LOSS_MODE or evaluate:
            raise ValueError("主链路需使用 configs/tacfrs.yaml 的 train 段")
        validate_config(config, check_paths=True)
        _train_historical_ablation(config)
        return

    spec = TRSpec.from_config(config)
    if ablation:
        raise ValueError("--ablation 仅用于历史单臂消融")
    if tactile_refresh not in ("live", "frozen", "every_6"):
        raise ValueError("非法触觉刷新模式")
    if tactile_refresh != "live" and (not evaluate or not spec.aligned or spec.tr_variant != "full"):
        raise ValueError("非实时触觉刷新仅用于两版 TR-07 Full 离线评估")
    validate_config(config, check_paths=not evaluate)
    from train.pi05_frs.training import train_or_evaluate

    train_or_evaluate(config, spec, evaluate=evaluate, tactile_refresh=tactile_refresh)


def _train_historical_ablation(config: Mapping[str, Any]) -> None:
    # Keep the validation-only path free of JAX/model imports.
    decoder = train_decoder
    if decoder is None:
        from train.pi05_frs.train import train_decoder as decoder

    datasets = config["datasets"]
    action_cache = config["action_cache"]
    tactile_cache = config["tactile_embedding_cache"]
    model = config["model"]
    training = config["frs_training"]
    dataset_sources = resolved_dataset_sources(datasets)
    encoder_dir = resolve_local_path(str(model["tactile_encoder_path"]))
    if not encoder_dir.is_dir():
        raise FileNotFoundError(f"tactile encoder does not exist: {encoder_dir}")
    cache_dirs = [source_cache_dir(action_cache["root"], str(source["repo_id"])) for source in datasets]
    missing = [path for path in cache_dirs if not (path / "manifest.json").is_file()]
    if missing:
        raise FileNotFoundError(f"action caches are missing: {missing}")

    decoder(
        cache_dir=None,
        tactile_encoder_dir=encoder_dir,
        output_dir=resolve_local_path(str(training["output"])),
        dataset_repo_id=None,
        dataset_root=None,
        tactile_window_divisor=_positive_int(training, "tactile_window_divisor", 1),
        history_stride=_positive_int(training, "history_stride", 3),
        loss_mode=str(training.get("loss_mode", "gated")),
        composite_fm_target=str(training.get("composite_fm_target", "gated")),
        composite_decode_target=str(training.get("composite_decode_target", "gated")),
        loss_action_dim=training.get("loss_action_dim"),
        supervision_mode=training.get("supervision_mode"),
        save_training_raw=_boolean(training, "save_training_raw", prefix="frs_training.", default=False),
        gate_tau=float(training.get("gate_tau", 0.5)),
        gate_temperature=float(training.get("gate_temperature", 0.1)),
        gate_lambda=(
            0.0
            if training.get("loss_mode", "gated")
            in (
                COMPOSITE_GATED_LOSS_MODE,
                LEARNED_RESIDUAL_GATED_LOSS_MODE,
                BIMANUAL_LOSS_MODE,
            )
            else float(training.get("gate_lambda", 1.0))
        ),
        aux_decode_weight=float(training.get("aux_decode_weight", 1.0)),
        aux_decode_steps=_positive_int(training, "aux_decode_steps", 10),
        aux_decode_solver=str(training.get("aux_decode_solver", "fireflow")),
        low_gate_safety_weight=float(training.get("low_gate_safety_weight", 0.0)),
        low_gate_safety_margin=float(training.get("low_gate_safety_margin", 0.03)),
        low_gate_regression_margin=float(
            training.get("low_gate_regression_margin", 0.005)
        ),
        oracle_safe_mse_threshold=float(
            training.get("oracle_safe_mse_threshold", 0.01)
        ),
        oracle_repair_mse_threshold=float(
            training.get("oracle_repair_mse_threshold", 0.03)
        ),
        gate_classification_weight=float(
            training.get("gate_classification_weight", 1.0)
        ),
        residual_loss_weight=float(training.get("residual_loss_weight", 1.0)),
        execute_loss_weight=float(training.get("execute_loss_weight", 4.0)),
        preserve_loss_weight=float(training.get("preserve_loss_weight", 4.0)),
        residual_bound=float(training.get("residual_bound", 0.25)),
        rank_weight=float(training.get("rank_weight", 0.0)),
        rank_margin=float(training.get("rank_margin", 0.0)),
        repair_weight=float(training.get("repair_weight", 0.0)),
        repair_margin=float(training.get("repair_margin", 0.0)),
        low_gate_threshold=float(training.get("rank_low_gate_threshold", 0.3)),
        high_gate_threshold=float(training.get("rank_high_gate_threshold", 0.7)),
        state_conditioning=model.get("state_conditioning", False),
        state_dropout_rate=float(model.get("state_dropout_rate", 0.0)),
        best_max_low_gate_unsafe_frac=float(training.get("best_max_low_gate_unsafe_frac", 0.1)),
        best_min_high_gate_gain=float(training.get("best_min_high_gate_gain", 0.0)),
        best_min_high_gate_rank_satisfied_frac=float(training.get("best_min_high_gate_rank_satisfied_frac", 0.8)),
        best_min_high_gate_repair_satisfied_frac=float(
            training.get("best_min_high_gate_repair_satisfied_frac", 0.8)
        ),
        best_max_high_gate_harm_p95=float(
            training.get("best_max_high_gate_harm_p95", 0.03)
        ),
        best_max_low_gate_regression_frac=float(
            training.get("best_max_low_gate_regression_frac", 0.05)
        ),
        model_dim=_positive_int(training, "model_dim", 256),
        depth=_positive_int(training, "depth", 6),
        num_heads=_positive_int(training, "num_heads", 4),
        mlp_ratio=_positive_int(training, "mlp_ratio", 4),
        learning_rate=float(training.get("learning_rate", 3e-4)),
        weight_decay=float(training.get("weight_decay", 1e-4)),
        grad_clip_norm=float(training.get("grad_clip_norm", 1.0)),
        warmup_epochs=int(training.get("warmup_epochs", 5)),
        lr_reference_dim=int(training.get("lr_reference_dim", 256)),
        min_learning_rate_ratio=float(training.get("min_lr_ratio", 0.1)),
        cosine_decay=training.get("lr_schedule", "cosine") == "cosine",
        batch_size=_positive_int(training, "batch_size", 64),
        epochs=_positive_int(training, "epochs", 300),
        validation_steps=_positive_int(training, "validation_steps", 10),
        eval_every=_positive_int(training, "eval_every", 5),
        seed=int(training.get("seed", 42)),
        write_plots=training.get("write_plots", True),
        num_workers=0,
        prefetch_batches=1,
        load_threads=1,
        pipeline_prefetch=1,
        image_cache_size=0,
        encode_batch_size=1,
        resume=training.get("resume", False),
        resume_from=(None if training.get("resume_from") in (None, "") else resolve_local_path(str(training["resume_from"]))),
        cache_dirs=cache_dirs,
        dataset_sources=dataset_sources,
        tactile_embedding_cache_root=resolve_local_path(str(tactile_cache["root"])),
        tactile_keys=tuple(str(key) for key in model["tactile_keys"]),
        tactile_embedding_dim=int(model.get("tactile_embedding_dim", 512)),
        tactile_image_size=int(model.get("tactile_image_size", 224)),
        tactile_num_tokens=int(model.get("tactile_num_tokens", 4)),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--check-schema", action="store_true", help="仅校验训练配置，无需 GPU 或数据")
    mode.add_argument("--evaluate", action="store_true", help="读取 output/best 并离线评估")
    parser.add_argument("--eval-tactile-refresh", choices=("live", "frozen", "every_6"), default=None)
    parser.add_argument("--ablation", action="store_true", help="使用历史单臂消融配方")
    parser.add_argument("--print-output", action="store_true")
    args = parser.parse_args()
    if args.eval_tactile_refresh is not None and not args.evaluate:
        parser.error("--eval-tactile-refresh 仅与 --evaluate 合用")
    config = load_config(args.config)
    if "tr_version" in config:
        if args.ablation:
            parser.error("--ablation 仅用于历史单臂消融")
    elif not args.ablation or config.get("frs_training", {}).get("loss_mode") != COMPOSITE_GATED_LOSS_MODE:
        parser.error("请使用包含 train 段的 configs/tacfrs.yaml，历史消融需显式启用 --ablation")
    if args.check_schema:
        validate_config(config, check_paths=False)
        print(f"训练配置校验通过 {args.config}")
        return
    if args.check:
        preflight_environment()
        validate_config(config, check_paths=True)
        if args.print_output:
            print(resolve_local_path(str(config["frs_training"]["output"])))
        else:
            print(f"configuration and input paths are valid: {args.config}")
        return
    if args.print_output:
        parser.error("--print-output requires --check")
    train_from_config(config, ablation=args.ablation, evaluate=args.evaluate, tactile_refresh=args.eval_tactile_refresh or "live")


if __name__ == "__main__":
    main()
