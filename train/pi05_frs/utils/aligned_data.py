"""Read per-frame LeRobot states with the action cache's Pi0.5 preprocessing."""

from __future__ import annotations

import pathlib
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np


def integer_vector(values: Sequence[int] | np.ndarray, *, label: str) -> np.ndarray:
    """Convert a one-dimensional integer sequence without truncating fractional values."""
    array = np.asarray(values)
    if array.ndim != 1 or (array.size and array.dtype.kind not in "iu"):
        raise ValueError(f"{label} must be a one-dimensional integer sequence")
    return array.astype(np.int64, copy=False)


def load_normalized_states(
    metadata: Any,
    pairs: Any,
    source: Mapping[str, Any],
    starts: np.ndarray,
    ends: np.ndarray,
) -> np.ndarray:
    """Read scalar columns only, then reproduce the Pi0.5 state transform on CPU."""
    import pyarrow.parquet as pq

    from lerobot.policies.pi05_jax import transforms
    from train.pi05_frs.pi05_cache.policy_inputs import _match_norm_stats_dim
    from train.pi05_frs.pi05_cache.prepare import load_norm_stats_or_raise

    configuration = pairs.manifest.get("configuration") or {}
    rename_map = configuration.get("rename_map") or {}
    if not isinstance(rename_map, Mapping):
        raise ValueError("action cache rename_map must be a mapping")
    state_keys = [
        key for key in metadata.features
        if key.startswith("observation.") and rename_map.get(key, key) == "observation.state"
    ]
    if len(state_keys) != 1:
        raise ValueError(f"action cache must resolve exactly one state column, got {state_keys}")
    state_key = state_keys[0]
    state_dim = int(pairs.manifest["state_dim"])
    source_dim = int(metadata.features[state_key]["shape"][0])
    if source_dim != state_dim:
        raise ValueError(f"state width for {state_key} is {source_dim}, cache expects {state_dim}")

    paths = list(dict.fromkeys(metadata.root / metadata.get_data_file_path(i) for i in range(len(starts))))
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"LeRobot parquet file is missing: {path}")
    columns = ["index", "episode_index", "frame_index", state_key]
    table = pq.read_table(paths, columns=columns).sort_by("index")
    if len(table) != metadata.total_frames or any(table[name].null_count for name in columns):
        raise ValueError(f"missing frames or null state/index values in {metadata.root}")
    frame_indices = table["index"].to_numpy()
    if not np.array_equal(frame_indices, np.arange(metadata.total_frames, dtype=np.int64)):
        raise ValueError(f"LeRobot frame indices are not unique and contiguous in {metadata.root}")
    episode_indices = np.searchsorted(ends, frame_indices, side="right")
    if (
        not np.array_equal(table["episode_index"].to_numpy(), episode_indices)
        or not np.array_equal(table["frame_index"].to_numpy(), frame_indices - starts[episode_indices])
    ):
        raise ValueError(f"LeRobot frame/episode indices disagree with metadata in {metadata.root}")
    raw = np.stack(table[state_key].to_numpy()).astype(np.float32, copy=False)
    if raw.shape != (metadata.total_frames, state_dim) or not np.isfinite(raw).all():
        raise ValueError(f"invalid state values or shape {raw.shape} in {metadata.root}")

    stats_dir = source.get("norm_stats_dir") or configuration.get("norm_stats_dir")
    asset_id = configuration.get("norm_stats_asset_id")
    quantiles = configuration.get("use_quantile_norm")
    if not stats_dir or not isinstance(asset_id, str) or not asset_id or type(quantiles) is not bool:
        raise ValueError("action cache must specify norm_stats_dir, norm_stats_asset_id and use_quantile_norm")
    stats_path = pathlib.Path(stats_dir).expanduser() / asset_id / "norm_stats.json"
    if not stats_path.is_file():
        raise FileNotFoundError(f"local Pi0.5 norm stats file is missing: {stats_path}")
    state_stats, _ = load_norm_stats_or_raise(stats_path.parent.parent, stats_path.parent.name)
    state_stats = _match_norm_stats_dim(state_stats, state_dim, label="state")
    states = transforms.Normalize({"state": state_stats}, use_quantiles=quantiles)(
        {"state": raw}
    )["state"].astype(np.float32, copy=False)
    if not np.isfinite(states).all():
        raise ValueError(f"normalization produced non-finite state values in {metadata.root}")

    cache_frames = np.asarray(pairs.arrays["dataset_index"], dtype=np.int64)
    cache_episodes = np.asarray(pairs.arrays["episode_index"], dtype=np.int64)
    if (
        np.any(cache_frames < 0)
        or np.any(cache_frames >= len(states))
        or not np.array_equal(episode_indices[cache_frames], cache_episodes)
    ):
        raise ValueError(f"action cache records disagree with dataset episodes in {metadata.root}")
    cached_states = np.asarray(pairs.arrays["state"], dtype=np.float32)
    aligned_states = states[cache_frames]
    if not np.array_equal(cached_states, aligned_states):
        if cached_states.shape != aligned_states.shape:
            raise ValueError("action cache state shape does not match normalized dataset states")
        difference = float(np.max(np.abs(cached_states - aligned_states)))
        raise ValueError(f"action cache states disagree with normalized dataset states (max difference {difference})")
    return states
