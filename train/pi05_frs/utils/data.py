"""Online tactile conditioning: frozen ResNet window features for a trainable GRU."""

from __future__ import annotations

import pathlib
from collections.abc import Iterator, Mapping, Sequence
from typing import Any, Literal

import jax
import jax.numpy as jnp
import numpy as np

from train.pi05_frs.pi05_cache.cache import MultiCachedPairs
from lerobot.datasets import LeRobotDatasetMetadata
from lerobot.datasets.dataset_sources import resolve_source_visual_keys
from lerobot.datasets.tactile_cache import TactileEmbeddingCache, tactile_cache_dir
from train.pi05_frs.utils.tactile_gate import (
    gate_weights_from_change,
    tactile_change_from_tokens,
    tactile_change_per_wrist_from_tokens,
)

Array = jax.Array
SplitName = Literal["train", "val"]


def random_flow_base(pairs: MultiCachedPairs, indices, shape, *, seed: int, epoch: int) -> np.ndarray:
    """按数据源、轨迹和帧为每个计划生成高斯初态，验证固定使用第 0 轮。"""
    sources, _ = pairs.source_and_local_indices(indices)
    episodes = pairs.metadata_values(indices, "episode_index")
    frames = pairs.metadata_values(indices, "dataset_index")
    return np.stack([
        np.random.default_rng(np.random.SeedSequence(
            [int(seed), int(epoch), int(source), int(episode), int(frame)]
        )).standard_normal(shape, dtype=np.float32)
        for source, episode, frame in zip(sources, episodes, frames, strict=True)
    ])


def resolve_tactile_window(*, action_horizon: int, window_divisor: int) -> int:
    """Return window = action_horizon // window_divisor (must divide evenly)."""

    if action_horizon <= 0:
        raise ValueError(f"action_horizon must be positive, got {action_horizon}.")
    if window_divisor <= 0:
        raise ValueError(f"window_divisor must be positive, got {window_divisor}.")
    if action_horizon % window_divisor != 0:
        raise ValueError(
            f"action_horizon ({action_horizon}) must be divisible by "
            f"window_divisor ({window_divisor})."
        )
    window = action_horizon // window_divisor
    if window <= 0:
        raise ValueError(f"Resolved tactile window must be positive, got {window}.")
    return window


class CachedTactileEmbeddingBatches:
    """Source-aware FRS batches backed by precomputed frozen ResNet embeddings."""

    def __init__(
        self,
        pairs: MultiCachedPairs,
        *,
        sources: Sequence[Mapping[str, Any]],
        tactile_cache_root: pathlib.Path,
        tactile_encoder_dir: pathlib.Path,
        tactile_keys: Sequence[str],
        tactile_window: int,
        history_stride: int,
        embedding_dim: int,
        image_size: int,
        build_episode_baselines: bool = False,
    ):
        if len(sources) != len(pairs.sources):
            raise ValueError(
                f"dataset source/action cache length mismatch: {len(sources)} != {len(pairs.sources)}"
            )
        if tactile_window <= 0 or history_stride <= 0:
            raise ValueError("tactile_window and history_stride must be positive")
        self.pairs = pairs
        self.sources = tuple(dict(source) for source in sources)
        self.tactile_window = int(tactile_window)
        self.history_stride = int(history_stride)
        self.resnet_embedding_dim = int(embedding_dim)
        self.image_size = int(image_size)
        self.tactile_keys = tuple(str(key) for key in tactile_keys)
        self.repo_id = tuple(str(source["repo_id"]) for source in self.sources)
        self._embedding_caches: list[TactileEmbeddingCache] = []
        self._episode_starts: list[np.ndarray] = []
        self._episode_ends: list[np.ndarray | None] = []
        self._metadata: list[LeRobotDatasetMetadata] = []
        self._aligned_sources_checked: set[int] = set()
        self._aligned_states: dict[int, np.ndarray] = {}
        self.episode_baselines: dict[tuple[int, int], np.ndarray] = {}

        for source_index, source in enumerate(self.sources):
            repo_id = str(source["repo_id"])
            root_value = source.get("root")
            root = None if root_value in (None, "") else pathlib.Path(root_value).expanduser()
            revision = source.get("revision")
            metadata = LeRobotDatasetMetadata(
                repo_id=repo_id,
                root=root,
                revision=revision,
            )
            rename_map = dict(source.get("rename_map") or {})
            source_tactile_keys = tuple(
                resolve_source_visual_keys(
                    self.tactile_keys,
                    rename_map,
                    metadata.camera_keys,
                )
            )
            cache = TactileEmbeddingCache(
                tactile_cache_dir(tactile_cache_root, repo_id),
                repo_id=repo_id,
                revision=metadata.revision,
                total_frames=metadata.total_frames,
                tactile_keys=self.tactile_keys,
                source_tactile_keys=source_tactile_keys,
                embedding_dim=self.resnet_embedding_dim,
                image_size=self.image_size,
                encoder_path=tactile_encoder_dir,
            )
            starts = np.asarray(
                [int(metadata.episodes[index]["dataset_from_index"]) for index in range(metadata.total_episodes)],
                dtype=np.int64,
            )
            self._embedding_caches.append(cache)
            self._episode_starts.append(starts)
            self._episode_ends.append(None)
            self._metadata.append(metadata)
            print(
                f"tactile_embedding_source={source_index}:{repo_id} "
                f"frames={metadata.total_frames} episodes={metadata.total_episodes} "
                f"cache={cache.cache_dir}",
                flush=True,
            )
        if build_episode_baselines:
            self.build_episode_baseline_embeddings()

    def close(self) -> None:
        return

    def _source_episode_frames(
        self, cache_indices: Sequence[int] | np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        global_indices = np.asarray(cache_indices, dtype=np.int64)
        source_indices, _ = self.pairs.source_and_local_indices(global_indices)
        dataset_indices = self.pairs.metadata_values(global_indices, "dataset_index")
        episode_indices = self.pairs.metadata_values(global_indices, "episode_index")
        return source_indices, dataset_indices, episode_indices

    def _aligned_bounds(
        self, source_indices: np.ndarray, frames: np.ndarray, episodes: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        starts = np.empty_like(frames)
        ends = np.empty_like(frames)
        for source_index in np.unique(source_indices):
            source_index = int(source_index)
            metadata = self._metadata[source_index]
            source_starts = self._episode_starts[source_index]
            source_ends = self._episode_ends[source_index]
            if source_ends is None:
                source_ends = np.asarray(
                    [int(metadata.episodes[i]["dataset_to_index"]) for i in range(metadata.total_episodes)],
                    dtype=np.int64,
                )
                self._episode_ends[source_index] = source_ends
            if source_index not in self._aligned_sources_checked:
                config = self.pairs.sources[source_index].manifest.get("configuration") or {}
                cached_repo = config.get("dataset_repo_id")
                if isinstance(cached_repo, list) and len(cached_repo) == 1:
                    cached_repo = cached_repo[0]
                if cached_repo != self.repo_id[source_index]:
                    raise ValueError(
                        f"dataset source {source_index} repo does not match action cache: "
                        f"{self.repo_id[source_index]!r} != {cached_repo!r}"
                    )
                cached_revision = config.get("dataset_revision")
                if cached_revision is not None and metadata.revision != cached_revision:
                    raise ValueError(
                        f"dataset source {source_index} revision does not match action cache: "
                        f"{metadata.revision!r} != {cached_revision!r}"
                    )
                if (
                    len(source_starts) == 0
                    or source_starts[0] != 0
                    or source_ends[-1] != metadata.total_frames
                    or np.any(source_ends <= source_starts)
                    or np.any(source_starts[1:] != source_ends[:-1])
                    or any(int(metadata.episodes[i]["episode_index"]) != i for i in range(len(source_starts)))
                ):
                    raise ValueError(f"invalid episode bounds for dataset source {source_index}")
                self._aligned_sources_checked.add(source_index)
            positions = np.flatnonzero(source_indices == source_index)
            source_episodes = episodes[positions]
            if np.any(source_episodes < 0) or np.any(source_episodes >= len(source_starts)):
                raise IndexError(f"episode index out of range for source {source_index}")
            starts[positions] = source_starts[source_episodes]
            ends[positions] = source_ends[source_episodes]
            if np.any(frames[positions] < starts[positions]) or np.any(frames[positions] >= ends[positions]):
                raise ValueError(f"action cache frame is outside its episode for source {source_index}")
        return starts, ends

    def complete_indices(self, indices: Sequence[int] | np.ndarray) -> np.ndarray:
        """Filter cache indices to complete history and nonterminal actions through t+H-1.

        The last recorded frame is treated as terminal, as in the pilot.
        Input order and duplicate indices are preserved.
        """
        from train.pi05_frs.utils.aligned_data import integer_vector

        indices = integer_vector(indices, label="indices")
        source_indices, frames, episodes = self._source_episode_frames(indices)
        starts, ends = self._aligned_bounds(source_indices, frames, episodes)
        horizon = int(self.pairs.manifest["action_horizon"])
        if horizon <= 0:
            raise ValueError("action horizon must be positive")
        history = (self.tactile_window - 1) * self.history_stride
        valid = (frames - starts >= history) & (ends - frames > horizon)
        return indices[valid]

    def aligned_conditions(
        self, indices: Sequence[int] | np.ndarray, offsets: Sequence[int] | np.ndarray,
        *, tactile_offsets: Sequence[int] | np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return per-row tactile history and normalized state at t+k, for 0 <= k < H.

        The result shapes are [B, W, N, D] and [B, S]. Histories before the
        episode start repeat its first frame, matching ``encode_cache_indices``.
        Frames must remain inside the episode and have a corresponding action.
        """
        from train.pi05_frs.utils.aligned_data import integer_vector, load_normalized_states

        indices = integer_vector(indices, label="indices")
        offsets = integer_vector(offsets, label="offsets")
        if offsets.shape != indices.shape:
            raise ValueError(f"offsets must have one entry per index: {offsets.shape} != {indices.shape}")
        tactile_offsets = offsets if tactile_offsets is None else integer_vector(tactile_offsets, label="tactile_offsets")
        if tactile_offsets.shape != offsets.shape or np.any(tactile_offsets < 0) or np.any(tactile_offsets > offsets):
            raise ValueError("tactile_offsets must satisfy 0 <= tactile_offsets <= offsets")
        horizon = int(self.pairs.manifest["action_horizon"])
        if horizon <= 0 or np.any(offsets < 0) or np.any(offsets >= horizon):
            raise ValueError(f"offsets must be in [0, {horizon})")
        source_indices, frames, episodes = self._source_episode_frames(indices)
        starts, ends = self._aligned_bounds(source_indices, frames, episodes)
        if np.any(offsets >= ends - frames - 1):
            raise ValueError("requested condition frame is outside the episode's action rows")
        current = frames + offsets
        history_offsets = np.arange(self.tactile_window - 1, -1, -1, dtype=np.int64) * self.history_stride
        windows = np.maximum((frames + tactile_offsets)[:, None] - history_offsets, starts[:, None])
        tactile = np.empty(
            (len(indices), self.tactile_window, len(self.tactile_keys), self.resnet_embedding_dim),
            dtype=np.float32,
        )
        state = np.empty((len(indices), int(self.pairs.manifest["state_dim"])), dtype=np.float32)
        for source_index in np.unique(source_indices):
            source_index = int(source_index)
            positions = np.flatnonzero(source_indices == source_index)
            cache = self._embedding_caches[source_index]
            tactile[positions] = cache.get_many(windows[positions].reshape(-1)).reshape(
                len(positions), self.tactile_window, len(self.tactile_keys), self.resnet_embedding_dim
            )
            if source_index not in self._aligned_states:
                source_ends = self._episode_ends[source_index]
                assert source_ends is not None  # _aligned_bounds loads and validates it above.
                self._aligned_states[source_index] = load_normalized_states(
                    self._metadata[source_index],
                    self.pairs.sources[source_index],
                    self.sources[source_index],
                    self._episode_starts[source_index],
                    source_ends,
                )
            state[positions] = self._aligned_states[source_index][current[positions]]
        return tactile, state

    def _window_indices(self, cache_indices: Sequence[int] | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        source_indices, current_frames, episode_indices = self._source_episode_frames(cache_indices)
        windows = np.empty((len(current_frames), self.tactile_window), dtype=np.int64)
        offsets = np.arange(self.tactile_window - 1, -1, -1, dtype=np.int64) * self.history_stride
        for source_index in np.unique(source_indices):
            positions = np.flatnonzero(source_indices == source_index)
            episodes = episode_indices[positions]
            starts_table = self._episode_starts[int(source_index)]
            if np.any(episodes < 0) or np.any(episodes >= len(starts_table)):
                raise IndexError(f"episode index out of range for source {source_index}")
            starts = starts_table[episodes]
            current = current_frames[positions]
            if np.any(current < starts):
                raise ValueError(f"cache frame precedes episode start for source {source_index}")
            windows[positions] = np.maximum(current[:, None] - offsets[None, :], starts[:, None])
        return source_indices, windows

    def encode_cache_indices(self, cache_indices: Sequence[int] | np.ndarray) -> Array:
        source_indices, windows = self._window_indices(cache_indices)
        output = np.empty(
            (
                len(windows),
                self.tactile_window,
                len(self.tactile_keys),
                self.resnet_embedding_dim,
            ),
            dtype=np.float32,
        )
        for source_index in np.unique(source_indices):
            positions = np.flatnonzero(source_indices == source_index)
            cache = self._embedding_caches[int(source_index)]
            encoded = cache.get_many(windows[positions].reshape(-1)).reshape(
                len(positions),
                self.tactile_window,
                len(self.tactile_keys),
                self.resnet_embedding_dim,
            )
            output[positions] = encoded.astype(np.float32, copy=False)
        return jnp.asarray(output)

    def build_episode_baseline_embeddings(self) -> dict[tuple[int, int], np.ndarray]:
        baselines: dict[tuple[int, int], np.ndarray] = {}
        for source_index, (starts, cache) in enumerate(
            zip(self._episode_starts, self._embedding_caches, strict=True)
        ):
            encoded = cache.get_many(starts).astype(np.float32, copy=False)
            baselines.update(
                {(source_index, episode_index): encoded[episode_index] for episode_index in range(len(starts))}
            )
        self.episode_baselines = baselines
        print(f"episode_baselines={len(baselines)} (cached first-frame tokens)", flush=True)
        return baselines

    def baseline_tokens_for_cache_indices(
        self, cache_indices: Sequence[int]
    ) -> np.ndarray:
        """Return source-aware episode baseline tokens aligned with cache indices."""

        if not self.episode_baselines:
            raise RuntimeError("episode baselines have not been built")
        source_indices, _, episode_indices = self._source_episode_frames(cache_indices)
        return np.stack(
            [
                self.episode_baselines[(int(source_index), int(episode_index))]
                for source_index, episode_index in zip(
                    source_indices, episode_indices, strict=True
                )
            ],
            axis=0,
        ).astype(np.float32, copy=False)

    def tactile_change_for_cache_indices(
        self,
        cache_indices: Sequence[int],
        current_tokens: np.ndarray | Array,
    ) -> np.ndarray:
        if not self.episode_baselines:
            raise RuntimeError("episode baselines have not been built")
        current = np.asarray(current_tokens, dtype=np.float32)
        source_indices, _, episode_indices = self._source_episode_frames(cache_indices)
        baseline = np.stack(
            [
                self.episode_baselines[(int(source_index), int(episode_index))]
                for source_index, episode_index in zip(source_indices, episode_indices, strict=True)
            ],
            axis=0,
        )
        return tactile_change_from_tokens(current, baseline)

    def gate_weights_for_cache_indices(
        self,
        cache_indices: Sequence[int],
        current_tokens: np.ndarray | Array,
        *,
        tau: float,
        temperature: float,
    ) -> np.ndarray:
        change = self.tactile_change_for_cache_indices(cache_indices, current_tokens)
        return gate_weights_from_change(change, tau=tau, temperature=temperature)

    def tactile_change_per_wrist_for_cache_indices(
        self,
        cache_indices: Sequence[int],
        current_tokens: np.ndarray | Array,
    ) -> np.ndarray:
        """Per-wrist tactile change ``[B, 2]`` vs source episode baselines."""

        if not self.episode_baselines:
            raise RuntimeError("episode baselines have not been built")
        current = np.asarray(current_tokens, dtype=np.float32)
        source_indices, _, episode_indices = self._source_episode_frames(cache_indices)
        baseline = np.stack(
            [
                self.episode_baselines[(int(source_index), int(episode_index))]
                for source_index, episode_index in zip(source_indices, episode_indices, strict=True)
            ],
            axis=0,
        )
        return tactile_change_per_wrist_from_tokens(current, baseline)

    def batches(
        self,
        split: SplitName,
        *,
        batch_size: int,
        shuffle: bool,
        seed: int,
    ) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Array]]:
        for indices, x_base, predicted, gt_action, state in self.pairs.batches(
            split, batch_size=batch_size, shuffle=shuffle, seed=seed
        ):
            yield indices, x_base, predicted, gt_action, state, self.encode_cache_indices(indices)
