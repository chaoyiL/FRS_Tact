"""Model-neutral on-disk cache for frozen tactile embeddings."""

from __future__ import annotations

import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

TACTILE_CACHE_VERSION = 1
TACTILE_EMBEDDINGS_NAME = "embeddings.npy"
TACTILE_METADATA_NAME = "metadata.json"
TACTILE_EMBEDDING_OBSERVATION_KEY = "observation.tactile_embeddings"


def tactile_cache_dir(cache_root: str | Path, repo_id: str) -> Path:
    parts = [part for part in str(repo_id).split("/") if part not in ("", ".", "..")]
    if not parts:
        raise ValueError(f"invalid dataset repo id: {repo_id!r}")
    return Path(cache_root).expanduser().joinpath(*parts)


def atomic_write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as file:
        json.dump(dict(value), file, indent=2, sort_keys=True)
        file.write("\n")
        file.flush()
        os.fsync(file.fileno())
    temporary.replace(path)


@lru_cache(maxsize=8)
def tactile_encoder_fingerprint(checkpoint_dir: str | Path) -> str:
    directory = Path(checkpoint_dir).expanduser().resolve()
    metadata_path = directory / "checkpoint.json"
    if not metadata_path.exists():
        raise FileNotFoundError(f"tactile encoder checkpoint metadata is missing: {metadata_path}")
    if not metadata_path.is_file():
        raise ValueError(f"tactile encoder checkpoint metadata must be a regular file: {metadata_path}")
    with metadata_path.open(encoding="utf-8") as file:
        metadata = json.load(file)
    if not isinstance(metadata, Mapping):
        raise ValueError(f"tactile encoder checkpoint metadata must be a mapping: {metadata_path}")

    params_file = metadata.get("params_file", "params.npz")
    if not isinstance(params_file, str) or not params_file.strip() or "\x00" in params_file:
        raise ValueError("tactile encoder params_file must be a non-empty relative path")
    relative_params_path = Path(params_file)
    if relative_params_path.is_absolute():
        raise ValueError("tactile encoder params_file must remain within the checkpoint directory")
    params_path = (directory / relative_params_path).resolve()
    try:
        params_path.relative_to(directory)
    except ValueError as error:
        raise ValueError(
            "tactile encoder params_file must remain within the checkpoint directory"
        ) from error
    if not params_path.exists():
        raise FileNotFoundError(f"tactile encoder params_file is missing: {params_path}")
    if not params_path.is_file():
        raise ValueError(f"tactile encoder params_file must be a regular file: {params_path}")

    digest = hashlib.sha256()
    for relative_path, path in (("checkpoint.json", metadata_path), (params_file, params_path)):
        digest.update(relative_path.encode())
        with path.open("rb") as file:
            while chunk := file.read(8 * 1024 * 1024):
                digest.update(chunk)
    return digest.hexdigest()


def create_tactile_cache_metadata(
    *,
    repo_id: str,
    revision: str | None,
    dataset_root: str | Path,
    total_frames: int,
    tactile_keys: Sequence[str],
    source_tactile_keys: Sequence[str],
    embedding_dim: int,
    image_size: int,
    dtype: str | np.dtype,
    encoder_path: str | Path,
    completed_frames: int = 0,
    status: str = "incomplete",
) -> dict[str, Any]:
    resolved_dtype = np.dtype(dtype)
    if resolved_dtype not in (np.dtype(np.float16), np.dtype(np.float32)):
        raise ValueError(f"cache dtype must be float16 or float32, got {resolved_dtype}")
    return {
        "version": TACTILE_CACHE_VERSION,
        "status": status,
        "completed_frames": int(completed_frames),
        "repo_id": str(repo_id),
        "revision": None if revision is None else str(revision),
        "dataset_root": str(Path(dataset_root).expanduser().resolve()),
        "total_frames": int(total_frames),
        "tactile_keys": list(tactile_keys),
        "source_tactile_keys": list(source_tactile_keys),
        "num_tactile_tokens": len(tactile_keys),
        "embedding_dim": int(embedding_dim),
        "image_size": int(image_size),
        "dtype": resolved_dtype.name,
        "encoder_path": str(Path(encoder_path).expanduser().resolve()),
        "encoder_sha256": tactile_encoder_fingerprint(encoder_path),
        "preprocessing": "tactile_encoder.parse_image_to_unit.v1",
    }


def load_tactile_cache_metadata(cache_dir: str | Path) -> dict[str, Any]:
    path = Path(cache_dir) / TACTILE_METADATA_NAME
    if not path.is_file():
        raise FileNotFoundError(f"tactile embedding cache metadata not found: {path}")
    with path.open(encoding="utf-8") as file:
        metadata = json.load(file)
    if int(metadata.get("version", -1)) != TACTILE_CACHE_VERSION:
        raise ValueError(
            f"unsupported tactile cache version {metadata.get('version')}; "
            f"expected {TACTILE_CACHE_VERSION}"
        )
    return metadata


class TactileEmbeddingCache:
    """Lazy, spawn-safe memmap reader for per-frame frozen ResNet embeddings."""

    def __init__(
        self,
        cache_dir: str | Path,
        *,
        repo_id: str,
        revision: str | None,
        total_frames: int,
        tactile_keys: Sequence[str],
        source_tactile_keys: Sequence[str],
        embedding_dim: int,
        image_size: int,
        encoder_path: str | Path,
    ):
        self.cache_dir = Path(cache_dir).expanduser()
        self.metadata = load_tactile_cache_metadata(self.cache_dir)
        self._embeddings: np.ndarray | None = None
        expected = {
            "repo_id": str(repo_id),
            "revision": None if revision is None else str(revision),
            "total_frames": int(total_frames),
            "tactile_keys": list(tactile_keys),
            "source_tactile_keys": list(source_tactile_keys),
            "num_tactile_tokens": len(tactile_keys),
            "embedding_dim": int(embedding_dim),
            "image_size": int(image_size),
            "encoder_sha256": tactile_encoder_fingerprint(encoder_path),
        }
        mismatches = {
            key: (self.metadata.get(key), value)
            for key, value in expected.items()
            if self.metadata.get(key) != value
        }
        if self.metadata.get("status") != "complete":
            raise ValueError(
                "tactile embedding cache is incomplete: "
                f"{self.metadata.get('completed_frames', 0)}/{self.metadata.get('total_frames')} "
                f"at {self.cache_dir}"
            )
        if mismatches:
            raise ValueError(f"tactile embedding cache does not match training inputs: {mismatches}")
        if not (self.cache_dir / TACTILE_EMBEDDINGS_NAME).is_file():
            raise FileNotFoundError(f"tactile embeddings not found: {self.cache_dir / TACTILE_EMBEDDINGS_NAME}")
        self._coverage: np.ndarray | None = None
        if self.metadata.get("coverage") == "sampled_action_context":
            indices = np.load(self.cache_dir / "computed_frame_indices.npy", allow_pickle=False)
            if (indices.ndim != 1 or indices.dtype.kind not in "iu"
                    or np.any(indices < 0) or np.any(indices >= total_frames)
                    or np.any(indices[1:] <= indices[:-1])
                    or len(indices) != self.metadata.get("completed_frames")):
                raise ValueError("invalid sampled tactile cache frame coverage")
            self._coverage = np.zeros(total_frames, dtype=bool)
            self._coverage[indices] = True

    def _array(self) -> np.ndarray:
        if self._embeddings is None:
            embeddings = np.load(self.cache_dir / TACTILE_EMBEDDINGS_NAME, mmap_mode="r", allow_pickle=False)
            expected_shape = (
                int(self.metadata["total_frames"]),
                int(self.metadata["num_tactile_tokens"]),
                int(self.metadata["embedding_dim"]),
            )
            if embeddings.shape != expected_shape:
                raise ValueError(f"tactile embedding array shape mismatch: {embeddings.shape} != {expected_shape}")
            self._embeddings = embeddings
        return self._embeddings

    def __len__(self) -> int:
        return int(self.metadata["total_frames"])

    def __getitem__(self, frame_index: int) -> np.ndarray:
        index = int(frame_index)
        if index < 0 or index >= len(self):
            raise IndexError(index)
        if self._coverage is not None and not self._coverage[index]:
            raise ValueError(f"tactile frame {index} was not included in sampled cache")
        return np.array(self._array()[index], copy=True)

    def get_many(self, frame_indices: Sequence[int] | np.ndarray) -> np.ndarray:
        indices = np.asarray(frame_indices, dtype=np.int64)
        if np.any(indices < 0) or np.any(indices >= len(self)):
            raise IndexError("tactile embedding frame index out of range")
        if self._coverage is not None and not np.all(self._coverage[indices]):
            raise ValueError("requested tactile frames were not included in sampled cache")
        return np.array(self._array()[indices], copy=True)

    def __getstate__(self) -> dict[str, Any]:
        state = dict(self.__dict__)
        state["_embeddings"] = None
        return state
