"""触觉变化量与门控权重，仅依赖 NumPy 和固定的手腕索引。"""

import numpy as np

from train.pi05_frs.utils.bimanual_schema import (
    LEFT_WRIST_TOKEN_INDICES,
    RIGHT_WRIST_TOKEN_INDICES,
)


def _l2_normalize(vectors: np.ndarray, *, eps: float = 1e-8) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.maximum(norms, eps)


def tactile_change_from_tokens(
    current_tokens: np.ndarray,
    baseline_tokens: np.ndarray,
) -> np.ndarray:
    """Per-sample tactile change ``s = mean_i(1 - cos)`` for tokens ``[B, N, D]``."""

    if current_tokens.ndim != 3 or baseline_tokens.ndim != 3:
        raise ValueError(
            f"Expected tokens [B, N, D], got current={current_tokens.shape}, "
            f"baseline={baseline_tokens.shape}."
        )
    if current_tokens.shape != baseline_tokens.shape:
        raise ValueError(
            f"current/baseline shape mismatch: {current_tokens.shape} vs {baseline_tokens.shape}."
        )
    current_n = _l2_normalize(current_tokens.astype(np.float32))
    baseline_n = _l2_normalize(baseline_tokens.astype(np.float32))
    cosine = np.sum(current_n * baseline_n, axis=-1)  # [B, N]
    return np.mean(1.0 - cosine, axis=-1).astype(np.float32)


def tactile_change_per_wrist_from_tokens(
    current_tokens: np.ndarray,
    baseline_tokens: np.ndarray,
) -> np.ndarray:
    """Return per-wrist tactile change ``[B, 2]`` for tokens ``[B, 4, D]``."""

    current = np.asarray(current_tokens, dtype=np.float32)
    baseline = np.asarray(baseline_tokens, dtype=np.float32)
    if current.shape != baseline.shape or current.ndim != 3 or current.shape[1] != 4:
        raise ValueError("Expected matching [B, four tactile tokens, D]")
    per_token = 1.0 - np.sum(_l2_normalize(current) * _l2_normalize(baseline), axis=-1)
    return np.stack(
        [
            np.mean(per_token[:, LEFT_WRIST_TOKEN_INDICES], axis=1),
            np.mean(per_token[:, RIGHT_WRIST_TOKEN_INDICES], axis=1),
        ],
        axis=1,
    ).astype(np.float32)


def gate_weights_from_change(
    change: np.ndarray,
    *,
    tau: float,
    temperature: float,
) -> np.ndarray:
    """``w(s) = sigmoid((s - tau) / T)``."""

    if temperature <= 0:
        raise ValueError(f"temperature must be positive, got {temperature}.")
    logits = (np.asarray(change, dtype=np.float32) - float(tau)) / float(temperature)
    return (1.0 / (1.0 + np.exp(-logits))).astype(np.float32)
