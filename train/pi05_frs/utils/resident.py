"""将单源 TR-07-residual 的训练数据常驻设备并组装整轮输入。"""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from train.pi05_frs.utils.data import random_flow_base
from train.pi05_frs.utils.objective_schema import time_alignment


@partial(jax.jit, static_argnames=("action_init",))
def _prepare_epoch(positions, k, frames, starts, vla, gt, reverse, states,
                   embeddings, history, *, action_init):
    frames = frames[positions]
    vla = vla[positions]
    at = frames if k is None else frames + k
    windows = jnp.maximum(at[:, None] - history, starts[positions, None])
    tactile = embeddings[windows].astype(jnp.float32)
    batch = {"vla": vla, "gt": gt[positions]}
    if action_init:
        batch["flow_base"] = vla
    elif reverse is not None:
        batch["flow_base"] = reverse[positions]
    if k is None:
        batch.update(state=states[positions], tactile=tactile)
    else:
        batch.update(k=k, live_state=states[at], live_tactile=tactile)
    return batch


class ResidentInputs:
    """以给定的完整训练索引缓存动作块和逐帧条件，不上传其他动作维度。"""

    def __init__(self, data, indices, spec, hp):
        if not spec.predicts_delta:
            raise ValueError("常驻数据只支持 TR-07-residual")
        pairs = data.pairs
        if len(pairs.sources) != 1:
            raise ValueError("常驻数据只支持单个数据源")
        indices = np.asarray(indices)
        if indices.ndim != 1 or indices.dtype.kind not in "iu" or not len(indices):
            raise ValueError("训练索引必须是非空整数向量")

        self._aligned = time_alignment(spec, hp)
        if self._aligned:
            # 对齐模式使用逐帧状态，块首模式直接使用动作缓存中的起点状态。
            data.aligned_conditions(indices[:1], np.zeros(1, dtype=np.int32))
        cache = data._embedding_caches[0]
        if cache._coverage is not None:
            raise ValueError("常驻数据需要完整逐帧触觉缓存")
        _, local = pairs.source_and_local_indices(indices)
        arrays = pairs.sources[0].arrays
        self._positions = np.full(len(pairs), -1, dtype=np.int32)
        self._positions[indices] = np.arange(len(indices), dtype=np.int32)
        self._size = len(indices)
        self._horizon = int(pairs.manifest["action_horizon"])
        self._batch_size = int(hp.get("batch_size", 64))
        if self._batch_size <= 0:
            raise ValueError("batch_size 必须为正整数")
        self._action_init = spec.tr_variant == "action_init"
        self._noise_pairs = pairs if spec.uses_plan_condition else None
        self._seed = hp.get("seed", 42)

        frames = np.asarray(arrays["dataset_index"][local], dtype=np.int32)
        episodes = np.asarray(arrays["episode_index"][local], dtype=np.int64)
        starts = np.asarray(data._episode_starts[0][episodes], dtype=np.int32)
        self._frames, self._starts = jax.device_put((frames, starts))
        self._vla = jax.device_put(np.asarray(arrays["target"][local][..., spec.indices], dtype=np.float32))
        self._gt = jax.device_put(np.asarray(arrays["gt_action"][local][..., spec.indices], dtype=np.float32))
        self._reverse = None if not spec.uses_reverse else jax.device_put(
            np.asarray(arrays["x_base"][local][..., spec.indices], dtype=np.float32)
        )
        self._embeddings = jax.device_put(cache._array())
        states = data._aligned_states[0] if self._aligned else np.asarray(arrays["state"][local], dtype=np.float32)
        self._states = jax.device_put(states)
        history = np.arange(data.tactile_window - 1, -1, -1, dtype=np.int32) * data.history_stride
        self._history = jax.device_put(history)

    def prepare(self, order, rng, *, epoch):
        """返回与按同一随机数流逐批组装一致的整轮设备数组。"""
        order = np.asarray(order)
        if order.ndim != 1 or order.dtype.kind not in "iu" or len(order) != self._size:
            raise ValueError("order 必须包含整轮训练索引")
        if np.any(order < 0) or np.any(order >= len(self._positions)):
            raise IndexError("训练索引超出缓存范围")
        positions = self._positions[order]
        if np.any(positions < 0):
            raise ValueError("order 包含不属于训练集的索引")
        k = None
        if self._aligned:
            k = np.empty(len(order), dtype=np.int32)
            for start in range(0, len(order), self._batch_size):
                stop = min(start + self._batch_size, len(order))
                k[start:stop] = rng.integers(0, self._horizon, stop - start, dtype=np.int32)
        batch = _prepare_epoch(
            jax.device_put(positions), jax.device_put(k), self._frames, self._starts,
            self._vla, self._gt, self._reverse, self._states, self._embeddings, self._history,
            action_init=self._action_init,
        )
        if self._noise_pairs is not None:
            batch["flow_base"] = jax.device_put(random_flow_base(
                self._noise_pairs, order, self._vla.shape[1:], seed=self._seed, epoch=epoch,
            ))
        return batch
