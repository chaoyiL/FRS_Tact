"""将单源 TR-07-residual 的训练数据常驻设备并组装整轮输入。"""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from train.pi05_frs.utils.tr_loss import sampled_step_weight


@partial(jax.jit, static_argnames=("action_init", "use_start"))
def _prepare_epoch(positions, k, frames, starts, vla, gt, reverse, start_state,
                   embeddings, states, history, *, action_init, use_start):
    frames = frames[positions]
    starts = starts[positions]
    vla = vla[positions]
    live_frames = frames + k
    live_windows = jnp.maximum(live_frames[:, None] - history, starts[:, None])
    batch = {
        "vla": vla,
        "gt": gt[positions],
        "flow_base": vla if action_init else reverse[positions],
        "k": k,
        "live_tactile": embeddings[live_windows].astype(jnp.float32),
        "live_state": states[live_frames],
    }
    if use_start:
        windows = jnp.maximum(frames[:, None] - history, starts[:, None])
        batch.update(state=start_state[positions], tactile=embeddings[windows].astype(jnp.float32))
    return batch


class ResidentInputs:
    """以给定的完整训练索引缓存动作块和逐帧条件，不上传其他动作维度。"""

    def __init__(self, data, indices, spec, hp):
        if spec.tr_version != "TR-07-residual" or spec.tr_variant not in ("full", "action_init"):
            raise ValueError("常驻数据只支持 TR-07-residual 的 full 和 action_init")
        pairs = data.pairs
        if len(pairs.sources) != 1:
            raise ValueError("常驻数据只支持单个数据源")
        indices = np.asarray(indices)
        if indices.ndim != 1 or indices.dtype.kind not in "iu" or not len(indices):
            raise ValueError("训练索引必须是非空整数向量")

        # 复用原有对齐和归一化检查，并填充逐帧状态的惰性缓存。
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
        self._use_start = sampled_step_weight(spec, hp) < 1

        frames = np.asarray(arrays["dataset_index"][local], dtype=np.int32)
        episodes = np.asarray(arrays["episode_index"][local], dtype=np.int64)
        starts = np.asarray(data._episode_starts[0][episodes], dtype=np.int32)
        self._frames, self._starts = jax.device_put((frames, starts))
        self._vla = jax.device_put(np.asarray(arrays["target"][local][..., spec.indices], dtype=np.float32))
        self._gt = jax.device_put(np.asarray(arrays["gt_action"][local][..., spec.indices], dtype=np.float32))
        self._reverse = None if self._action_init else jax.device_put(
            np.asarray(arrays["x_base"][local][..., spec.indices], dtype=np.float32)
        )
        self._start_state = (
            jax.device_put(np.asarray(arrays["state"][local], dtype=np.float32))
            if self._use_start else None
        )
        self._embeddings = jax.device_put(cache._array())
        self._states = jax.device_put(data._aligned_states[0])
        history = np.arange(data.tactile_window - 1, -1, -1, dtype=np.int32) * data.history_stride
        self._history = jax.device_put(history)

    def prepare(self, order, rng):
        """返回与按同一随机数流逐批组装一致的整轮设备数组。"""
        order = np.asarray(order)
        if order.ndim != 1 or order.dtype.kind not in "iu" or len(order) != self._size:
            raise ValueError("order 必须包含整轮训练索引")
        if np.any(order < 0) or np.any(order >= len(self._positions)):
            raise IndexError("训练索引超出缓存范围")
        positions = self._positions[order]
        if np.any(positions < 0):
            raise ValueError("order 包含不属于训练集的索引")
        # 保留原逐批调用次数，避免改变生成器在尾批的状态。
        k = np.empty(len(order), dtype=np.int32)
        for start in range(0, len(order), self._batch_size):
            stop = min(start + self._batch_size, len(order))
            k[start:stop] = rng.integers(0, self._horizon, stop - start, dtype=np.int32)
        return _prepare_epoch(
            jax.device_put(positions), jax.device_put(k), self._frames, self._starts,
            self._vla, self._gt, self._reverse, self._start_state,
            self._embeddings, self._states, self._history,
            action_init=self._action_init, use_start=self._use_start,
        )
