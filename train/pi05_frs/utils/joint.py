"""Q6 共享残差网络的手臂布局、有效通道损失及每步掩码。"""

import jax.numpy as jnp
import numpy as np
from flax import nnx


def pack_batch(batch, num_arms):
    """将单任务的原生批次映射到左、右各 10 维，保持每项原有的归一化。"""
    if num_arms not in (1, 2) or batch["vla"].shape[-1] != num_arms * 10:
        raise ValueError("共享训练要求每臂 10 维动作")
    result = {k: np.asarray(v) for k, v in batch.items()}
    active = np.ones((len(result["k"]), 20), dtype=bool)
    if num_arms == 1:
        active[:, :10] = False
        for key in ("vla", "gt", "flow_base"):
            result[key] = np.pad(result[key], ((0, 0), (0, 0), (10, 0)))
        for key in ("state", "live_state"):
            if key in result:
                # 与 deploy/pi05/right_arm_adapter.py 的 observation.state[7:14] 一致。
                result[key] = np.pad(result[key], ((0, 0), (7, 6)))
        for key in ("tactile", "live_tactile"):
            if key in result:
                result[key] = np.pad(result[key], ((0, 0), (0, 0), (2, 0), (0, 0)))
    result["action_mask"] = active
    return result


def active_mse(error, mask):
    """先按每条样本的有效维度取均值，再按样本取均值。全零掩码仅用于尾批补齐。"""
    squared = jnp.square(error.reshape(len(error), -1, 20))
    count = mask.sum(axis=1)
    total = jnp.where(mask[:, None, :], squared, 0).sum(axis=(1, 2))
    per_sample = total / (squared.shape[1] * jnp.maximum(count, 1))
    return per_sample.sum() / jnp.maximum((count > 0).sum(), 1)


class MaskedResidual(nnx.Module):
    """同一个解码器的临时视图。屏蔽无效触觉的注意力以及每次积分的输入和速度。"""

    def __init__(self, model, action_mask):
        self.model = model
        self.mask = nnx.Variable(action_mask)

    @property
    def condition_mask(self):
        tactile = jnp.repeat(self.mask[...][:, ::10], 2, axis=1)
        return jnp.pad(tactile, ((0, 0), (1, 0)), constant_values=True)

    @property
    def blocks(self):
        return self.model.blocks

    def encode_condition(self, tactile_seq, state, state_keep_mask=None):
        tactile = jnp.where(self.condition_mask[:, None, 1:, None], tactile_seq, 0)
        return self.model.encode_condition(tactile, state, state_keep_mask)

    def velocity_from_condition(self, x, t, condition):
        active = self.mask[...][:, None, :]
        velocity = self.model.velocity_from_condition(
            jnp.where(active, x, 0), t, condition, self.condition_mask,
        )
        return jnp.where(active, velocity, 0)

    def __call__(self, x, t, tactile_seq, *, state, state_keep_mask=None):
        condition = self.encode_condition(tactile_seq, state, state_keep_mask)
        return self.velocity_from_condition(x, t, condition)
