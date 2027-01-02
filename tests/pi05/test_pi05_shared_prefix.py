"""验证 π0.5 在线采样和动作反演共用前缀，不加载权重或连接设备。"""

from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np

from deploy.pi05.policy import Pi05RemotePolicy
from deploy.pi05.utils import pi05_source_model as source
from lerobot.policies.pi05_jax import nnx_utils
from lerobot.policies.pi05_jax.model import Observation
from lerobot.policies.pi05_jax.pi0 import Pi0
from utils.reversal import REVERSE_STEPS


class FakePaliGemma(nnx.Module):
    def __init__(self):
        self.scale = nnx.Param(jnp.asarray(0.73, dtype=jnp.float32))

    def llm(self, tokens, *, kv_cache=None, **kwargs):
        del kwargs
        prefix, suffix = tokens
        if prefix is not None:
            return (prefix, None), jnp.sum(prefix, axis=1, keepdims=True) * self.scale.value
        return (None, suffix * self.scale.value + kv_cache), kv_cache


class FakePi0(Pi0):
    """使用真实 Pi0 采样循环和 FRS 前缀函数的轻量模型。"""

    def __init__(self):
        self.action_horizon = 3
        self.action_dim = 2
        self.max_token_len = 2
        self.pi05 = True
        self.image_keys = ("right_wrist_0_rgb",)
        self.PaliGemma = FakePaliGemma()

    def embed_prefix(self, observation):
        image = jnp.mean(observation.images[self.image_keys[0]], axis=(1, 2, 3))
        image_token = jnp.broadcast_to(image[:, None], observation.state[:, :2].shape)
        tokens = jnp.stack((observation.state[:, :2], image_token), axis=1)
        return tokens, jnp.ones(tokens.shape[:2], dtype=bool), jnp.zeros((2,), dtype=bool)

    def embed_suffix(self, observation, actions, timestep):
        tokens = actions + observation.state[:, None, :2] * 0.31 + timestep[:, None, None] * 0.83
        return tokens, jnp.ones(tokens.shape[:2], dtype=bool), jnp.array([True, False, False]), None

    def action_out_proj(self, suffix):
        return jnp.sin(suffix)

    def sample_actions(self, *args, **kwargs):
        return Pi0.sample_actions(self, *args, **kwargs)


def make_policy(model):
    policy = Pi05RemotePolicy.__new__(Pi05RemotePolicy)
    policy.config = SimpleNamespace(action_horizon=model.action_horizon, action_dim=model.action_dim)
    policy.model = model
    policy._rng = None
    policy._rng_seed = None
    policy._sample_actions = nnx_utils.module_jit(
        model.sample_actions, static_argnames=("num_steps", "return_readiness")
    )

    def prepare(observation, task):
        del task
        value = observation["value"]
        return Observation(
            images={model.image_keys[0]: jnp.full((1, 224, 224, 3), value, dtype=jnp.float32)},
            image_masks={model.image_keys[0]: jnp.ones((1,), dtype=bool)},
            state=jnp.asarray([[value, -value]], dtype=jnp.float32),
        )

    policy.prepare_observation = Mock(side_effect=prepare)
    return policy


class SharedPrefixTest(unittest.TestCase):
    def test_shared_path_matches_separate_calls_and_preserves_rng_sequence(self):
        model = FakePi0()
        separate, shared = make_policy(model), make_policy(model)
        for index, (steps, solver) in enumerate(((7, "euler"), (10, "fireflow"), (17, "slerpflow"))):
            observation = {"value": 0.1 * (index + 1)}
            expected = separate.predict_action_chunk(observation, "pick", seed=42, num_steps=steps)
            expected_base = separate.reverse_action_chunk(
                observation, "pick", expected, num_steps=REVERSE_STEPS, solver=solver
            )
            with patch.object(source, "_jitted_prefix", wraps=source._jitted_prefix) as prefix:
                actions, x_base = shared.predict_and_reverse_action_chunk(
                    observation, "pick", seed=42, num_steps=steps,
                    reverse_steps=REVERSE_STEPS, reverse_solver=solver,
                )
            self.assertEqual(prefix.call_count, 1)
            np.testing.assert_array_equal(actions, expected)
            np.testing.assert_array_equal(x_base, expected_base)

        self.assertEqual(shared.prepare_observation.call_count, 3)
        self.assertEqual(separate.prepare_observation.call_count, 6)
        # Ordinary and shared requests consume the same RNG stream when interleaved.
        observation = {"value": 0.7}
        expected = separate.predict_action_chunk(observation, "pick", seed=42, num_steps=10)
        actual = shared.predict_action_chunk(observation, "pick", seed=42, num_steps=10)
        np.testing.assert_array_equal(actual, expected)
        with self.assertRaisesRegex(ValueError, "seed changed"):
            shared.predict_and_reverse_action_chunk(
                observation, "pick", seed=43, num_steps=10,
                reverse_steps=REVERSE_STEPS, reverse_solver="euler",
            )

    def test_invalid_arguments_do_not_consume_randomness(self):
        policy = make_policy(FakePi0())
        for overrides in (
            {"num_steps": 0},
            {"reverse_steps": REVERSE_STEPS + 1},
            {"reverse_solver": "invalid"},
        ):
            arguments = dict(seed=42, num_steps=10, reverse_steps=REVERSE_STEPS, reverse_solver="euler")
            arguments.update(overrides)
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                policy.predict_and_reverse_action_chunk({"value": 0.1}, "pick", **arguments)
            self.assertIsNone(policy._rng)
        policy.prepare_observation.assert_not_called()


if __name__ == "__main__":
    unittest.main()
