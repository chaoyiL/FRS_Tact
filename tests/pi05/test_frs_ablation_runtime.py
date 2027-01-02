"""离线验证两版 TR-07 的部署分派和触觉窗口，不连接设备。"""

from itertools import product
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

from utils.reversal import REVERSE_STEPS

from deploy.pi05.frs_inference.decoder import infer_single_actions
from deploy.pi05.frs_config import validate_frs_config_section
from deploy.pi05.frs_runtime import FRSRuntime, TactileHistory
from utils.tacfrs import TRSpec


VERSIONS = ("TR-07-gate", "TR-07-residual")
VARIANTS = ("full", "action_init", "direct_residual", "state_only", "random_action_cond")


class DummyPolicy:
    def __init__(self, arms):
        self.config = SimpleNamespace(
            action_horizon=50, action_dim=10 if arms == 1 else 32, robot_action_dim=10 * arms,
        )

    def predict_and_reverse_action_chunk(self, *args, **kwargs):
        raise AssertionError("unexpected reverse")

    def unnormalize_actions(self, value):
        return np.asarray(value)[..., :self.config.robot_action_dim]


def runtime(variant="full", refresh="live", *, version="TR-07-residual", arms=1, dim=9):
    r = FRSRuntime.__new__(FRSRuntime)
    r.spec = TRSpec(version, arms, dim, variant)
    r.policy = DummyPolicy(arms)
    r.model = None
    r._infer_action_chunk = lambda base, tactile, **kwargs: infer_single_actions(
        r.model, r.spec, base, tactile, num_steps=10, solver="fireflow", **kwargs
    )
    r.config = SimpleNamespace(
        tactile_keys=("tactile",), tactile_refresh=refresh,
        noise_seed=7, noise_trial_id="test", reverse_steps=REVERSE_STEPS, reverse_solver="euler",
        max_normalized_residual_abs=None, max_normalized_action_abs=8.,
        max_normalized_delta_rms=4., hard_low_gate_bypass=False, temporal_ensemble_coeff=None,
    )
    r.history = TactileHistory(window=2, stride=1, token_shape=(1, 1))
    r.history.reset(np.zeros((1, 1), np.float32))
    r._episode_baseline = np.zeros((1, 1), np.float32)
    r._encode_observation = lambda obs: np.array([[obs["tactile"]]], np.float32)
    r._normalized_state = lambda obs: np.asarray(obs["observation.state"])[None, :]
    r._gate_contract = None
    r.metadata = {"extra_metadata": {}}
    r._vla_gripper_action_indices = tuple(arm * 10 + 9 for arm in range(arms)) if dim == 9 else ()
    r._vla_translation_latched = (False, False)
    r.task = 0
    r._clear_chunk_state()
    r._active_chunk_id = 1
    r._action_vla_normalized = np.zeros((1, 50, r.policy.config.action_dim), np.float32)
    r._action_vla = r.policy.unnormalize_actions(r._action_vla_normalized).copy()
    r._x_base = r._action_vla_normalized.copy()
    r._x_base_device = r._x_base
    return r


def obs(index, arms=1):
    return {
        "tactile": float(index),
        "observation.state": np.full((7 if arms == 1 else 20,), index, np.float32),
    }


class RuntimeAblationTest(unittest.TestCase):
    def test_new_prediction_after_short_executed_prefix(self):
        r = runtime("action_init")
        r.end_chunk(1)
        first = np.broadcast_to(np.arange(50, dtype=np.float32)[None, :, None] / 100, (1, 50, 10)).copy()
        second = first + 0.5
        r.policy.predict_action_chunk = mock.Mock(side_effect=(first, second))
        r._infer_action_chunk = lambda base, tactile, *, frozen_endpoint, state: frozen_endpoint

        ready = r.begin_chunk(2, obs(0), "task", seed=0, num_steps=10)
        self.assertEqual(ready.action_vla_normalized.shape, (1, 50, 10))
        for index in range(10):
            result = r.steer_action(2, index, obs(index), index)
            np.testing.assert_allclose(result.selected_action, first[0, index])
        r.end_chunk(2)

        next_ready = r.begin_chunk(3, obs(10), "task", seed=0, num_steps=10)
        self.assertEqual(next_ready.action_vla_normalized.shape, (1, 50, 10))
        next_result = r.steer_action(3, 0, obs(10), 0)
        np.testing.assert_allclose(next_result.selected_action, second[0, 0])
        self.assertEqual(r.policy.predict_action_chunk.call_count, 2)

    def test_pose_and_gripper_outputs_for_each_action_step(self):
        for version, arms, dim in product(VERSIONS, (1, 2), (9, 10)):
            with self.subTest(version=version, arms=arms, dim=dim):
                r = runtime(version=version, arms=arms, dim=dim)
                width = r.policy.config.action_dim
                robot_width = r.policy.config.robot_action_dim
                steps = np.arange(50, dtype=np.float32)[None, :, None]
                features = np.arange(width, dtype=np.float32)[None, None, :]
                action = -0.8 + steps * 0.003 + features * 0.01
                prediction = (
                    0.17 + steps * 0.002
                    + np.arange(len(r.spec.indices), dtype=np.float32)[None, None, :] * 0.01
                )
                scale = np.linspace(0.01, 0.2, robot_width, dtype=np.float32)
                offset = np.linspace(1., 2., robot_width, dtype=np.float32)
                r.policy.unnormalize_actions = lambda value: np.asarray(value)[..., :robot_width] * scale + offset
                r.policy.predict_and_reverse_action_chunk = mock.Mock(return_value=(action, np.full_like(action, -0.4)))
                decode = self.enterContext(mock.patch(
                    "deploy.pi05.frs_inference.decoder._decode_actions_unjitted",
                    side_effect=lambda model, base, tactile, *, state, **kw: prediction + state[0, 0] * 0.004,
                ))
                r.end_chunk(1)
                r.begin_chunk(2, obs(0, arms), "task", seed=0, num_steps=10)
                for step in range(10):
                    result = r.steer_action(2, step, obs(step, arms), step)
                    expected = action.copy()
                    predicted = prediction + step * 0.004
                    expected[..., r.spec.indices] = (
                        action[..., r.spec.indices] + predicted if version == "TR-07-residual" else predicted
                    )
                    np.testing.assert_allclose(result.decoded_normalized, expected, atol=1e-6)
                    np.testing.assert_allclose(result.selected_normalized, expected[0, step], atol=1e-6)
                    np.testing.assert_allclose(
                        result.selected_action, expected[0, step, :robot_width] * scale + offset, atol=1e-6,
                    )
                self.assertEqual(decode.call_count, 10)

    def test_refresh_retries_skips_and_next_chunk(self):
        modes = (("live", 17, 18), ("frozen", 0, 1), ("every_6", 12, 3))
        for version, (mode, expected, count) in product(VERSIONS, modes):
            with self.subTest(version=version, mode=mode):
                r = runtime(refresh=mode, version=version)
                seen = []

                def infer(base, tactile, *, frozen_endpoint, state):
                    seen.append((float(tactile[0, -1, 0, 0]), int(state[0, 0])))
                    return frozen_endpoint

                r._infer_action_chunk = infer
                results = [r.steer_action(1, i, obs(i), i) for i in range(18)]
                self.assertEqual(seen[-1], (expected, 17))
                self.assertEqual(sum(x.tactile_refreshed for x in results), count)
                self.assertIs(r.steer_action(1, 17, obs(17), 17), results[-1])
                self.assertEqual(len(seen), 18)
                r.end_chunk(1)
                r._active_chunk_id = 2
                r._action_vla_normalized = np.zeros((1, 50, 10), np.float32)
                r._action_vla = r._action_vla_normalized.copy()
                r._x_base = r._action_vla_normalized.copy()
                r._x_base_device = r._x_base
                skipped = r.steer_action(2, 30, obs(3), 3)
                self.assertEqual(skipped.tactile_index, 3)
                self.assertEqual(skipped.missing_action_indices, (0, 1, 2))
                self.assertTrue(skipped.tactile_refreshed)

    def test_variant_dispatch_and_action_output(self):
        for version, variant, arms, dim in product(VERSIONS, VARIANTS, (1, 2), (9, 10)):
            with self.subTest(version=version, variant=variant, arms=arms, dim=dim):
                r = runtime(variant, version=version, arms=arms, dim=dim)
                width = r.policy.config.action_dim
                action = np.broadcast_to(np.linspace(-0.7, 0.7, width, dtype=np.float32), (1, 50, width)).copy()
                action += np.arange(50, dtype=np.float32)[None, :, None] / 1000
                latent = np.full_like(action, -0.35)
                reverse = r.policy.predict_and_reverse_action_chunk = mock.Mock(return_value=(action, latent))
                r.policy.predict_action_chunk = mock.Mock(return_value=action)
                _, base = r._prepare_action_chunk({}, "task", seed=0, num_steps=10, noise_key="chunk:1")
                if variant in ("full", "state_only"):
                    reverse.assert_called_once_with(
                        {}, "task", seed=0, num_steps=10, reverse_steps=REVERSE_STEPS, reverse_solver="euler"
                    )
                    r.policy.predict_action_chunk.assert_not_called()
                    np.testing.assert_array_equal(base, latent)
                else:
                    reverse.assert_not_called()
                    if variant != "random_action_cond":
                        np.testing.assert_array_equal(base, action)

                indices = r.spec.indices
                prediction = np.broadcast_to(
                    np.linspace(0.05, 0.25, len(indices), dtype=np.float32), (1, 50, len(indices)),
                ).copy()
                direct = mock.Mock(return_value=prediction)
                decode = mock.Mock(return_value=prediction)
                r.model = SimpleNamespace(predict_direct_residual=direct)
                self.enterContext(mock.patch("deploy.pi05.frs_inference.decoder._decode_actions_unjitted", decode))
                r._action_vla_normalized = action
                r._action_vla = r.policy.unnormalize_actions(action).copy()
                r._x_base = base
                r._x_base_device = base
                result = r.steer_action(1, 7, obs(7, arms), 7)

                self.assertEqual(r.spec.predicts_delta, version == "TR-07-residual")
                expected = action.copy()
                expected[..., indices] = prediction + action[..., indices] if version == "TR-07-residual" else prediction
                np.testing.assert_allclose(result.decoded_normalized, expected, atol=1e-6)
                np.testing.assert_allclose(result.selected_normalized, expected[0, 7], atol=1e-6)
                np.testing.assert_allclose(result.selected_action, expected[0, 7, :10 * arms], atol=1e-6)
                np.testing.assert_array_equal(result.decoded_normalized[..., r._vla_gripper_action_indices],
                                              action[..., r._vla_gripper_action_indices])
                np.testing.assert_array_equal(result.decoded_normalized[..., 10 * arms:], action[..., 10 * arms:])

                if variant == "direct_residual":
                    direct.assert_called_once()
                    decode.assert_not_called()
                    model_input, tactile, state, keep = direct.call_args.args
                    self.assertIsNone(keep)
                    np.testing.assert_array_equal(model_input, action[..., indices])
                else:
                    decode.assert_called_once()
                    direct.assert_not_called()
                    _, model_input, tactile = decode.call_args.args
                    kwargs = decode.call_args.kwargs
                    state = kwargs["state"]
                    np.testing.assert_array_equal(model_input, base[..., indices])
                    if variant == "random_action_cond":
                        np.testing.assert_array_equal(kwargs["plan"], action[..., indices])
                    else:
                        self.assertNotIn("plan", kwargs)
                np.testing.assert_array_equal(state, obs(7, arms)["observation.state"][None, :])
                if variant == "state_only":
                    self.assertIsNone(tactile)
                else:
                    np.testing.assert_array_equal(tactile, np.array([[[[0.]], [[7.]]]], np.float32))

    def test_zero_direct_prediction(self):
        action = np.full((1, 50, 10), 0.2, np.float32)
        for version in VERSIONS:
            with self.subTest(version=version):
                r = runtime("direct_residual", version=version)
                r.model = SimpleNamespace(predict_direct_residual=lambda a, t, s, keep: a * 0)
                result = r._infer_action_chunk(action, None, frozen_endpoint=action, state=None)
                expected = action.copy()
                if version == "TR-07-gate":
                    expected[..., :9] = 0
                np.testing.assert_array_equal(result, expected)

    def test_random_noise_is_stable_separate_and_compact(self):
        for version, arms in product(VERSIONS, (1, 2)):
            with self.subTest(version=version, arms=arms):
                r = runtime("random_action_cond", version=version, arms=arms)
                action = np.zeros((1, 50, r.policy.config.action_dim), np.float32)
                r.policy.predict_action_chunk = mock.Mock(return_value=action)
                def base(key):
                    return r._prepare_action_chunk({}, "", seed=0, num_steps=10, noise_key=key)[1]
                first = base("chunk:1")
                np.testing.assert_array_equal(first, base("chunk:1"))
                self.assertFalse(np.array_equal(first, base("chunk:2")))
                self.assertFalse(np.array_equal(first, base("warmup")))
                r.config.noise_trial_id = "other"
                self.assertFalse(np.array_equal(first, base("chunk:1")))
                np.testing.assert_array_equal(first[..., r._vla_gripper_action_indices], 0)
                np.testing.assert_array_equal(first[..., 10 * arms:], 0)
                for arm in range(arms):
                    self.assertTrue(np.any(first[..., arm * 10:arm * 10 + 9]))

    def test_gate_uses_the_visible_tactile_frame(self):
        for mode, bypassed in (("live", (True, False, False)), ("every_6", (True, True, False)),
                               ("frozen", (True, True, True))):
            with self.subTest(mode=mode):
                r = runtime(refresh=mode, version="TR-07-gate")
                r._episode_baseline = np.array([[1., 0.]], np.float32)
                r.history = TactileHistory(window=2, stride=1, token_shape=(1, 2))
                r.history.reset(r._episode_baseline)
                r._encode_observation = lambda value: np.array(
                    [[1., 0.] if value["tactile"] == 0 else [0., 1.]], np.float32,
                )
                r._gate_contract = (0.5, 0.05, 0.5)
                r.config.hard_low_gate_bypass = True
                r._infer_action_chunk = mock.Mock(side_effect=lambda base, tactile, *, frozen_endpoint, state:
                                                 np.full_like(frozen_endpoint, 0.25))
                results = [r.steer_action(1, i, obs(i), i) for i in (0, 1, 6)]
                self.assertEqual(tuple(x.diagnostics.bypassed for x in results), bypassed)
                np.testing.assert_array_equal([x.diagnostics.tactile_change for x in results],
                                              [0. if bypass else 1. for bypass in bypassed])
                self.assertEqual(r._infer_action_chunk.call_count, bypassed.count(False))

    def test_state_only_rejects_gate_bypass(self):
        for version in VERSIONS:
            with self.subTest(version=version):
                spec = TRSpec(version, 1, 9, "state_only")
                self.assertFalse(spec.supports_low_gate_bypass)
                config = {
                    "tr_version": version, "tr_variant": "state_only", "num_arms": 1,
                    "output_dim_per_arm": 9, "model": spec.model_config({}),
                    "observation": {"data_type": "vitac"},
                    "control": {"steps_per_inference": 50, "action_horizon": 50},
                    "frs": {
                        "checkpoint": "model", "tactile_encoder_checkpoint": "encoder",
                        "tactile_keys": spec.tactile_keys, "tactile_window_divisor": 5,
                        "reverse_solver": "euler",
                        "decode_steps": 4, "decode_solver": "euler", "hard_low_gate_bypass": False,
                    },
                }
                validate_frs_config_section(config)
                config["frs"]["hard_low_gate_bypass"] = True
                with self.assertRaisesRegex(ValueError, "hard_low_gate_bypass"):
                    validate_frs_config_section(config)
                runtime_config = SimpleNamespace(tactile_refresh="live", tactile_keys=spec.tactile_keys,
                                                 hard_low_gate_bypass=True)
                with mock.patch("deploy.pi05.frs_runtime.parse_frs_config", return_value=runtime_config), \
                     mock.patch("deploy.pi05.frs_runtime.load_frs_checkpoint") as load_checkpoint:
                    with self.assertRaisesRegex(ValueError, "hard_low_gate_bypass"):
                        FRSRuntime({}, spec=spec, config_path=None, policy=DummyPolicy(1),
                                   source_sample_steps=1, gripper_hysteresis=None)
                    load_checkpoint.assert_not_called()


if __name__ == "__main__":
    unittest.main()
