"""离线验证 TR-07 部署分派和触觉窗口，不连接设备。"""

from types import SimpleNamespace
import unittest

import numpy as np

from deploy.pi05.frs_runtime import FRSRuntime, TactileHistory
from utils.tacfrs import TRSpec


class DummyPolicy:
    def __init__(self):
        self.config = SimpleNamespace(action_horizon=50, action_dim=10, robot_action_dim=10)

    def reverse_action_chunk(self, *args, **kwargs):
        raise AssertionError("unexpected reverse")

    def unnormalize_actions(self, value):
        return np.asarray(value)


def runtime(variant="full", refresh="live"):
    r = FRSRuntime.__new__(FRSRuntime)
    r.spec = TRSpec("TR-07", 1, 9, variant)
    r.policy = DummyPolicy()
    r.config = SimpleNamespace(
        tactile_keys=("tactile",), tactile_refresh=refresh,
        noise_seed=7, noise_trial_id="test", max_normalized_residual_abs=None,
        max_normalized_action_abs=8., max_normalized_delta_rms=4.,
        hard_low_gate_bypass=False, temporal_ensemble_coeff=None,
    )
    r.history = TactileHistory(window=2, stride=1, token_shape=(1, 1))
    r.history.reset(np.zeros((1, 1), np.float32))
    r._episode_baseline = np.zeros((1, 1), np.float32)
    r._encode_observation = lambda obs: np.array([[obs["tactile"]]], np.float32)
    r._normalized_state = lambda obs: np.asarray(obs["observation.state"])[None, :]
    r._gate_contract = None
    r.metadata = {"extra_metadata": {}}
    r._vla_gripper_action_indices = (9,)
    r._vla_translation_latched = (False, False)
    r.task = 0
    r._clear_chunk_state()
    r._active_chunk_id = 1
    r._action_vla_normalized = np.zeros((1, 50, 10), np.float32)
    r._action_vla = r._action_vla_normalized.copy()
    r._x_base = r._action_vla_normalized.copy()
    r._x_base_device = r._x_base
    return r


def obs(index):
    return {"tactile": float(index), "observation.state": np.full((7,), index, np.float32)}


class RuntimeAblationTest(unittest.TestCase):
    def test_refresh_retries_skips_and_next_chunk(self):
        for mode, expected, count in (("live", 17, 18), ("frozen", 0, 1), ("every_6", 12, 3)):
            with self.subTest(mode=mode):
                r = runtime(refresh=mode)
                seen = []
                def infer(base, tactile, *, frozen_endpoint, state):
                    seen.append((float(tactile[0, -1, 0, 0]), int(state[0, 0])))
                    return frozen_endpoint, None, None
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

    def test_bases_and_direct_residual(self):
        action = np.full((1, 50, 10), 0.2, np.float32)
        for variant in ("action_init", "direct_residual"):
            r = runtime(variant)
            np.testing.assert_array_equal(r._reverse_or_vla_base({}, "", action), action)
        r = runtime("direct_residual")
        r.model = SimpleNamespace(predict_direct_residual=lambda a, t, s, keep: a * 0)
        result, _, _ = r._infer_action_chunk(action, None, frozen_endpoint=action, state=None)
        np.testing.assert_allclose(result, action)
        r.model.predict_direct_residual = lambda a, t, s, keep: a * 1.5
        result, _, _ = r._infer_action_chunk(action, None, frozen_endpoint=action, state=None)
        np.testing.assert_allclose(result[..., :9], 0.5)
        np.testing.assert_allclose(result[..., 9], 0.2)

    def test_random_noise_is_stable_separate_and_compact(self):
        r = runtime("random_action_cond")
        action = np.zeros((1, 50, 10), np.float32)
        first = r._reverse_or_vla_base({}, "", action, noise_key="chunk:1")
        np.testing.assert_array_equal(first, r._reverse_or_vla_base({}, "", action, noise_key="chunk:1"))
        self.assertFalse(np.array_equal(first, r._reverse_or_vla_base({}, "", action, noise_key="chunk:2")))
        self.assertFalse(np.array_equal(first, r._reverse_or_vla_base({}, "", action, noise_key="warmup")))
        np.testing.assert_array_equal(first[..., 9], 0)
        r.spec = TRSpec("TR-07", 2, 9, "random_action_cond")
        padded = r._reverse_or_vla_base({}, "", np.zeros((1, 50, 32), np.float32), noise_key="chunk:1")
        np.testing.assert_array_equal(padded[..., (9, 19)], 0)
        np.testing.assert_array_equal(padded[..., 20:], 0)
        self.assertTrue(np.any(padded[..., 10:19]))

    def test_state_only_and_plan_passed_to_flow(self):
        action = np.ones((1, 50, 10), np.float32)
        for variant in ("state_only", "random_action_cond"):
            r = runtime(variant)
            observed = {}
            def decode(base, tactile, **kwargs):
                observed.update(tactile=tactile, **kwargs)
                return base * 0
            r._decode_action_chunk = decode
            result, _, _ = r._infer_action_chunk(action, np.ones((1, 2, 1, 1)), frozen_endpoint=action, state=np.ones((1, 7)))
            np.testing.assert_allclose(result, action)
            if variant == "state_only":
                self.assertIsNone(observed["tactile"])
                self.assertNotIn("plan", observed)
            else:
                np.testing.assert_array_equal(observed["plan"], action[..., :9])


if __name__ == "__main__":
    unittest.main()
