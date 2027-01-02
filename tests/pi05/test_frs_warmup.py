"""验证部署的持久缓存设置和首次动作的 JIT 复用。"""

import os
import sys
from types import SimpleNamespace
import unittest
from unittest import mock

import jax
import numpy as np

from deploy.pi05 import run_task
from deploy.pi05.frs_runtime import FRSRuntime, TactileHistory
from utils.reversal import REVERSE_STEPS
from utils.tacfrs import TRSpec


class WarmupTest(unittest.TestCase):
    def test_launcher_configures_persistent_cache_and_respects_overrides(self):
        directory = "JAX_COMPILATION_CACHE_DIR"
        threshold = "JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS"
        for policy, client in (("pi05", "pi05_client"), ("residual", "remote_client")):
            with (
                self.subTest(policy=policy),
                mock.patch.dict(os.environ),
                mock.patch.object(sys, "argv", ["run_task", "T3", policy]),
                mock.patch(f"deploy.pi05.{client}.run_config") as run,
                mock.patch.object(run_task, "configure_deployment_logging"),
                mock.patch("builtins.print"),
            ):
                os.environ.pop(directory, None)
                os.environ.pop(threshold, None)
                run_task.main()
                self.assertEqual(os.environ[directory], str(run_task.PROJECT_ROOT / ".cache/jax-pi05"))
                self.assertEqual(os.environ[threshold], "0.1")
                os.environ.update({directory: "custom-cache", threshold: "2"})
                run_task.main()
                self.assertEqual((os.environ[directory], os.environ[threshold]), ("custom-cache", "2"))
                self.assertEqual(run.call_count, 2)

    def test_warmup_and_first_request_use_one_decoder_signature(self):
        r = FRSRuntime.__new__(FRSRuntime)
        r.spec = TRSpec("TR-07-residual", 1, 9)
        r.config = SimpleNamespace(
            tactile_keys=("tactile",), tactile_refresh="live",
            reverse_steps=REVERSE_STEPS, reverse_solver="slerpflow",
            max_normalized_action_abs=8.0, max_normalized_delta_rms=4.0,
        )
        r.policy = mock.Mock()
        r.policy.config = SimpleNamespace(action_horizon=50, action_dim=10, robot_action_dim=10)
        r.policy.unnormalize_actions = np.asarray
        r.history = TactileHistory(window=2, stride=1, token_shape=(1, 1))
        r._encode_observation = lambda obs: obs["tactile"]
        r._normalized_state = lambda obs: obs["observation.state"][None, :]
        r._gate_contract = None
        r._vla_gripper_action_indices = (9,)
        r.task = 0
        initial = {"tactile": np.zeros((1, 1), np.float32), "observation.state": np.zeros(7, np.float32)}
        live = {"tactile": np.ones((1, 1), np.float32), "observation.state": np.ones(7, np.float32)}
        r.reset_episode(initial)
        mesh = jax.sharding.Mesh(np.asarray([jax.devices()[0]]), ("x",))
        layout = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
        chunk = jax.device_put(np.full((1, 50, 10), 0.2, np.float32), layout)
        r.policy.predict_and_reverse_action_chunk = mock.Mock(return_value=(chunk, -chunk))
        traces = []

        @jax.jit
        def decode(base, tactile, *, frozen_endpoint, state):
            traces.append(base.shape)
            return frozen_endpoint + base * 0.25

        r._infer_action_chunk = decode
        r.warmup(initial, "task", seed=1, sample_steps=10)
        self.assertIsNone(r._active_chunk_id)
        self.assertEqual(len(traces), 1)
        r.begin_chunk(2, live, "task", seed=1, num_steps=10)
        result = r.steer_action(2, 0, live, 0)
        self.assertEqual(len(traces), 1)
        np.testing.assert_allclose(result.selected_action[:9], 0.15)
        self.assertEqual(r.policy.predict_and_reverse_action_chunk.call_count, 2)
        r.policy.predict_action_chunk.assert_not_called()
        self.assertEqual(r.history.window_tokens()[0, 0, 0], 0)
        self.assertEqual(r.history.window_tokens()[1, 0, 0], 1)
