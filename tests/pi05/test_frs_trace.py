"""检查纯视觉与 FRS 的诊断日志和原始动作留档，无需机器人或权重。"""

import json
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

from deploy.pi05.deployment import DUAL_ARM_PROFILE, ObservationSaver, SINGLE_RIGHT_ARM_PROFILE
from deploy.pi05.frs_protocol import FRSChunkEnd, FRSChunkStart, FRSSteerAck, FRSSteerRequest
from deploy.pi05.frs_runtime import FRSChunkReady, FRSDiagnostics, FRSSteerResult
from deploy.pi05.operator_commands import OperatorCommands
from deploy.pi05.pi05_client import run_vision_loop
from deploy.pi05.remote_client import run_frs_loop


class VisionTraceTest(unittest.TestCase):
    def test_original_prediction_and_sent_action_share_one_inference(self):
        for width, profile in ((10, SINGLE_RIGHT_ARM_PROFILE), (20, DUAL_ARM_PROFILE)):
            with self.subTest(width=width):
                obs = {"observation.state": np.full(20, .05, np.float32)}
                bridge, policy, saver = Mock(), Mock(), Mock()
                bridge.receive_observation.return_value = (7, obs)
                bridge.send_action.side_effect = lambda *args, **kwargs: saver.submit.assert_not_called()
                config = policy.config
                config.state_action_profile = profile
                config.action_horizon, config.action_dim, config.robot_action_dim = 2, 32, width
                config.state_dim = 7 if width == 10 else 20
                normalized = np.arange(64, dtype=np.float32).reshape(1, 2, 32)
                prediction = normalized[0, :, :width] / 1000
                policy.predict_action_chunk.return_value = normalized
                policy.unnormalize_actions.return_value = prediction
                commands = OperatorCommands(keep_gripper_open=True, single_right_arm=width == 10)
                with patch("deploy.pi05.pi05_client.time.time", side_effect=[10., 10.25]):
                    run_vision_loop(
                        bridge, policy, task="task", image_keys=(), observation_timeout_s=1.,
                        seed=0, sample_steps=10, max_iterations=1, saver=saver, commands=commands,
                    )
                policy.predict_action_chunk.assert_called_once()
                policy.unnormalize_actions.assert_called_once()
                bridge.send_action.assert_called_once()
                saver.submit.assert_called_once_with(1, 7, obs, frs_chunk=None)
                wire, seq = bridge.send_action.call_args.args
                trace = bridge.send_action.call_args.kwargs["trace"]
                self.assertEqual((seq, wire.shape), (7, (2, 20)))
                self.assertEqual(set(trace), {
                    "version", "kind", "prediction_source", "vla_normalized", "vla_action",
                    "inference_started_at", "inference_finished_at",
                })
                self.assertEqual((trace["version"], trace["kind"], trace["prediction_source"]),
                                 (1, "pi05_vision", "direct_decode"))
                self.assertEqual((trace["inference_started_at"], trace["inference_finished_at"]),
                                 (10., 10.25))
                np.testing.assert_array_equal(trace["vla_normalized"], normalized[0])
                np.testing.assert_array_equal(trace["vla_action"], normalized[0, :, :width] / 1000)
                np.testing.assert_array_equal(wire[:, 10:19], np.tile([0, 0, 0, 1, 0, 0, 0, 1, 0], (2, 1)))
                np.testing.assert_allclose(wire[:, -1], .1208)
                np.testing.assert_allclose(wire[:, 9], .05 if width == 10 else .1208)

    def test_stop_during_inference_discards_action_and_trace(self):
        bridge, policy, saver = Mock(), Mock(), Mock()
        bridge.receive_observation.return_value = (1, {"observation.state": np.zeros(20, np.float32)})
        policy.config.state_dim = policy.config.action_dim = policy.config.robot_action_dim = 20
        policy.config.action_horizon = 2
        policy.predict_action_chunk.return_value = np.zeros((1, 2, 20), np.float32)
        policy.unnormalize_actions.return_value = np.zeros((2, 20), np.float32)
        commands = Mock(hold_right_arm=False)
        commands.poll.side_effect = [None, "q"]
        stopped = run_vision_loop(
            bridge, policy, task="task", image_keys=(), observation_timeout_s=1.,
            seed=0, sample_steps=10, max_iterations=1, saver=saver, commands=commands,
        )
        self.assertTrue(stopped)
        policy.predict_action_chunk.assert_called_once()
        bridge.send_action.assert_not_called()
        saver.submit.assert_not_called()

    def test_manual_hold_and_tilt_have_no_model_predictions(self):
        obs = {"observation.state": np.zeros(20, np.float32)}
        bridge, tilt, commands = Mock(), Mock(), Mock(hold_right_arm=False, held_grippers=frozenset())
        bridge.receive_observation.side_effect = [(1, obs), (2, obs)]
        commands.poll.side_effect = [None, "t", None, None]
        tilt.config.action_horizon = 2
        tilt.active = tilt.done = False
        tilt.start.side_effect = lambda _: setattr(tilt, "active", True)
        tilt.next_chunk.return_value = np.ones((2, 20), np.float32)
        run_vision_loop(
            bridge, None, task="task", image_keys=(), observation_timeout_s=1.,
            seed=0, sample_steps=10, max_iterations=2, saver=None, commands=commands,
            manual_tilt=tilt, manual_tilt_only=True,
        )
        self.assertEqual([call.kwargs["trace"] for call in bridge.send_action.call_args_list], [
            {"version": 1, "kind": "pi05_manual_hold"},
            {"version": 1, "kind": "pi05_manual_tilt"},
        ])


class FRSTraceTest(unittest.TestCase):
    def test_rates_count_distinct_corrections_and_scheduled_targets(self):
        obs = {"observation.state": np.zeros(20, np.float32)}
        bridge = Mock()
        messages = [FRSChunkStart(0, 0, obs, 0., 1 / 30, 50, "block", None, None)]
        for index in (0, 0, 1, 2):
            messages.extend([
                FRSSteerRequest(0, index, index, None, False, obs),
                FRSSteerAck(0, index, index, "scheduled", 1 + index * .04),
            ])
        messages.append(FRSChunkEnd(0, "exhausted", 3, 0))
        bridge.receive_frs_message.side_effect = messages
        frs = Mock()
        frs.policy.config.action_horizon = 50
        frs.policy.config.robot_action_dim = frs.policy.config.state_dim = 20
        frs.steer_action.return_value.selected_action = np.zeros(20, np.float32)
        with patch("deploy.pi05.remote_client._safe_trace", return_value=None), \
                patch("deploy.pi05.remote_client.time.monotonic", side_effect=[0, 1 / 30, 2 / 30]), \
                patch("builtins.print") as log:
            run_frs_loop(
                bridge, frs, task="task", image_keys=(), observation_timeout_s=1.,
                action_ack_timeout_s=1., seed=0, sample_steps=10, max_chunks=1,
                saver=None, commands=OperatorCommands(keep_gripper_open=False, single_right_arm=False),
            )
        self.assertIn("tr_hz=30.00 scheduled_hz=25.00 scheduled=3/3 stale=0", log.call_args.args[0])

    def test_original_plan_and_corrected_row_are_separate(self):
        obs = {"observation.state": np.zeros(20, np.float32)}
        bridge = Mock()
        bridge.receive_frs_message.side_effect = [
            FRSChunkStart(5, 3, obs, 0., .1, 50, "block", None, None),
            FRSSteerRequest(3, 4, 1, None, False, obs),
            FRSSteerAck(3, 4, 1, "scheduled", 1.),
            FRSChunkEnd(3, "stopped", 1, 0),
        ]
        frs = Mock()
        config = frs.policy.config
        config.state_action_profile = SINGLE_RIGHT_ARM_PROFILE
        config.action_horizon, config.robot_action_dim, config.state_dim = 50, 10, 7
        normalized = np.arange(500, dtype=np.float32).reshape(1, 50, 10) / 500
        raw = normalized * .01
        base = -normalized
        decoded = normalized + .1
        selected = raw[0, 1] + .001
        frs.begin_chunk.return_value = FRSChunkReady(
            3, normalized, raw, base, 0., .1, tr_version="TR-07-residual",
        )
        frs.steer_action.return_value = FRSSteerResult(
            3, 4, 1, normalized, base, decoded, decoded[0, 1], selected, 10,
            FRSDiagnostics(.1, .2, .3), .2, .3, .4, .5, tactile_index=1, state_index=1,
        )
        root = self.enterContext(tempfile.TemporaryDirectory())
        saver = ObservationSaver({"save_observations": True, "output_dir": root}, ())
        saver.start()
        submit = self.enterContext(patch.object(saver, "submit", wraps=saver.submit))
        bridge.send_frs_chunk_ready.side_effect = lambda *_: submit.assert_not_called()
        try:
            run_frs_loop(
                bridge, frs, task="task", image_keys=(), observation_timeout_s=1.,
                action_ack_timeout_s=1., seed=0, sample_steps=10, max_chunks=1,
                saver=saver, commands=OperatorCommands(keep_gripper_open=False, single_right_arm=True),
            )
        finally:
            saver.close()

        chunk = bridge.send_frs_chunk_ready.call_args.args[2]
        steer = bridge.send_frs_steer_action.call_args.kwargs["trace"]
        with self.subTest("VB3 v2 chunk"):
            self.assertEqual(set(chunk), {
                "version", "kind", "chunk_id", "action_vla_normalized", "action_vla",
                "x_base", "prediction_started_at", "prediction_finished_at",
            })
            self.assertEqual((chunk["version"], chunk["kind"], chunk["chunk_id"]), (2, "frs_chunk", 3))
            np.testing.assert_array_equal(chunk["action_vla"], raw)
            np.testing.assert_array_equal(chunk["action_vla_normalized"], normalized)
            np.testing.assert_array_equal(chunk["x_base"], base)
        with self.subTest("VB3 v2 steer"):
            self.assertEqual(set(steer), {
                "version", "kind", "chunk_id", "request_id", "action_index", "target_timestamp",
                "protection_applied", "decoded_normalized", "selected_normalized", "selected_action",
                "tactile_sequence_length", "encode_started_at", "encode_finished_at",
                "decode_started_at", "decode_finished_at", "frs_diagnostics",
            })
            self.assertEqual((steer["version"], steer["kind"], steer["action_index"]), (2, "frs_steer", 1))
            np.testing.assert_array_equal(steer["selected_action"], selected)
            np.testing.assert_array_equal(steer["selected_normalized"], decoded[0, 1])
        with self.subTest("client snapshot"):
            step = saver.output_dir / "step_000001"
            self.assertTrue((step / "vla.npz").is_file())
            with np.load(step / "vla.npz", allow_pickle=False) as plan:
                np.testing.assert_array_equal(plan["action_vla"], raw)
                np.testing.assert_array_equal(plan["action_vla_normalized"], normalized)
                np.testing.assert_array_equal(plan["x_base"], base)
            meta = json.loads((step / "metadata.json").read_text())
            self.assertEqual((meta["obs_seq"], meta["chunk_id"], meta["tr_variant"]), (5, 3, "full"))
