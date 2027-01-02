"""Inference payloads on the π0.5 bridge, without a model or robot."""

from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np
import yaml

from deploy.pi05.deployment import DUAL_ARM_PROFILE, SINGLE_RIGHT_ARM_PROFILE, make_server_config
from deploy.pi05.frs_config import validate_frs_config_section
from deploy.pi05.frs_protocol import FRSChunkEnd, FRSChunkStart, FRSSteerAck, FRSSteerRequest
from deploy.pi05.frs_runtime import FRSChunkReady, FRSDiagnostics, FRSSteerResult
from deploy.pi05.manual_tilt import parse_manual_tilt_config
from deploy.pi05.operator_commands import OperatorCommands
from deploy.pi05.pi05_client import run_vision_loop
from deploy.pi05.remote_client import run_frs_loop
from deploy.pi05.run_task import DEFAULT_CONFIG, TASKS, load_task_config
from utils.reversal import REVERSE_STEPS
from utils.tacfrs import TRSpec

FIELDS = {
    "data_type", "language_prompt", "state_action_profile", "model_state_dim", "model_action_dim",
    "robot_action_dim", "task", "control_frequency", "steps_per_inference", "action_horizon",
    "observation_profile",
}


class DeploymentConfigTest(unittest.TestCase):
    def load_modified(self, data, policy="residual", *, task="T3", **options):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tacfrs.yaml"
            path.write_text(yaml.safe_dump(data))
            return load_task_config(path, task, policy, **options)

    def test_vision_inference_fields_only(self):
        for task in TASKS:
            with self.subTest(task=task):
                config = load_task_config(DEFAULT_CONFIG, task, "pi05")
                config["connection"]["token"] = "do-not-transmit"
                message = make_server_config(config, mode="pi05")
                self.assertEqual(message.keys(), FIELDS)
                self.assertNotIn("do-not-transmit", str(message))
                self.assertEqual(message["observation_profile"], "pi05_vision_224")
                self.assertEqual(message["control_frequency"], config["control"]["control_frequency"])

    def test_insert_right_wrist(self):
        config = load_task_config(DEFAULT_CONFIG, "T3", "pi05")
        self.assertEqual(config["model"]["camera_map"], {"right_wrist_0_rgb": "observation.images.camera1"})
        self.assertEqual(config["norm_stats"]["asset_id"], "insert_0102_train90")
        self.assertEqual(config["runtime"]["max_iterations"], 0)
        self.assertFalse(config["runtime"]["auto_start"])
        msg = make_server_config(config, mode="pi05")
        self.assertEqual((msg["model_state_dim"],msg["robot_action_dim"]), (7,10))
        self.assertEqual((msg["action_horizon"], msg["steps_per_inference"]), (50, 50))

    def test_vision_rejects_tacfrs_checkpoint(self):
        with self.assertRaisesRegex(ValueError, "--frs-checkpoint"):
            load_task_config(DEFAULT_CONFIG, "T3", "pi05", frs_checkpoint=Path("decoder"))

    def test_frs_single_and_shared_without_training_or_local_paths(self):
        for policy in ("residual", "shared"):
            with self.subTest(policy=policy):
                data = yaml.safe_load(DEFAULT_CONFIG.read_bytes())
                if policy == "shared":
                    data["deploy"]["output_dim_per_arm"] = 9
                config = self.load_modified(data, policy)
                msg = make_server_config(config, mode="frs")
                self.assertEqual(msg.keys(), FIELDS | {"execution_protocol", "frs_tactile_keys"})
                self.assertEqual(msg["execution_protocol"], "frs_steering_v1")
                self.assertEqual(msg["frs_tactile_keys"], ["observation.images.tactile_left_1", "observation.images.tactile_right_1"])
                self.assertEqual(msg["action_horizon"], 50)
                self.assertEqual(msg["steps_per_inference"], config["control"]["steps_per_inference"])

    def test_frs_execution_steps_are_configurable(self):
        for policy in ("residual", "shared"):
            data = yaml.safe_load(DEFAULT_CONFIG.read_bytes())
            if policy == "shared":
                data["deploy"]["output_dim_per_arm"] = 9
            for steps in (1, 10, 49, 50):
                with self.subTest(policy=policy, steps=steps):
                    data["deploy"]["control"]["steps_per_inference"] = steps
                    config = self.load_modified(data, policy)
                    message = make_server_config(config, mode="frs")
                    self.assertEqual(message["action_horizon"], 50)
                    self.assertEqual(message["steps_per_inference"], steps)
            for steps in (0, 51, True, 1.5, None):
                with self.subTest(policy=policy, steps=steps):
                    data["deploy"]["control"]["steps_per_inference"] = steps
                    with self.assertRaisesRegex(ValueError, "control.steps_per_inference"):
                        self.load_modified(data, policy)

    def test_frs_reverse_steps_come_from_shared_config(self):
        data = yaml.safe_load(DEFAULT_CONFIG.read_bytes())
        data["deploy"]["output_dim_per_arm"] = 9
        data["deploy"]["frs"]["reverse_steps"] = REVERSE_STEPS + 1
        for policy in ("residual", "gate", "shared"):
            with self.subTest(policy=policy):
                with self.assertRaisesRegex(ValueError, "reverse_steps"):
                    self.load_modified(data, policy)

    def test_keep_gripper_open_is_an_optional_boolean_on_the_client(self):
        for mode, policy in (("frs", "residual"), ("pi05", "pi05")):
            data = yaml.safe_load(DEFAULT_CONFIG.read_bytes())
            control = data["deploy"]["control"]
            for value in (True, False, None):
                with self.subTest(mode=mode, value=value):
                    if value is None:
                        control.pop("keep_gripper_open")
                    else:
                        control["keep_gripper_open"] = value
                    config = self.load_modified(data, policy)
                    self.assertIs(config["control"].get("keep_gripper_open", False), value is True)
                    self.assertNotIn("keep_gripper_open", make_server_config(config, mode=mode))
            for invalid in ("false", 1, None):
                control["keep_gripper_open"] = invalid
                with self.assertRaisesRegex(ValueError, "control.keep_gripper_open"):
                    self.load_modified(data, policy)

    def test_gripper_targets_in_vision_chunks_and_frs_steps(self):
        observation = {"observation.state": np.full(20, 0.085, dtype=np.float32)}
        for width, profile in ((10, SINGLE_RIGHT_ARM_PROFILE), (20, DUAL_ARM_PROFILE)):
            prediction = np.arange(50 * width, dtype=np.float32).reshape(50, width) / 10000
            prediction.setflags(write=False)
            policy = Mock(config=SimpleNamespace(
                action_horizon=50, action_dim=width, robot_action_dim=width,
                state_action_profile=profile, state_dim=7 if width == 10 else 20,
            ))
            policy.predict_action_chunk.return_value = prediction[None]
            policy.unnormalize_actions.return_value = prediction
            for enabled in (False, True):
                with self.subTest(width=width, enabled=enabled):
                    options = dict(task="pick", image_keys=(), seed=0, sample_steps=10,
                                   observation_timeout_s=1., saver=None,
                                   commands=OperatorCommands(keep_gripper_open=enabled, single_right_arm=width == 10))
                    expected = prediction.copy()
                    if enabled:
                        expected[:, -10:-1] = (0, 0, 0, 1, 0, 0, 0, 1, 0)
                        expected[:, 9] = 0.1208
                        expected[:, -1] = 0.1208
                    bridge = Mock()
                    bridge.receive_observation.return_value = (1, observation)
                    run_vision_loop(bridge, policy, max_iterations=1, **options)
                    chunk = bridge.send_action.call_args.args[0]
                    self.assertEqual(chunk.shape, (50, 20))
                    np.testing.assert_array_equal(chunk[:, -width:], expected)
                    if width == 10:
                        np.testing.assert_array_equal(chunk[:, 9], observation["observation.state"][6])

                    frs = Mock(policy=policy)
                    frs.begin_chunk.return_value = FRSChunkReady(1, prediction, prediction, prediction, 0., 1.)
                    frs.steer_action.return_value = FRSSteerResult(
                        1, 1, 3, prediction, prediction, prediction, prediction[3], prediction[3],
                        1, FRSDiagnostics(0., 0., 0.), 0., 1., 1., 2.,
                    )
                    bridge.receive_frs_message.side_effect = (
                        FRSChunkStart(1, 1, observation, 0., 0.1, 50, "block", None, None),
                        FRSSteerRequest(1, 1, 3, None, False, observation),
                        FRSSteerAck(1, 1, 3, "scheduled", 0.),
                        FRSChunkEnd(1, "exhausted", 1, 0),
                    )
                    run_frs_loop(bridge, frs, max_chunks=1, action_ack_timeout_s=1., **options)
                    sent = bridge.send_frs_steer_action.call_args
                    self.assertEqual(sent.kwargs.get("right_arm_mode"), "hold" if enabled else None)
                    np.testing.assert_array_equal(sent.args[3], chunk[3])
                    np.testing.assert_array_equal(sent.kwargs["trace"]["selected_action"], expected[3])
                    np.testing.assert_array_equal(sent.kwargs["trace"]["selected_normalized"], prediction[3])

    def test_tr07_both_versions_use_current_row_and_only_original_supports_bypass(self):
        payload = yaml.safe_load(DEFAULT_CONFIG.read_bytes())
        config = load_task_config(DEFAULT_CONFIG, "T3")
        spec = TRSpec.from_config(config)
        self.assertEqual(spec, TRSpec("TR-07-residual", 1, 10))
        self.assertEqual(spec.metadata["loss_mode"], "aligned_residual_flow")
        self.assertNotIn("temporal_ensemble_coeff", config["frs"])
        self.assertEqual(config["frs"]["max_normalized_residual_abs"], 0.5)
        payload["deploy"]["frs"]["hard_low_gate_bypass"] = True
        with self.assertRaisesRegex(ValueError, "hard_low_gate_bypass"):
            self.load_modified(payload)
        config = self.load_modified(payload, "gate")
        self.assertNotIn("temporal_ensemble_coeff", config["frs"])
        self.assertEqual(TRSpec.from_config(config).metadata["loss_mode"], "aligned_composite")
        self.assertFalse(TRSpec("TR-07-gate", 2, 9).supports_low_gate_bypass)

    def test_tactile_refresh_only_supports_full_tr07(self):
        data = yaml.safe_load(DEFAULT_CONFIG.read_bytes())
        for policy in ("residual", "gate"):
            for refresh in ("live", "frozen", "every_6"):
                data["deploy"]["frs"]["tactile_refresh"] = refresh
                config = self.load_modified(data, policy)
            config["tr_variant"] = "action_init"
            with self.assertRaisesRegex(ValueError, "tactile refresh"):
                validate_frs_config_section(config)
            data["deploy"]["frs"]["tactile_refresh"] = "bad"
            with self.assertRaisesRegex(ValueError, "tactile refresh|tactile_refresh"):
                self.load_modified(data, policy)
        with self.assertRaisesRegex(ValueError, "--ablation"):
            load_task_config(DEFAULT_CONFIG, "T3", "shared", "action_init")

    def test_reject_client_hardware_overrides(self):
        for section, key in (("model", "camera_map"), ("control", "controller_frequency"),
                             ("control", "dispatch_lead_time_s"), ("control", "max_consecutive_unsafe_chunks"),
                             ("manual_tilt", "quest_to_ee_matrix"), (None, "cam_path"), (None, "gripper")):
            with self.subTest(key=key):
                data = yaml.safe_load(DEFAULT_CONFIG.read_bytes())
                deploy = data["deploy"]
                (deploy.setdefault(section, {}) if section else deploy)[key] = {}
                with self.assertRaisesRegex(ValueError, key):
                    self.load_modified(data, "pi05", task="T1", manual_tilt=True)

    def test_manual_tilt_uses_only_server_calibration(self):
        data = load_task_config(DEFAULT_CONFIG, "T1", "pi05", manual_tilt_only=True)
        warmup = {"calibration.quest_2_ee_left": np.eye(4), "gripper_hysteresis_enabled": False}
        result = parse_manual_tilt_config(data, warmup=warmup)
        np.testing.assert_array_equal(result.quest_to_ee_matrix, np.eye(4))
        for invalid in ({"gripper_hysteresis_enabled": False}, {**warmup, "gripper_hysteresis_enabled": True}):
            with self.assertRaises(ValueError):
                parse_manual_tilt_config(data, warmup=invalid)

    def test_manual_tilt_is_explicit_and_only_for_dual_arm_vision(self):
        shared = yaml.safe_load(DEFAULT_CONFIG.read_bytes())["deploy"]
        plain = load_task_config(DEFAULT_CONFIG, "T1", "pi05")
        self.assertNotIn("manual_tilt", plain)
        active = load_task_config(DEFAULT_CONFIG, "T1", "pi05", manual_tilt=True)
        self.assertTrue(active["manual_tilt"]["enabled"])
        self.assertEqual(plain["control"]["control_frequency"], shared["control"]["tr_frequency"])
        self.assertEqual(
            active["control"], dict(plain["control"], control_frequency=shared["control"]["control_frequency"])
        )
        only = load_task_config(DEFAULT_CONFIG, "T1", "pi05", manual_tilt_only=True)
        for key, value in shared["manual_tilt"]["test_control"].items():
            self.assertEqual(only["control"][key], value)
        for task, policy in (("T3", "pi05"), ("T1", "residual")):
            with self.subTest(task=task, policy=policy), self.assertRaisesRegex(ValueError, "手动倾转"):
                load_task_config(DEFAULT_CONFIG, task, policy, manual_tilt_only=True)

    def test_reject_shape_mismatch(self):
        for key, value in (("action_horizon", 20), ("robot_action_dim", 20), ("state_dim", 20)):
            data = yaml.safe_load(DEFAULT_CONFIG.read_bytes())
            data["deploy"]["model"][key] = value
            with self.assertRaisesRegex(ValueError, key):
                self.load_modified(data, "pi05")
