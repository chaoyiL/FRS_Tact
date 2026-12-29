"""Inference payloads on the π0.5 bridge, without a model or robot."""

from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np
import yaml

from deploy.pi05.deployment import (
    DUAL_ARM_PROFILE, SINGLE_RIGHT_ARM_PROFILE,
    load_deployment_config, load_deployment_config_bytes, make_server_config,
)
from deploy.pi05.frs_protocol import FRSChunkEnd, FRSChunkStart, FRSSteerAck, FRSSteerRequest
from deploy.pi05.frs_runtime import FRSChunkReady, FRSDiagnostics, FRSSteerResult
from deploy.pi05.manual_tilt import parse_manual_tilt_config
from deploy.pi05.operator_commands import OperatorCommands
from deploy.pi05.pi05_client import run_legacy_loop
from deploy.pi05.remote_client import _run_frs
from utils.tacfrs import TRSpec

ROOT = Path(__file__).resolve().parents[2]
VISION = ROOT / "deploy/pi05/configs"
INSERT = VISION / "deploy_pi05_insert.yaml"
FIELDS = {
    "data_type", "language_prompt", "state_action_profile", "model_state_dim", "model_action_dim",
    "robot_action_dim", "task", "control_frequency", "steps_per_inference", "action_horizon",
    "observation_profile",
}


class DeploymentConfigTest(unittest.TestCase):
    def test_vision_inference_fields_only(self):
        for path in VISION.glob("*.yaml"):
            with self.subTest(path=path.name):
                config = load_deployment_config(path, "pi05")
                config["connection"]["token"] = "do-not-transmit"
                message = make_server_config(config, mode="pi05")
                self.assertEqual(message.keys(), FIELDS)
                self.assertNotIn("do-not-transmit", str(message))
                self.assertEqual(message["observation_profile"], "pi05_vision_224")
                self.assertEqual(message["control_frequency"], config["control"]["control_frequency"])

    def test_insert_right_wrist_and_one_chunk(self):
        config = load_deployment_config(INSERT, "pi05")
        self.assertEqual(config["model"]["camera_map"], {"right_wrist_0_rgb": "observation.images.camera1"})
        self.assertEqual(config["norm_stats"]["asset_id"], "insert_0102_train90")
        self.assertEqual(config["runtime"]["max_iterations"], 1)
        self.assertFalse(config["runtime"]["auto_start"])
        msg = make_server_config(config, mode="pi05")
        self.assertEqual((msg["model_state_dim"],msg["robot_action_dim"]), (7,10))
        self.assertEqual((msg["action_horizon"], msg["steps_per_inference"]), (50, 50))

    def test_vision_rejects_tacfrs_config_with_launcher_guidance(self):
        with self.assertRaisesRegex(ValueError, "PI05_DEPLOY_CONFIG.*deploy_pi05_insert.yaml.*start_pi05_frs.sh"):
            load_deployment_config(ROOT / "configs/tacfrs.yaml", "pi05")

    def test_frs_single_and_shared_without_training_or_local_paths(self):
        for filename in ("tacfrs.yaml", "tacfrs_shared.yaml"):
            with self.subTest(filename=filename):
                config = load_deployment_config(ROOT / "configs" / filename, "frs")
                msg = make_server_config(config, mode="frs")
                self.assertEqual(msg.keys(), FIELDS | {"execution_protocol", "frs_tactile_keys"})
                self.assertEqual(msg["execution_protocol"], "frs_steering_v1")
                self.assertEqual(msg["frs_tactile_keys"], ["observation.images.tactile_left_1", "observation.images.tactile_right_1"])
                self.assertEqual(msg["action_horizon"], 50)
                self.assertEqual(msg["steps_per_inference"], config["control"]["steps_per_inference"])

    def test_frs_execution_steps_are_configurable(self):
        for filename in ("tacfrs.yaml", "tacfrs_shared.yaml"):
            data = yaml.safe_load((ROOT / "configs" / filename).read_bytes())
            for steps in (1, 10, 49, 50):
                with self.subTest(filename=filename, steps=steps):
                    data["deploy"]["control"]["steps_per_inference"] = steps
                    config = load_deployment_config_bytes(yaml.safe_dump(data).encode(), "frs")
                    message = make_server_config(config, mode="frs")
                    self.assertEqual(message["action_horizon"], 50)
                    self.assertEqual(message["steps_per_inference"], steps)
            for steps in (0, 51, True, 1.5, None):
                with self.subTest(filename=filename, steps=steps):
                    data["deploy"]["control"]["steps_per_inference"] = steps
                    with self.assertRaisesRegex(ValueError, "control.steps_per_inference"):
                        load_deployment_config_bytes(yaml.safe_dump(data).encode(), "frs")

    def test_keep_gripper_open_is_an_optional_boolean_on_the_client(self):
        for mode, path in (("frs", ROOT / "configs/tacfrs.yaml"), ("pi05", VISION / "deploy_pi05.yaml")):
            data = yaml.safe_load(path.read_bytes())
            control = (data["deploy"] if mode == "frs" else data)["control"]
            for value in (True, False, None):
                with self.subTest(mode=mode, value=value):
                    if value is None:
                        control.pop("keep_gripper_open")
                    else:
                        control["keep_gripper_open"] = value
                    config = load_deployment_config_bytes(yaml.safe_dump(data).encode(), mode)
                    self.assertIs(config["control"].get("keep_gripper_open", False), value is True)
                    self.assertNotIn("keep_gripper_open", make_server_config(config, mode=mode))
            for invalid in ("false", 1, None):
                control["keep_gripper_open"] = invalid
                with self.assertRaisesRegex(ValueError, "control.keep_gripper_open"):
                    load_deployment_config_bytes(yaml.safe_dump(data).encode(), mode)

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
                                   commands=OperatorCommands(keep_gripper_open=enabled))
                    expected = prediction.copy()
                    if enabled:
                        expected[:, 9] = 0.1208
                        expected[:, -1] = 0.1208
                    bridge = Mock()
                    bridge.receive_observation.return_value = (1, observation)
                    run_legacy_loop(bridge, policy, max_iterations=1, **options)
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
                    _run_frs(bridge, frs, max_chunks=1, action_ack_timeout_s=1., **options)
                    sent = bridge.send_frs_steer_action.call_args
                    np.testing.assert_array_equal(sent.args[3], chunk[3])
                    np.testing.assert_array_equal(sent.kwargs["trace"]["selected_action"], expected[3])
                    np.testing.assert_array_equal(sent.kwargs["trace"]["selected_normalized"], prediction[3])

    def test_tr07_both_versions_use_current_row_and_only_original_supports_bypass(self):
        payload = yaml.safe_load((ROOT / "configs/tacfrs.yaml").read_bytes())
        config = load_deployment_config_bytes(yaml.safe_dump(payload).encode(), "frs")
        spec = TRSpec.from_config(config)
        self.assertEqual(spec, TRSpec("TR-07", 1, 9))
        self.assertEqual(spec.metadata["loss_mode"], "aligned_composite")
        self.assertNotIn("temporal_ensemble_coeff", config["frs"])
        self.assertEqual(config["frs"]["max_normalized_residual_abs"], 0.5)
        payload["deploy"]["frs"]["hard_low_gate_bypass"] = True
        load_deployment_config_bytes(yaml.safe_dump(payload).encode(), "frs")
        self.assertFalse(TRSpec("TR-07", 2, 9).supports_low_gate_bypass)
        payload["deploy"]["tr_version"] = "TR-07-residual"
        with self.assertRaisesRegex(ValueError, "hard_low_gate_bypass"):
            load_deployment_config_bytes(yaml.safe_dump(payload).encode(), "frs")
        payload["deploy"]["frs"]["hard_low_gate_bypass"] = False
        config = load_deployment_config_bytes(yaml.safe_dump(payload).encode(), "frs")
        self.assertNotIn("temporal_ensemble_coeff", config["frs"])
        self.assertEqual(TRSpec.from_config(config).metadata["loss_mode"], "aligned_residual_flow")

    def test_tactile_refresh_only_supports_full_tr07(self):
        data = yaml.safe_load((ROOT / "configs/tacfrs.yaml").read_bytes())
        for version in ("TR-07", "TR-07-residual"):
            data["deploy"].update(tr_version=version, tr_variant="full")
            for refresh in ("live", "frozen", "every_6"):
                data["deploy"]["frs"]["tactile_refresh"] = refresh
                load_deployment_config_bytes(yaml.safe_dump(data).encode(), "frs")
            for variant, refresh in (("action_init", "frozen"), ("full", "bad")):
                data["deploy"]["tr_variant"] = variant
                data["deploy"]["frs"]["tactile_refresh"] = refresh
                with self.assertRaisesRegex(ValueError, "tactile refresh|tactile_refresh"):
                    load_deployment_config_bytes(yaml.safe_dump(data).encode(), "frs")
        shared = yaml.safe_load((ROOT / "configs/tacfrs_shared.yaml").read_bytes())
        shared["deploy"]["tr_variant"] = "action_init"
        with self.assertRaisesRegex(ValueError, "shared-v1"):
            load_deployment_config_bytes(yaml.safe_dump(shared).encode(), "frs")

    def test_reject_client_hardware_overrides(self):
        for section, key in (("model", "camera_map"), ("control", "controller_frequency"),
                             ("control", "dispatch_lead_time_s"), ("control", "max_consecutive_unsafe_chunks"),
                             ("manual_tilt", "quest_to_ee_matrix"), (None, "cam_path"), (None, "gripper")):
            with self.subTest(key=key):
                data = yaml.safe_load(INSERT.read_bytes())
                (data.setdefault(section, {}) if section else data)[key] = {}
                with self.assertRaisesRegex(ValueError, key):
                    load_deployment_config_bytes(yaml.safe_dump(data).encode(), "pi05")

    def test_manual_tilt_uses_only_server_calibration(self):
        data = load_deployment_config(VISION / "test_manual_tilt.yaml", "pi05")
        warmup = {"calibration.quest_2_ee_left": np.eye(4), "gripper_hysteresis_enabled": False}
        result = parse_manual_tilt_config(data, warmup=warmup)
        np.testing.assert_array_equal(result.quest_to_ee_matrix, np.eye(4))
        for invalid in ({"gripper_hysteresis_enabled": False}, {**warmup, "gripper_hysteresis_enabled": True}):
            with self.assertRaises(ValueError):
                parse_manual_tilt_config(data, warmup=invalid)

    def test_reject_shape_mismatch(self):
        for key, value in (("action_horizon", 20), ("robot_action_dim", 20), ("state_dim", 20)):
            data = yaml.safe_load(INSERT.read_bytes())
            data["model"][key] = value
            with self.assertRaisesRegex(ValueError, key):
                load_deployment_config_bytes(yaml.safe_dump(data).encode(), "pi05")
