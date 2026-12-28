"""Inference payloads on the π0.5 bridge, without a model or robot."""

from pathlib import Path
import unittest

import numpy as np
import yaml

from deploy.pi05.deployment import load_deployment_config, load_deployment_config_bytes, make_server_config
from deploy.pi05.manual_tilt import parse_manual_tilt_config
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

    def test_frs_single_and_shared_without_training_or_local_paths(self):
        for filename in ("tacfrs.yaml", "tacfrs_shared.yaml"):
            with self.subTest(filename=filename):
                config = load_deployment_config(ROOT / "configs" / filename, "frs")
                msg = make_server_config(config, mode="frs")
                self.assertEqual(msg.keys(), FIELDS | {"execution_protocol", "frs_tactile_keys"})
                self.assertEqual(msg["execution_protocol"], "frs_steering_v1")
                self.assertEqual(msg["frs_tactile_keys"], ["observation.images.tactile_left_1", "observation.images.tactile_right_1"])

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
