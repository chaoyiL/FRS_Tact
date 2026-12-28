"""Check baseline policy messages without models, networks, or robot hardware."""

import importlib
from pathlib import Path
import tempfile
import unittest

import yaml


ROOT = Path(__file__).resolve().parents[2]
POLICY_FIELDS = {
    "data_type", "language_prompt", "control_frequency", "action_horizon",
    "steps_per_inference", "model_action_dim", "model_state_dim",
    "execution_protocol", "frs_tactile_keys",
}


class BaselineHandshakeTests(unittest.TestCase):
    def test_all_examples_send_only_policy_contract(self):
        for name in ("baseline_state", "baseline_act_inter", "baseline_pi05"):
            module = importlib.import_module(f"deploy.{name}.deployment")
            for path in (ROOT / "deploy" / name / "configs").glob("*.yaml"):
                with self.subTest(config=path):
                    config = module.load_deployment_config(path)
                    wire = module.make_server_config(config)
                    self.assertEqual(set(wire), POLICY_FIELDS)
                    self.assertEqual(wire["model_action_dim"], config.source.action_dim)
                    self.assertEqual(wire["model_state_dim"], config.source.state_dim)
                    self.assertEqual(wire["control_frequency"], config.control.control_frequency)
                    self.assertEqual(wire["execution_protocol"], "frs_steering_v1")
                    expected_cameras = {"right_wrist_0_rgb": "observation.images.camera1"}
                    if config.source.action_dim == 20:
                        expected_cameras = {"left_wrist_0_rgb": "observation.images.camera0", **expected_cameras}
                    self.assertEqual(config.source.camera_map, expected_cameras)
                    self.assertNotIn("camera_map", yaml.safe_load(path.read_text())["source"])
                    if name == "baseline_state":
                        self.assertEqual(wire["frs_tactile_keys"], [])
                    else:
                        self.assertEqual(
                            wire["frs_tactile_keys"],
                            [config.tactile_encoder.key_map[k] for k in config.tactile_encoder.tactile_keys],
                        )

    def test_old_hardware_settings_are_rejected_in_local_configuration(self):
        for name in ("baseline_state", "baseline_act_inter", "baseline_pi05"):
            module = importlib.import_module(f"deploy.{name}.deployment")
            path = next((ROOT / "deploy" / name / "configs").glob("*.yaml"))
            for key in ("server", "controller_frequency", "camera_map", "model.camera_map"):
                with self.subTest(package=name, old_key=key), tempfile.TemporaryDirectory() as tmp:
                    data = yaml.safe_load(path.read_text())
                    if key == "server":
                        data["server"] = {"cam_path": ["/dev/video0", "/dev/video2"]}
                    elif key == "camera_map":
                        data["source"][key] = {"right_wrist_0_rgb": "observation.images.camera0"}
                    elif key == "model.camera_map":
                        data["model"] = {"camera_map": {"right_wrist_0_rgb": "observation.images.camera0"}}
                    else:
                        data["control"][key] = 80.0
                    config_path = Path(tmp) / "old.yaml"
                    config_path.write_text(yaml.safe_dump(data))
                    with self.assertRaisesRegex(ValueError, "hardware settings|camera_map is fixed"):
                        module.load_deployment_config(config_path)


if __name__ == "__main__":
    unittest.main()
