"""DECO client handshake contains only inference-owned configuration."""

import copy
from pathlib import Path
import unittest

from deploy.deco.config import load_config, make_server_config, validate_config


ROOT = Path(__file__).resolve().parents[2]


class DecoDeploymentConfigTest(unittest.TestCase):
    def test_all_deploy_profiles_send_inference_configuration(self):
        directory = ROOT / "deploy" / "deco" / "configs"
        for path in sorted(directory.glob("deploy_deco*.yaml")):
            with self.subTest(path=path.name):
                config = load_config(path)
                payload = make_server_config(config)
                self.assertEqual(payload["data_type"], config["observation"]["data_type"])
                self.assertEqual(payload["control_frequency"], config["control"]["control_frequency"])
                self.assertEqual(payload["action_horizon"], config["control"]["action_horizon"])
                self.assertEqual(payload["steps_per_inference"], config["control"]["steps_per_inference"])
                self.assertNotIn("controller_frequency", config["control"])
                self.assertNotIn("controller_frequency", payload)
                self.assertNotIn("camera_paths", payload)
                self.assertNotIn("/dev/video", str(payload))
                self.assertNotIn("dispatch_lead_time_s", payload)

    def test_client_inference_frequency_is_used(self):
        config = load_config(ROOT / "deploy/deco/configs/deploy_deco.yaml")
        config["control"].update(control_frequency=25.0, action_horizon=20, steps_per_inference=5)
        validate_config(config)
        payload = make_server_config(config)
        self.assertEqual(payload["control_frequency"], 25.0)
        self.assertEqual(payload["action_horizon"], 20)
        self.assertEqual(payload["steps_per_inference"], 5)

    def test_controller_frequency_belongs_to_server(self):
        config = copy.deepcopy(load_config(ROOT / "deploy/deco/configs/deploy_deco.yaml"))
        config["control"]["controller_frequency"] = 80.0
        with self.assertRaisesRegex(ValueError, "robot server"):
            validate_config(config)


if __name__ == "__main__":
    unittest.main()
