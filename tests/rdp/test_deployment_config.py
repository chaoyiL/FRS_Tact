"""RDP handshake keeps server hardware settings off the wire."""

import json
from pathlib import Path
import subprocess
import sys
import unittest


ROOT = Path(__file__).resolve().parents[2]
RDP_ROOT = ROOT / "deploy" / "RDP"


class RdpDeploymentConfigTest(unittest.TestCase):
    def test_profiles_and_protocols_send_inference_configuration(self):
        # Import in the same working directory as the RDP launcher.
        code = '''
import json
from pathlib import Path
from deploy_pick_tube_rdp import load_config, build_server_config
items = []
for path in sorted(Path("configs").glob("deploy_pick_tube_rdp*.yaml")):
    config = load_config(path)
    for baseline, deadline in [(False, False), (True, False), (True, True)]:
        items.append({"name": path.name, "control": config["control"],
                      "payload": build_server_config(config, baseline=baseline, deadline=deadline)})
print(json.dumps(items))
'''
        result = subprocess.run(
            [sys.executable, "-c", code], cwd=RDP_ROOT,
            check=True, capture_output=True, text=True,
        )
        items = json.loads(result.stdout)
        self.assertEqual(len(items), 6)
        for item in items:
            with self.subTest(name=item["name"], protocol=item["payload"]["execution_protocol"]):
                payload = item["payload"]
                self.assertEqual(payload["control_frequency"], item["control"]["control_frequency"])
                self.assertEqual(payload["action_horizon"], 1)
                self.assertEqual(payload["steps_per_inference"], 1)
                self.assertNotIn("controller_frequency", item["control"])
                self.assertNotIn("controller_frequency", payload)
                self.assertNotIn("camera_paths", payload)
                self.assertNotIn("/dev/video", str(payload))
                self.assertNotIn("dispatch_lead_time_s", payload)
        self.assertEqual(
            {item["payload"]["execution_protocol"] for item in items},
            {"rdp_step_v3", "rdp_observation_step_v1", "rdp_observation_deadline_v1"},
        )

    def test_controller_frequency_belongs_to_server(self):
        code = '''
from pathlib import Path
import tempfile
import yaml
from deploy_pick_tube_rdp import load_config
config = yaml.safe_load(Path("configs/deploy_pick_tube_rdp.yaml").read_text())
config["control"]["controller_frequency"] = 80.0
with tempfile.TemporaryDirectory() as directory:
    path = Path(directory) / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    try:
        load_config(path)
    except ValueError as exc:
        assert "robot server" in str(exc)
    else:
        raise AssertionError("obsolete hardware frequency was accepted")
'''
        subprocess.run([sys.executable, "-c", code], cwd=RDP_ROOT, check=True)


if __name__ == "__main__":
    unittest.main()
