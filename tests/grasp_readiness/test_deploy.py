"""验证特征分类入口的离线模式、会话边界和启动环境。"""

from contextlib import redirect_stdout
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch

import cv2
import numpy as np
import torch
import yaml

from utils.reversal import REVERSE_STEPS
from grasp_readiness.model import FEATURE_DIM, FORMAT, ReadinessHead
from tests.grasp_readiness.test_rollout import policy_for


class DeploymentTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.checkpoint = self.folder / "ready.pt"
        torch.save({"format": FORMAT, "threshold": .87,
                    "models": {side: ReadinessHead().state_dict() for side in ("left", "right")}},
                   self.checkpoint)

    def config_for_check(self, mode):
        from grasp_readiness.deploy import DEFAULT_CONFIG

        (self.folder / "params").mkdir(exist_ok=True)
        (self.folder / "assets/pick_0102").mkdir(parents=True, exist_ok=True)
        (self.folder / "assets/pick_0102/norm_stats.json").write_text("{}")
        (self.folder / "T1/residual/full/best").mkdir(parents=True, exist_ok=True)
        data = yaml.safe_load(DEFAULT_CONFIG.read_text())
        base = data["deploy"]
        base["tasks"]["T1"]["checkpoint"] = "."
        base["tasks"]["T1"]["residual_10d_root"] = "T1/residual"
        base["tasks"]["tr07_root"] = "."
        base["frs"]["tactile_encoder_checkpoint"] = "."
        config = self.folder / f"{mode}.yaml"
        config.write_text(yaml.safe_dump(data))
        return config

    def test_check_loads_head_and_assets_without_policy_or_connection(self):
        from grasp_readiness import deploy

        for mode in ("pi05", "frs"):
            with self.subTest(mode=mode), patch.object(deploy, "RobotBridgeClient") as bridge, \
                    patch.object(deploy, "_load_policy") as load_policy:
                config = self.config_for_check(mode)
                output = io.StringIO()
                with redirect_stdout(output):
                    deploy.main(["--mode", mode, "--classifier", str(self.checkpoint),
                                 "--config", str(config), "--check"])
                self.assertIn("threshold=0.87", output.getvalue())
                self.assertIn("离线检查通过", output.getvalue())
                bridge.assert_not_called()
                load_policy.assert_not_called()

    def test_default_classifier_path(self):
        from grasp_readiness import deploy

        config = self.config_for_check("pi05")
        with patch.object(deploy, "Classifier") as classifier:
            classifier.return_value.threshold = .8
            classifier.return_value.return_value = .9
            deploy.main(["--mode", "pi05", "--config", str(config), "--check"])
            classifier.assert_called_once_with(deploy.DEFAULT_CLASSIFIER)
            self.assertEqual(deploy.DEFAULT_CLASSIFIER, Path(deploy.__file__).resolve().parent / "outputs/best.pt")
            self.assertEqual(classifier.return_value.call_count, 2)
            self.assertEqual(classifier.return_value.call_args.args[1].shape, (FEATURE_DIM,))

    def test_replay_reads_both_rgb_images_and_each_state_without_frs_or_connection(self):
        from grasp_readiness import deploy

        for index in range(2):
            step = self.folder / f"step_{index + 1:06d}"
            step.mkdir()
            for camera in range(2):
                bgr = np.full((224, 224, 3), (10, 20, 200 + camera), np.uint8)
                cv2.imwrite(str(step / f"observation_images_camera{camera}.jpg"), bgr)
            np.save(step / "observation_state.npy", np.full(20, index + 3, dtype=np.float32))
        for mode in ("pi05", "frs"):
            policy, _ = policy_for(20)
            policy.extract_readiness_features.return_value = np.zeros((2, FEATURE_DIM), np.float32)
            policy.extract_readiness_features.side_effect = None
            with self.subTest(mode=mode), patch.object(deploy, "RobotBridgeClient") as bridge, \
                    patch.object(deploy, "_load_policy", return_value=policy) as load_policy, \
                    patch.object(deploy, "_load_policies") as load_frs, \
                    patch.object(deploy, "Classifier") as classifier:
                classifier.return_value.threshold = .8
                classifier.return_value.side_effect = [.9, .1, .95]
                deploy.main(["--mode", mode, "--classifier", str(self.checkpoint),
                             "--replay", str(self.folder), "--consecutive", "1"])
                bridge.assert_not_called()
                load_frs.assert_not_called()
                load_policy.assert_called_once()
                self.assertEqual(policy.extract_readiness_features.call_count, 2)
                self.assertEqual(classifier.return_value.call_count, 3)
                for i, extraction in enumerate(policy.extract_readiness_features.call_args_list):
                    obs, task = extraction.args
                    self.assertIn("blue tube", task)
                    np.testing.assert_array_equal(obs["observation.state"], np.full(20, i + 3))
                    for camera in range(2):
                        image = obs[f"observation.images.camera{camera}"]
                        self.assertGreater(image[0, 0, 0], 190)
                        self.assertLess(image[0, 0, 2], 20)

    def test_replay_requires_saved_state(self):
        from grasp_readiness import deploy
        from grasp_readiness.rollout import ReadinessGate

        (self.folder / "step_000001").mkdir()
        policy, _ = policy_for(20)
        gate = ReadinessGate(sides=("left", "right"), score=lambda *_: .9, threshold=.8, consecutive=1)
        with self.assertRaisesRegex(FileNotFoundError, "observation_state.npy"):
            deploy.replay(self.folder, gate, policy, "pick")
        policy.extract_readiness_features.assert_not_called()

    def test_warmup_uses_live_inference_route_without_counting_and_cleans_up(self):
        from grasp_readiness import deploy

        for mode in ("pi05", "frs"):
            with self.subTest(mode=mode), patch.object(deploy, "RobotBridgeClient") as connect, \
                    patch.object(deploy, "run_rollout", side_effect=RuntimeError("test stop")) as rollout, \
                    patch("builtins.input"):
                config = deploy.load_readiness_config(deploy.DEFAULT_CONFIG, mode)
                config["connection"].update(require_token=False)
                config["logging"] = {}
                gate = Mock()
                policy, _ = policy_for(20)
                frs = Mock(tactile_keys=()) if mode == "frs" else None
                raw = {"observation.state": np.zeros(20, np.float32)}
                raw.update({key: np.zeros((224, 224, 3), np.uint8) for key in policy.robot_image_keys})
                bridge = connect.return_value
                bridge.receive_observation.return_value = (5, raw)
                with self.assertRaisesRegex(RuntimeError, "test stop"):
                    deploy.run_session(config, mode, policy=policy, frs=frs, gate=gate, max_iterations=1,
                                       capture_dir=self.folder)
                capture = rollout.call_args.kwargs["capture"]
                self.assertEqual(capture.folder.parent, self.folder)
                self.assertEqual(capture.mode, mode)
                gate.observe.assert_not_called()
                gate.warmup.assert_called_once()
                self.assertEqual(gate.warmup.call_args.args[0].shape, (2, FEATURE_DIM))
                if frs:
                    self.assertEqual([c[0] for c in frs.method_calls], [
                        "reset_episode", "begin_chunk", "steer_action", "end_chunk", "reset_episode",
                    ])
                    bridge.send_frs_steer_action.assert_not_called()
                    policy.extract_readiness_features.assert_called_once()
                    policy.predict_action_chunk_with_readiness.assert_not_called()
                else:
                    policy.predict_action_chunk_with_readiness.assert_called_once()
                    policy.predict_action_chunk.assert_not_called()
                    policy.extract_readiness_features.assert_not_called()
                payload = bridge.send_config.call_args.args[0]
                self.assertNotIn("classifier", payload)
                self.assertNotIn("keep_gripper_open", payload)
                start = call("start", obs_seq=5) if frs else call("start")
                self.assertEqual(bridge.send_state.call_args_list, [start, call("stop")])
                bridge.close.assert_called_once()

    def test_non_t1_config_fails_before_classifier_or_connection(self):
        from grasp_readiness import deploy

        config = self.config_for_check("pi05")
        data = yaml.safe_load(config.read_text())
        data["deploy"]["task"] = 1
        config.write_text(yaml.safe_dump(data))
        with patch.object(deploy, "RobotBridgeClient") as bridge, patch.object(deploy, "Classifier") as classifier:
            with self.assertRaisesRegex(ValueError, "T1"):
                deploy.main(["--mode", "pi05", "--config", str(config), "--check"])
            classifier.assert_not_called()
            bridge.assert_not_called()

    def test_shared_t1_config_preserves_mode_specific_readiness_behavior(self):
        from grasp_readiness import deploy

        path = self.config_for_check("shared")
        data = yaml.safe_load(path.read_text())
        base = data["deploy"]
        base["tasks"]["T1"].update(checkpoint="custom_model", asset_id="custom_asset", language_prompt="T1 prompt")
        base["connection"]["address"] = "192.0.2.1"
        base["control"].update(control_frequency=12, tr_frequency=24, steps_per_inference=7, keep_gripper_open=True)
        path.write_text(yaml.safe_dump(data))

        for mode in ("pi05", "frs"):
            with self.subTest(mode=mode):
                config = deploy.load_readiness_config(path, mode)
                self.assertEqual(config["checkpoint"], "custom_model")
                self.assertEqual(config["norm_stats"]["dir"], "custom_model/assets")
                self.assertEqual(config["norm_stats"]["asset_id"], "custom_asset")
                self.assertEqual(config["observation"]["language_prompt"], "T1 prompt")
                self.assertEqual(config["connection"]["address"], "192.0.2.1")
                self.assertEqual(config["control"]["control_frequency"], 24)
                self.assertEqual(config["control"]["steps_per_inference"], 1 if mode == "pi05" else 7)
                self.assertNotIn("keep_gripper_open", config["control"])
                self.assertEqual(config["logging"]["output_dir"], f"grasp_readiness/outputs/{mode}")
                if mode == "frs":
                    self.assertEqual(config["frs"]["checkpoint"], "T1/residual/full/best")
                    self.assertEqual(config["frs"]["reverse_steps"], REVERSE_STEPS)
        with self.assertRaisesRegex(ValueError, "unsupported readiness mode"):
            deploy.load_readiness_config(path, "gate")

    def test_single_arm_t1_config_fails_before_classifier_or_connection(self):
        from grasp_readiness import deploy

        path = self.config_for_check("single_arm")
        data = yaml.safe_load(path.read_text())
        data["deploy"]["tasks"]["T1"]["num_arms"] = 1
        path.write_text(yaml.safe_dump(data))
        with patch.object(deploy, "RobotBridgeClient") as bridge, patch.object(deploy, "Classifier") as classifier:
            with self.assertRaisesRegex(ValueError, "T1"):
                deploy.main(["--mode", "pi05", "--config", str(path), "--check"])
            classifier.assert_not_called()
            bridge.assert_not_called()

    def test_extract_uses_shared_t1_config(self):
        from grasp_readiness import deploy, extract

        observations = self.folder / "observations.npz"
        output = self.folder / "features.npz"
        np.savez(observations, images=np.zeros((1, 2, 1, 1, 3)), states=np.zeros((1, 20)),
                 sources=["demo"], episodes=[1], frames=[2], labels=[[0, 1]])
        path = self.config_for_check("extract")
        data = yaml.safe_load(path.read_text())
        data["deploy"]["tasks"]["T1"]["language_prompt"] = "custom T1 prompt"
        path.write_text(yaml.safe_dump(data))
        policy_module = ModuleType("deploy.pi05.policy")
        policy_module.Pi05RemotePolicy = Mock(return_value=SimpleNamespace(checkpoint="test-model"))

        for extra, expected_path, expected_prompt in (
            ([], deploy.DEFAULT_CONFIG, "blue tube"),
            (["--config", str(path)], path, "custom T1 prompt"),
        ):
            with self.subTest(config=expected_path), patch.dict(sys.modules, {"deploy.pi05.policy": policy_module}), \
                    patch("sys.argv", ["extract", str(observations), str(output), *extra]), \
                    patch("deploy.pi05.deployment.make_policy_config", return_value="policy-config") as make_config, \
                    patch.object(extract, "extract", return_value=np.ones((1, 2, FEATURE_DIM))) as run_extract:
                extract.main()
                config, config_path = make_config.call_args.args
                self.assertEqual(config_path, expected_path)
                self.assertEqual(make_config.call_args.kwargs, {"relative_to_config": True})
                self.assertIn(expected_prompt, config["observation"]["language_prompt"])
                self.assertEqual(config["control"]["steps_per_inference"], 1)
                self.assertEqual(run_extract.call_args.args[1], config["observation"]["language_prompt"])
                with np.load(output) as saved:
                    self.assertEqual(str(saved["checkpoint"]), "test-model")
                    self.assertEqual(saved["labels"].tolist(), [[0, 1]])

    def test_launcher_defaults_and_explicit_environment(self):
        from grasp_readiness import deploy

        stub = self.folder / "python-stub"
        stub.write_text('#!/bin/sh\nprintf "%s\\n" "$XLA_PYTHON_CLIENT_PREALLOCATE" '
                        '"$XLA_PYTHON_CLIENT_MEM_FRACTION" "${OPENPI_DATA_HOME:-}"\n')
        stub.chmod(0o755)
        launcher = Path(deploy.__file__).with_name("deploy.sh")
        environment = os.environ.copy()
        for name in ("XLA_PYTHON_CLIENT_PREALLOCATE", "XLA_PYTHON_CLIENT_MEM_FRACTION", "OPENPI_DATA_HOME"):
            environment.pop(name, None)
        environment["PI05_PYTHON"] = str(stub)
        result = subprocess.run(["bash", str(launcher), "--help"], env=environment, text=True,
                                capture_output=True, check=True)
        cache = Path(deploy.__file__).resolve().parent.parent / ".cache/openpi-cache"
        self.assertEqual(result.stdout.splitlines(), ["false", "0.90", str(cache) if cache.is_dir() else ""])
        environment.update(XLA_PYTHON_CLIENT_PREALLOCATE="true", XLA_PYTHON_CLIENT_MEM_FRACTION="0.5",
                           OPENPI_DATA_HOME="/tmp/explicit-openpi-cache")
        result = subprocess.run(["bash", str(launcher), "--help"], env=environment, text=True,
                                capture_output=True, check=True)
        self.assertEqual(result.stdout.splitlines(), ["true", "0.5", "/tmp/explicit-openpi-cache"])


if __name__ == "__main__":
    unittest.main()
