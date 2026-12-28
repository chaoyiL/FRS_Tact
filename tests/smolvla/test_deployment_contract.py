from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from deploy.smolvla import jax_remote_client as jax_client
from deploy.smolvla.frs_protocol import FRSChunkEnd, FRSChunkStart, FRSSteerAck, FRSSteerRequest
from deploy.vlatouch import config as vlatouch

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("name", ["deploy_frs.yaml", "deploy_frs_right.yaml", "deploy_direct_decoder.yaml"])
def test_smolvla_jax_config_sends_only_inference_contract(name):
    config = jax_client.load_config(ROOT / "deploy/smolvla/configs" / name)
    observation = config["observation"]
    control = config["control"]
    steering = SimpleNamespace(config=SimpleNamespace(steering_protection_interval_s=None),
                               tactile_keys=tuple(config.get("frs", {}).get("tactile_keys", ["observation.images.tactile_left_0"])) )
    payload = jax_client._build_server_config(observation, control, frs_policy=steering)
    assert payload["control_frequency"] == control["control_frequency"]
    assert payload["task"] == observation["task"]
    assert payload["single_arm_mode"] is False
    assert "controller_frequency" not in payload
    assert "steering_protection_interval_s" not in payload
    assert not any("gripper" in key or "camera" in key for key in payload)
    if name == "deploy_frs_right.yaml":
        assert payload["state_action_profile"] == "single-right-arm-7x10"
        assert payload["frs_tactile_keys"] == [
            "observation.images.tactile_left_1", "observation.images.tactile_right_1"
        ]
        assert "rename_map" not in config


@pytest.mark.parametrize("name,profile", [("deploy_insert.yaml", "single-right-arm-7x10"),
                                           ("deploy_two_tubes.yaml", "dual-arm-20x20")])
def test_vlatouch_payload_uses_client_inference_cadence_without_hardware(name, profile):
    config = vlatouch.load_config(ROOT / "deploy/vlatouch/configs" / name)
    contract = {
        "format": "frs-vla-touch-v1", "state_action_profile": profile,
        "state_dim": vlatouch.PROFILES[profile][0], "action_dim": vlatouch.PROFILES[profile][1],
        "action_semantics": vlatouch.SEMANTICS, "base_policy": {"type": "rdt"},
        "horizon": 32, "observation_stride": 8, "fps": 30,
    }
    vlatouch.validate_config(config, contract)
    payload = vlatouch.make_server_config(config, contract)
    assert (payload["control_frequency"], payload["action_horizon"], payload["steps_per_inference"]) == (30, 32, 8)
    assert "controller_frequency" not in payload
    if profile == "single-right-arm-7x10":
        assert payload["state_action_profile"] == profile and payload["controlled_arm"] == "right"


def test_single_right_frs_projects_observations_and_expands_actions():
    image = lambda value: np.full((2, 2, 3), value, dtype=np.uint8)
    state = np.arange(20, dtype=np.float32)
    observation = {
        "observation.state": state,
        "observation.images.camera0": image(10),
        "observation.images.camera1": image(20),
        "observation.images.tactile_left_1": image(30),
        "observation.images.tactile_right_1": image(40),
    }
    messages = iter([
        FRSChunkStart(1, 2, observation, 10.0, 0.1, 1, "block", None, None),
        FRSSteerRequest(2, 3, 0, None, False, observation),
        FRSSteerAck(2, 3, 0, "scheduled", 10.1),
        FRSChunkEnd(2, "exhausted", 1, 0),
    ])
    seen = []
    class Bridge:
        def receive_frs_message(self, timeout): return next(messages)
        def send_frs_chunk_ready(self, *args): pass
        def send_frs_steer_action(self, *args, **kwargs): seen.append(args[3])
    class Steering:
        tactile_keys = ("observation.images.tactile_left_1", "observation.images.tactile_right_1")
        policy = SimpleNamespace(config=SimpleNamespace(action_dim=10))
        def begin_chunk(self, chunk_id, frame, task, **kwargs):
            np.testing.assert_array_equal(frame["observation.state"], state[7:14])
            assert frame["observation.images.camera1"][0, 0, 0] == 20
            assert frame[self.tactile_keys[0]][0, 0, 0] == 30
            return SimpleNamespace(chunk_id=chunk_id)
        def steer_action(self, chunk_id, request_id, frame, action_index):
            np.testing.assert_array_equal(frame["observation.state"], state[7:14])
            return SimpleNamespace(chunk_id=chunk_id, request_id=request_id, action_index=action_index,
                                   selected_action=np.arange(10, dtype=np.float32))
        def end_chunk(self, chunk_id): pass
    saver = SimpleNamespace(submit=lambda *args: None)
    jax_client._run_per_action_protocol(
        Bridge(), Steering(), backend_label="FRS", trace_label="test",
        build_chunk_trace=lambda *args: None, build_steer_trace=lambda *args: None,
        task="task", state_dim=7, state_action_profile="single-right-arm-7x10",
        image_keys=("observation.images.camera1", *Steering.tactile_keys), empty_cameras=0,
        observation_timeout_s=1, action_ack_timeout_s=1, seed=0, jit=False,
        num_steps=None, max_chunks=1, observation_saver=saver,
    )
    assert seen[0].shape == (20,)
    np.testing.assert_array_equal(seen[0][10:], np.arange(10, dtype=np.float32))
    assert seen[0][9] == state[6]
    assert seen[0][3] == seen[0][7] == 1


def test_image_mapping_is_derived_from_model_profile():
    from deploy.smolvla.observation import image_rename_map
    assert image_rename_map("dual-arm-20x20") == {
        "observation.images.camera0": "observation.images.camera1",
        "observation.images.camera1": "observation.images.camera2",
    }
    assert image_rename_map("single-right-arm-7x10") == {}
    with pytest.raises(ValueError):
        image_rename_map("unknown")


def test_right_checkpoint_rejects_left_wrist_camera():
    profile = {"state_action_profile": "single-right-arm-7x10"}
    policy = SimpleNamespace(config=SimpleNamespace(state_dim=7, action_dim=10,
                                                   image_keys=("observation.images.camera1",)))
    assert jax_client._validate_state_action_profile(profile, policy) == profile["state_action_profile"]
    policy.config.image_keys = ("observation.images.camera0",)
    with pytest.raises(ValueError, match="right-wrist camera1"):
        jax_client._validate_state_action_profile(profile, policy)
