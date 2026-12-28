"""VLA-Touch defaults for the existing VB3 server; no hardware is initialized.

Load this module through ``scripts/start_server.sh`` so the VB3 source tree is
on Python's import path. Hardware, cameras, calibration and motion limits come
from that server's DECO tactile profile. Both shipped VLA-Touch tasks predict
32 actions and refresh their RDT image history after 8 executed actions.
"""

from dataclasses import replace


def make_server_config():
    # These server modules contain only dataclasses and validation helpers.
    from configs.deco_stage2_server_config import DecoStage2ServerConfig

    defaults = DecoStage2ServerConfig()
    return replace(
        defaults,
        # Preserve the user's physical left/right camera order for this deployment.
        camera=defaults.camera.with_device_paths(("/dev/video2", "/dev/video0")),
        expected_steps_per_inference=8,
        # Three 30-second planner attempts, backoff, and local model inference.
        action_timeout_s=180.0,
        policy_family="vla-touch",
        gripper_hysteresis_enabled=False,
        right_gripper_one_shot_hysteresis=False,
    )


SERVER_CONFIG = make_server_config()
