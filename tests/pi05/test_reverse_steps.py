"""离线验证缓存与部署的反演步数。"""

import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from deploy.pi05.frs_runtime import FRSRuntime, parse_frs_config
from utils.reversal import REVERSE_STEPS
from utils.tacfrs import TRSpec


class ReverseStepsTest(unittest.TestCase):
    def test_cache_provenance_does_not_override_deployment_steps(self):
        runtime = FRSRuntime.__new__(FRSRuntime)
        runtime.spec = TRSpec("TR-07-residual", 2, 10)
        runtime.policy = SimpleNamespace(
            config=SimpleNamespace(action_horizon=50, action_dim=20, state_dim=20,
                                   asset_id="pick_0102", use_quantile_norm=True),
            predict_and_reverse_action_chunk=Mock(),
        )
        runtime.embedding_dim = 512
        runtime.model = SimpleNamespace(config=SimpleNamespace(
            action_horizon=50, resnet_embedding_dim=512, state_conditioning=True, state_dim=20,
            tactile_window=10, num_tactile_tokens=4,
        ))
        runtime.metadata = {"extra_metadata": {
            "action_dim": 20, "history_stride": 3, "tactile_window_divisor": 5,
            "cache_configuration": {
                "base_model": "pi0.5", "model_sample_steps": 10, "reverse_steps": REVERSE_STEPS + 1,
                "reverse_solver": "slerpflow", "norm_stats_asset_id": "pick_0102",
                "use_quantile_norm": True,
            },
        }}
        raw = {
            "checkpoint": ".", "tactile_encoder_checkpoint": ".", "tactile_keys": runtime.spec.tactile_keys,
            "history_stride": 3, "tactile_window_divisor": 5, "reverse_solver": "slerpflow",
            "decode_solver": "fireflow", "decode_steps": 10,
        }
        for key in ("reverse_steps", "cache_reverse_steps"):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "reverse_steps"):
                parse_frs_config({**raw, key: REVERSE_STEPS + 1}, config_path=Path(__file__))

        runtime.config = parse_frs_config(raw, config_path=Path(__file__))
        runtime._validate_contract(source_sample_steps=10)
        plan = np.zeros((1, 50, 20), dtype=np.float32)
        runtime.policy.predict_and_reverse_action_chunk.return_value = (plan, plan.copy())
        runtime._prepare_action_chunk({}, "pick", seed=7, num_steps=10, noise_key="warmup")
        runtime.policy.predict_and_reverse_action_chunk.assert_called_once_with(
            {}, "pick", seed=7, num_steps=10, reverse_steps=REVERSE_STEPS, reverse_solver="slerpflow"
        )
