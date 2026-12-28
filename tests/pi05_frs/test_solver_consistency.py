"""训练和部署必须使用同一计划条件及相同的流积分。"""

import unittest

import jax.numpy as jnp
import numpy as np
from flax import nnx

from deploy.pi05.frs_inference import decoder as deploy_decoder
from train.pi05_frs.utils import model as train_decoder
from utils.tr_decoder import DecoderConfig, TactileConditionedFlowDecoder


class SolverConsistencyTest(unittest.TestCase):
    def test_train_and_deploy_match_for_condition_modes(self):
        for mode, width, state_dim, streams in (
            ("tactile_state", 9, 7, 2),
            ("state_only", 18, 20, 4),
            ("tactile_state_plan", 18, 20, 4),
        ):
            with self.subTest(mode=mode):
                config = DecoderConfig(
                    action_dim=width, action_horizon=3, tactile_window=2,
                    gru_hidden_dim=4, resnet_embedding_dim=4, model_dim=8,
                    depth=1, num_heads=2, mlp_ratio=2,
                    num_tactile_tokens=streams, state_conditioning=True,
                    state_dim=state_dim, condition_mode=mode,
                )
                model = TactileConditionedFlowDecoder(config, rngs=nnx.Rngs(7))
                base = jnp.arange(3 * width, dtype=jnp.float32).reshape(1, 3, width) / 100
                tactile = None if mode == "state_only" else jnp.ones((1, 2, streams, 4))
                state = jnp.arange(state_dim, dtype=jnp.float32)[None, :]
                plan = base * 2 if mode == "tactile_state_plan" else None
                for solver in ("euler", "fireflow"):
                    with self.subTest(solver=solver):
                        opts = dict(num_steps=2, solver=solver, state=state, plan=plan)
                        train = train_decoder.decode_actions(model, base, tactile, **opts)
                        deploy = deploy_decoder.decode_actions(model, base, tactile, **opts)
                        np.testing.assert_allclose(train, deploy, atol=1e-6, rtol=1e-6)


if __name__ == "__main__":
    unittest.main()
