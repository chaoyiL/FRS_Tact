"""冻结部署解码器在 CPU 上保持原动作和求解器契约。"""

from itertools import product
from functools import partial
import unittest
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from deploy.pi05.frs_inference.decoder import infer_single_actions, make_frozen_decoder
from deploy.pi05.frs_inference.integration import fireflow_integrate_velocity
from deploy.pi05.frs_inference.shared import infer_shared_actions
from deploy.pi05.frs_spec import SharedFRSSpec
from utils.tacfrs import TRSpec
from utils.tr_decoder import DecoderConfig, TactileConditionedFlowDecoder


class _ToyDecoder(nnx.Module):
    def __init__(self):
        self.gain = nnx.Param(jnp.asarray(0.37, dtype=jnp.float32))

    def encode_condition(self, tactile, state, state_keep_mask=None, *, plan=None):
        value = jnp.mean(state, axis=-1)
        if tactile is not None:
            value = value + jnp.mean(tactile, axis=(1, 2, 3))
        if plan is not None:
            value = value + jnp.mean(plan, axis=(1, 2))
        return value[:, None, None]

    def velocity_from_condition(self, x, t, condition):
        return self.gain.value * x + condition + 0.1 * t[:, None, None]

    def predict_direct_residual(self, endpoint, tactile, state, keep):
        return self.gain.value * endpoint + self.encode_condition(tactile, state, keep)


@partial(nnx.jit, static_argnames=("num_steps", "solver"))
def _old_decode(model, base, tactile, *, state, plan, num_steps, solver):
    """原部署流积分：Euler 使用 fori_loop，FireFlow 使用公共积分器。"""
    condition = model.encode_condition(tactile, state, None, plan=plan)
    if solver == "fireflow":
        return fireflow_integrate_velocity(
            lambda x, t: model.velocity_from_condition(x, t, condition), base, num_steps=num_steps,
        )
    dt = jnp.asarray(1.0 / num_steps, dtype=jnp.float32)

    def body(step, x):
        t = jnp.full((x.shape[0],), step * dt, dtype=jnp.float32)
        return x + dt * model.velocity_from_condition(x, t, condition)

    return jax.lax.fori_loop(0, num_steps, body, jnp.asarray(base, dtype=jnp.float32))


def _old_single(model, spec, base, tactile, endpoint, state, *, solver):
    indices = jnp.asarray(spec.indices, dtype=jnp.int32)
    endpoint = jnp.asarray(endpoint, dtype=jnp.float32)
    compact_endpoint = jnp.take(endpoint, indices, axis=-1)
    tactile = tactile if spec.uses_tactile else None
    if spec.uses_flow:
        compact_base = jnp.take(jnp.asarray(base, dtype=jnp.float32), indices, axis=-1)
        executed = _old_decode(
            model, compact_base, tactile, state=state,
            plan=compact_endpoint if spec.uses_plan_condition else None,
            num_steps=3, solver=solver,
        )
    else:
        executed = model.predict_direct_residual(compact_endpoint, tactile, state, None)
    if spec.predicts_delta:
        executed = compact_endpoint + executed
    return endpoint.at[..., indices].set(executed)


class FrozenDecoderTest(unittest.TestCase):
    def test_single_task_variants_match_previous_flow_and_writeback(self):
        variants = ("full", "action_init", "direct_residual", "state_only", "random_action_cond")
        layouts = ((1, 9), (1, 10), (2, 9), (2, 10))
        for version, (variant_index, variant), (solver_index, solver) in product(
            ("TR-07-gate", "TR-07-residual"), enumerate(variants), enumerate(("euler", "fireflow")),
        ):
            arms, dim = layouts[(2 * variant_index + solver_index) % len(layouts)]
            with self.subTest(version=version, variant=variant, solver=solver, arms=arms, dim=dim):
                spec = TRSpec(version, arms, dim, variant)
                model = _ToyDecoder()
                width = 10 if arms == 1 else 32
                endpoint = jnp.arange(3 * width, dtype=jnp.float32).reshape(1, 3, width) / 100
                base = -0.3 - endpoint * 0.4
                tactile = jnp.arange(2 * arms * 2 * 4, dtype=jnp.float32).reshape(1, 2, arms * 2, 4) / 50
                state = jnp.arange(spec.state_dim, dtype=jnp.float32)[None, :] / 10
                expected = _old_single(model, spec, base, tactile, endpoint, state, solver=solver)
                decoder = make_frozen_decoder(model, spec, num_steps=3, solver=solver)
                actual = decoder(base, tactile, frozen_endpoint=endpoint, state=state)
                np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)
                untouched = [i for i in range(width) if i not in spec.indices]
                np.testing.assert_array_equal(actual[..., untouched], endpoint[..., untouched])

    def test_real_model_matches_previous_euler_and_fireflow(self):
        spec = TRSpec("TR-07-residual", 1, 9)
        model = TactileConditionedFlowDecoder(DecoderConfig(
            action_dim=9, action_horizon=3, tactile_window=2, gru_hidden_dim=4,
            resnet_embedding_dim=4, model_dim=8, depth=1, num_heads=2, mlp_ratio=2,
            num_tactile_tokens=2, state_conditioning=True, state_dim=7,
        ), rngs=nnx.Rngs(7))
        endpoint = jnp.arange(30, dtype=jnp.float32).reshape(1, 3, 10) / 100
        base = endpoint * -0.7
        tactile = jnp.arange(16, dtype=jnp.float32).reshape(1, 2, 2, 4) / 10
        state = jnp.arange(7, dtype=jnp.float32)[None, :]
        for solver in ("euler", "fireflow"):
            with self.subTest(solver=solver):
                expected = _old_single(model, spec, base, tactile, endpoint, state, solver=solver)
                decoder = make_frozen_decoder(model, spec, num_steps=3, solver=solver)
                actual = decoder(base, tactile, frozen_endpoint=endpoint, state=state)
                np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)

    def test_shared_matches_existing_adapter(self):
        model = TactileConditionedFlowDecoder(DecoderConfig(
            action_dim=20, action_horizon=3, tactile_window=2, gru_hidden_dim=4,
            resnet_embedding_dim=4, model_dim=8, depth=1, num_heads=2, mlp_ratio=2,
            num_tactile_tokens=4, tactile_token_identity=True,
        ), rngs=nnx.Rngs(9))
        for arms, width, wrists, solver in (
            (1, 10, ("right",), "euler"),
            (2, 32, ("left",), "fireflow"),
            (2, 20, ("left", "right"), "fireflow"),
        ):
            with self.subTest(arms=arms, width=width, wrists=wrists, solver=solver):
                spec = SharedFRSSpec("shared-v1", arms, 9)
                endpoint = jnp.arange(3 * width, dtype=jnp.float32).reshape(1, 3, width) / 100
                base = endpoint * -0.4
                tactile = jnp.ones((1, 2, 2 * arms, 4), dtype=jnp.float32)
                expected = infer_shared_actions(
                    model, base, tactile, active_wrists=wrists, predicted_action=endpoint,
                    num_steps=2, solver=solver,
                )
                decoder = make_frozen_decoder(model, spec, num_steps=2, solver=solver, active_wrists=wrists)
                actual = decoder(base, tactile, frozen_endpoint=endpoint, state=None)
                np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)

    def test_model_snapshot_is_reused_without_graph_splitting(self):
        spec = TRSpec("TR-07-residual", 1, 9)
        model = _ToyDecoder()
        base = jnp.ones((1, 3, 10))
        tactile = jnp.ones((1, 2, 2, 4))
        state = jnp.ones((1, 7))
        expected = _old_single(model, spec, base, tactile, base, state, solver="fireflow")
        decoder = make_frozen_decoder(model, spec, num_steps=3, solver="fireflow")
        model.gain.value = jnp.asarray(-9.0)
        with mock.patch("deploy.pi05.frs_inference.decoder.nnx.split", side_effect=AssertionError("graph split")):
            first = decoder(base, tactile, frozen_endpoint=base, state=state)
            second = decoder(base * 2, tactile, frozen_endpoint=base, state=state)
        np.testing.assert_allclose(first, expected, rtol=1e-6, atol=1e-6)
        self.assertFalse(np.array_equal(first, second))

    def test_invalid_shapes_and_solver_fail(self):
        spec = TRSpec("TR-07-gate", 1, 9)
        model = _ToyDecoder()
        base = jnp.ones((1, 3, 10))
        tactile = jnp.ones((1, 2, 2, 4))
        state = jnp.ones((1, 7))
        decoder = make_frozen_decoder(model, spec, num_steps=3, solver="euler")
        with self.assertRaisesRegex(ValueError, "endpoint cannot supply"):
            decoder(base, tactile, frozen_endpoint=base[..., :8], state=state)
        with self.assertRaisesRegex(ValueError, "base cannot supply"):
            decoder(base[..., :8], tactile, frozen_endpoint=base, state=state)
        with mock.patch("deploy.pi05.frs_inference.decoder._decode_actions_unjitted", return_value=jnp.zeros((1, 2, 9))):
            with self.assertRaisesRegex(ValueError, "compact output must have shape"):
                infer_single_actions(model, spec, base, tactile, frozen_endpoint=base, state=state,
                                     num_steps=3, solver="euler")
        for steps, solver, message in ((0, "euler", "num_steps must be positive"), (3, "unknown", "solver must")):
            with self.subTest(steps=steps, solver=solver):
                decoder = make_frozen_decoder(model, spec, num_steps=steps, solver=solver)
                with self.assertRaisesRegex(ValueError, message):
                    decoder(base, tactile, frozen_endpoint=base, state=state)


if __name__ == "__main__":
    unittest.main()
