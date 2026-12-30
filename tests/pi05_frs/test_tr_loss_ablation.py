"""TR-07 残差版损失消融的数值、监督范围和梯度。"""

import unittest
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np

from train.pi05_frs.utils.tr_loss import loss_components
from utils.tacfrs import TRSpec


def _channels(values):
    """把手算用例扩展到规格允许的九个动作通道。"""
    return jnp.repeat(jnp.asarray(values, dtype=jnp.float32)[..., None], 9, axis=-1)


class LossAblationTest(unittest.TestCase):
    def setUp(self):
        self.spec = TRSpec("TR-07-residual", 1, 9, "full")
        self.batch = {
            "vla": _channels([[0, 0]]),
            "gt": _channels([[0, 0]]),
            "flow_base": _channels([[0, 0]]),
            "k": jnp.array([1]),
            "tactile": jnp.array([[10.0]]),
            "state": jnp.array([[11.0]]),
            "live_tactile": jnp.array([[20.0]]),
            "live_state": jnp.array([[21.0]]),
        }
        self.u = jnp.array([0.3])
        self.keep = jnp.array([True])
        self.weights = {"sampled_step_weight": 0.5, "aux_decode_weight": 4.0}
        self.outputs = (
            _channels([[0, 0]]), _channels([[2, 1]]),
            _channels([[1, 1]]), _channels([[3, 0]]),
        )

    def evaluate(self, outputs, training, *, forbid_decode=False):
        calls = []

        def velocity(x, u, tactile, *, state, state_keep_mask):
            calls.append((x, u, tactile, state, state_keep_mask))
            if tactile is self.batch["tactile"]:
                return outputs[0]
            self.assertIs(tactile, self.batch["live_tactile"])
            return outputs[1]

        def decode(model, base, tactile, *, state, **kwargs):
            if forbid_decode:
                self.fail("端点权重为零时不应执行积分")
            self.assertIs(base, self.batch["flow_base"])
            if tactile is self.batch["tactile"]:
                self.assertIs(state, self.batch["state"])
                return outputs[2]
            self.assertIs(tactile, self.batch["live_tactile"])
            self.assertIs(state, self.batch["live_state"])
            return outputs[3]

        with mock.patch("train.pi05_frs.utils.tr_loss.flow.decode_actions", side_effect=decode) as decoder:
            terms = loss_components(
                velocity, self.batch, spec=self.spec, training=training, u=self.u, keep=self.keep,
            )
        return terms, calls, decoder.call_count

    def test_hand_calculation_and_default_row_mode(self):
        full, calls, count = self.evaluate(self.outputs, self.weights)
        row, _, _ = self.evaluate(self.outputs, {**self.weights, "live_supervision": "row"})
        all_rows, _, _ = self.evaluate(self.outputs, {**self.weights, "live_supervision": "all"})
        no_endpoint, _, count_zero = self.evaluate(
            self.outputs, {**self.weights, "aux_decode_weight": 0.0}, forbid_decode=True,
        )

        self.assertEqual(count, 2)
        self.assertEqual(count_zero, 0)
        self.assertEqual(set(full), {"fm", "decode", "row_fm", "row_decode"})
        for key in full:
            np.testing.assert_allclose(full[key], row[key])
        for parts, expected in ((full, 2.50), (all_rows, 12.25), (no_endpoint, 0.50)):
            self.assertAlmostEqual(float(sum(parts.values())), expected, places=6)
        self.assertEqual(float(no_endpoint["decode"]), 0.0)
        self.assertEqual(float(no_endpoint["row_decode"]), 0.0)
        self.assertIs(calls[0][2], self.batch["tactile"])
        self.assertIs(calls[0][3], self.batch["state"])
        self.assertIs(calls[1][2], self.batch["live_tactile"])
        self.assertIs(calls[1][3], self.batch["live_state"])
        for _, u, _, _, keep in calls:
            self.assertIs(u, self.u)
            self.assertIs(keep, self.keep)

    def test_only_all_rows_responds_to_unselected_live_output(self):
        changed = list(self.outputs)
        changed[1] = changed[1].at[0, 0, :].add(5)
        changed[3] = changed[3].at[0, 0, :].add(7)
        for extra in ({}, {"aux_decode_weight": 0.0}, {"live_supervision": "all"}):
            hp = {**self.weights, **extra}
            before, _, _ = self.evaluate(self.outputs, hp)
            after, _, _ = self.evaluate(changed, hp)
            for name in ("fm", "decode"):
                np.testing.assert_allclose(before[name], after[name])
            if extra.get("live_supervision") == "all":
                self.assertNotEqual(float(before["row_fm"]), float(after["row_fm"]))
                self.assertNotEqual(float(before["row_decode"]), float(after["row_decode"]))
            else:
                for name in ("row_fm", "row_decode"):
                    np.testing.assert_allclose(before[name], after[name])

    def test_all_rows_use_their_own_residual_targets(self):
        self.batch["vla"] = _channels([[1, 2, 3], [4, 5, 6]])
        residual = _channels([[0.4, -0.7, 1.2], [1.4, -1.7, 2.2]])
        self.batch["gt"] = self.batch["vla"] + residual
        self.batch["flow_base"] = _channels([[0.1, 0.3, -0.2], [-0.4, 0.7, 0.9]])
        self.batch["k"] = jnp.array([0, 2])
        self.u = jnp.array([0.2, 0.8])
        self.keep = jnp.array([True, False])
        velocity = residual - self.batch["flow_base"]
        terms, calls, _ = self.evaluate(
            (velocity, velocity, residual, residual),
            {**self.weights, "live_supervision": "all"},
        )
        for value in terms.values():
            self.assertAlmostEqual(float(value), 0.0, places=12)
        expected_x = (1 - self.u[:, None, None]) * self.batch["flow_base"] + self.u[:, None, None] * residual
        for x, _, _, _, _ in calls:
            np.testing.assert_allclose(x, expected_x, rtol=1e-6, atol=1e-6)

    def test_no_endpoint_preserves_fm_and_removes_endpoint_gradients(self):
        outputs = (
            _channels([[0.2, 0.4]]), _channels([[2, 1]]),
            _channels([[1, 1]]), _channels([[3, 2]]),
        )
        no_endpoint = {**self.weights, "aux_decode_weight": 0.0}
        full_terms, _, _ = self.evaluate(outputs, self.weights)
        l2_terms, _, _ = self.evaluate(outputs, no_endpoint, forbid_decode=True)
        for name in ("fm", "row_fm"):
            np.testing.assert_allclose(full_terms[name], l2_terms[name])

        def total(*params, hp, forbid_decode):
            terms, _, _ = self.evaluate(params, hp, forbid_decode=forbid_decode)
            return sum(terms.values())

        grad = jax.grad(total, argnums=(0, 1, 2, 3))
        full_grad = grad(*outputs, hp=self.weights, forbid_decode=False)
        l2_grad = grad(*outputs, hp=no_endpoint, forbid_decode=True)
        for index in (0, 1):
            np.testing.assert_allclose(full_grad[index], l2_grad[index])
        for index in (2, 3):
            self.assertGreater(float(jnp.linalg.norm(full_grad[index])), 0.0)
            np.testing.assert_array_equal(l2_grad[index], jnp.zeros_like(l2_grad[index]))


if __name__ == "__main__":
    unittest.main()
