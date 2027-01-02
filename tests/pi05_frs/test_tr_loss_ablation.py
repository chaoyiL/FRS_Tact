"""TR-07 残差版损失消融的数值、监督范围和梯度。"""

import json
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from train.pi05_frs.pi05_cache.cache import MultiCachedPairs
from train.pi05_frs.training import (
    _compile_train_step, _make_validator, _train_epoch, _train_group, _train_resident_epoch, batches,
)
from train.pi05_frs.utils.data import CachedTactileEmbeddingBatches
from train.pi05_frs.utils.integration import fireflow_integrate_velocity
from train.pi05_frs.utils.model import decode_actions, make_optimizer
from train.pi05_frs.utils.resident import ResidentInputs
from train.pi05_frs.utils.tr_loss import loss_components, make_train_step
from utils.tacfrs import TRSpec
from utils.tr_decoder import DecoderConfig, TactileConditionedFlowDecoder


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
        self.weights = {"aux_decode_weight": 4.0}
        self.outputs = (
            _channels([[0, 0]]), _channels([[2, 1]]),
            _channels([[1, 1]]), _channels([[3, 0]]),
        )

    def evaluate(self, outputs, training, *, forbid_decode=False):
        calls = []

        def velocity(x, u, tactile, *, state, state_keep_mask):
            calls.append((x, u, tactile, state, state_keep_mask))
            if "tactile" in self.batch and tactile is self.batch["tactile"]:
                return outputs[0]
            self.assertIs(tactile, self.batch["live_tactile"])
            return outputs[1]

        def decode(model, base, tactile, *, state, **kwargs):
            if forbid_decode:
                self.fail("端点权重为零时不应执行积分")
            self.assertIs(base, self.batch["flow_base"])
            if "tactile" in self.batch and tactile is self.batch["tactile"]:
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

    def test_aligned_full_uses_only_live_condition_and_selected_row(self):
        self.batch.pop("tactile")
        self.batch.pop("state")
        full, calls, count = self.evaluate(self.outputs, self.weights)
        explicit, _, _ = self.evaluate(self.outputs, {**self.weights, "time_alignment": True})
        no_endpoint, _, count_zero = self.evaluate(
            self.outputs, {"aux_decode_weight": 0.0}, forbid_decode=True,
        )
        self.assertEqual(set(full), {"row_fm", "row_decode"})
        self.assertEqual(set(no_endpoint), {"row_fm", "row_decode"})
        self.assertEqual(count, 1)
        self.assertEqual(count_zero, 0)
        self.assertEqual(len(calls), 1)
        self.assertIs(calls[0][2], self.batch["live_tactile"])
        self.assertIs(calls[0][3], self.batch["live_state"])
        self.assertIs(calls[0][1], self.u)
        self.assertIs(calls[0][4], self.keep)
        for key in full:
            np.testing.assert_allclose(full[key], explicit[key])
        self.assertAlmostEqual(float(sum(full.values())), 1.0, places=6)
        self.assertAlmostEqual(float(sum(no_endpoint.values())), 1.0, places=6)
        self.assertEqual(float(no_endpoint["row_decode"]), 0.0)

        changed = list(self.outputs)
        changed[1] = changed[1].at[0, 0, :].add(5)
        changed[3] = changed[3].at[0, 0, :].add(7)
        after, _, _ = self.evaluate(changed, self.weights)
        for name in full:
            np.testing.assert_allclose(full[name], after[name])

    def test_unaligned_full_uses_only_start_condition_and_whole_chunk(self):
        for key in ("k", "live_tactile", "live_state"):
            self.batch.pop(key)
        hp = {**self.weights, "time_alignment": False}
        terms, calls, count = self.evaluate(self.outputs, hp)
        self.assertEqual(set(terms), {"fm", "decode"})
        self.assertEqual(len(calls), 1)
        self.assertEqual(count, 1)
        self.assertIs(calls[0][2], self.batch["tactile"])
        self.assertIs(calls[0][3], self.batch["state"])
        self.assertAlmostEqual(float(terms["fm"]), 0.0, places=6)
        self.assertAlmostEqual(float(terms["decode"]), 4.0, places=6)

        changed = list(self.outputs)
        changed[0] = changed[0].at[0, 0, :].add(5)
        changed[2] = changed[2].at[0, 0, :].add(7)
        after, _, _ = self.evaluate(changed, hp)
        self.assertNotEqual(float(terms["fm"]), float(after["fm"]))
        self.assertNotEqual(float(terms["decode"]), float(after["decode"]))

    def test_endpoint_default_is_one_for_residual_and_four_for_gate(self):
        outputs = (*self.outputs[:3], _channels([[3, 2]]))
        self.batch.pop("tactile")
        self.batch.pop("state")
        residual, _, _ = self.evaluate(outputs, {})
        weighted, _, _ = self.evaluate(outputs, self.weights)
        self.assertAlmostEqual(float(residual["row_decode"]), 4.0, places=6)
        self.assertAlmostEqual(float(weighted["row_decode"]), 16.0, places=6)

        self.spec = TRSpec("TR-07-gate", 1, 9, "full")
        self.batch["live_gate"] = jnp.array([[0.0]])
        gate, _, _ = self.evaluate(outputs, {})
        self.assertEqual(set(gate), {"row_fm", "row_decode"})
        self.assertAlmostEqual(float(gate["row_decode"]), 16.0, places=6)

    def test_unaligned_rows_use_their_own_residual_targets(self):
        self.batch["vla"] = _channels([[1, 2, 3], [4, 5, 6]])
        residual = _channels([[0.4, -0.7, 1.2], [1.4, -1.7, 2.2]])
        self.batch["gt"] = self.batch["vla"] + residual
        self.batch["flow_base"] = _channels([[0.1, 0.3, -0.2], [-0.4, 0.7, 0.9]])
        for key in ("k", "live_tactile", "live_state"):
            self.batch.pop(key)
        self.u = jnp.array([0.2, 0.8])
        self.keep = jnp.array([True, False])
        velocity = residual - self.batch["flow_base"]
        terms, calls, _ = self.evaluate(
            (velocity, velocity, residual, residual),
            {**self.weights, "time_alignment": False},
        )
        self.assertEqual(set(terms), {"fm", "decode"})
        for value in terms.values():
            self.assertAlmostEqual(float(value), 0.0, places=12)
        expected_x = (1 - self.u[:, None, None]) * self.batch["flow_base"] + self.u[:, None, None] * residual
        self.assertEqual(len(calls), 1)
        np.testing.assert_allclose(calls[0][0], expected_x, rtol=1e-6, atol=1e-6)

    def test_aligned_no_endpoint_removes_only_endpoint_gradients(self):
        outputs = (
            _channels([[0.2, 0.4]]), _channels([[2, 1]]),
            _channels([[1, 1]]), _channels([[3, 2]]),
        )
        self.batch.pop("tactile")
        self.batch.pop("state")
        no_endpoint = {"aux_decode_weight": 0.0}
        full_terms, _, _ = self.evaluate(outputs, self.weights)
        l2_terms, _, _ = self.evaluate(outputs, no_endpoint, forbid_decode=True)
        np.testing.assert_allclose(full_terms["row_fm"], l2_terms["row_fm"])

        def total(*params, hp, forbid_decode):
            terms, _, _ = self.evaluate(params, hp, forbid_decode=forbid_decode)
            return sum(terms.values())

        grad = jax.grad(total, argnums=(0, 1, 2, 3))
        full_grad = grad(*outputs, hp=self.weights, forbid_decode=False)
        l2_grad = grad(*outputs, hp=no_endpoint, forbid_decode=True)
        np.testing.assert_allclose(full_grad[1], l2_grad[1])
        for index in (0, 2):
            np.testing.assert_array_equal(full_grad[index], jnp.zeros_like(full_grad[index]))
            np.testing.assert_array_equal(l2_grad[index], jnp.zeros_like(l2_grad[index]))
        np.testing.assert_array_equal(l2_grad[3], jnp.zeros_like(l2_grad[3]))
        for index in (1, 3):
            np.testing.assert_array_equal(full_grad[index][:, 0], jnp.zeros_like(full_grad[index][:, 0]))
            self.assertGreater(float(jnp.linalg.norm(full_grad[index][:, 1])), 0.0)

    def test_unaligned_gradients_cover_all_rows_of_start_condition(self):
        outputs = (
            _channels([[0.2, 0.4]]), _channels([[2, 1]]),
            _channels([[1, 1]]), _channels([[3, 2]]),
        )
        for key in ("k", "live_tactile", "live_state"):
            self.batch.pop(key)

        def total(*params):
            terms, _, _ = self.evaluate(params, {**self.weights, "time_alignment": False})
            return sum(terms.values())

        gradients = jax.grad(total, argnums=(0, 1, 2, 3))(*outputs)
        for index in (0, 2):
            for row in (0, 1):
                self.assertGreater(float(jnp.linalg.norm(gradients[index][:, row])), 0.0)
        for index in (1, 3):
            np.testing.assert_array_equal(gradients[index], jnp.zeros_like(gradients[index]))


class TrainingStepTest(unittest.TestCase):
    def make_model(self):
        config = DecoderConfig(
            action_dim=9, action_horizon=3, tactile_window=2, gru_hidden_dim=4,
            resnet_embedding_dim=4, model_dim=8, depth=1, num_heads=2, mlp_ratio=2,
            num_tactile_tokens=2, state_conditioning=True, state_dim=7,
        )
        return TactileConditionedFlowDecoder(config, rngs=nnx.Rngs(1))

    def test_unrolled_fireflow_matches_values_gradients_and_evaluations(self):
        x = jnp.arange(18, dtype=jnp.float32).reshape(2, 1, 9) / 20

        def integrate(scale, unroll):
            return fireflow_integrate_velocity(
                lambda state, t: jnp.sin(scale * state + t[:, None, None]),
                x, num_steps=10, unroll=unroll, return_nfe=True,
            )

        expected, nfe = integrate(0.7, 1)
        actual, unrolled_nfe = integrate(0.7, 9)
        self.assertEqual(int(nfe), 11)
        self.assertEqual(int(unrolled_nfe), int(nfe))
        np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=1e-6)
        derivative = jax.grad(lambda scale, unroll: integrate(scale, unroll)[0].sum())
        np.testing.assert_allclose(derivative(0.7, 9), derivative(0.7, 1), atol=1e-5, rtol=1e-6)

    def test_validation_keeps_sample_order_and_weights_tail_by_size(self):
        class FixedResidual(nnx.Module):
            def predict_direct_residual(self, vla, tactile, state, keep):
                return jnp.broadcast_to(state[:, None, :1], vla.shape)

        spec = TRSpec("TR-07-residual", 1, 9, "direct_residual")
        rng = np.random.default_rng(12)
        batch = {
            "vla": rng.normal(size=(7, 3, 9)).astype(np.float32),
            "gt": rng.normal(size=(7, 3, 9)).astype(np.float32),
            "k": rng.integers(0, 3, size=7, dtype=np.int32),
            "live_state": rng.normal(size=(7, 7)).astype(np.float32),
            "live_tactile": np.zeros((7, 2, 2, 4), np.float32),
        }
        rows = np.arange(7), batch["k"]
        vla, target = batch["vla"][rows], batch["gt"][rows]
        got = vla + batch["live_state"][:, :1]
        expected = np.stack([np.square(got - target), np.square(vla - target), np.square(got - vla)])
        expected = expected.mean(axis=(1, 2), dtype=np.float64)
        chunks = [(i, {k: v[i:i + 3] for k, v in batch.items()}) for i in (0, 3, 6)]
        with mock.patch("train.pi05_frs.training.batches", return_value=chunks):
            validate = _make_validator(None, np.arange(7), spec, {})
            actual = validate(FixedResidual())
        np.testing.assert_array_equal(
            [actual["val_mse_gt"], actual["val_vla_mse_gt"], actual["val_mse_vla"]], expected
        )

    def test_compiled_state_matches_nnx_step_across_batches(self):
        spec = TRSpec("TR-07-residual", 1, 9)
        hp = {"aux_decode_steps": 2}

        def create():
            model = self.make_model()
            optimizer = make_optimizer(
                model, learning_rate=3e-4, weight_decay=1e-4,
                warmup_steps=1, total_steps=3,
            )
            return model, optimizer

        reference_model, reference_optimizer = create()
        model, optimizer = create()
        graphdef, state = nnx.split((model, optimizer))
        flat_state, state_tree = jax.tree.flatten(state)
        initial_params = nnx.state(reference_model, nnx.Param)
        update = make_train_step(spec, hp, 0.5)
        reference_step = nnx.jit(update)
        compiled_step = _compile_train_step(graphdef, state_tree, update)

        rng = np.random.default_rng(8)
        vla = rng.normal(size=(3, 3, 9)).astype(np.float32)
        batch = {
            "vla": vla,
            "gt": vla + rng.normal(scale=0.2, size=vla.shape).astype(np.float32),
            "flow_base": rng.normal(size=vla.shape).astype(np.float32),
            "k": np.array([0, 1, 2], dtype=np.int32),
            "tactile": rng.normal(size=(3, 2, 2, 4)).astype(np.float32),
            "live_tactile": rng.normal(size=(3, 2, 2, 4)).astype(np.float32),
            "state": rng.normal(size=(3, 7)).astype(np.float32),
            "live_state": rng.normal(size=(3, 7)).astype(np.float32),
        }

        def assert_tree_close(actual, expected):
            actual_leaves, actual_structure = jax.tree_util.tree_flatten(actual)
            expected_leaves, expected_structure = jax.tree_util.tree_flatten(expected)
            self.assertEqual(actual_structure, expected_structure)
            for actual_leaf, expected_leaf in zip(actual_leaves, expected_leaves, strict=True):
                if jax.dtypes.issubdtype(actual_leaf.dtype, jax.dtypes.prng_key):
                    actual_leaf = jax.random.key_data(actual_leaf)
                    expected_leaf = jax.random.key_data(expected_leaf)
                np.testing.assert_allclose(actual_leaf, expected_leaf, rtol=1e-5, atol=1e-6)

        for i, selection in enumerate((slice(0, 2), slice(0, 2), slice(2, 3))):
            current = {name: value[selection] for name, value in batch.items()}
            key = jax.random.fold_in(jax.random.key(9), i)
            expected = reference_step(reference_model, reference_optimizer, current, key)
            flat_state, actual = compiled_step(flat_state, current, key)
            self.assertEqual(set(actual), {"total", "row_fm", "row_decode"})
            assert_tree_close(actual, expected)
            assert_tree_close(state_tree.unflatten(flat_state), nnx.state((reference_model, reference_optimizer)))

        state = state_tree.unflatten(flat_state)
        model, optimizer = nnx.merge(graphdef, state)
        self.assertEqual(int(optimizer.step.value), 3)
        self.assertTrue(any(
            not np.array_equal(before, after)
            for before, after in zip(
                jax.tree_util.tree_leaves(initial_params),
                jax.tree_util.tree_leaves(nnx.state(model, nnx.Param)), strict=True,
            )
        ))
        assert_tree_close(nnx.state((model, optimizer)), nnx.state((reference_model, reference_optimizer)))

    def test_bf16_training_keeps_main_graph_and_states_fp32(self):
        model = self.make_model()
        optimizer = make_optimizer(model, learning_rate=3e-4, weight_decay=1e-4, total_steps=3)
        initial_params = nnx.state(model, nnx.Param)
        graphdef, state = nnx.split((model, optimizer))
        flat_state, state_tree = jax.tree.flatten(state)
        update = make_train_step(TRSpec("TR-07-residual", 1, 9), {"aux_decode_steps": 2}, 0.5)

        def transformer_layers(candidate):
            block = candidate.blocks[0]
            attention = (block.self_attention, block.cross_attention)
            return (block.fc1, block.fc2, *attention, *(
                projection for item in attention for projection in (item.query, item.key, item.value, item.out)
            ))

        def inspect_and_update(candidate, opt, batch, key):
            block = candidate.blocks[0]
            for layer in transformer_layers(candidate):
                self.assertEqual(layer.dtype, jnp.bfloat16)
            for layer in (candidate.action_in, candidate.action_out, candidate.time_mlp.fc1, candidate.state_fc1):
                self.assertIsNone(layer.dtype)
            x = jnp.ones((1, 3, 8), dtype=jnp.float32)
            hidden = block.fc1(x)
            probes = (hidden, block.fc2(hidden), block.self_attention(x, deterministic=True),
                      block.cross_attention(x, x, x, deterministic=True))
            for probe in probes:
                self.assertEqual(probe.dtype, jnp.bfloat16)
            return {**update(candidate, opt, batch, key),
                    "probe": sum(jnp.mean(probe.astype(jnp.float32)) for probe in probes)}

        step = _compile_train_step(graphdef, state_tree, inspect_and_update, bf16=True)
        vla = np.full((2, 3, 9), 0.2, dtype=np.float32)
        batch = {
            "vla": vla, "gt": vla + 0.3, "flow_base": np.zeros_like(vla),
            "k": np.array([0, 2]), "live_tactile": np.ones((2, 2, 2, 4), dtype=np.float32),
            "live_state": np.arange(14, dtype=np.float32).reshape(2, 7),
        }
        flat_state, metrics = step(flat_state, batch, jax.random.key(9))
        self.assertTrue(all(np.isfinite(value) for value in jax.device_get(metrics).values()))
        for leaf in flat_state:
            if jax.dtypes.issubdtype(leaf.dtype, jnp.floating):
                self.assertEqual(leaf.dtype, jnp.float32)

        restored, restored_optimizer = nnx.merge(graphdef, state_tree.unflatten(flat_state))
        for original in (model, restored):
            for layer in transformer_layers(original):
                self.assertIsNone(layer.dtype)
            self.assertEqual(original.blocks[0].fc1(jnp.ones((1, 3, 8))).dtype, jnp.float32)
        self.assertEqual(int(restored_optimizer.step.value), 1)
        self.assertTrue(any(
            not np.array_equal(before, after)
            for before, after in zip(
                jax.tree_util.tree_leaves(initial_params),
                jax.tree_util.tree_leaves(nnx.state(restored, nnx.Param)), strict=True,
            )
        ))

    def test_epoch_weights_tail_and_records_raw_batches(self):
        epoch_batches = [
            (np.array([4, 7]), {"value": np.array([2.0, 2.0]), "k": np.array([1, 2])}),
            (np.array([9]), {"value": np.array([5.0]), "k": np.array([0])}),
        ]
        keys = []

        def step(state, batch, key):
            keys.append(jax.random.key_data(key))
            value = jnp.mean(batch["value"])
            return state + 1, {"total": value, "fm": value / 2}

        with tempfile.TemporaryDirectory() as temp:
            raw_path = Path(temp) / "batches.jsonl"
            state, totals = _train_epoch(
                step, 0, iter(epoch_batches), seed=13, epoch=2, steps=2, raw_path=raw_path,
            )
            records = [json.loads(line) for line in raw_path.read_text().splitlines()]
        self.assertEqual(state, 2)
        self.assertEqual(totals, {"total": 9.0, "fm": 4.5})
        self.assertEqual(records, [
            {"epoch": 2, "batch": 0, "cache_indices": [4, 7], "k": [1, 2], "loss": 2.0},
            {"epoch": 2, "batch": 1, "cache_indices": [9], "k": [0], "loss": 5.0},
        ])
        for i, key in enumerate(keys):
            expected = jax.random.key_data(jax.random.fold_in(jax.random.key(13), 2 + i))
            np.testing.assert_array_equal(key, expected)

    def test_nonfinite_loss_stops_before_next_update(self):
        epoch_batches = [
            (np.array([i]), {"value": np.array([value])})
            for i, value in enumerate((1.0, float("nan"), 3.0))
        ]
        calls = []

        def step(state, batch, key):
            calls.append(state)
            return state + 1, {"total": jnp.mean(batch["value"])}

        with self.assertRaisesRegex(FloatingPointError, "epoch 2 batch 1"):
            _train_epoch(step, 0, iter(epoch_batches), seed=13, epoch=2, steps=3)
        self.assertEqual(calls, [0, 1])


def _separate_losses(model, batch, u, keep, *, time_alignment):
    """独立参考计算：对齐取实时行，无对齐取块首整块。"""
    base, vla, gt = batch["flow_base"], batch["vla"], batch["gt"]
    target = gt - vla
    x = (1.0 - u[:, None, None]) * base + u[:, None, None] * target
    velocity_target = target - base
    tactile = batch["live_tactile"] if time_alignment else batch["tactile"]
    state = batch["live_state"] if time_alignment else batch["state"]
    velocity = model(x, u, tactile, state=state, state_keep_mask=keep)
    end = decode_actions(
        model, base, tactile, state=state,
        state_keep_mask=keep, num_steps=2, solver="fireflow",
    )
    selected = (jnp.arange(vla.shape[0]), batch["k"]) if time_alignment else slice(None)
    prefix = "row_" if time_alignment else ""
    return {
        f"{prefix}fm": jnp.mean(jnp.square(velocity[selected] - velocity_target[selected])),
        f"{prefix}decode": 4.0 * jnp.mean(jnp.square(end[selected] - target[selected])),
    }


class SingleConditionFlowTest(unittest.TestCase):
    def test_separate_losses_and_gradients_for_full_and_tail_batches(self):
        config = DecoderConfig(
            action_dim=9, action_horizon=3, tactile_window=2, gru_hidden_dim=4,
            resnet_embedding_dim=4, model_dim=8, depth=1, num_heads=2, mlp_ratio=2,
            num_tactile_tokens=2, state_conditioning=True, state_dim=7,
        )
        model = TactileConditionedFlowDecoder(config, rngs=nnx.Rngs(7))
        for parameter in jax.tree.leaves(nnx.state(model, nnx.Param)):
            self.assertEqual(parameter.dtype, jnp.float32)
        graph, initial = nnx.split(model)
        rng = np.random.default_rng(92)
        count = 57  # 一批 32，加本次训练实际的 25 样本尾批。
        vla = rng.normal(size=(count, 3, 9)).astype(np.float32)
        inputs = {
            "vla": vla,
            "gt": vla + rng.normal(scale=0.3, size=vla.shape).astype(np.float32),
            "reverse": rng.normal(size=vla.shape).astype(np.float32),
            "k": rng.integers(0, 3, size=count, dtype=np.int32),
            "tactile": rng.normal(size=(count, 2, 2, 4)).astype(np.float32),
            "live_tactile": rng.normal(size=(count, 2, 2, 4)).astype(np.float32),
            "state": rng.normal(size=(count, 7)).astype(np.float32),
            "live_state": rng.normal(size=(count, 7)).astype(np.float32),
        }

        for variant in ("action_init", "full"):
            spec = TRSpec("TR-07-residual", 1, 9, variant)
            for step, selection in enumerate((slice(0, 32), slice(32, 57))):
                batch = {name: jnp.asarray(value[selection]) for name, value in inputs.items() if name != "reverse"}
                batch["flow_base"] = (
                    batch["vla"] if variant == "action_init" else jnp.asarray(inputs["reverse"][selection])
                )
                time_key, state_key = jax.random.split(jax.random.fold_in(jax.random.key(42), step))
                size = batch["vla"].shape[0]
                u = jax.random.uniform(time_key, (size,))
                keep = jax.random.bernoulli(state_key, 0.9, (size,))
                for time_alignment in ((True, False) if variant == "full" else (True,)):
                    with self.subTest(variant=variant, size=size, time_alignment=time_alignment):
                        hp = {
                            "aux_decode_weight": 4.0,
                            "aux_decode_steps": 2,
                            "aux_decode_solver": "fireflow",
                            "time_alignment": time_alignment,
                            # 检查 BF16 训练配置下的损失接口；参考计算为 FP32。
                            "bf16": True,
                        }

                        excluded = ("tactile", "state") if time_alignment else ("k", "live_tactile", "live_state")
                        current = {key: value for key, value in batch.items() if key not in excluded}

                        def result(candidate, reference):
                            parts = (
                                _separate_losses(candidate, current, u, keep, time_alignment=time_alignment)
                                if reference else loss_components(candidate, current, spec=spec, training=hp, u=u, keep=keep)
                            )
                            return sum(parts.values()), parts

                        calculate = nnx.value_and_grad(result, has_aux=True)
                        (_, expected), expected_grad = calculate(nnx.merge(graph, initial), True)
                        (_, actual), actual_grad = calculate(nnx.merge(graph, initial), False)
                        self.assertEqual(set(actual), set(expected))
                        self.assertEqual(
                            set(actual), {"row_fm", "row_decode"} if time_alignment else {"fm", "decode"},
                        )
                        for name in expected:
                            self.assertEqual(actual[name].dtype, jnp.float32)
                            self.assertTrue(np.isfinite(actual[name]))
                            self.assertTrue(np.isfinite(expected[name]))
                            np.testing.assert_allclose(actual[name], expected[name], rtol=3e-5, atol=3e-6, err_msg=name)
                        actual_leaves, actual_tree = jax.tree.flatten(actual_grad)
                        expected_leaves, expected_tree = jax.tree.flatten(expected_grad)
                        self.assertEqual(actual_tree, expected_tree)
                        self.assertTrue(any(np.any(np.asarray(leaf) != 0) for leaf in expected_leaves))
                        for actual_leaf, expected_leaf in zip(actual_leaves, expected_leaves, strict=True):
                            self.assertTrue(np.isfinite(actual_leaf).all())
                            self.assertTrue(np.isfinite(expected_leaf).all())
                            np.testing.assert_allclose(actual_leaf, expected_leaf, rtol=3e-5, atol=3e-6)


class ResidentInputTest(unittest.TestCase):
    def test_cached_epoch_matches_streaming_with_history_stride(self):
        frames = np.array([1, 6, 8, 10, 18, 27, 29, 32, 39])
        actions = np.arange(len(frames) * 3 * 10, dtype=np.float32).reshape(-1, 3, 10)
        states = np.arange(40 * 7, dtype=np.float32).reshape(40, 7)
        embeddings = np.arange(40 * 2 * 4, dtype=np.float16).reshape(40, 2, 4)
        source = SimpleNamespace(arrays={
            "dataset_index": frames, "episode_index": frames // 20,
            "target": actions, "gt_action": actions + 1, "x_base": actions - 2, "state": states[frames],
        })
        pairs = object.__new__(MultiCachedPairs)
        pairs.sources = (source,)
        pairs._starts, pairs._stops = np.array([0]), np.array([len(frames)])
        pairs.manifest = {"sample_count": len(frames), "action_horizon": 3, "action_dim": 10, "state_dim": 7}
        data = object.__new__(CachedTactileEmbeddingBatches)
        data.pairs = pairs
        data.tactile_window, data.history_stride = 4, 2
        data.tactile_keys, data.resnet_embedding_dim = ("left", "right"), 4
        data._metadata, data._aligned_sources_checked = [None], {0}
        data._episode_starts, data._episode_ends = [np.array([0, 20])], [np.array([20, 40])]
        data._aligned_states = {0: states}
        data._embedding_caches = [SimpleNamespace(
            _coverage=None, _array=lambda: embeddings, get_many=lambda ix: embeddings[ix],
        )]
        train = data.complete_indices(np.arange(len(frames)))
        order = np.random.default_rng(9).permutation(train)
        cases = (
            ("full", {}),
            ("full", {"aux_decode_weight": 0.0}),
            ("full", {"time_alignment": False}),
            ("action_init", {}),
            ("state_only", {}),
            ("direct_residual", {}),
            ("random_action_cond", {"seed": 123}),
        )
        for variant, changes in cases:
            with self.subTest(variant=variant, changes=changes):
                spec = TRSpec("TR-07-residual", 1, 10 if variant != "full" else 9, variant)
                hp = {"batch_size": 4, **changes}
                resident = ResidentInputs(data, train, spec, hp)
                expected_rng, actual_rng = np.random.default_rng(7), np.random.default_rng(7)
                original_rng = np.random.default_rng(7).bit_generator.state
                aligned = changes.get("time_alignment", True)
                with mock.patch.object(data, "aligned_conditions", wraps=data.aligned_conditions) as live_conditions:
                    expected = list(batches(data, order, spec, hp, rng=expected_rng, epoch=7))
                    if not aligned:
                        live_conditions.assert_not_called()
                actual = resident.prepare(order, actual_rng, epoch=7)
                self.assertEqual(actual_rng.bit_generator.state, expected_rng.bit_generator.state)
                self.assertEqual(actual.keys(), expected[0][1].keys())
                for key in ("tactile", "state"):
                    self.assertEqual(key in actual, not aligned)
                for key in ("k", "live_tactile", "live_state"):
                    self.assertEqual(key in actual, aligned)
                if not aligned:
                    self.assertEqual(actual_rng.bit_generator.state, original_rng)
                for name, value in actual.items():
                    reference = np.concatenate([batch[name] for _, batch in expected])
                    self.assertEqual(value.dtype, reference.dtype)
                    np.testing.assert_array_equal(value, reference, err_msg=name)
                if variant == "random_action_cond":
                    second = resident.prepare(order[::-1], actual_rng, epoch=7)
                    np.testing.assert_array_equal(second["flow_base"][::-1], actual["flow_base"])
                    third = resident.prepare(order, actual_rng, epoch=8)
                    self.assertFalse(np.array_equal(third["flow_base"], actual["flow_base"]))
                if variant == "direct_residual":
                    self.assertNotIn("flow_base", actual)
                with self.assertRaises(ValueError):
                    resident.prepare(np.zeros_like(order), actual_rng, epoch=7)


@jax.jit
def _resident_test_step(state, batch, key):
    """轻量纯 JAX 更新；在状态中记录每一步的实际随机键。"""
    index, accum, keys = state
    key_data = jax.random.key_data(key)
    keys = keys.at[index].set(key_data)
    updated = accum + jnp.sum(batch["vla"]) + (key_data[0] % 7).astype(jnp.float32) * 0.125
    loss = batch["loss"][0]
    loss = jnp.where(jnp.any(batch["bad"] == 1), jnp.float32(jnp.nan), loss)
    loss = jnp.where(jnp.any(batch["bad"] == 2), jnp.float32(jnp.inf), loss)
    offset = batch["k"][0].astype(jnp.float32) if "k" in batch else 0.0
    aux = batch["vla"][0] + offset * 0.125 + accum * 0.0625
    return [index + 1, updated, keys], {"total": loss, "aux": aux}


def _resident_test_inputs(count, batch_size, failures=()):
    # 大值加小值可区分 Python FP64 顺序累加与设备上的 FP32 分组规约。
    losses = np.array([2**24, 1, 1, 0.25, 0.5, 0.75], dtype=np.float32)
    sample = np.arange(count)
    inputs = {
        "vla": (sample.astype(np.float32) + 1) * np.float32(0.125),
        "k": ((sample * 13 + 7) % 50).astype(np.int32),
        "loss": losses[(sample // batch_size) % len(losses)],
        "bad": np.zeros(count, dtype=np.int32),
    }
    for batch, kind in failures:
        inputs["bad"][batch * batch_size] = kind  # 1 为 NaN，2 为 Inf。
    return jax.device_put(inputs)


def _resident_test_state(steps):
    return [jnp.int32(0), jnp.float32(0), jnp.zeros((steps, 2), dtype=jnp.uint32)]


def _resident_test_reference(inputs, batch_size, *, seed, epoch, steps):
    count = len(inputs["vla"])
    batches = (
        (np.arange(start, min(start + batch_size, count)),
         {name: value[start:start + batch_size] for name, value in inputs.items()})
        for start in range(0, count, batch_size)
    )
    return _train_epoch(
        _resident_test_step, _resident_test_state(steps), batches,
        seed=seed, epoch=epoch, steps=steps,
    )


class ResidentEpochTest(unittest.TestCase):
    seed, epoch, batch_size = 42, 3, 3

    def test_reference_uses_ordered_cpu_totals_and_step_keys(self):
        count = 17
        steps = math.ceil(count / self.batch_size)
        inputs = _resident_test_inputs(count, self.batch_size)
        state, totals = _resident_test_reference(
            inputs, self.batch_size, seed=self.seed, epoch=self.epoch, steps=steps,
        )
        expected_total = sum(
            float(inputs["loss"][start]) * min(self.batch_size, count - start)
            for start in range(0, count, self.batch_size)
        )
        self.assertEqual(totals["total"], expected_total)
        self.assertNotEqual(totals["total"], float(np.float32(totals["total"])))
        self.assertEqual(int(state[0]), steps)
        expected_keys = np.stack([
            np.asarray(jax.random.key_data(jax.random.fold_in(
                jax.random.key(self.seed), (self.epoch - 1) * steps + i,
            )))
            for i in range(steps)
        ])
        np.testing.assert_array_equal(state[2], expected_keys)

    def test_grouped_updates_match_original_for_full_partial_and_tail_batches(self):
        # 完整组；不满组且有尾批；单步组；仅有尾批。
        for count, group_size in ((12, 4), (17, 4), (17, 1), (2, 4), (107, 16), (107, 8)):
            with self.subTest(count=count, group_size=group_size):
                steps = math.ceil(count / self.batch_size)
                inputs = _resident_test_inputs(count, self.batch_size)
                kwargs = dict(seed=self.seed, epoch=self.epoch, steps=steps)
                expected_state, expected_totals = _resident_test_reference(inputs, self.batch_size, **kwargs)
                actual_state, actual_totals = _train_resident_epoch(
                    _resident_test_step, _resident_test_state(steps), inputs,
                    batch_size=self.batch_size, group_size=group_size, **kwargs,
                )
                self.assertEqual(actual_totals, expected_totals)
                for actual, expected in zip(actual_state, expected_state, strict=True):
                    np.testing.assert_array_equal(actual, expected)

    def test_grouped_raw_batches_keep_order_losses_and_tail(self):
        count, group_size = 17, 4
        steps = math.ceil(count / self.batch_size)
        inputs = _resident_test_inputs(count, self.batch_size)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "training_batches.jsonl"
            path.write_text('{"previous": true}\n')
            _train_resident_epoch(
                _resident_test_step, _resident_test_state(steps), inputs,
                batch_size=self.batch_size, seed=self.seed, epoch=self.epoch,
                steps=steps, group_size=group_size, raw_path=path, order=np.arange(count),
            )
            rows = [json.loads(line) for line in path.read_text().splitlines()]
        self.assertEqual(rows[0], {"previous": True})
        expected = []
        for i, start in enumerate(range(0, count, self.batch_size)):
            stop = min(start + self.batch_size, count)
            expected.append({
                "epoch": self.epoch,
                "batch": i,
                "cache_indices": list(range(start, stop)),
                "k": np.asarray(inputs["k"][start:stop]).tolist(),
                "loss": float(inputs["loss"][start]),
            })
        self.assertEqual(rows[1:], expected)

    def test_unaligned_grouped_updates_allow_no_k_and_record_null(self):
        count = 7
        steps = math.ceil(count / self.batch_size)
        inputs = dict(_resident_test_inputs(count, self.batch_size))
        del inputs["k"]
        kwargs = dict(seed=self.seed, epoch=self.epoch, steps=steps)
        expected_state, expected_totals = _resident_test_reference(inputs, self.batch_size, **kwargs)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "training_batches.jsonl"
            actual_state, actual_totals = _train_resident_epoch(
                _resident_test_step, _resident_test_state(steps), inputs,
                batch_size=self.batch_size, group_size=2, raw_path=path,
                order=np.arange(count), **kwargs,
            )
            rows = [json.loads(line) for line in path.read_text().splitlines()]
        self.assertEqual(actual_totals, expected_totals)
        for actual, expected in zip(actual_state, expected_state, strict=True):
            np.testing.assert_array_equal(actual, expected)
        self.assertEqual(len(rows), steps)
        self.assertTrue(all(row["k"] is None for row in rows))

    def test_device_loop_stops_running_updates_at_first_nonfinite_loss(self):
        inputs = _resident_test_inputs(12, self.batch_size, failures=((1, 1),))
        keys = jax.random.split(jax.random.key(self.seed), 4)
        state, losses = _train_group(
            _resident_test_step, _resident_test_state(4), inputs, keys, 0, 4, batch_size=self.batch_size,
        )
        self.assertEqual(int(state[0]), 2)
        self.assertTrue(np.isnan(losses["total"][1]))
        np.testing.assert_array_equal(state[2][2:], np.zeros((2, 2), dtype=np.uint32))

    def test_first_nonfinite_batch_reports_the_original_index(self):
        count, group_size = 17, 4
        steps = math.ceil(count / self.batch_size)
        kwargs = dict(seed=self.seed, epoch=self.epoch, steps=steps)
        # 同一组有两个非有限值；不满组中的 Inf；单独的尾批 NaN。
        for failures in (((1, 1), (3, 2)), ((4, 2), (5, 1)), ((5, 1),)):
            with self.subTest(failures=failures):
                inputs = _resident_test_inputs(count, self.batch_size, failures)
                with self.assertRaises(FloatingPointError) as original:
                    _resident_test_reference(inputs, self.batch_size, **kwargs)
                with self.assertRaises(FloatingPointError) as grouped:
                    _train_resident_epoch(
                        _resident_test_step, _resident_test_state(steps), inputs,
                        batch_size=self.batch_size, group_size=group_size, **kwargs,
                    )
                self.assertIn(f"epoch {self.epoch} batch {failures[0][0]}", str(original.exception))
                self.assertEqual(str(grouped.exception), str(original.exception))


if __name__ == "__main__":
    unittest.main()
