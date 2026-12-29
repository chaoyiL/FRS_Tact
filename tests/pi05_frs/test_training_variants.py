"""TR-07 训练分派、噪声与触觉历史对齐。"""
import dataclasses
import unittest
from unittest import mock

import jax.numpy as jnp
import numpy as np
from flax import nnx

from train.pi05_frs.tools.train_frs import DEFAULT_CONFIG, load_config, validate_config
from train.pi05_frs.training import _matches_checkpoint, batches
from train.pi05_frs.utils.data import CachedTactileEmbeddingBatches
from train.pi05_frs.utils.tr_loss import loss_components, sampled_step_weight
from utils.tacfrs import TRSpec, TR_VARIANTS
from utils.tr_decoder import DecoderConfig, TactileConditionedFlowDecoder


class FakePairs:
    manifest = {"action_horizon": 3}
    sources = [object()]

    def batches_for_indices(self, indices, *, batch_size):
        for start in range(0, len(indices), batch_size):
            ix = np.asarray(indices[start:start + batch_size])
            shape = (len(ix), 3, 10)
            a = np.full(shape, 0.2, np.float32)
            yield ix, np.full(shape, 4, np.float32), a, a + 0.3, np.zeros((len(ix), 7), np.float32)

    def source_and_local_indices(self, ix):
        return np.zeros_like(ix), ix

    def metadata_values(self, ix, key):
        return np.zeros_like(ix) if key == "episode_index" else ix * 4


class FakeData:
    pairs = FakePairs()

    def aligned_conditions(self, ix, k, *, tactile_offsets=None):
        return np.zeros((len(ix), 2, 2, 4), np.float32), np.zeros((len(ix), 7), np.float32)

    def encode_cache_indices(self, ix):
        return np.ones((len(ix), 2, 2, 4), np.float32)

    def baseline_tokens_for_cache_indices(self, ix):
        return np.ones((len(ix), 2, 4), np.float32)


class TrainingVariantTest(unittest.TestCase):
    def model(self, output_mode="flow", condition_mode="tactile_state"):
        return TactileConditionedFlowDecoder(DecoderConfig(
            action_dim=9, action_horizon=3, tactile_window=2, gru_hidden_dim=4,
            resnet_embedding_dim=4, model_dim=8, depth=1, num_heads=2,
            num_tactile_tokens=2, state_conditioning=True, state_dim=7,
            output_mode=output_mode, condition_mode=condition_mode,
        ), rngs=nnx.Rngs(1))

    def test_equal_base_gives_equal_losses_for_full_and_action_init(self):
        data = FakeData()
        for version in ("TR-07", "TR-07-residual"):
            with self.subTest(version=version):
                full, action = (TRSpec(version, 1, 9, v) for v in ("full", "action_init"))
                _, batch = next(batches(data, np.array([1, 2]), action, {}, rng=np.random.default_rng(3)))
                self.assertNotIn("z", batch)
                m = self.model()
                kwargs = dict(training={"aux_decode_steps": 2}, u=jnp.array([0.1, 0.8]), keep=jnp.array([True, False]))
                left = loss_components(m, batch, spec=full, **kwargs)
                right = loss_components(m, batch, spec=action, **kwargs)
                for name in left:
                    np.testing.assert_allclose(left[name], right[name], rtol=1e-6)

    def test_both_direct_heads_skip_flow_and_use_their_own_targets(self):
        for version in ("TR-07", "TR-07-residual"):
            with self.subTest(version=version):
                spec = TRSpec(version, 1, 9, "direct_residual")
                _, batch = next(batches(FakeData(), np.array([1]), spec, {}, rng=np.random.default_rng(3)))
                model = mock.Mock()
                model.predict_direct_residual.side_effect = lambda a, *args: jnp.zeros_like(a)
                with mock.patch("train.pi05_frs.utils.tr_loss.flow.decode_actions", side_effect=AssertionError), \
                     mock.patch("train.pi05_frs.utils.tr_loss.flow.flow_matching_loss_per_sample", side_effect=AssertionError):
                    result = loss_components(model, batch, spec=spec, training={},
                                             u=jnp.array([0.5]), keep=jnp.array([True]))
                if spec.predicts_delta:
                    model.predict_direct_residual.assert_called_once()
                    self.assertEqual(set(result), {"row_residual"})
                    self.assertAlmostEqual(float(result["row_residual"]), .3 ** 2)
                else:
                    # 起点 Gate 低、实时 Gate 高，分别监督 A=0.2 和 G=0.5。
                    self.assertEqual(set(result), {"action", "row_action"})
                    self.assertAlmostEqual(float(result["action"]), .5 * .2 ** 2)
                    self.assertAlmostEqual(float(result["row_action"]), .5 * .5 ** 2)

    def test_aligned_flows_use_the_current_gate_only_on_the_sampled_row(self):
        for version in ("TR-07", "TR-07-residual"):
            for variant in sorted(TR_VARIANTS):
                spec = TRSpec(version, 1, 9, variant)
                if not spec.uses_flow:
                    continue
                with self.subTest(version=version, variant=variant):
                    data = FakeData()
                    if spec.predicts_delta:
                        data.baseline_tokens_for_cache_indices = mock.Mock(side_effect=AssertionError)
                        data.encode_cache_indices = mock.Mock(side_effect=AssertionError)
                    _, batch = next(batches(data, np.array([1]), spec, {}, rng=np.random.default_rng(3)))
                    base = batch["flow_base"]
                    self.assertEqual("gate" in batch, not spec.predicts_delta)
                    self.assertEqual("live_gate" in batch, not spec.predicts_delta)
                    if variant in ("state_only", "full"):
                        np.testing.assert_array_equal(base, 4.)
                    if variant == "action_init":
                        np.testing.assert_array_equal(base, batch["vla"])
                    if not spec.predicts_delta:
                        # 中间 Gate 的端点项应混合两个 MSE。
                        batch["gate"][:] = .5
                    seen = []

                    def velocity(x, u, tactile, **kwargs):
                        self.assertEqual(tactile is None, variant == "state_only")
                        self.assertEqual("plan" in kwargs, variant == "random_action_cond")
                        seen.append(np.asarray(x))
                        return jnp.zeros_like(x)

                    with mock.patch("train.pi05_frs.utils.tr_loss.flow.decode_actions",
                                    return_value=jnp.zeros_like(base)) as decode:
                        result = loss_components(velocity, batch, spec=spec, training={},
                                                 u=jnp.array([.5]), keep=jnp.array([True]))
                    target = np.full_like(base, .3 if spec.predicts_delta else .35)
                    np.testing.assert_allclose(seen[0], .5 * (base + target), atol=1e-6)
                    if spec.predicts_delta:
                        self.assertNotIn("tactile", batch)
                        self.assertNotIn("state", batch)
                        self.assertEqual(len(seen), 1)
                        decode.assert_called_once()
                        self.assertEqual(set(result), {"row_fm", "row_decode"})
                        self.assertAlmostEqual(float(result["row_decode"]), 4 * .3**2, places=6)
                    else:
                        self.assertEqual(set(result), {"fm", "decode", "row_fm", "row_decode"})
                        target[0, batch["k"][0]] = .5
                        np.testing.assert_allclose(seen[1], .5 * (base + target), atol=1e-6)
                        self.assertAlmostEqual(float(result["decode"]), .2**2 + .5**2, places=6)
                        self.assertAlmostEqual(float(result["row_decode"]), 2 * .5**2, places=6)

    def test_row_only_scores_only_selected_output_and_uses_live_conditions(self):
        spec = TRSpec("TR-07-residual", 1, 9)
        kwargs = dict(spec=spec, u=jnp.array([.3, .8]), keep=jnp.array([True, False]))
        data = FakeData()
        for hp in ({}, {"sampled_step_weight": 1.0}, {"sampled_step_weight": .5}):
            with self.subTest(hp=hp):
                _, batch = next(batches(data, np.array([1, 2]), spec, hp, rng=np.random.default_rng(0)))
                batch["k"] = np.array([0, 2])
                batch["live_state"][:] = 7
                # 未抽中的行带很大的误差，只有起点整块项会计入它们。
                pred = np.full_like(batch["vla"], 100.)
                pred[[0, 1], batch["k"]] = 0.
                model = mock.Mock(return_value=pred)
                with mock.patch("train.pi05_frs.utils.tr_loss.flow.decode_actions", return_value=pred) as decode:
                    result = loss_components(model, batch, training=hp, **kwargs)
                beta = hp.get("sampled_step_weight", 1.)
                self.assertEqual(model.call_count, 1 if beta == 1 else 2)
                self.assertEqual(decode.call_count, model.call_count)
                for call in (model.call_args, decode.call_args):
                    self.assertIs(call.args[2], batch["live_tactile"])
                    self.assertIs(call.kwargs["state"], batch["live_state"])
                self.assertAlmostEqual(float(result["row_decode"]), beta * 4 * .3**2, places=6)
                self.assertAlmostEqual(float(result["row_fm"]), beta * (4 - .3)**2, places=4)
                if beta < 1:
                    self.assertGreater(float(result["decode"]), 1000.)

    def test_row_weight_config_and_checkpoint_identity(self):
        cfg = load_config(DEFAULT_CONFIG)
        cfg["tr_version"] = "TR-07-residual"
        spec = TRSpec.from_config(cfg)
        self.assertEqual(sampled_step_weight(spec, {}), 1.)
        hp = cfg["frs_training"]
        for weight in (.5, 1.):
            hp["sampled_step_weight"] = weight
            validate_config(cfg, check_paths=False)
        for weight in (0., 1.01):
            hp["sampled_step_weight"] = weight
            with self.assertRaisesRegex(ValueError, "sampled_step_weight"):
                validate_config(cfg, check_paths=False)
        cfg["tr_version"] = "TR-07"
        hp["sampled_step_weight"] = 1.
        with self.assertRaisesRegex(ValueError, "sampled_step_weight"):
            validate_config(cfg, check_paths=False)

        decoder = self.model().config
        current = {**spec.metadata, "sampled_step_weight": 1., "training_configuration": {"frs_training": {"seed": 42}}}
        old = {**spec.metadata, "sampled_step_weight": .5, "training_configuration": {"frs_training": {"seed": 42}}}
        saved = {"decoder_config": dataclasses.asdict(decoder), "extra_metadata": old}
        self.assertFalse(_matches_checkpoint(saved, decoder, current, spec))
        self.assertTrue(_matches_checkpoint(saved, decoder, current, spec, evaluate=True))
        old["training_configuration"]["frs_training"]["seed"] = 43
        self.assertFalse(_matches_checkpoint(saved, decoder, current, spec, evaluate=True))

    def test_random_base_is_stable_per_plan_and_epoch(self):
        spec = TRSpec("TR-07", 1, 9, "random_action_cond")
        def collect(order, epoch, size):
            found = {}
            for ix, batch in batches(FakeData(), np.array(order), spec, {"seed": 42, "batch_size": size},
                                     rng=np.random.default_rng(2), epoch=epoch):
                self.assertNotIn("z", batch)
                found.update(zip(ix, batch["flow_base"], strict=True))
            return found
        first, reordered, other = collect([1, 2], 1, 2), collect([2, 1], 1, 1), collect([1, 2], 2, 2)
        np.testing.assert_array_equal(first[1], reordered[1])
        self.assertFalse(np.array_equal(first[1], other[1]))
        self.assertFalse(np.array_equal(first[1], first[2]))

    def test_tactile_offsets_leave_state_at_live_row(self):
        data = object.__new__(CachedTactileEmbeddingBatches)
        data.pairs = type("Pairs", (), {"manifest": {"action_horizon": 20, "state_dim": 1}})()
        data.tactile_window, data.history_stride, data.tactile_keys, data.resnet_embedding_dim = 2, 1, ["x"], 1
        data._source_episode_frames = lambda ix: (np.zeros(len(ix), dtype=int), np.full(len(ix), 10), np.zeros(len(ix), dtype=int))
        data._aligned_bounds = lambda *args: (np.zeros(1, dtype=int), np.full(1, 100))
        data._embedding_caches = [type("Cache", (), {"get_many": lambda self, x: x[:, None, None].astype(np.float32)})()]
        data._aligned_states = {0: np.arange(100, dtype=np.float32)[:, None]}
        tactile, state = data.aligned_conditions([0], [17], tactile_offsets=[12])
        np.testing.assert_array_equal(tactile[0, :, 0, 0], [21, 22])
        self.assertEqual(state[0, 0], 27)
        with self.assertRaises(ValueError):
            data.aligned_conditions([0], [17], tactile_offsets=[18])


if __name__ == "__main__":
    unittest.main()
