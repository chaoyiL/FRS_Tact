"""TR-07 变体的模型条件与权重身份。"""
import unittest

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from utils.tacfrs import TRSpec, TR_VARIANTS, checkpoint_extra
from utils.tr_decoder import DecoderConfig, TactileConditionedFlowDecoder


class VariantSpecTest(unittest.TestCase):
    def test_variants_and_checkpoint_identity(self):
        full = TRSpec("TR-07", 2, 9)
        self.assertEqual(full.indices, tuple(range(9)) + tuple(range(10, 19)))
        variants = {
            "full": (True, True, True, False),
            "action_init": (False, True, True, False),
            "direct_residual": (False, False, True, False),
            "state_only": (True, True, False, False),
            "random_action_cond": (False, True, True, True),
        }
        decoder = dict(output_mode="flow", action_dim=18, num_tactile_tokens=4,
                       state_conditioning=True, state_dim=20, tactile_token_identity=False)
        legacy = {"extra_metadata": {k: v for k, v in full.metadata.items() if k != "tr_variant"},
                  "decoder_config": decoder}
        full.validate_checkpoint(legacy)
        for name, expected in variants.items():
            spec = TRSpec("TR-07", 2, 9, name)
            self.assertEqual((spec.uses_reverse, spec.uses_flow, spec.uses_tactile,
                              spec.uses_plan_condition), expected)
            if name != "full":
                with self.assertRaises(ValueError):
                    spec.validate_checkpoint(legacy)
        with self.assertRaises(ValueError):
            TRSpec("TR-04", 1, 9, "action_init")

    def test_versions_reject_each_others_weights_and_preserve_legacy_residuals(self):
        for variant in sorted(TR_VARIANTS):
            with self.subTest(variant=variant):
                direct = TRSpec("TR-07", 1, 9, variant)
                residual = TRSpec("TR-07-residual", 1, 9, variant)
                decoder = dict(output_mode=direct.output_mode, condition_mode=direct.condition_mode,
                               action_dim=9, num_tactile_tokens=2, state_conditioning=True,
                               state_dim=7, tactile_token_identity=False)
                legacy = dict(residual.metadata, tr_version="TR-07",
                              training_configuration={"tr_version": "TR-07", "tr_variant": variant})
                if variant == "full":
                    legacy.pop("tr_variant")
                    decoder.pop("condition_mode")
                for spec, extra, other in ((direct, direct.metadata, residual),
                                           (residual, residual.metadata, direct), (residual, legacy, direct)):
                    meta = dict(decoder_config=decoder, extra_metadata=extra)
                    spec.validate_checkpoint(meta)
                    with self.assertRaises(ValueError):
                        other.validate_checkpoint(meta)
                    meta["extra_metadata"] = dict(extra, output_target=other.output_target)
                    with self.assertRaisesRegex(ValueError, "output_target"):
                        spec.validate_checkpoint(meta)
                    meta["extra_metadata"] = dict(extra, loss_mode=None)
                    with self.assertRaises(ValueError):
                        spec.validate_checkpoint(meta)
                self.assertEqual(checkpoint_extra(legacy)["training_configuration"],
                                 {"tr_version": "TR-07-residual", "tr_variant": variant})
                self.assertEqual(legacy["training_configuration"]["tr_version"], "TR-07")


class VariantDecoderTest(unittest.TestCase):
    def make_model(self, **overrides):
        args = dict(action_dim=9, action_horizon=3, tactile_window=2,
                    gru_hidden_dim=4, resnet_embedding_dim=4, model_dim=8,
                    depth=1, num_heads=2, num_tactile_tokens=2,
                    state_conditioning=True, state_dim=7)
        args.update(overrides)
        return TactileConditionedFlowDecoder(DecoderConfig(**args), rngs=nnx.Rngs(0))

    def test_state_only_removes_tactile_path_and_uses_state(self):
        model = self.make_model(condition_mode="state_only")
        self.assertFalse(hasattr(model, "tactile_gru"))
        self.assertFalse(hasattr(model, "tactile_proj"))
        x = jnp.zeros((1, 3, 9))
        t = jnp.array([0.5])
        state = jnp.arange(7, dtype=jnp.float32)[None, :]
        out = model(x, t, None, state=state)
        changed = model(x, t, None, state=state.at[0, 0].set(10))
        self.assertFalse(np.allclose(out, changed))
        with self.assertRaises(ValueError):
            model(x, t, jnp.zeros((1, 2, 2, 4)), state=state)

    def test_plan_is_required_and_changes_condition(self):
        model = self.make_model(condition_mode="tactile_state_plan")
        tactile = jnp.zeros((1, 2, 2, 4))
        state = jnp.zeros((1, 7))
        plan = jnp.zeros((1, 3, 9))
        condition = model.encode_condition(tactile, state, plan=plan)
        changed = model.encode_condition(tactile, state, plan=plan + 1)
        self.assertEqual(condition.shape, (1, 6, 8))
        self.assertFalse(np.allclose(condition[:, -3:], changed[:, -3:]))
        with self.assertRaises(ValueError):
            model.encode_condition(tactile, state)
        with self.assertRaises(ValueError):
            self.make_model().encode_condition(tactile, state, plan=plan)

    def test_direct_residual_has_no_time_or_gate_heads(self):
        model = self.make_model(output_mode="direct_residual")
        self.assertFalse(hasattr(model, "time_mlp"))
        self.assertFalse(hasattr(model, "gate_out"))
        self.assertFalse(hasattr(model, "baseline_proj"))
        result = model.predict_direct_residual(jnp.zeros((1, 3, 9)),
                                               jnp.zeros((1, 2, 2, 4)),
                                               jnp.zeros((1, 7)))
        self.assertEqual(result.shape, (1, 3, 9))
        self.assertTrue(np.isfinite(result).all())


if __name__ == "__main__":
    unittest.main()
