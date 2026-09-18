from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from modalities_eval.frs.likelihood import (
    FRSLikelihoodEvaluator,
    ablate_condition,
    integrate_gt_to_base,
    resolve_modalities,
    standard_normal_log_prob,
    velocity_and_trace,
)


@pytest.mark.parametrize("solver", ["euler", "fireflow"])
def test_zero_velocity_is_standard_normal(solver):
    gt = jnp.arange(12, dtype=jnp.float32).reshape(2, 2, 3) / 10
    result = integrate_gt_to_base(lambda x, t: jnp.zeros_like(x), gt, num_steps=3, ode_solver=solver)
    np.testing.assert_array_equal(result.x_base, gt)
    np.testing.assert_array_equal(result.divergence_integral, [0, 0])
    np.testing.assert_allclose(result.log_likelihood, standard_normal_log_prob(gt))
    np.testing.assert_array_equal(result.roundtrip_mse, [0, 0])


@pytest.mark.parametrize("solver", ["euler", "fireflow"])
def test_expanding_flow_has_negative_logp_correction(solver):
    # a = exp(rate) * z: exact logp(a) = logN(a * exp(-rate)) - dimension * rate.
    rate = 0.3
    gt = jnp.array([[[1.0, -0.5]], [[0.2, 0.7]]])
    result = integrate_gt_to_base(lambda x, t: rate * x, gt, num_steps=160, ode_solver=solver)
    exact_base = gt * np.exp(-rate)
    exact_logp = standard_normal_log_prob(exact_base) - 2 * rate
    np.testing.assert_allclose(result.x_base, exact_base, atol=3e-4)
    np.testing.assert_allclose(result.divergence_integral, -2 * rate, atol=2e-6)
    np.testing.assert_allclose(result.log_likelihood, exact_logp, atol=4e-4)
    assert np.max(result.roundtrip_mse) < 1e-6


def test_time_dependent_flow_uses_reverse_midpoint_times():
    # v(x,t)=t: a=z+1/2. This catches reversed time and double-negation errors.
    gt = jnp.array([[[0.25, 0.8]]])
    result = integrate_gt_to_base(
        lambda x, t: jnp.ones_like(x) * t[:, None, None],
        gt,
        num_steps=7,
    )
    np.testing.assert_allclose(result.x_base, gt - 0.5, atol=1e-6)
    np.testing.assert_allclose(result.log_likelihood, standard_normal_log_prob(gt - 0.5), atol=1e-6)
    assert float(result.roundtrip_mse[0]) < 1e-12


def test_hutchinson_trace_and_ids_are_independent_of_batch_partition():
    matrix = jnp.array([[0.1, 1.3], [-0.7, 0.2]])

    def fn(x, t):
        return x @ matrix

    gt = jnp.array([[[1.0, 0.5]], [[-1.0, 0.3]]])
    ids = jnp.array([19, 82], dtype=jnp.uint32)
    settings = {"num_steps": 5, "hutchinson_seed": 17, "hutchinson_samples": 3}
    together = integrate_gt_to_base(fn, gt, sample_ids=ids, **settings)
    for i in range(2):
        alone = integrate_gt_to_base(fn, gt[i : i + 1], sample_ids=ids[i : i + 1], **settings)
        np.testing.assert_allclose(together.log_likelihood[i : i + 1], alone.log_likelihood, atol=1e-6)
    _, trace = velocity_and_trace(fn, gt, jnp.zeros(2), jax.random.key(0), ids, num_samples=4096)
    np.testing.assert_allclose(trace, np.trace(matrix), atol=0.035)


def test_zero_post_encoder_tokens_preserve_other_modality_and_shape():
    tokens = jnp.arange(30, dtype=jnp.float32).reshape(2, 5, 3) + 1
    no_tactile = ablate_condition(tokens, "tactile", state_conditioning=True)
    no_state = ablate_condition(tokens, "state", state_conditioning=True)
    np.testing.assert_array_equal(no_tactile[:, 0], tokens[:, 0])
    np.testing.assert_array_equal(no_tactile[:, 1:], 0)
    np.testing.assert_array_equal(no_state[:, 0], 0)
    np.testing.assert_array_equal(no_state[:, 1:], tokens[:, 1:])
    assert no_state.shape == no_tactile.shape == tokens.shape
    np.testing.assert_array_equal(ablate_condition(tokens[:, 1:], "tactile", state_conditioning=False), 0)
    with pytest.raises(ValueError, match="No ablation path"):
        ablate_condition(tokens, "vision", state_conditioning=True)


def test_unsupported_modalities_are_na_not_zero():
    config = SimpleNamespace(state_conditioning=True, zero_tactile_tokens=False)
    supported, skipped = resolve_modalities(config, ("vision", "tactile", "language_prompt", "state"))
    assert supported == ("tactile", "state")
    assert set(skipped) == {"vision", "language_prompt"}
    with pytest.raises(ValueError, match="Unavailable"):
        resolve_modalities(config, ("vision", "state"), strict=True)
    with pytest.raises(ValueError, match="No directly"):
        resolve_modalities(config, ("vision", "language_prompt"))
    config.state_conditioning = False
    assert resolve_modalities(config, ("state", "tactile"))[0] == ("tactile",)


class TranslationModel(nnx.Module):
    """Analytic conditional flow also checking raw uint8 handling through NNX/JIT."""

    def __init__(self):
        self.config = SimpleNamespace(
            state_conditioning=True,
            zero_tactile_tokens=False,
            use_flow_matching=True,
            tactile_encoder_trainable=True,
            action_horizon=1,
            action_dim=2,
        )
        self.scale = nnx.Param(jnp.array(1.0))

    def encode_condition(self, tactile, state):
        assert tactile.dtype == jnp.uint8
        tactile = tactile.astype(jnp.float32).mean(axis=(1, 3, 4, 5)) / 255.0
        return jnp.concatenate((state[:, :1], tactile), axis=1)[..., None]

    def velocity_from_condition(self, x, t, condition):
        return jnp.ones_like(x) * condition.sum(axis=(1, 2))[:, None, None] * self.scale[...]


def test_nnx_evaluator_encodes_raw_images_and_inverts_each_condition_from_same_gt():
    model = TranslationModel()
    evaluator = FRSLikelihoodEvaluator(model, num_steps=4)
    gt = np.array([[[1.0, 1.0]]], dtype=np.float32)
    tactile = np.full((1, 2, 4, 3, 3, 3), 51, dtype=np.uint8)
    state = np.array([[0.2, 0.0]], dtype=np.float32)
    full, ablated = evaluator.evaluate(gt, tactile, state, sample_ids=np.array([13]))
    # full shift .2 + 4*.2 = 1; no-tactile shift .2; no-state shift .8.
    np.testing.assert_allclose(full.x_base, 0.0, atol=1e-6)
    np.testing.assert_allclose(ablated["tactile"].x_base, 0.8, atol=1e-6)
    np.testing.assert_allclose(ablated["state"].x_base, 0.2, atol=1e-6)
    np.testing.assert_allclose(full.log_likelihood - ablated["tactile"].log_likelihood, 0.64, atol=1e-6)
    np.testing.assert_allclose(full.log_likelihood - ablated["state"].log_likelihood, 0.04, atol=1e-6)
    with pytest.raises(ValueError, match="requires raw"):
        evaluator.evaluate(gt, np.ones((1, 2, 4, 3)), state, sample_ids=np.array([13]))


@pytest.mark.parametrize("raw_images", [False, True])
def test_real_frs_decoder_jvp_and_condition_path(raw_images):
    from train_smolvla_frs.utils.model import DecoderConfig, TactileConditionedFlowDecoder

    config = DecoderConfig(
        action_dim=2,
        action_horizon=2,
        tactile_window=2,
        resnet_embedding_dim=4,
        gru_hidden_dim=4,
        model_dim=8,
        depth=1,
        num_heads=2,
        state_dim=2,
        state_conditioning=True,
        tactile_encoder_trainable=raw_images,
        tactile_image_size=16,
    )
    model = TactileConditionedFlowDecoder(config, rngs=nnx.Rngs(0))
    evaluator = FRSLikelihoodEvaluator(model, num_steps=2, hutchinson_samples=1)
    gt = jnp.ones((1, 2, 2), dtype=jnp.float32)
    tactile = jnp.full((1, 2, 4, 16, 16, 3), 128, dtype=jnp.uint8) if raw_images else jnp.ones((1, 2, 4, 4))
    full, ablated = evaluator.evaluate(
        gt,
        tactile,
        jnp.array([[0.1, 0.3]]),
        sample_ids=jnp.array([10]),
    )
    assert set(ablated) == {"tactile", "state"}
    for result in (full, *ablated.values()):
        assert result.x_base.shape == gt.shape
        assert np.isfinite(result.log_likelihood).all()
        np.testing.assert_allclose(result.log_likelihood, result.log_p_base + result.divergence_integral)


@pytest.mark.parametrize("settings", [{"num_steps": 0}, {"hutchinson_samples": 0}, {"ode_solver": "bad"}])
def test_invalid_settings(settings):
    options = {"num_steps": 2, **settings}
    with pytest.raises(ValueError):
        integrate_gt_to_base(lambda x, t: x, jnp.ones((1, 1, 1)), **options)
