"""Numerical and gradient contracts for matched 9D/10D ablations."""
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from train_pi05_frs.utils import model as m
from train_pi05_frs.utils.objective_schema import composite_gated_objective_metadata
from train_pi05_frs.train import _validate_resume_loss_objective
from train_pi05_frs.tools.train_frs import load_config, validate_config


class CoupledVelocity(nnx.Module):
    """Tail input influences the arm unless the flow projection is applied."""
    def __init__(self):
        self.velocity = nnx.Param(jnp.full((10,), 3.0))

    def encode_condition(self, tactile, state=None, state_keep_mask=None):
        return jnp.zeros((tactile.shape[0], 1))

    def velocity_from_condition(self, x, t, condition):
        return jnp.broadcast_to(self.velocity[...], x.shape) + .01 * jnp.sum(x, axis=-1, keepdims=True)

    def __call__(self, x, t, tactile, **kwargs):
        return self.velocity_from_condition(x, t, None)


def components(model, dimensions, mode="tactile_adaptive", solver="fireflow", tail=0., vla_value=1., gates=None):
    x = jnp.zeros((3, 2, 10)).at[..., 9].set(tail)
    gt = jnp.zeros_like(x).at[..., 9].set(tail * 2)
    vla = jnp.full_like(x, vla_value).at[..., 9].add(tail * 3)
    return m.gated_loss_components_per_sample(
        model, x, gt, vla, jnp.full((3,), .5), jnp.zeros((3, 1, 2, 4)),
        jnp.array([.1, .5, .9]) if gates is None else gates,
        gate_lambda=0., use_composite_endpoint=True, loss_action_dim=dimensions,
        supervision_mode=mode, aux_decode_weight=4., aux_decode_steps=2,
        aux_decode_solver=solver, low_gate_safety_weight=.5 if mode != "gt" else 0.,
        rank_weight=4. if mode != "gt" else 0., repair_weight=2. if mode != "gt" else 0.,
    )


@pytest.mark.parametrize("solver", ["euler", "fireflow"])
def test_arm9_excludes_gripper_inputs_targets_and_gradients(solver):
    model = CoupledVelocity()
    left = components(model, 9, solver=solver)
    right = components(model, 9, solver=solver, tail=100.)
    for name in left:
        np.testing.assert_allclose(left[name], right[name], rtol=1e-6)
    for name in ("composite_fm", "decode", "low_safety", "rank", "repair"):
        grad = nnx.grad(lambda candidate: components(candidate, 9, solver=solver)[name].mean())(model)
        assert float(grad.velocity.value[9]) == 0.
        assert np.any(np.asarray(grad.velocity.value[:9]) != 0.)


@pytest.mark.parametrize("solver", ["euler", "fireflow"])
def test_all10_every_enabled_loss_constrains_gripper(solver):
    model = CoupledVelocity()
    for name in ("composite_fm", "decode", "low_safety", "rank", "repair"):
        grad = nnx.grad(lambda candidate: components(candidate, 10, solver=solver)[name].mean())(model)
        assert abs(float(grad.velocity.value[9])) > 1e-6, name


@pytest.mark.parametrize("dimensions", [9, 10])
def test_gt_every_loss_and_gradient_independent_of_gate_and_vla(dimensions):
    model = CoupledVelocity()
    kwargs = dict(dimensions=dimensions, mode="gt")
    def loss(candidate, alternate):
        return components(candidate, **kwargs, vla_value=-100. if alternate else 1.,
                          gates=jnp.array([.95, .02, .4]) if alternate else None)
    left, right = loss(model, False), loss(model, True)
    for name in left:
        np.testing.assert_array_equal(left[name], right[name])
    for name in ("low_safety", "rank", "repair"):
        np.testing.assert_array_equal(left[name], 0.)
    gradients = [nnx.grad(lambda c: sum(x.mean() for x in loss(c, alt).values()))(model) for alt in (False, True)]
    np.testing.assert_array_equal(gradients[0].velocity.value, gradients[1].velocity.value)


@pytest.mark.parametrize("dimensions", [9, 10])
def test_uniform_contract_rejects_mixed_policies_and_old_resume(dimensions):
    base = load_config(Path(__file__).resolve().parents[1] / "configs/train_pi05_frs_right.yaml")
    training = base["frs_training"]
    training.update(loss_action_dim=dimensions, supervision_mode="gt",
                    low_gate_safety_weight=0., rank_weight=0., repair_weight=0.)
    validate_config(base, check_paths=False)
    training["rank_weight"] = 1.
    with pytest.raises(ValueError, match="weights all zero"):
        validate_config(base, check_paths=False)
    training["rank_weight"] = 0.
    training["composite_fm_target"] = "gt"
    with pytest.raises(ValueError, match="switches are forbidden"):
        validate_config(base, check_paths=False)
    old = {"extra_metadata": {"loss_mode": "composite_gated", **composite_gated_objective_metadata()}}
    with pytest.raises(ValueError, match="loss_objective_version"):
        _validate_resume_loss_objective(old, loss_mode="composite_gated", action_dim=10,
                                       loss_action_dim=dimensions, supervision_mode="gt")


@pytest.mark.parametrize("dimensions", [9, 10])
def test_uniform_contract_reaches_compiled_optimizer_update(dimensions):
    config = m.DecoderConfig(action_dim=10, action_horizon=2, tactile_window=1,
        gru_hidden_dim=8, resnet_embedding_dim=4, model_dim=8, depth=1, num_heads=2, num_tactile_tokens=2)
    model = m.TactileConditionedFlowDecoder(config, rngs=nnx.Rngs(42))
    optimizer = m.make_optimizer(model, learning_rate=1e-4, weight_decay=0.)
    x = jnp.zeros((2, 2, 10))
    total, _ = m.train_step(model, optimizer, x, jnp.ones_like(x), x,
        jnp.zeros((2, 1, 2, 4)), jnp.array([.1, .9]), jax.random.key(7),
        loss_mode="composite_gated", loss_action_dim=dimensions, supervision_mode="gt",
        aux_decode_weight=4., aux_decode_steps=2, aux_decode_solver="fireflow")
    assert np.isfinite(total)
    assert int(optimizer.step[...]) == 1


def test_six_configs_only_differ_in_declared_loss_controls(tmp_path):
    from train_pi05_frs.tools.prepare_uniform_ablation import build_uniform_configs
    base = load_config(Path(__file__).resolve().parents[1] / "configs/train_pi05_frs_right.yaml")
    configs = build_uniform_configs(base, root=tmp_path)
    assert len(configs) == 6
    reference = configs["arm9/full"]
    for key, config in configs.items():
        scope, variant = key.split("/")
        training = config["frs_training"]
        assert training["epochs"] == 20 and training["resume"] is False
        assert training["loss_action_dim"] == (9 if scope == "arm9" else 10)
        assert training["supervision_mode"] == ("gt" if variant == "gt_endpoint" else "tactile_adaptive")
        assert not any(k in training for k in ("composite_fm_target", "composite_decode_target"))
        for section in ("datasets", "model", "norm_stats", "action_cache", "tactile_embedding_cache"):
            assert config[section] == reference[section]
        for field in ("seed", "batch_size", "learning_rate", "weight_decay", "warmup_epochs", "aux_decode_steps", "aux_decode_solver"):
            assert training[field] == reference["frs_training"][field]


@pytest.mark.parametrize("dimensions", [9, 10])
def test_adaptive_policy_affects_every_enabled_term(dimensions):
    model = CoupledVelocity()
    left = components(model, dimensions)
    right = components(model, dimensions, gates=jnp.array([.9, .1, .5]))
    for name in ("composite_fm", "decode", "low_safety", "rank", "repair"):
        assert not np.allclose(left[name], right[name]), name


@pytest.mark.parametrize("dimensions", [9, 10])
def test_validation_and_selection_inputs_use_the_training_dimensions(monkeypatch, dimensions):
    from train_pi05_frs.utils import metrics as metrics_module
    class Conditioner:
        episode_baselines = {0: 1}
        def batches(self, *args, **kwargs):
            zeros = np.zeros((3, 2, 10), dtype=np.float32)
            yield np.arange(3), zeros, zeros + .1, zeros + 1., np.zeros((3, 7)), jnp.zeros((3, 1, 2, 4))
        def tactile_change_for_cache_indices(self, *args):
            return np.array([0., .4, .8])
    def decode(model, x, *args, **kwargs):
        assert kwargs["action_dimensions"] == dimensions
        return jnp.full_like(x, .7).at[..., 9].set(3.)
    def flow(model, x, target, *args, **kwargs):
        assert kwargs["action_dimensions"] == dimensions
        return jnp.mean(target[..., :dimensions] ** 2, axis=(1, 2))
    monkeypatch.setattr(metrics_module, "decode_actions", decode)
    monkeypatch.setattr(metrics_module, "flow_matching_loss_per_sample", flow)
    result = metrics_module.evaluate_split(
        None, Conditioner(), split="val", batch_size=3, num_steps=2, keep_predictions=True,
        loss_mode="composite_gated", loss_action_dim=dimensions, supervision_mode="gt",
        gate_tau=.4, gate_temperature=.1,
    )
    expected = .09 if dimensions == 9 else .481
    np.testing.assert_allclose(result.mse_gt, expected, rtol=1e-5)
    np.testing.assert_allclose(result.sample_mse_gt, expected, rtol=1e-5)
    np.testing.assert_allclose(result.high_gate_gain, .81 - expected, rtol=1e-5)
