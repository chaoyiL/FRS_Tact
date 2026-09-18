"""The all-GT ablation removes Gate/VLA dependence from every training loss."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from train_pi05_frs.tools.prepare_single_hand_ablation import build_configs
from train_pi05_frs.tools.train_frs import load_config, validate_config
from train_pi05_frs.train import _validate_resume_loss_objective
from train_pi05_frs.utils import model as model_module
from train_pi05_frs.utils.objective_schema import composite_gated_objective_metadata


def test_all_gt_losses_ignore_gate_and_vla_and_include_gripper(monkeypatch):
    targets = []
    gt = jnp.ones((3, 2, 10)).at[..., 9].set(3.0)
    decoded = jnp.full_like(gt, 0.8)

    def flow(model, x, target, *args, **kwargs):
        targets.append(np.asarray(target))
        return jnp.mean(target ** 2, axis=(1, 2))

    def forbidden(*args, **kwargs):
        pytest.fail("Gate-specific loss was evaluated in the all-GT ablation")

    monkeypatch.setattr(model_module, "flow_matching_loss_per_sample", flow)
    monkeypatch.setattr(model_module, "decode_actions", lambda *args, **kwargs: decoded)
    for name in ("low_gate_safety_loss_per_sample", "gate_preference_ranking_loss_per_sample",
                 "high_gate_repair_loss_per_sample"):
        monkeypatch.setattr(model_module, name, forbidden)
    outputs = []
    for gates, vla in ((jnp.array([0.0, 0.5, 1.0]), jnp.zeros_like(gt)),
                       (jnp.array([1.0, 0.0, 0.5]), jnp.full_like(gt, -100.0))):
        outputs.append(model_module.gated_loss_components_per_sample(
            None, jnp.zeros_like(gt), gt, vla, jnp.full(3, 0.5), None, gates,
            gate_lambda=0.0, use_composite_endpoint=True, composite_fm_target="gt",
            composite_decode_target="gt", aux_decode_weight=4.0,
            low_gate_safety_weight=0.0, rank_weight=0.0, repair_weight=0.0,
        ))
    for target in targets:
        np.testing.assert_array_equal(target, gt)
    np.testing.assert_allclose(outputs[0]["decode"], 2.08, rtol=1e-6)
    for key in outputs[0]:
        np.testing.assert_array_equal(outputs[0][key], outputs[1][key])
        if key not in ("composite_fm", "decode"):
            np.testing.assert_array_equal(outputs[0][key], 0)


def test_all_gt_compiled_update_matches_plain_gt_training():
    config = model_module.DecoderConfig(
        action_dim=10, action_horizon=2, tactile_window=1, gru_hidden_dim=8,
        resnet_embedding_dim=4, model_dim=8, depth=1, num_heads=2, num_tactile_tokens=2,
    )
    models = [model_module.TactileConditionedFlowDecoder(config, rngs=nnx.Rngs(42)) for _ in range(2)]
    x = jnp.zeros((2, 2, 10))
    gt = jnp.ones_like(x).at[..., 9].set(2.0)
    tactile = jnp.zeros((2, 1, 2, 4))
    losses = []
    modes = ({"loss_mode": "gt"},
             {"loss_mode": "composite_gated", "composite_fm_target": "gt", "composite_decode_target": "gt"})
    for index, (model, mode) in enumerate(zip(models, modes, strict=True)):
        optimizer = model_module.make_optimizer(model, learning_rate=1e-4, weight_decay=0.0)
        loss, components = model_module.train_step(
            model, optimizer, x, gt, jnp.full_like(x, index * 100.0), tactile,
            jnp.array([0.1, 0.9]) if index == 0 else jnp.array([0.9, 0.1]), jax.random.key(7),
            **mode, aux_decode_weight=4.0, aux_decode_steps=2,
            low_gate_safety_weight=0.0, rank_weight=0.0, repair_weight=0.0,
        )
        losses.append(loss)
        assert int(optimizer.step[...]) == 1
        for key in ("low_safety", "rank", "repair"):
            np.testing.assert_array_equal(components[key], 0)
    np.testing.assert_allclose(losses[0], losses[1], rtol=1e-6)
    for left, right in zip(jax.tree.leaves(nnx.state(models[0], nnx.Param)),
                           jax.tree.leaves(nnx.state(models[1], nnx.Param)), strict=True):
        np.testing.assert_allclose(left, right, rtol=1e-6, atol=1e-7)


def test_resume_rejects_the_old_gt_endpoint_objective():
    extra = {"loss_mode": "composite_gated", "aux_decode_weight": 4.0,
             **composite_gated_objective_metadata(fm_target="gt")}
    with pytest.raises(ValueError, match="decode_policy"):
        _validate_resume_loss_objective(
            {"extra_metadata": extra}, loss_mode="composite_gated", action_dim=10,
            composite_fm_target="gt", composite_decode_target="gt", aux_decode_weight=4.0,
        )
    extra.update(composite_gated_objective_metadata(fm_target="gt", decode_target="gt"))
    _validate_resume_loss_objective(
        {"extra_metadata": extra}, loss_mode="composite_gated", action_dim=10,
        composite_fm_target="gt", composite_decode_target="gt", aux_decode_weight=4.0,
    )


def test_all_gt_configs_keep_the_two_controls_unchanged(tmp_path):
    base = load_config(Path(__file__).resolve().parents[1] / "configs/train_pi05_frs_right.yaml")
    kwargs = dict(output_root=tmp_path, checkpoint=tmp_path / "vla", norm_asset="stats",
                  train_root=tmp_path / "train", eval_root=tmp_path / "eval",
                  encoder=tmp_path / "encoder", epochs=30, seed=42)
    original = build_configs(base, **kwargs)
    ablated = build_configs(base, **kwargs, supervision_ablation="all_gt")
    for variant in ("full", "no_decode", "external"):
        assert ablated[variant] == original[variant]
    training = ablated["gt_endpoint"]["frs_training"]
    assert training["composite_fm_target"] == training["composite_decode_target"] == "gt"
    assert training["aux_decode_weight"] == 4.0
    for key in ("low_gate_safety_weight", "rank_weight", "repair_weight"):
        assert training[key] == 0.0
    training["composite_fm_target"] = "gated"
    with pytest.raises(ValueError, match="requires composite_fm_target=gt"):
        validate_config(ablated["gt_endpoint"], check_paths=False)
