from __future__ import annotations

import copy
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import jax.numpy as jnp
import jax
from flax import nnx
import numpy as np
import pytest

from train_pi05_frs.tools.prepare_single_hand_ablation import build_configs
from train_pi05_frs.tools.train_frs import load_config, validate_config
from train_pi05_frs.tools.evaluate_single_hand_ablation import validate_external_provenance
from train_pi05_frs.utils import model as model_module
from train_pi05_frs.utils.ablation_analysis import action_metrics, paired_episode_comparisons, summarize
from train_pi05_frs.utils.objective_schema import (
    composite_gated_objective_metadata, validate_composite_gated_objective_metadata,
)


def test_ablation_changes_only_its_declared_loss(monkeypatch):
    endpoints = []
    gt = jnp.ones((3, 2, 10)).at[..., 9].set(3.)
    vla = jnp.zeros_like(gt)
    decoded = jnp.full_like(gt, .8)

    def fake_flow(model, x, target, t, tactile, **kwargs):
        endpoints.append(np.asarray(target))
        return jnp.mean(target ** 2, axis=(1, 2))

    monkeypatch.setattr(model_module, "flow_matching_loss_per_sample", fake_flow)
    monkeypatch.setattr(model_module, "decode_actions", lambda *args, **kwargs: decoded)
    args = (None, vla, gt, vla, jnp.ones(3) * .5, None, jnp.array([.1, .5, .9]))
    kwargs = dict(gate_lambda=0., use_composite_endpoint=True, aux_decode_weight=4.,
                  low_gate_safety_weight=.5, low_gate_safety_margin=.03, rank_weight=4., repair_weight=2.)
    full = model_module.gated_loss_components_per_sample(*args, **kwargs)
    no_decode = model_module.gated_loss_components_per_sample(*args, **{**kwargs, "aux_decode_weight": 0.})
    gt_endpoint = model_module.gated_loss_components_per_sample(*args, **kwargs, composite_fm_target="gt")
    np.testing.assert_allclose(endpoints[0][:, 0, 0], [0, .5, 1], atol=1e-6)
    np.testing.assert_array_equal(endpoints[0][..., 9], 0)
    np.testing.assert_array_equal(endpoints[2], gt)  # Includes the GT gripper.
    np.testing.assert_array_equal(no_decode["decode"], 0)
    assert float(full["decode"].sum()) > 0
    for key in full:
        if key != "decode":
            np.testing.assert_allclose(full[key], no_decode[key])
        if key != "composite_fm":
            np.testing.assert_allclose(full[key], gt_endpoint[key])


def test_objective_metadata_prevents_resuming_a_different_endpoint():
    standard = {"loss_mode": "composite_gated", **composite_gated_objective_metadata()}
    ablated = {"loss_mode": "composite_gated", **composite_gated_objective_metadata(fm_target="gt")}
    validate_composite_gated_objective_metadata(standard)
    validate_composite_gated_objective_metadata(ablated, fm_target="gt")
    with pytest.raises(ValueError, match="endpoint_policy"):
        validate_composite_gated_objective_metadata(standard, fm_target="gt")
    with pytest.raises(ValueError, match="endpoint_policy"):
        validate_composite_gated_objective_metadata(ablated)


def test_gt_endpoint_reaches_compiled_optimizer_step():
    config = model_module.DecoderConfig(
        action_dim=10, action_horizon=2, tactile_window=1, gru_hidden_dim=8,
        resnet_embedding_dim=4, model_dim=8, depth=1, num_heads=2, num_tactile_tokens=2,
    )
    model = model_module.TactileConditionedFlowDecoder(config, rngs=nnx.Rngs(42))
    optimizer = model_module.make_optimizer(model, learning_rate=1e-4, weight_decay=0.)
    x_base = jnp.zeros((3, 2, 10)); gt = jnp.ones_like(x_base)
    tactile = jnp.zeros((3, 1, 2, 4)); key = jax.random.key(42)
    time_key, _ = jax.random.split(key)
    t = jax.random.uniform(time_key, (3,))
    expected = jnp.mean(model_module.flow_matching_loss_per_sample(model, x_base, gt, t, tactile))
    loss, components = model_module.train_step(
        model, optimizer, x_base, gt, -gt, tactile, jnp.array([.1, .5, .9]), key,
        loss_mode="composite_gated", composite_fm_target="gt", aux_decode_weight=0.,
    )
    np.testing.assert_allclose(loss, expected, rtol=1e-5)
    np.testing.assert_allclose(components["composite_fm"], expected, rtol=1e-5)
    assert int(optimizer.step[...]) == 1


@pytest.mark.parametrize("loss_profile", ("original", "fm_decode"))
def test_configs_share_training_data_and_initialization(tmp_path, loss_profile):
    base = load_config(Path(__file__).resolve().parents[1] / "configs/train_pi05_frs_right.yaml")
    configs = build_configs(base, output_root=tmp_path, checkpoint=tmp_path / "vla",
                            norm_asset="insert_0102_train90", train_root=tmp_path / "insert_02",
                            eval_root=tmp_path / "insert_01", encoder=tmp_path / "encoder", epochs=30, seed=42,
                            loss_profile=loss_profile)
    if loss_profile == "fm_decode":
        for config in configs.values():
            for key in ("low_gate_safety_weight", "rank_weight", "repair_weight"):
                assert config["frs_training"][key] == 0.0
    for name in ("no_decode", "gt_endpoint"):
        changed = copy.deepcopy(configs[name])
        reference = configs["full"]
        for key in ("output", "aux_decode_weight", "composite_fm_target"):
            changed["frs_training"][key] = reference["frs_training"][key]
        assert changed == reference
    assert configs["full"]["datasets"][0]["repo_id"] == "KaiyueChen/insert_02"
    assert configs["external"]["datasets"][0]["repo_id"] == "KaiyueChen/insert_01"
    assert configs["external"]["action_cache"]["root"] != configs["full"]["action_cache"]["root"]
    invalid = copy.deepcopy(configs["gt_endpoint"])
    invalid["frs_training"]["loss_mode"] = "gt"
    with pytest.raises(ValueError, match="requires composite_gated"):
        validate_config(invalid, check_paths=False)


@pytest.mark.parametrize("fm_target,decode_weight", (("gated", 4.), ("gated", 0.), ("gt", 4.)))
def test_fm_decode_profile_excludes_removed_objectives(monkeypatch, fm_target, decode_weight):
    """The disabled penalties never execute; the no-decode run uses FM alone."""
    def forbidden(*args, **kwargs):
        pytest.fail("Removed auxiliary loss must not be evaluated")

    for name in ("low_gate_safety_loss_per_sample", "gate_preference_ranking_loss_per_sample",
                 "high_gate_repair_loss_per_sample"):
        monkeypatch.setattr(model_module, name, forbidden)
    decode_calls = []
    def fake_decode(*args, **kwargs):
        decode_calls.append(1)
        return jnp.full((3, 2, 10), .8)

    monkeypatch.setattr(model_module, "decode_actions", fake_decode)
    monkeypatch.setattr(model_module, "flow_matching_loss_per_sample",
                        lambda model, x, target, *args, **kwargs: jnp.mean(target ** 2, axis=(1, 2)))
    vla = jnp.zeros((3, 2, 10))
    components = model_module.gated_loss_components_per_sample(
        None, vla, jnp.ones_like(vla), vla, jnp.full(3, .5), None, jnp.array([.1, .5, .9]),
        gate_lambda=0., use_composite_endpoint=True, composite_fm_target=fm_target,
        aux_decode_weight=decode_weight, low_gate_safety_weight=0., rank_weight=0., repair_weight=0.,
    )
    for key in ("low_safety", "rank", "repair", "gt_fm", "vla_fm"):
        np.testing.assert_array_equal(components[key], 0.)
    np.testing.assert_allclose(sum(components.values()), components["composite_fm"] + components["decode"])
    assert len(decode_calls) == int(decode_weight != 0.)


def test_preference_and_gain_distinguish_rank_from_repair():
    vla = np.zeros((3, 2, 10)); gt = np.ones_like(vla)
    prediction = np.stack([vla[0], gt[0], 3 * gt[0]])
    prediction[..., 9] = 999  # Gripper cannot affect arm9 metrics.
    metrics = action_metrics(prediction, gt, vla, np.array([.3, .5, .7]), dimensions=9)
    np.testing.assert_array_equal(metrics["region"], ["low", "mid", "high"])
    np.testing.assert_allclose(metrics["preference_delta"], [1, -1, -5])
    np.testing.assert_allclose(metrics["gt_gain"], [0, 1, -3])
    groups, rows = summarize(metrics, np.array([0, 1, 2]))
    assert [g["samples"] for g in groups] == [1, 1, 1]
    differences = paired_episode_comparisons({"full": rows, "no_decode": rows})
    assert all(row["variant_minus_full"] == 0 for row in differences)
    assert all(row["ci_low"] is None for row in differences)  # One episode is not a CI.


def test_all10_metrics_include_raw_gripper_error():
    gt = np.zeros((2, 3, 10), dtype=np.float32)
    prediction = gt.copy()
    prediction[..., 9] = 10.
    arm9 = action_metrics(prediction, gt, gt, np.array([.1, .9]), dimensions=9)
    all10 = action_metrics(prediction, gt, gt, np.array([.1, .9]), dimensions=10)
    default = action_metrics(prediction, gt, gt, np.array([.1, .9]))
    np.testing.assert_array_equal(default["mse_gt"], all10["mse_gt"])
    np.testing.assert_array_equal(arm9["mse_gt"], 0.)
    np.testing.assert_allclose(all10["mse_gt"], 10.)  # 100 / 10, not 100 / 9.
    np.testing.assert_allclose(all10["mse_vla"], 10.)
    np.testing.assert_allclose(all10["gt_gain"], -10.)
    with pytest.raises(ValueError, match="9 or 10"):
        action_metrics(prediction, gt, gt, np.array([.1, .9]), dimensions=8)


def test_external_evaluation_rejects_seen_data_and_vla_mismatch():
    training = dict(gate_tau=.4, gate_temperature=.1, tactile_window_divisor=5, history_stride=3)
    config = {"frs_training": training}
    provenance = dict(dataset_repo_id="KaiyueChen/insert_02", checkpoint_fingerprint="same",
                      norm_stats_asset_id="insert_0102_train90", use_quantile_norm=True,
                      action_dim=10, action_horizon=50, camera_map={"right_wrist_0_rgb": "camera1"},
                      model_sample_steps=10, reverse_solver="slerpflow", reverse_steps=50)
    extra = {**training, "cache_configuration": {"sources": [{"configuration": provenance}]}}
    external = {"configuration": {**provenance, "dataset_repo_id": "KaiyueChen/insert_01"}}
    validate_external_provenance(extra, config, external)
    with pytest.raises(ValueError, match="was used to train"):
        validate_external_provenance(extra, config, {"configuration": provenance})
    external["configuration"]["checkpoint_fingerprint"] = "task4"
    with pytest.raises(ValueError, match="checkpoint_fingerprint"):
        validate_external_provenance(extra, config, external)


def test_training_provenance_rejects_different_records_or_configuration():
    from train_pi05_frs.tools.evaluate_single_hand_ablation import validate_training_provenance
    training = dict(gate_tau=.4, gate_temperature=.1, tactile_window_divisor=5, history_stride=3)
    provenance = {"dataset_repo_id": "KaiyueChen/insert_02", "frame_stride": 5}
    extra = {**training, "cache_records_sha256": "same-records",
             "cache_configuration": {"sources": [{"configuration": provenance}]}}
    validate_training_provenance(extra, {"frs_training": training}, {"configuration": provenance},
                                 records_sha256="same-records")
    with pytest.raises(ValueError, match="records differ"):
        validate_training_provenance(extra, {"frs_training": training}, {"configuration": provenance},
                                     records_sha256="other-records")
    with pytest.raises(ValueError, match="configuration differs"):
        validate_training_provenance(extra, {"frs_training": training},
                                     {"configuration": {**provenance, "frame_stride": 1}},
                                     records_sha256="same-records")


@pytest.mark.parametrize("evaluation_set", ("external", "train", "val"))
@pytest.mark.parametrize("skip_episode_plots", (False, True))
@pytest.mark.parametrize("supervision_ablation", ("endpoint", "all_gt"))
def test_evaluator_saves_only_selected_samples_and_labeled_figures(tmp_path, monkeypatch, evaluation_set, skip_episode_plots, supervision_ablation, loss_action_dim=None):
    import yaml
    import train_pi05_frs.pi05_cache.cache as cache_module
    import train_pi05_frs.utils.checkpoint as checkpoint_module
    import train_pi05_frs.utils.data as data_module
    from train_pi05_frs.tools.evaluate_single_hand_ablation import evaluate
    from train_pi05_frs.tools.prepare_single_hand_ablation import VARIANTS

    base = load_config(Path(__file__).resolve().parents[1] / "configs/train_pi05_frs_right.yaml")
    base["model"]["action_horizon"] = 2
    base["frs_training"]["tactile_window_divisor"] = 1
    config = build_configs(base, output_root=tmp_path, checkpoint=tmp_path / "vla",
                          norm_asset="stats", train_root=tmp_path / "insert_02",
                          eval_root=tmp_path / "insert_01", encoder=tmp_path / "encoder",
                          epochs=30, seed=42, supervision_ablation=supervision_ablation)
    scope = "arm9" if loss_action_dim == 9 else "all10"
    if loss_action_dim is not None:
        from train_pi05_frs.tools.prepare_uniform_ablation import build_uniform_configs
        uniform = build_uniform_configs(config["full"], root=tmp_path)
        for name in VARIANTS:
            config[name] = uniform[f"{scope}/{name}"]
        config["external"]["frs_training"] = dict(config["full"]["frs_training"])
    (tmp_path / "configs").mkdir()
    for name, value in config.items():
        (tmp_path / "configs" / f"{name}.yaml").write_text(yaml.safe_dump(value))
    norm_root = tmp_path / "vla/assets/stats"
    norm_root.mkdir(parents=True)
    (norm_root / "norm_stats.json").write_text(json.dumps({"norm_stats": {"actions": {
        "mean": [0.] * 10, "std": [1.] * 10, "q01": [-1.] * 10, "q99": [1.] * 10,
    }}}))
    (tmp_path / "insert_01/meta").mkdir(parents=True)
    (tmp_path / "insert_01/meta/info.json").write_text(json.dumps({"fps": 30}))
    (tmp_path / "insert_02/meta").mkdir(parents=True)
    (tmp_path / "insert_02/meta/info.json").write_text(json.dumps({"fps": 30}))
    provenance = dict(dataset_repo_id="KaiyueChen/insert_02", checkpoint_fingerprint="same",
                      norm_stats_asset_id="stats", use_quantile_norm=True,
                      action_dim=10, action_horizon=2, camera_map=base["model"]["camera_map"],
                      model_sample_steps=10, reverse_solver="slerpflow", reverse_steps=50)
    metadata = {}
    for number, (name, intervention) in enumerate(VARIANTS.items()):
        path = tmp_path / "runs" / name / "best"
        path.mkdir(parents=True)
        extra = {**config[name]["frs_training"],
                 **composite_gated_objective_metadata(
                     fm_target=config[name]["frs_training"].get("composite_fm_target", "gated"),
                     decode_target=config[name]["frs_training"].get("composite_decode_target", "gated"),
                     loss_action_dim=loss_action_dim, supervision_mode=config[name]["frs_training"].get("supervision_mode")),
                 "cache_configuration": {"sources": [{"configuration": provenance}]},
                 "cache_records_sha256": "same-records"}
        metadata[name] = {"epoch": 30, "extra_metadata": extra}
        (path / "checkpoint.json").write_text(json.dumps(metadata[name]))

    class FakePairs:
        def __init__(self, *args, **kwargs):
            self.manifest = {"action_horizon": 2, "action_dim": 10, "state_dim": 7, "sample_count": 6,
                             "records_sha256": "same-records"}
            self.sources = [SimpleNamespace(manifest={"configuration": {
                **provenance, "dataset_repo_id": "KaiyueChen/insert_01" if evaluation_set == "external" else "KaiyueChen/insert_02",
            }})]

        def __len__(self):
            return 6

        def metadata_values(self, indices, key):
            return np.asarray(indices) if key == "dataset_index" else np.asarray(indices) // 3

        def indices(self, split):
            return np.array([0, 2, 4] if split == "train" else [1, 3, 5])

    class FakeConditioner:
        def __init__(self, *args, **kwargs):
            self._episode_starts = [np.array([0, 3])]

        def batches(self, split, **kwargs):
            if evaluation_set != "external":
                assert split == evaluation_set  # Never leak samples across the selected split.
            indices = np.array([0, 2, 4] if split == "train" else [1, 3, 5])
            zeros = np.zeros((3, 2, 10), dtype=np.float32)
            yield indices, zeros, zeros + .1, zeros + 1., np.zeros((3, 7)), np.zeros((3, 2, 2, 4))

        def tactile_change_for_cache_indices(self, indices, tokens):
            return np.array([0., .4, .8, 0., .4, .8])[indices]

        def close(self):
            pass

    monkeypatch.setattr(cache_module, "MultiCachedPairs", FakePairs)
    monkeypatch.setattr(data_module, "CachedTactileEmbeddingBatches", FakeConditioner)
    monkeypatch.setattr(checkpoint_module, "load_checkpoint", lambda path: (
        SimpleNamespace(config=SimpleNamespace(action_horizon=2, action_dim=10)), metadata[path.parent.name],
    ))
    def fake_decode(decoder, x, tactile, **kw):
        assert kw.get("action_dimensions") == loss_action_dim
        result = np.asarray(x) + .7
        result[..., 9] = 3.
        return result

    monkeypatch.setattr(model_module, "decode_actions", fake_decode)
    args = argparse.Namespace(experiment_root=tmp_path, output_dir=None, snapshot="best", batch_size=3,
                              evaluation_set=evaluation_set, skip_episode_plots=skip_episode_plots)
    output = evaluate(args)
    expected_indices = {"train": np.array([0, 2, 4]), "val": np.array([1, 3, 5]), "external": np.arange(6)}[evaluation_set]
    status = json.loads((output / "status.json").read_text())
    assert status["sample_count"] == len(expected_indices)
    assert status["training_observations"] == (evaluation_set == "train")
    assert status["included_cache_splits"] == (["train", "val"] if evaluation_set == "external" else [evaluation_set])
    np.testing.assert_array_equal(np.load(output / "inputs/dataset_index.npy"), expected_indices)
    np.testing.assert_array_equal(np.load(output / "inputs/cache_index.npy"), expected_indices)
    for name in VARIANTS:
        raw = np.load(output / name / "raw_predictions.npy")
        np.testing.assert_allclose(raw[..., :9], .7)
        np.testing.assert_allclose(raw[..., 9], 3.)
        executed = np.load(output / name / "executed_predictions.npy")
        np.testing.assert_allclose(executed[..., :9], .7)
        np.testing.assert_allclose(executed[..., 9], 3. if loss_action_dim == 10 else .1)
        import csv
        excluded_scope = "all10" if loss_action_dim == 9 else "arm9"
        assert not (output / name / f"metrics_{excluded_scope}").exists()
        for scope, expected in ((scope, .09 if loss_action_dim == 9 else .481),):
            metric_root = output / name / f"metrics_{scope}"
            with (metric_root / "per_sample.csv").open() as handle:
                rows = list(csv.DictReader(handle))
            assert len(rows) == len(expected_indices)
            np.testing.assert_array_equal([int(row["cache_index"]) for row in rows], expected_indices)
            np.testing.assert_allclose([float(row["mse_gt"]) for row in rows], expected, rtol=1e-5)
    assert not (output / "plots" / excluded_scope).exists()
    assert not (output / f"metrics_{excluded_scope}").exists()
    assert json.loads((output / "status.json").read_text())["metric_scopes"] == {scope: loss_action_dim or 10}
    for scope, dimension in ((scope, loss_action_dim or 10),):
        assert len(list((output / "plots" / scope / "episodes").glob("*.png"))) == (0 if skip_episode_plots else 2)
        assert status["episode_plots"] == (not skip_episode_plots)
        svg = output / "plots" / scope / "gate_region_comparison.svg"
        assert f"{dimension}D" in svg.read_text()
        if evaluation_set == "train":
            assert "TRAIN split" in svg.read_text()
        elif evaluation_set == "val":
            assert "VAL split" in svg.read_text()
        assert (output / f"metrics_{scope}/paired_episode_comparisons.csv").is_file()
    with pytest.raises(FileExistsError):
        evaluate(args)


@pytest.mark.parametrize("dimensions", [9, 10])
def test_uniform_evaluator_matches_training_dimensions(tmp_path, monkeypatch, dimensions):
    test_evaluator_saves_only_selected_samples_and_labeled_figures(
        tmp_path, monkeypatch, "train", True, "all_gt", loss_action_dim=dimensions,
    )
