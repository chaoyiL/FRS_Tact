"""TR-07 的消融训练、断点身份和部署配置。"""

import copy
import dataclasses
import json
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import jax
import numpy as np
import yaml
from flax import nnx

from deploy.pi05.deployment import make_server_config
from deploy.pi05.frs_inference.decoder_checkpoint import load_checkpoint as load_deployment_checkpoint
from deploy.pi05.frs_spec import SharedFRSSpec
from deploy.pi05.run_task import DEFAULT_CONFIG, load_task_config, prepare_task_config
from tools.benchmark_pi05_tacfrs_latency import DEFAULT_CONFIG as LATENCY_CONFIG
from tools.pi05_tacfrs_latency_backend import load_offline_config
from train.pi05_frs.tools.prepare_tr07_ablation import T3_FULL, prepare
from train.pi05_frs.tools.train_frs import DEFAULT_CONFIG as TRAIN_CONFIG, load_config, validate_config
from train.pi05_frs.training import _matches_checkpoint, _metadata
from train.pi05_frs.utils import checkpoint
from train.pi05_frs.utils.objective_schema import endpoint_weight, time_alignment
from utils.reversal import REVERSE_STEPS, require_reverse_steps
from utils.tacfrs import TRSpec, TR_VARIANTS, checkpoint_extra
from utils.tr_decoder import DecoderConfig, TactileConditionedFlowDecoder


class TaskDeploymentTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # 四任务、shared 与历史变体的权重按 9D 选择，不能依赖现场正在用的 T3 维度。
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.config_9d = Path(tmp.name) / "tacfrs.yaml"
        data = yaml.safe_load(DEFAULT_CONFIG.read_bytes())
        data["deploy"]["output_dim_per_arm"] = 9
        cls.config_9d.write_text(yaml.safe_dump(data))

    def test_t1_source_and_norm_stats_follow_policy_and_override(self):
        deploy = yaml.safe_load(DEFAULT_CONFIG.read_bytes())["deploy"]
        deploy["output_dim_per_arm"] = 9
        for policy in ("pi05", "residual", "gate", "shared"):
            with self.subTest(policy=policy):
                config = prepare_task_config(deploy, "T1", policy)
                source = Path(config["checkpoint"])
                expected = "pi05_task1_0902_8k" if policy == "shared" else "pi05_task1_0902_6k"
                self.assertEqual(source.name, expected)
                self.assertEqual(Path(config["norm_stats"]["dir"]), source / "assets")
                self.assertEqual(config["norm_stats"]["asset_id"], "pick_0102")
        override = Path("custom/pick")
        config = prepare_task_config(deploy, "T1", "shared", source_checkpoint=override)
        self.assertEqual(Path(config["checkpoint"]), override.absolute())
        self.assertEqual(Path(config["norm_stats"]["dir"]), override.absolute() / "assets")

    def test_offline_latency_uses_t3_shared_from_deployment_config(self):
        self.assertEqual(LATENCY_CONFIG, DEFAULT_CONFIG)
        offline = load_offline_config(self.config_9d.read_bytes())
        self.assertEqual(offline, load_task_config(self.config_9d, "T3", "shared"))
        self.assertEqual(offline["tr_version"], "shared-v1")
        self.assertIsNone(offline["frs"]["max_normalized_residual_abs"])
        deploy = yaml.safe_load(self.config_9d.read_bytes())["deploy"]
        deploy["output_dim_per_arm"] = 10
        with self.assertRaisesRegex(ValueError, "shared-v1 requires output_dim_per_arm=9"):
            prepare_task_config(deploy, "T3", "shared")

    def test_reversal_steps_are_shared_and_independent_of_horizon(self):
        self.assertEqual(REVERSE_STEPS, 15)
        raw = yaml.safe_load(TRAIN_CONFIG.read_bytes())
        self.assertEqual(raw["train"]["action_cache"]["reverse_steps"], REVERSE_STEPS)
        self.assertEqual(raw["deploy"]["frs"]["reverse_steps"], REVERSE_STEPS)
        for policy in ("residual", "gate", "shared"):
            config = load_task_config(self.config_9d, "T3", policy)
            self.assertEqual(config["frs"]["reverse_steps"], REVERSE_STEPS)
            self.assertEqual(config["model"]["action_horizon"], 50)
        training = load_config(T3_FULL)
        validate_config(training, check_paths=False)
        for invalid in (REVERSE_STEPS + 1, 0, True, float(REVERSE_STEPS), str(REVERSE_STEPS)):
            with self.subTest(invalid=invalid):
                training["action_cache"]["reverse_steps"] = invalid
                with self.assertRaisesRegex(ValueError, "reverse_steps"):
                    validate_config(training, check_paths=False)
                with self.assertRaisesRegex(ValueError, "reverse_steps"):
                    require_reverse_steps(invalid)

    def test_single_task_training_and_deployment_default_to_residual(self):
        training = load_config(TRAIN_CONFIG)
        validate_config(training, check_paths=False)
        deployment = load_task_config(DEFAULT_CONFIG, "T3")
        full = TRSpec("TR-07-residual", 1, 10)
        for config in (training, load_config(T3_FULL)):
            self.assertEqual(TRSpec.from_config(config), full)
            hp = config["frs_training"]
            self.assertTrue(time_alignment(full, hp))
            self.assertEqual(endpoint_weight(full, hp), 1.0)
        self.assertEqual(TRSpec.from_config(deployment), full)
        tasks = yaml.safe_load(DEFAULT_CONFIG.read_bytes())["deploy"]["tasks"]
        root = Path(tasks["T3"]["residual_10d_root"])
        self.assertEqual(Path(deployment["frs"]["checkpoint"]), root / "full/best")
        self.assertTrue(str(root).endswith("/TacFRS-TR07-residual-10d/T3"))
        self.assertEqual(Path(training["frs_training"]["output"]).name, "tr07_residual")

    def test_task_policy_defaults_to_residual(self):
        for task in ("T1", "T2", "T3", "T4"):
            with self.subTest(task=task):
                default = load_task_config(self.config_9d, task)
                self.assertEqual(default, load_task_config(self.config_9d, task, "residual"))
                self.assertEqual(default["tr_version"], "TR-07-residual")
                self.assertTrue(default["frs"]["checkpoint"].endswith(f"/{task}/residual/full/best"))
                gate = load_task_config(self.config_9d, task, "gate")
                self.assertEqual(gate["tr_version"], "TR-07-gate")
                self.assertTrue(gate["frs"]["checkpoint"].endswith(f"/{task}/gate/full/best"))
        for policy in ("tr04", "tr06"):
            with self.subTest(policy=policy), self.assertRaises(ValueError):
                load_task_config(self.config_9d, "T3", policy)

    def test_generic_vision_and_tr07_share_control_frequency(self):
        for task in ("T1", "T2", "T3", "T4"):
            for policy, hz in (("residual", 30), ("gate", 30), ("pi05", 30), ("shared", 10)):
                with self.subTest(task=task, policy=policy):
                    config = load_task_config(self.config_9d, task, policy)
                    msg = make_server_config(config, mode="pi05" if policy == "pi05" else "frs")
                    self.assertEqual(msg["control_frequency"], hz)
                    self.assertEqual((msg["steps_per_inference"], msg["action_horizon"]), (50, 50))
                    self.assertNotIn("tr_frequency", msg)

        deploy = yaml.safe_load(self.config_9d.read_bytes())["deploy"]
        deploy["control"]["tr_frequency"] = 0
        for policy in ("pi05", "residual", "gate"):
            with self.subTest(policy=policy), self.assertRaisesRegex(ValueError, "control_frequency"):
                prepare_task_config(deploy, "T3", policy)

    def test_manual_tilt_and_special_tasks_keep_independent_controls(self):
        deploy = yaml.safe_load(self.config_9d.read_bytes())["deploy"]
        deploy["control"].update(steps_per_inference=17, tr_frequency=24)
        for options, hz, steps in (({"manual_tilt": True}, 10, 17), ({"manual_tilt_only": True}, 30, 5)):
            with self.subTest(options=options):
                config = prepare_task_config(deploy, "T1", "pi05", **options)
                msg = make_server_config(config, mode="pi05")
                self.assertEqual((msg["control_frequency"], msg["steps_per_inference"]), (hz, steps))

        deploy["task"] = 1
        self.assertEqual(prepare_task_config(deploy, "T1", "pi05")["control"]["control_frequency"], 10)
        deploy["task1"] = dict(
            approach_translation_gain=1., right_approach_translation_gain=1.,
            translation_gain=1., rotation_gain=1., left_close_threshold=0.08,
            left_reopen_threshold=0.1, right_close_threshold=0.105, right_reopen_threshold=0.115,
        )
        self.assertEqual(prepare_task_config(deploy, "T1", "residual")["control"]["control_frequency"], 10)

    def test_reload_shared_controls_without_writing_task_files(self):
        source = yaml.safe_load(self.config_9d.read_text())
        deploy = source["deploy"]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tacfrs.yaml"
            for held, steps in ((True, 15), (False, 37)):
                deploy["control"].update(keep_gripper_open=held, steps_per_inference=steps, tr_frequency=24)
                expected_control = dict(deploy["control"])
                expected_control["control_frequency"] = expected_control.pop("tr_frequency")
                deploy["connection"]["port"] = 27123
                deploy["runtime"]["max_iterations"] = 4
                data = yaml.safe_dump(source)
                path.write_text(data)
                for task in ("T1", "T2", "T3", "T4"):
                    for policy in ("pi05", "gate", "residual"):
                        with self.subTest(task=task, policy=policy, held=held):
                            cfg = load_task_config(path, task, policy)
                            mode = "pi05" if policy == "pi05" else "frs"
                            wire = make_server_config(cfg, mode=mode)
                            self.assertEqual(cfg["control"], expected_control)
                            self.assertEqual(wire["control_frequency"], expected_control["control_frequency"])
                            self.assertEqual(cfg["connection"]["port"], 27123)
                            self.assertEqual(cfg["runtime"]["max_iterations"], 4)
                            self.assertEqual(wire["steps_per_inference"], steps)
                            self.assertEqual(wire["robot_action_dim"], 20 if task in ("T1", "T2") else 10)
                            self.assertEqual(wire["data_type"], "vision" if policy == "pi05" else "vitac")
                            self.assertEqual(cfg["norm_stats"]["asset_id"], deploy["tasks"][task]["asset_id"])
                            self.assertEqual(wire["language_prompt"], deploy["tasks"][task]["language_prompt"])
                            if mode == "frs":
                                self.assertEqual(cfg["tr_version"], "TR-07-gate" if policy == "gate" else "TR-07-residual")
                                self.assertTrue(cfg["frs"]["checkpoint"].endswith(f"/{task}/{policy}/full/best"))
                            else:
                                self.assertNotIn("tr_version", cfg)
                ablation = load_task_config(path, "T3", "residual", "state_only")
                self.assertEqual(ablation["control"], expected_control)
                self.assertEqual(path.read_text(), data)
                self.assertEqual(list(path.parent.iterdir()), [path])

    def test_four_task_ablations_select_best_by_experiment_name(self):
        root = Path(yaml.safe_load(self.config_9d.read_bytes())["deploy"]["tasks"]["four_task_ablation_root"])
        for task in ("T1", "T2", "T3", "T4"):
            base = load_task_config(self.config_9d, task)
            for name, variant in (
                ("action_init", "action_init"), ("state_only", "state_only"),
                ("loss_no_alignment", "full"), ("loss_no_endpoint", "full"),
            ):
                with self.subTest(task=task, name=name):
                    cfg = load_task_config(self.config_9d, task, "residual", name)
                    self.assertEqual(Path(cfg["frs"]["checkpoint"]), root / task / name / "best")
                    self.assertEqual(cfg["tr_version"], "TR-07-residual")
                    self.assertEqual(cfg["tr_variant"], variant)
                    self.assertEqual(cfg["frs"]["tactile_refresh"], "live")
                    self.assertEqual(cfg["control"], base["control"])
                    self.assertEqual(cfg["checkpoint"], base["checkpoint"])
        override = Path("custom/best")
        cfg = load_task_config(self.config_9d, "T2", "residual", "loss_no_endpoint", frs_checkpoint=override)
        self.assertEqual(Path(cfg["frs"]["checkpoint"]), override.absolute())

    def test_10d_residual_selects_full_and_ablations_by_task(self):
        deploy = yaml.safe_load(DEFAULT_CONFIG.read_bytes())["deploy"]
        deploy["output_dim_per_arm"] = 10
        for task, arms in (("T1", 2), ("T3", 1)):
            base = load_task_config(DEFAULT_CONFIG, task)
            root = Path(deploy["tasks"][task]["residual_10d_root"])
            self.assertEqual(root.name, task)
            names = [None, "full", "action_init", "state_only", "loss_no_alignment",
                     "loss_no_endpoint", "full_frozen", "full_every_6"]
            if task == "T3":
                names.extend(["direct_residual", "random_action_cond"])
            for name in names:
                with self.subTest(task=task, name=name):
                    cfg = load_task_config(DEFAULT_CONFIG, task, "residual", name, use_10d=True)
                    self.assertEqual(cfg, prepare_task_config(deploy, task, "residual", name))
                    variant = name if name in TR_VARIANTS else "full"
                    self.assertEqual(TRSpec.from_config(cfg), TRSpec("TR-07-residual", arms, 10, variant))
                    refresh = {"full_frozen": "frozen", "full_every_6": "every_6"}.get(name, "live")
                    experiment = "full" if refresh != "live" else name or "full"
                    self.assertEqual(Path(cfg["frs"]["checkpoint"]), root / experiment / "best")
                    self.assertEqual(cfg["frs"]["tactile_refresh"], refresh)
                    self.assertEqual(cfg["checkpoint"], base["checkpoint"])
            self.assertEqual(load_task_config(DEFAULT_CONFIG, task), base)

    def test_10d_never_uses_9d_weights_and_respects_explicit_checkpoint(self):
        for task, name in (("T2", None), ("T4", "action_init"), ("T1", "direct_residual"),
                           ("T1", "random_action_cond")):
            with self.subTest(task=task, name=name), self.assertRaisesRegex(ValueError, "10 维"):
                load_task_config(DEFAULT_CONFIG, task, "residual", name, use_10d=True)
        for policy in ("pi05", "gate", "shared"):
            with self.subTest(policy=policy), self.assertRaisesRegex(ValueError, "--10d"):
                load_task_config(DEFAULT_CONFIG, "T1", policy, use_10d=True)
        override = Path("custom/best")
        cfg = load_task_config(DEFAULT_CONFIG, "T3", use_10d=True, frs_checkpoint=override)
        self.assertEqual(Path(cfg["frs"]["checkpoint"]), override.absolute())
        self.assertEqual(cfg["output_dim_per_arm"], 10)

    def test_t3_specific_ablations_keep_their_weights_and_shared_controls(self):
        base = load_task_config(self.config_9d, "T3", "residual")
        for name in ("full", "direct_residual", "random_action_cond", "full_frozen", "full_every_6"):
            with self.subTest(name=name):
                cfg = load_task_config(self.config_9d, "T3", "residual", name)
                variant = name if name in TR_VARIANTS else "full"
                self.assertEqual(cfg["control"], base["control"])
                self.assertEqual(cfg["tr_version"], "TR-07-residual")
                self.assertEqual(cfg["tr_variant"], variant)
                self.assertNotEqual(cfg["frs"]["checkpoint"], base["frs"]["checkpoint"])
                self.assertEqual(Path(cfg["frs"]["checkpoint"]).name, variant)
                refresh = {"full_frozen": "frozen", "full_every_6": "every_6"}.get(name, "live")
                self.assertEqual(cfg["frs"]["tactile_refresh"], refresh)
        for task, policy in (("T1", "residual"), ("T3", "pi05"), ("T3", "gate")):
            with self.assertRaises(ValueError):
                load_task_config(self.config_9d, task, policy, "full")


class TRSpecTest(unittest.TestCase):
    def test_only_named_single_task_versions_are_accepted(self):
        for version, predicts_delta, gated in (
            ("TR-07-gate", False, True),
            ("TR-07-residual", True, False),
        ):
            with self.subTest(version=version):
                spec = TRSpec.from_config({"tr_version": version, "num_arms": 1, "output_dim_per_arm": 9})
                self.assertTrue(spec.aligned)
                self.assertEqual(spec.predicts_delta, predicts_delta)
                self.assertEqual(spec.uses_tactile_gate, gated)
                self.assertEqual(spec.supports_low_gate_bypass, gated)
                self.assertFalse(TRSpec(version, 2, 9).supports_low_gate_bypass)
        for version in ("TR-04", "TR-06", "TR-07"):
            with self.subTest(version=version), self.assertRaises(ValueError):
                TRSpec.from_config({"tr_version": version, "num_arms": 1, "output_dim_per_arm": 9})
        with self.assertRaisesRegex(ValueError, "output_mode"):
            DecoderConfig.from_checkpoint({
                "action_dim": 9, "action_horizon": 3, "tactile_window": 2,
                "output_mode": "learned_residual_gate", "residual_bound": 0.5,
            })

    def test_legacy_weights_are_identified_by_loss_mode_without_mutation(self):
        for variant in sorted(TR_VARIANTS):
            with self.subTest(variant=variant):
                gate = TRSpec("TR-07-gate", 1, 9, variant)
                residual = TRSpec("TR-07-residual", 1, 9, variant)
                decoder = dataclasses.asdict(DecoderConfig(
                    action_dim=9, action_horizon=3, tactile_window=2,
                    num_tactile_tokens=2, state_conditioning=True, state_dim=7,
                    output_mode=gate.output_mode, condition_mode=gate.condition_mode,
                ))
                if variant == "full":
                    decoder.pop("condition_mode")
                for spec, other in ((gate, residual), (residual, gate)):
                    legacy = {
                        **spec.metadata, "tr_version": "TR-07",
                        "training_configuration": {"tr_version": "TR-07", "tr_variant": variant},
                    }
                    if variant == "full":
                        legacy.pop("tr_variant")
                    before = copy.deepcopy(legacy)
                    normalized = checkpoint_extra(legacy)
                    self.assertEqual(normalized["tr_version"], spec.tr_version)
                    self.assertEqual(normalized["training_configuration"]["tr_version"], spec.tr_version)
                    self.assertEqual(legacy, before)
                    saved = {"decoder_config": decoder, "extra_metadata": legacy}
                    spec.validate_checkpoint(saved)
                    with self.assertRaises(ValueError):
                        other.validate_checkpoint(saved)
                    wrong_target = {**legacy, "output_target": other.output_target}
                    with self.assertRaisesRegex(ValueError, "output_target"):
                        spec.validate_checkpoint({**saved, "extra_metadata": wrong_target})
                    for loss_mode in (None, "unknown"):
                        invalid = {**legacy, "loss_mode": loss_mode}
                        with self.assertRaises(ValueError):
                            spec.validate_checkpoint({**saved, "extra_metadata": invalid})

    def test_actual_legacy_checkpoints_load_for_training_and_deployment(self):
        cases = (
            (TRSpec("TR-07-gate", 1, 9), 9, 2, True, 7, False),
            (TRSpec("TR-07-residual", 1, 9), 9, 2, True, 7, False),
            (SharedFRSSpec("shared-v1", 1, 9), 20, 4, False, 0, True),
        )
        for spec, action_dim, tactile_tokens, state_conditioning, state_dim, tactile_identity in cases:
            with self.subTest(version=spec.tr_version), tempfile.TemporaryDirectory() as tmp:
                config = DecoderConfig(
                    action_dim=action_dim, action_horizon=3, tactile_window=2,
                    gru_hidden_dim=4, resnet_embedding_dim=4, model_dim=8, depth=1,
                    num_heads=2, mlp_ratio=2, num_tactile_tokens=tactile_tokens,
                    state_conditioning=state_conditioning, state_dim=state_dim,
                    tactile_token_identity=tactile_identity,
                )
                model = TactileConditionedFlowDecoder(config, rngs=nnx.Rngs(7))
                source, legacy = Path(tmp) / "source", Path(tmp) / "legacy"
                checkpoint.save_checkpoint(source, model, epoch=1, metrics={}, extra_metadata=spec.metadata)
                legacy.mkdir()
                shutil.copyfile(source / checkpoint.PARAMS_NAME, legacy / checkpoint.PARAMS_NAME)
                metadata = json.loads((source / checkpoint.CHECKPOINT_NAME).read_text())
                metadata["version"] = 2
                metadata.pop("generation")
                metadata.pop("files")
                metadata["decoder_config"]["residual_bound"] = 0.5
                if spec.tr_version != "shared-v1":
                    metadata["extra_metadata"]["tr_version"] = "TR-07"
                (legacy / checkpoint.CHECKPOINT_NAME).write_text(json.dumps(metadata))
                expected = jax.tree_util.tree_leaves(nnx.state(model, nnx.Param))
                for loader in (checkpoint.load_checkpoint,
                               lambda path: load_deployment_checkpoint(path, spec=spec)):
                    restored, loaded = loader(legacy)
                    self.assertEqual(restored.config, config)
                    self.assertEqual(loaded, metadata)
                    actual = jax.tree_util.tree_leaves(nnx.state(restored, nnx.Param))
                    self.assertEqual(len(actual), len(expected))
                    for left, right in zip(actual, expected, strict=True):
                        np.testing.assert_array_equal(left, right)

    def test_shared_resume_accepts_old_decoder_config_but_rejects_model_changes(self):
        from train.pi05_frs.shared_training import train_shared

        training = {
            "tactile_window": 2, "history_stride": 1, "model_dim": 8, "depth": 1,
            "num_heads": 2, "mlp_ratio": 2, "loss_mode": "bimanual_gated",
            "batch_size": 2, "gate_tau": 0.5, "gate_temperature": 0.1, "epochs": 2,
            "learning_rate": 1e-4, "weight_decay": 0.0, "grad_clip_norm": 1.0,
            "warmup_epochs": 0, "min_lr_ratio": 0.1,
        }
        decoder = DecoderConfig(
            action_dim=20, action_horizon=3, tactile_window=2, resnet_embedding_dim=4,
            model_dim=8, depth=1, num_heads=2, mlp_ratio=2,
            num_tactile_tokens=4, tactile_token_identity=True,
        )
        data = SimpleNamespace(horizon=3, embedding_dim=4, fingerprint="cache",
                               selection={}, rows={"train": [(0, 0)], "val": [(0, 0)]})
        metadata = {
            "epoch": 1, "decoder_config": {**dataclasses.asdict(decoder), "residual_bound": 0.5},
            "extra_metadata": {"shared_frs_interface_version": 1, "cache_sha256": "cache",
                               "training_configuration": training},
        }

        class ConfigAccepted(Exception):
            pass

        with tempfile.TemporaryDirectory() as tmp:
            config = {"training": training, "seed": 1, "action_horizon": 3, "output": tmp,
                      "tactile_encoder": "encoder", "num_train_episodes": 1, "num_val_episodes": 1}
            with (mock.patch("train.pi05_frs.shared_data.SharedTaskData", return_value=data),
                  mock.patch("train.pi05_frs.shared_data.encoder_fingerprint", return_value="encoder"),
                  mock.patch("train.pi05_frs.utils.checkpoint.load_checkpoint", return_value=(None, metadata)),
                  mock.patch("train.pi05_frs.utils.model.make_optimizer", side_effect=ConfigAccepted)):
                with self.assertRaises(ConfigAccepted):
                    train_shared(config, [], resume=True)
                metadata["decoder_config"]["action_horizon"] = 4
                with self.assertRaisesRegex(ValueError, "training configuration differs"):
                    train_shared(config, [], resume=True)


class AblationConfigTest(unittest.TestCase):
    def test_bf16_can_change_at_resume_without_changing_the_recipe(self):
        config = load_config(T3_FULL)
        spec = TRSpec.from_config(config)
        decoder = DecoderConfig(action_dim=spec.action_dim, action_horizon=50, tactile_window=10,
                                num_tactile_tokens=2, state_dim=7, state_conditioning=True)
        hp = config["frs_training"]
        hp.pop("bf16", None)
        original = {**spec.metadata, "training_configuration": copy.deepcopy(config)}
        hp["bf16"] = True
        validate_config(config, check_paths=False)
        mixed = {**spec.metadata, "training_configuration": config}
        saved = {"decoder_config": dataclasses.asdict(decoder), "extra_metadata": original}
        self.assertTrue(_matches_checkpoint(saved, decoder, mixed, spec))
        self.assertTrue(_matches_checkpoint({**saved, "extra_metadata": mixed}, decoder, original, spec, evaluate=True))
        self.assertIs(hp["bf16"], True)
        hp["batch_size"] += 1
        self.assertFalse(_matches_checkpoint(saved, decoder, mixed, spec))
        hp["bf16"] = "false"
        with self.assertRaisesRegex(ValueError, "bf16"):
            validate_config(config, check_paths=False)

    def test_paired_t3_recipes_keep_full_inputs_and_reset_resume(self):
        full = load_config(T3_FULL)
        self.assertEqual(full["datasets"][0]["repo_id"], "KaiyueChen/insert_01")
        cache = full["action_cache"]
        self.assertEqual((cache["num_train_episodes"], cache["num_val_episodes"]), (300, 35))
        hp = full["frs_training"]
        self.assertNotIn("sampled_step_weight", hp)
        self.assertNotIn("live_supervision", hp)
        self.assertEqual(hp["aux_decode_weight"], 1.0)
        self.assertEqual((hp["aux_decode_steps"], hp["validation_steps"]), (10, 10))
        self.assertEqual((hp["seed"], hp["batch_size"], hp["epochs"], hp["eval_every"]), (42, 32, 40, 2))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            old = copy.deepcopy(full)
            old["action_cache"]["reverse_steps"] = REVERSE_STEPS
            old_hp = old["frs_training"]
            old_hp.update(output=str(root / "full"), resume=True, resume_from=str(root / "previous"),
                          time_alignment=True)
            source = root / "full.yaml"
            source.write_text(yaml.safe_dump({"train": old}))
            paths = prepare(source)
            self.assertEqual([p.stem for p in paths], ["loss_no_alignment", "loss_no_endpoint"])
            for path in paths:
                self.assertNotIn("reverse_steps", yaml.safe_load(path.read_text())["train"]["action_cache"])
                config = load_config(path)
                validate_config(config, check_paths=False)
                expected = copy.deepcopy(full)
                changes = {"time_alignment": False} if path.stem == "loss_no_alignment" else {"aux_decode_weight": 0.0}
                expected["frs_training"].update(output=str(root / path.stem), **changes)
                self.assertEqual(config, expected)
            with self.assertRaises(FileExistsError):
                prepare(source)
            combined = prepare(T3_FULL, root / "combined", include_variants=True)
            self.assertEqual({p.stem for p in combined}, (TR_VARIANTS - {"full"}) | {p.stem for p in paths})
            for path in combined:
                config = load_config(path)
                training = config["frs_training"]
                self.assertNotIn("sampled_step_weight", training)
                self.assertNotIn("live_supervision", training)
                self.assertIs(time_alignment(TRSpec.from_config(config), training), path.stem != "loss_no_alignment")
                if path.stem in TR_VARIANTS:
                    self.assertEqual(config["tr_variant"], path.stem)

    def test_single_condition_defaults_and_obsolete_keys(self):
        cfg = load_config(T3_FULL)
        hp = cfg["frs_training"]
        hp.pop("aux_decode_weight")
        for version, weight in (("TR-07-residual", 1.0), ("TR-07-gate", 4.0)):
            cfg["tr_version"] = version
            spec = TRSpec.from_config(cfg)
            self.assertTrue(time_alignment(spec, hp))
            self.assertEqual(endpoint_weight(spec, hp), weight)
            for key, value in (("sampled_step_weight", 0.5), ("live_supervision", "all")):
                with self.subTest(version=version, key=key), self.assertRaisesRegex(ValueError, key):
                    validate_config({**cfg, "frs_training": {**hp, key: value}}, check_paths=False)

    def test_reject_invalid_or_combined_supervision(self):
        cfg = load_config(T3_FULL)
        for version, variant, aligned, weight in (
            ("TR-07-residual", "full", "false", 1.0),
            ("TR-07-residual", "full", False, 0.0),
            ("TR-07-residual", "action_init", False, 1.0),
            ("TR-07-residual", "direct_residual", False, 1.0),
            ("TR-07-gate", "full", False, 4.0),
        ):
            cfg.update(tr_version=version, tr_variant=variant)
            cfg["frs_training"].update(time_alignment=aligned, aux_decode_weight=weight)
            with self.subTest(version=version, variant=variant, aligned=aligned, weight=weight):
                with self.assertRaisesRegex(ValueError, "time_alignment"):
                    validate_config(cfg, check_paths=False)

    def test_resume_never_crosses_objectives_or_reuses_mixed_supervision(self):
        config = load_config(T3_FULL)
        spec = TRSpec.from_config(config)
        data = SimpleNamespace(
            pairs=SimpleNamespace(manifest={"action_dim": 10, "records_sha256": "paired", "configuration": {}}),
            tactile_window=10, history_stride=3,
        )
        decoder = DecoderConfig(action_dim=spec.action_dim, action_horizon=50, tactile_window=10,
                                num_tactile_tokens=2, state_dim=7, state_conditioning=True)
        groups = []
        for aligned, weight in ((True, 1.0), (False, 1.0), (True, 0.0), (True, 4.0)):
            config["frs_training"].update(time_alignment=aligned, aux_decode_weight=weight)
            extra = _metadata(config, data, spec)
            self.assertEqual((extra["time_alignment"], extra["aux_decode_weight"]), (aligned, weight))
            self.assertNotIn("sampled_step_weight", extra)
            groups.append(extra)
        for extra in groups:
            saved = {"decoder_config": dataclasses.asdict(decoder), "extra_metadata": extra}
            spec.validate_checkpoint(saved)
            for target in groups:
                self.assertEqual(_matches_checkpoint(saved, decoder, target, spec), target == extra)
        old = copy.deepcopy(groups[-1])
        for item in (old, old["training_configuration"]["frs_training"]):
            del item["time_alignment"]
            item.update(sampled_step_weight=0.5, live_supervision="row")
        saved = {"decoder_config": dataclasses.asdict(decoder), "extra_metadata": old}
        self.assertFalse(_matches_checkpoint(saved, decoder, groups[-1], spec))
        self.assertTrue(_matches_checkpoint(saved, decoder, groups[-1], spec, evaluate=True))
        self.assertFalse(_matches_checkpoint(saved, decoder, groups[0], spec, evaluate=True))

    def test_legacy_version_and_decoder_config_can_resume_same_objective(self):
        data = SimpleNamespace(
            pairs=SimpleNamespace(manifest={"action_dim": 10, "records_sha256": "paired", "configuration": {}}),
            tactile_window=10, history_stride=3,
        )
        decoder = DecoderConfig(action_dim=9, action_horizon=50, tactile_window=10,
                                num_tactile_tokens=2, state_dim=7, state_conditioning=True)
        for version in ("TR-07-gate", "TR-07-residual"):
            with self.subTest(version=version):
                config = load_config(T3_FULL)
                config["tr_version"] = version
                config["output_dim_per_arm"] = decoder.action_dim
                spec = TRSpec.from_config(config)
                extra = _metadata(config, data, spec)
                legacy = copy.deepcopy(extra)
                legacy["tr_version"] = "TR-07"
                legacy["training_configuration"]["tr_version"] = "TR-07"
                legacy["training_configuration"]["frs_training"].update(
                    low_gate_safety_weight=0.5, low_gate_safety_margin=0.03,
                    rank_weight=4.0, rank_margin=0.0, repair_weight=2.0, repair_margin=0.0,
                )
                if version == "TR-07-gate":
                    legacy.update(residual_bound=0.25, oracle_safe_mse_threshold=0.01,
                                  oracle_repair_mse_threshold=0.03)
                old_decoder = {**dataclasses.asdict(decoder), "residual_bound": 0.5}
                saved = {"decoder_config": old_decoder, "extra_metadata": legacy}
                spec.validate_checkpoint(saved)
                self.assertTrue(_matches_checkpoint(saved, decoder, extra, spec))
                old_decoder["action_horizon"] += 1
                self.assertFalse(_matches_checkpoint(saved, decoder, extra, spec))
