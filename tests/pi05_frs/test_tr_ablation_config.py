"""TR-07 Residual 损失消融的训练配置和断点身份。"""

import copy
import dataclasses
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import yaml

from train.pi05_frs.tools.prepare_tr07_ablation import T3_FULL, prepare
from train.pi05_frs.tools.train_frs import load_config, validate_config
from train.pi05_frs.training import _matches_checkpoint, _metadata
from utils.reversal import REVERSE_STEPS
from utils.tacfrs import TRSpec, TR_VARIANTS
from utils.tr_decoder import DecoderConfig


class AblationConfigTest(unittest.TestCase):
    def test_paired_t3_recipes_keep_full_inputs_and_reset_resume(self):
        full = load_config(T3_FULL)
        self.assertEqual(full["datasets"][0]["repo_id"], "KaiyueChen/insert_01")
        cache = full["action_cache"]
        self.assertEqual((cache["num_train_episodes"], cache["num_val_episodes"]), (300, 35))
        hp = full["frs_training"]
        self.assertEqual((hp["sampled_step_weight"], hp["aux_decode_weight"]), (0.5, 4.0))
        self.assertEqual((hp["aux_decode_steps"], hp["validation_steps"]), (10, 10))
        self.assertEqual((hp["seed"], hp["batch_size"], hp["epochs"], hp["eval_every"]), (42, 32, 40, 2))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            old = copy.deepcopy(full)
            old["action_cache"]["reverse_steps"] = REVERSE_STEPS
            old_hp = old["frs_training"]
            del old_hp["sampled_step_weight"], old_hp["live_supervision"]
            old_hp.update(output=str(root / "full"), resume=True, resume_from=str(root / "previous"))
            source = root / "full.yaml"
            source.write_text(yaml.safe_dump({"train": old}))
            paths = prepare(source)
            self.assertEqual([p.stem for p in paths], ["loss_no_alignment", "loss_no_endpoint"])
            for path in paths:
                self.assertNotIn("reverse_steps", yaml.safe_load(path.read_text())["train"]["action_cache"])
                config = load_config(path)
                validate_config(config, check_paths=False)
                expected = copy.deepcopy(full)
                changes = {"live_supervision": "all"} if path.stem == "loss_no_alignment" else {"aux_decode_weight": 0.0}
                expected["frs_training"].update(output=str(root / path.stem), **changes)
                self.assertEqual(config, expected)
            with self.assertRaises(FileExistsError):
                prepare(source)
            combined = prepare(T3_FULL, root / "combined", include_variants=True)
            self.assertEqual({p.stem for p in combined}, (TR_VARIANTS - {"full"}) | {p.stem for p in paths})
            for path in combined:
                if path.stem in TR_VARIANTS:
                    self.assertEqual(load_config(path)["tr_variant"], path.stem)

    def test_reject_invalid_or_combined_supervision(self):
        cfg = load_config(T3_FULL)
        for version, variant, scope, weight in (
            ("TR-07-residual", "full", "other", 4.0),
            ("TR-07-residual", "full", "all", 0.0),
            ("TR-07-residual", "action_init", "all", 4.0),
            ("TR-07-residual", "direct_residual", "all", 4.0),
            ("TR-07", "full", "all", 4.0),
        ):
            cfg.update(tr_version=version, tr_variant=variant)
            cfg["frs_training"].update(live_supervision=scope, aux_decode_weight=weight)
            with self.subTest(version=version, variant=variant, scope=scope, weight=weight):
                with self.assertRaisesRegex(ValueError, "live_supervision"):
                    validate_config(cfg, check_paths=False)

    def test_old_full_is_row_and_resume_never_crosses_objectives(self):
        config = load_config(T3_FULL)
        spec = TRSpec.from_config(config)
        data = SimpleNamespace(
            pairs=SimpleNamespace(manifest={"action_dim": 10, "records_sha256": "paired", "configuration": {}}),
            tactile_window=10, history_stride=3,
        )
        decoder = DecoderConfig(action_dim=9, action_horizon=50, tactile_window=10,
                                num_tactile_tokens=2, state_dim=7, state_conditioning=True)
        groups = []
        for scope, weight in (("row", 4.0), ("all", 4.0), ("row", 0.0)):
            config["frs_training"].update(live_supervision=scope, aux_decode_weight=weight)
            extra = _metadata(config, data, spec)
            self.assertEqual((extra["live_supervision"], extra["aux_decode_weight"]), (scope, weight))
            groups.append(extra)
        old = copy.deepcopy(groups[0])
        del old["live_supervision"], old["aux_decode_weight"]
        old_hp = old["training_configuration"]["frs_training"]
        del old_hp["live_supervision"], old_hp["sampled_step_weight"]
        for extra in [*groups, old]:
            saved = {"decoder_config": dataclasses.asdict(decoder), "extra_metadata": extra}
            spec.validate_checkpoint(saved)
            expected = groups[0] if extra is old else extra
            for target in groups:
                self.assertEqual(_matches_checkpoint(saved, decoder, target, spec), target == expected)
        self.assertNotIn("live_supervision", old_hp)
