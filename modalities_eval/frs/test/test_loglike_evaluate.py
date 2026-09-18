import csv
import json
from types import SimpleNamespace

import numpy as np
import pytest

from modalities_eval.frs import loglike_evaluate as entry
from modalities_eval.frs.test.test_likelihood import TranslationModel


def _args(tmp_path, *extras):
    return entry.build_parser().parse_args(
        [
            "--config",
            str(tmp_path / "training.yaml"),
            "--checkpoint-dir",
            str(tmp_path / "checkpoint"),
            "--output-dir",
            str(tmp_path / "report"),
            "--num-steps",
            "3",
            "--bootstrap-samples",
            "100",
            *extras,
        ]
    )


class FakeContext:
    def __init__(self):
        self.model = TranslationModel()
        self.provenance = {"status": "configuration_only", "strong_content_hashes_verified": False}
        self.pairs = SimpleNamespace(
            indices=lambda split: np.arange(6, dtype=np.int64),
            source_names=["dataset/a"],
            source_and_local_indices=lambda ids: (np.zeros(len(ids), dtype=np.int64), np.asarray(ids)),
            metadata_values=lambda ids, name: np.zeros(len(ids), dtype=np.int64),
            manifest={"records_sha256": "test-digest"},
        )
        self.conditioner = SimpleNamespace(episode_frame_indices=lambda ids: np.asarray(ids) * 5)
        self.closed = False
        self.seen = []

    def batches(self, *, split, batch_size, cache_indices):
        self.seen = list(cache_indices)
        for offset in range(0, len(cache_indices), batch_size):
            ids = cache_indices[offset : offset + batch_size]
            n = len(ids)
            metadata = [
                {
                    "cache_index": int(i),
                    "source": "dataset/a",
                    "source_index": 0,
                    "source_cache_index": int(i),
                    "dataset_index": int(i * 5),
                    "episode_index": 0,
                }
                for i in ids
            ]
            gt = np.broadcast_to(np.asarray(ids, dtype=np.float32)[:, None, None] / 2, (n, 1, 2)).copy()
            # Cached VLA bases and actions must NEVER enter the GT logp calculation.
            unused = np.full_like(gt, np.nan)
            state = np.full((n, 2), 0.2, dtype=np.float32)
            tactile = np.full((n, 2, 4, 3, 3, 3), 51, dtype=np.uint8)
            yield ids, unused, unused, gt, state, tactile, metadata

    def close(self):
        self.closed = True


def test_cache_selection_caps_uniformly_and_filters_real_episode_frames(tmp_path):
    context = FakeContext()
    args = _args(tmp_path, "--max-samples", "3")
    np.testing.assert_array_equal(entry.select_cache_indices(context, args), [0, 2, 5])
    args = _args(tmp_path, "--episode-index", "0", "--episode-start-frame", "10")
    np.testing.assert_array_equal(entry.select_cache_indices(context, args), [2, 4])
    args.source_name = "missing"
    with pytest.raises(ValueError, match="Unknown source"):
        entry.select_cache_indices(context, args)
    args.source_name = None
    args.episode_start_frame = 100
    with pytest.raises(ValueError, match="No cache records"):
        entry.select_cache_indices(context, args)


def test_loglike_entrypoint_writes_paired_sign_reports_and_na_provenance(monkeypatch, tmp_path):
    context = FakeContext()

    def load(**kwargs):
        assert kwargs["build_episode_baselines"] is False
        return context

    monkeypatch.setattr(entry, "load_evaluation_context", load)
    paths = entry.evaluate(_args(tmp_path, "--max-samples", "3", "--batch-size", "2"))
    assert context.closed
    assert context.seen == [0, 2, 5]
    assert all(path.is_file() for path in paths.values())
    report = json.loads(paths["summary"].read_text())
    assert report["by_task_index"] == {}
    assert set(report["modalities"]) == {"tactile", "state"}
    provenance = report["provenance"]
    assert provenance["is_deployment_pipeline_likelihood"] is False
    assert set(provenance["skipped_modality_reasons"]) == {"vision", "language_prompt"}
    assert report["modalities"]["tactile"]["positive_count"] == 2
    assert report["modalities"]["tactile"]["negative_count"] == 1
    with paths["per_sample"].open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 6
    for row in rows:
        assert float(row["contribution"]) == pytest.approx(
            float(row["delta_log_p_base"]) + float(row["delta_divergence_integral"])
        )
        assert float(row["full_roundtrip_mse"]) < 1e-10
    assert {int(row["frame_index"]) for row in rows} == {0, 10, 25}


def test_context_closed_when_requested_modality_has_no_path(monkeypatch, tmp_path):
    context = FakeContext()
    monkeypatch.setattr(entry, "load_evaluation_context", lambda **kwargs: context)
    with pytest.raises(ValueError, match="Unavailable"):
        entry.evaluate(_args(tmp_path, "--modalities", "vision", "--strict-modalities"))
    assert context.closed


def test_config_inventory_matches_cli_destinations():
    from pathlib import Path

    import yaml

    root = Path(__file__).resolve().parents[2]
    inventory = yaml.safe_load((root / "config.yaml").read_text())["scripts"]["frs_loglike_evaluate"]
    destinations = {action.dest for action in entry.build_parser()._actions if action.dest != "help"}
    assert set(inventory) == destinations
