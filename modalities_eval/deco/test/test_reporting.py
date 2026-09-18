from __future__ import annotations

import csv
import json

import pytest

from modalities_eval.deco.reporting import (
    aggregate_episode_rows,
    summarize_rows,
    write_report,
)


def _rows():
    contributions = {
        ("vision", 0): (1.0, 3.0),
        ("vision", 1): (5.0,),
        ("state", 0): (-1.0, 1.0),
        ("state", 1): (0.0,),
    }
    rows = []
    position = 0
    for (modality, episode), values in contributions.items():
        for frame, contribution in enumerate(values):
            full = 10.0 + frame
            ablated = full - contribution
            rows.append(
                {
                    "dataset_position": position,
                    "source": "source-a",
                    "episode_index": episode,
                    "global_episode_index": episode,
                    "frame_index": frame,
                    "task_index": 0,
                    "modality": modality,
                    "full_log_likelihood": full,
                    "ablated_log_likelihood": ablated,
                    "contribution": contribution,
                    "full_log_p_base": full - 2.0,
                    "ablated_log_p_base": ablated - 1.5,
                    "delta_log_p_base": contribution - 0.5,
                    "full_divergence_integral": 2.0,
                    "ablated_divergence_integral": 1.5,
                    "delta_divergence_integral": 0.5,
                }
            )
            position += 1
    return rows


def test_summary_and_episode_aggregation() -> None:
    rows = _rows()
    summary = summarize_rows(rows, bootstrap_samples=100, bootstrap_seed=9)
    assert summary["vision"]["sample_count"] == 3
    assert summary["vision"]["episode_count"] == 2
    assert summary["vision"]["mean_contribution"] == pytest.approx(3.0)
    assert summary["vision"]["positive_fraction"] == pytest.approx(1.0)
    assert summary["vision"]["positive_count"] == 3
    assert summary["vision"]["negative_count"] == 0
    assert summary["vision"]["mean_positive_contribution"] == pytest.approx(3.0)
    assert summary["vision"]["mean_negative_contribution"] is None
    assert summary["vision"]["mean_positive_part"] == pytest.approx(3.0)
    assert summary["vision"]["mean_negative_part"] == pytest.approx(0.0)
    assert summary["vision"]["cancellation_fraction"] == pytest.approx(0.0)
    assert summary["state"]["mean_contribution"] == pytest.approx(0.0)
    assert summary["state"]["positive_count"] == 1
    assert summary["state"]["negative_count"] == 1
    assert summary["state"]["zero_count"] == 1
    assert summary["state"]["mean_positive_contribution"] == pytest.approx(1.0)
    assert summary["state"]["mean_negative_contribution"] == pytest.approx(-1.0)
    assert summary["state"]["mean_positive_part"] == pytest.approx(1.0 / 3.0)
    assert summary["state"]["mean_negative_part"] == pytest.approx(-1.0 / 3.0)
    assert summary["state"]["mean_absolute_contribution"] == pytest.approx(2.0 / 3.0)
    assert summary["state"]["cancellation_fraction"] == pytest.approx(1.0)
    episode_rows = aggregate_episode_rows(rows)
    vision_episode_zero = next(
        row
        for row in episode_rows
        if row["modality"] == "vision" and row["episode_index"] == 0
    )
    assert vision_episode_zero["sample_count"] == 2
    assert vision_episode_zero["mean_contribution"] == pytest.approx(2.0)


def test_write_report(tmp_path) -> None:
    (tmp_path / "log_likelihood_curves.png").write_bytes(b"obsolete")
    paths = write_report(
        _rows(),
        output_dir=tmp_path,
        bootstrap_samples=20,
        bootstrap_seed=4,
        provenance={"checkpoint": "model.pt"},
    )
    assert {"contribution_sign_summary", "plot"}.issubset(paths)
    assert {p.name for p in tmp_path.glob("*.png")} == {"contribution.png"}
    assert all(path.is_file() for path in paths.values())
    with paths["summary"].open(encoding="utf-8") as handle:
        document = json.load(handle)
    assert document["provenance"]["checkpoint"] == "model.pt"
    assert set(document["modalities"]) == {"state", "vision"}
    assert set(document["by_source"]) == {"source-a"}
    assert set(document["by_task_index"]) == {"0"}
    assert document["ranking_by_mean_contribution"][0]["modality"] == "vision"
    with paths["per_sample"].open(newline="", encoding="utf-8") as handle:
        assert len(list(csv.DictReader(handle))) == len(_rows())
