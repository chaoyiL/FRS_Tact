"""Measure Pi0.5 + TacFRS on saved observations, without any robot connection.

Run as a module with the deploy/pi05 environment. Model imports are deliberately lazy so
--help, statistics tests, and --inspect do not initialize JAX or load weights.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import statistics
import sys
import time
from collections.abc import Callable, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs/tacfrs.yaml"
DEFAULT_OBSERVATIONS = (
    PROJECT_ROOT / "deploy/pi05/outputs/observations"
)
LATENCY_NAMES = (
    "source_sampling", "reverse_preparation", "reverse_integration", "reverse_total",
    "prepare_chunk_total", "tactile_encode", "revision_network", "revision_total",
    "start_lag", "response",
)


def latency_statistics(values: Sequence[float]) -> dict[str, Any]:
    """Summarize milliseconds using linearly interpolated empirical percentiles."""
    ordered = sorted(float(value) for value in values)
    if any(not math.isfinite(value) or value < 0 for value in ordered):
        raise ValueError("latencies must be finite, nonnegative milliseconds")
    if not ordered:
        return {"count": 0}

    def percentile(fraction: float) -> float:
        index = fraction * (len(ordered) - 1)
        lower = math.floor(index)
        upper = math.ceil(index)
        return ordered[lower] + (ordered[upper] - ordered[lower]) * (index - lower)

    return {
        "count": len(ordered),
        "mean_ms": statistics.fmean(ordered),
        "std_ms": statistics.pstdev(ordered),
        "min_ms": ordered[0],
        "p50_ms": percentile(0.50),
        "p95_ms": percentile(0.95),
        "p99_ms": percentile(0.99),
        "max_ms": ordered[-1],
    }


class StageRecorder:
    """Collect synchronized backend stage timings only during a measured call."""

    def __init__(self) -> None:
        self._active = False
        self._stages: dict[str, list[float]] = {}

    def on_stage(self, name: str, elapsed_ms: float) -> None:
        if self._active:
            if not math.isfinite(elapsed_ms) or elapsed_ms < 0:
                raise ValueError(f"invalid {name} duration: {elapsed_ms}")
            self._stages.setdefault(name, []).append(float(elapsed_ms))

    def begin(self) -> None:
        self._stages = {}
        self._active = True

    def finish(self) -> dict[str, Any]:
        self._active = False
        totals = {f"{name}_ms": sum(values) for name, values in self._stages.items()}
        # 复用采样前缀后，反演没有单独的准备阶段。保留报告的总耗时列。
        if "reverse_integration_ms" in totals:
            totals.setdefault("reverse_total_ms", totals["reverse_integration_ms"])
        return {
            **totals,
            "stage_call_counts": {name: len(values) for name, values in self._stages.items()},
        }


def _summarize_mode(
    records: list[dict[str, Any]], *, mode: str, elapsed_s: float,
    revision_windows_s: float, target_hz: float,
) -> dict[str, Any]:
    revisions = [row for row in records if row["operation"] == "revision"]
    latencies = {
        name: latency_statistics([row[f"{name}_ms"] for row in records if row.get(f"{name}_ms") is not None])
        for name in LATENCY_NAMES
    }
    count = len(revisions)
    missed = sum(bool(row["deadline_miss"]) for row in revisions) if mode == "paced" else None
    over_budget = sum(row["revision_total_ms"] > 1000 / target_hz for row in revisions)
    mean_service = latencies["revision_total"].get("mean_ms", 0.0)
    return {
        "revision_count": count,
        "network_call_count": sum("revision_network_ms" in row for row in revisions),
        "elapsed_s": elapsed_s,
        "revision_windows_s": revision_windows_s,
        "target_hz": target_hz,
        "budget_ms": 1000 / target_hz,
        "offline_revision_hz": count / revision_windows_s if revision_windows_s > 0 else None,
        "offline_rollout_hz_including_chunk_preparation": count / elapsed_s if elapsed_s > 0 else None,
        "revision_compute_capacity_hz": 1000 / mean_service if mean_service > 0 else None,
        "compute_budget_exceeded_count": over_budget,
        "compute_budget_exceeded_fraction": over_budget / count,
        "deadline_miss_count": missed,
        "deadline_miss_fraction": missed / count if missed is not None else None,
        "latencies": latencies,
    }


def run_benchmark(
    backend: Any,
    observations: Sequence[Any],
    *,
    recorder: StageRecorder,
    chunks: int = 10,
    warmup_chunks: int = 2,
    revisions_per_chunk: int | None = None,
    target_hz: float = 30.0,
    mode: str = "both",
    clock: Callable[[], float] = time.perf_counter,
    sleep: Callable[[float], None] = time.sleep,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Replay synchronized full chunks; no transport or action executor exists here.

    Paced releases are absolute within each chunk. All requests are processed;
    overload accumulates lateness rather than dropping work or resetting clocks.
    Chunk preparation is excluded from the within-chunk frequency and explicitly
    included in the separate rollout frequency.
    """
    horizon = int(backend.metadata["action_horizon"])
    revisions = horizon if revisions_per_chunk is None else revisions_per_chunk
    for name, value in [("chunks", chunks), ("warmup_chunks", warmup_chunks),
                        ("revisions_per_chunk", revisions)]:
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if revisions > horizon:
        raise ValueError("revisions_per_chunk cannot exceed the configured action horizon")
    if not math.isfinite(target_hz) or target_hz <= 0:
        raise ValueError("target_hz must be finite and positive")
    if mode not in {"asap", "paced", "both"}:
        raise ValueError("mode must be asap, paced, or both")
    if not len(observations):
        raise ValueError("at least one saved observation is required")
    period = 1 / target_hz
    request_id = 0
    chunk_id = 0
    observation_cursor = 0
    records: list[dict[str, Any]] = []

    def next_observation() -> tuple[int, Any]:
        nonlocal observation_cursor
        index = observation_cursor % len(observations)
        observation_cursor += 1
        return index, observations[index]

    def measured_call(operation: Callable[[], Any], capture: bool) -> tuple[float, dict[str, Any]]:
        if capture:
            recorder.begin()
        started = clock()
        try:
            backend.synchronize(operation())
        except BaseException:
            recorder.finish()
            raise
        elapsed_ms = (clock() - started) * 1000
        return elapsed_ms, recorder.finish() if capture else {}

    def one_chunk(replay_mode: str, capture: bool, mode_started: float) -> tuple[list[dict[str, Any]], float]:
        nonlocal chunk_id, request_id
        rows = []
        obs_index, observation = next_observation()
        prefix_start = clock()
        prepare_ms, stages = measured_call(lambda: backend.begin_chunk(chunk_id, observation), capture)
        if capture:
            rows.append({
                "mode": replay_mode, "operation": "chunk_preparation", "chunk_id": chunk_id,
                "observation_index": obs_index, "start_offset_ms": (prefix_start - mode_started) * 1000,
                "prepare_chunk_total_ms": prepare_ms, **stages,
            })
        revision_start = clock()
        for action_index in range(revisions):
            release = revision_start + action_index * period
            if replay_mode == "paced":
                delay = release - clock()
                if delay > 0:
                    sleep(delay)
            obs_index, observation = next_observation()
            request_id += 1
            started = clock()
            total_ms, stages = measured_call(
                lambda: backend.revise(chunk_id, request_id, observation, action_index), capture,
            )
            finished = clock()
            if capture:
                rows.append({
                    "mode": replay_mode, "operation": "revision", "chunk_id": chunk_id,
                    "request_id": request_id, "action_index": action_index,
                    "observation_index": obs_index,
                    "start_offset_ms": (started - mode_started) * 1000,
                    "finish_offset_ms": (finished - mode_started) * 1000,
                    "release_offset_ms": (release - mode_started) * 1000 if replay_mode == "paced" else None,
                    "start_lag_ms": max(0.0, started - release) * 1000 if replay_mode == "paced" else None,
                    "response_ms": (finished - release) * 1000 if replay_mode == "paced" else None,
                    "deadline_miss": finished > release + period + 1e-9 if replay_mode == "paced" else None,
                    "revision_total_ms": total_ms, **stages,
                })
        if replay_mode == "paced":
            # Include the final requested period; otherwise a fast final update
            # biases N / elapsed upward in short measurements.
            remaining = revision_start + revisions * period - clock()
            if remaining > 0:
                sleep(remaining)
        revision_elapsed = clock() - revision_start
        backend.end_chunk(chunk_id)
        chunk_id += 1
        return rows, revision_elapsed

    backend.reset_episode(observations[0])
    warmup_started = clock()
    for index in range(warmup_chunks):
        if progress:
            progress(f"warmup chunk {index + 1}/{warmup_chunks}")
        one_chunk("asap", False, warmup_started)
    warmup_elapsed = clock() - warmup_started
    summaries = {}
    for replay_mode in (["asap", "paced"] if mode == "both" else [mode]):
        # Replay both modes from the same saved input sequence and initial tactile
        # baseline. RNG continues exactly as it does in normal policy operation.
        backend.reset_episode(observations[0])
        observation_cursor = 0
        mode_records = []
        revision_windows = 0.0
        started = clock()
        for index in range(chunks):
            rows, window = one_chunk(replay_mode, True, started)
            mode_records.extend(rows)
            revision_windows += window
            if progress:
                progress(f"{replay_mode} chunk {index + 1}/{chunks}: {revisions} revisions completed")
        elapsed = clock() - started
        records.extend(mode_records)
        summaries[replay_mode] = _summarize_mode(
            mode_records, mode=replay_mode, elapsed_s=elapsed,
            revision_windows_s=revision_windows, target_hz=target_hz,
        )
    return {
        "schema_version": 1,
        "experiment": "pi05_tacfrs_saved_observation_latency",
        "on_robot_measured": False,
        "scope": "Offline model computation and host scheduling; no robot, camera, transport, ACK, or actuation.",
        "input_policy": "Cycle saved snapshots in numeric order; source acquisition intervals are unavailable.",
        "timing": "Synchronized wall-clock latency after warmup; stage timings are nested and must not all be added.",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "metadata": dict(backend.metadata),
        "options": {"chunks_per_mode": chunks, "warmup_chunks": warmup_chunks,
                    "revisions_per_chunk": revisions, "target_hz": target_hz, "mode": mode},
        "observation_count": len(observations),
        "warmup_elapsed_s": warmup_elapsed,
        "modes": summaries,
        "records": records,
    }


def _markdown_report(report: dict[str, Any]) -> str:
    lines = [
        "# Pi0.5 + TacFRS offline latency", "",
        "This is saved-observation replay, not an on-robot throughput measurement.",
        "No robot connection or action execution is used.", "",
        "All times are synchronized wall-clock milliseconds; warmup is excluded.",
        "`revision_network` is the full TacFRS solver invocation, not a single velocity forward.",
        "The prefix is encoded during sampling. With prefix reuse, reverse_total and reverse_integration report the same measurement.", "",
    ]
    for mode, summary in report["modes"].items():
        lines.extend([
            f"## {mode}", "",
            "| Operation | N | Mean ms | P50 ms | P95 ms | P99 ms | Max ms |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
        for name, stats in summary["latencies"].items():
            if stats["count"]:
                cells = " | ".join(f"{stats[key]:.3f}" for key in ["mean_ms", "p50_ms", "p95_ms", "p99_ms", "max_ms"])
                lines.append(f"| {name} | {stats['count']} | {cells} |")
        lines.extend([
            "", f"- Requested revision rate: {summary['target_hz']:.3f} Hz.",
            f"- Measured offline revision rate within chunks: {summary['offline_revision_hz']:.3f} Hz.",
            f"- Measured offline rate including chunk preparation: {summary['offline_rollout_hz_including_chunk_preparation']:.3f} Hz.",
            f"- Compute capacity from mean full-revision latency: {summary['revision_compute_capacity_hz']:.3f} Hz (not measured throughput).",
            f"- Revision service over budget: {summary['compute_budget_exceeded_fraction']:.2%}.",
        ])
        if summary["deadline_miss_fraction"] is not None:
            lines.append(f"- Paced deadline misses: {summary['deadline_miss_count']}/{summary['revision_count']} ({summary['deadline_miss_fraction']:.2%}).")
        lines.append("")
    lines.extend([
        "A measured offline 30 Hz result only establishes replay feasibility on the reported hardware.",
        "On-robot claims additionally require real acquisition, transport, acknowledgement and execution timestamps.",
        "Saved observations here are chunk-start snapshots, not a recorded 30 Hz tactile stream.", "",
    ])
    return "\n".join(lines)


def write_report(report: dict[str, Any], output_dir: Path) -> None:
    """Write reproducible summaries and every measured call, excluding action arrays."""
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = {key: value for key, value in report.items() if key != "records"}
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    with (output_dir / "samples.jsonl").open("w", encoding="utf-8") as stream:
        for row in report["records"]:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    columns = list(dict.fromkeys(key for row in report["records"] for key in row if key != "stage_call_counts"))
    with (output_dir / "samples.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(report["records"])
    (output_dir / "report.md").write_text(_markdown_report(report), encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG,
                        help="Pi0.5 + TacFRS deployment YAML (uses T3 shared for multi-task configs)")
    parser.add_argument("--observations", type=Path, default=DEFAULT_OBSERVATIONS, help="saved session or step_###### directory")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--chunks", type=int, default=10, help="measured chunks per mode")
    parser.add_argument("--warmup-chunks", type=int, default=2)
    parser.add_argument("--revisions-per-chunk", type=int, default=None, help="default: configured action horizon")
    parser.add_argument("--target-hz", type=float, default=30.0, help="offline pacing target; does not change deployment YAML")
    parser.add_argument("--mode", choices=["asap", "paced", "both"], default="both")
    parser.add_argument("--allow-cpu", action="store_true", help="permit explicitly labeled CPU measurements")
    parser.add_argument("--inspect", action="store_true", help="read local config/snapshots only; do not initialize JAX or load models")
    args = parser.parse_args(argv)
    from tools.pi05_tacfrs_latency_backend import create_backend, load_observations, load_offline_config

    try:
        config_path = args.config.expanduser().resolve()
        config_bytes = config_path.read_bytes()
        config = load_offline_config(config_bytes)
        observations_path = args.observations.expanduser().resolve()
        print(f"[offline] Reading saved Pi0.5 + TacFRS observations: {observations_path}", flush=True)
        observations = load_observations(observations_path)
        if args.inspect:
            keys = sorted(observations[0])
            required = set(config["model"]["camera_map"].values()) | set(config["frs"]["tactile_keys"])
            for index, observation in enumerate(observations):
                missing = required - observation.keys()
                if missing:
                    raise ValueError(f"snapshot {index} is missing configured image keys: {sorted(missing)}")
            print(json.dumps({
                "mode": "inspect_only_no_models_or_robot", "config": str(config_path),
                "observation_count": len(observations), "observation_keys": keys,
                "pi05_checkpoint": config["checkpoint"], "tacfrs_checkpoint": config["frs"]["checkpoint"],
                "configured_control_hz": config["control"]["control_frequency"],
                "offline_target_hz": args.target_hz,
                "reverse_steps": config["frs"]["reverse_steps"], "decode_steps": config["frs"]["decode_steps"],
            }, indent=2))
            return 0
        recorder = StageRecorder()
        print("[offline] Loading local Pi0.5 + TacFRS weights; robot transport is not imported.", flush=True)
        backend = create_backend(config_path, recorder.on_stage, require_gpu=not args.allow_cpu)
        observations = [backend.prepare_observation(observation) for observation in observations]
        report = run_benchmark(
            backend, observations, recorder=recorder, chunks=args.chunks,
            warmup_chunks=args.warmup_chunks, revisions_per_chunk=args.revisions_per_chunk,
            target_hz=args.target_hz, mode=args.mode,
            progress=lambda message: print(f"[offline] {message}", flush=True),
        )
        report["metadata"].update({
            "config_path": str(config_path), "config_sha256": hashlib.sha256(config_bytes).hexdigest(),
            "observations_path": str(observations_path), "python_executable": sys.executable,
            "python_version": platform.python_version(), "host_platform": platform.platform(),
        })
        output = args.output_dir or PROJECT_ROOT / "outputs/pi05_tacfrs_latency" / datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_UTC")
        write_report(report, output.expanduser().resolve())
        print(_markdown_report(report), flush=True)
        print(f"[offline] Wrote report.md, summary.json, samples.csv and samples.jsonl to {output}", flush=True)
        return 0
    except (OSError, ValueError, RuntimeError, ImportError) as error:
        print(f"[offline] Benchmark stopped: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
