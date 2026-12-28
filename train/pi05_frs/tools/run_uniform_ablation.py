"""Durable sequential training, training-set evaluation and verified reporting."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

import numpy as np
import yaml


def read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def atomic_json(path: Path, data: dict) -> None:
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def verify_results(root: Path, manifest: dict) -> dict:
    from train.pi05_frs.utils.ablation_analysis import action_metrics, summarize
    summary = {"dataset": manifest["dataset"], "evaluation_set": "train", "epochs": manifest["epochs"],
               "snapshot": "best", "aggregation": "episode mean within each gate region", "modes": {}}
    common_indices = None
    for scope, dimensions in manifest["modes"].items():
        evaluation = root / scope / "evaluation/train/best"
        status = read_json(evaluation / "status.json")
        if status.get("status") != "complete" or status.get("sample_count") != manifest["training_samples"]:
            raise ValueError(f"incomplete evaluation: {scope}")
        if status.get("metric_scopes") != {scope: dimensions}:
            raise ValueError(f"incorrect evaluation dimensions: {scope}")
        inputs = {key: np.load(evaluation / "inputs" / f"{key}.npy", mmap_mode="r")
                  for key in ("gt", "vla", "gate", "episode_index", "cache_index")}
        if common_indices is None:
            common_indices = np.asarray(inputs["cache_index"])
        else:
            np.testing.assert_array_equal(common_indices, inputs["cache_index"])
        models = {}
        for name in manifest["variants"]:
            raw = np.load(evaluation / name / "raw_predictions.npy", mmap_mode="r")
            if dimensions == 9 and np.any(raw[..., 9] != 0.):
                raise ValueError("excluded flow coordinate must remain zero")
            metrics = action_metrics(raw, inputs["gt"], inputs["vla"], inputs["gate"], dimensions=dimensions)
            recalculated, _ = summarize(metrics, inputs["episode_index"])
            recorded = read_json(evaluation / name / f"metrics_{scope}/groups.json")
            for actual, saved in zip(recalculated, recorded, strict=True):
                for key in ("samples", "episodes", "episode_mean_mse_gt", "episode_mean_mse_vla", "episode_mean_vla_mse_gt"):
                    np.testing.assert_allclose(actual[key], saved[key], rtol=1e-6, atol=1e-9)
            extra = read_json(evaluation / name / "checkpoint.json")["extra_metadata"]
            expected = manifest["objectives"][f"{scope}/{name}"]
            for field in ("loss_objective_version", "loss_action_dim", "supervision_mode", "endpoint_policy", "decode_policy"):
                if extra.get(field) != expected[field]:
                    raise ValueError(f"objective mismatch: {scope}/{name}/{field}")
            for field, weight in expected["weights"].items():
                if extra.get(field) != weight:
                    raise ValueError(f"loss weight mismatch: {scope}/{name}/{field}")
            last = read_json(root / scope / "runs" / name / "last/checkpoint.json")
            if last.get("epoch") != manifest["epochs"]:
                raise ValueError(f"unfinished training: {scope}/{name}")
            models[name] = {"best_epoch": status["checkpoints"][name]["epoch"],
                            "last_epoch": last["epoch"], "regions": recalculated,
                            "sample_mean_mse_gt": float(metrics["mse_gt"].mean()),
                            "sample_mean_vla_mse_gt": float(metrics["vla_mse_gt"].mean())}
        summary["modes"][scope] = {"dimensions": dimensions, "models": models}
    for filename, digest in manifest["cache_guard_sha256"].items():
        if hashlib.sha256(Path(filename).read_bytes()).hexdigest() != digest:
            raise ValueError(f"source cache changed: {filename}")
    return summary


def run(root: Path) -> None:
    root = root.resolve(strict=True)
    manifest = read_json(root / "experiment.json")
    repo = Path(manifest["repository"])
    snapshot = root / "provenance/source"
    python = repo / "train/pi05_frs/.venv/bin/python"
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONSAFEPATH="1", XLA_PYTHON_CLIENT_PREALLOCATE="false",
               PYTHONPATH=f"{snapshot}/train/pi05_frs/src:{snapshot}:{repo}/train/pi05_frs/src:{repo}")
    env.pop("JAX_PLATFORMS", None)
    log_root = root / "logs"
    log_root.mkdir(exist_ok=True)
    state = {"status": "running", "started_at": datetime.now(timezone.utc).isoformat(),
             "supervisor_pid": os.getpid(), "completed_stages": [], "epochs": manifest["epochs"],
             "dataset": manifest["dataset"], "evaluation_set": "train", "runs": {}}
    def update():
        for scope in manifest["modes"]:
            for variant in manifest["variants"]:
                checkpoint = read_json(root / scope / "runs" / variant / "last/checkpoint.json")
                state["runs"][f"{scope}/{variant}"] = {"last_epoch": checkpoint.get("epoch", 0)}
        state["updated_at"] = datetime.now(timezone.utc).isoformat()
        state["free_disk_gb"] = round(shutil.disk_usage(root).free / 2**30, 2)
        atomic_json(root / "runtime_status.json", state)

    def execute(stage, module, args):
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log = log_root / f"{stage}_{stamp}.log"
        state.update(stage=stage, log=str(log), latest_progress="")
        command = [str(python), "-m", module, *map(str, args)]
        state["command"] = command
        print(f"START {stage}", flush=True)
        with log.open("x") as output:
            process = subprocess.Popen(command, cwd=snapshot, env=env, stdout=output, stderr=subprocess.STDOUT)
            state["child_pid"] = process.pid
            while True:
                code = process.poll()
                with log.open("rb") as handle:
                    handle.seek(max(0, log.stat().st_size - 12000))
                    tail = handle.read().decode("utf-8", errors="replace")
                lines = re.split(r"[\r\n]", tail)
                progress = [line for line in lines if "epoch=" in line or "Epoch " in line or "train epoch" in line]
                if progress:
                    state["latest_progress"] = progress[-1][-500:]
                update()
                if code is not None:
                    if code:
                        raise RuntimeError(f"{stage} exited {code}; see {log}\n{tail[-2500:]}")
                    break
                try:
                    process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    pass
        state["completed_stages"].append(stage)
        print(f"DONE {stage}", flush=True)

    try:
        # Refuse silent changes to either the training configuration or frozen code.
        for filename, digest in manifest["config_sha256"].items():
            if hashlib.sha256((root / filename).read_bytes()).hexdigest() != digest:
                raise ValueError(f"config changed: {filename}")
        for filename, digest in read_json(root / "provenance/source_sha256.json").items():
            if hashlib.sha256((snapshot / filename).read_bytes()).hexdigest() != digest:
                raise ValueError(f"frozen source changed: {filename}")
        for scope in manifest["modes"]:
            for name in manifest["variants"]:
                config_path = root / scope / "configs" / f"{name}.yaml"
                last = read_json(root / scope / "runs" / name / "last/checkpoint.json")
                if last.get("epoch") == manifest["epochs"]:
                    state["completed_stages"].append(f"train_{scope}_{name}")
                    continue
                if last:
                    config = yaml.safe_load(config_path.read_text())
                    config["frs_training"].update(resume=True, resume_from=None)
                    config_path = config_path.with_name(f"{name}.resume.yaml")
                    config_path.write_text(yaml.safe_dump(config, sort_keys=False))
                execute(f"check_{scope}_{name}", "train.pi05_frs.tools.train_frs", ["--ablation", "--config", config_path, "--check"])
                execute(f"train_{scope}_{name}", "train.pi05_frs.tools.train_frs", ["--ablation", "--config", config_path])
                if read_json(root / scope / "runs" / name / "last/checkpoint.json").get("epoch") != manifest["epochs"]:
                    raise ValueError(f"missing final checkpoint: {scope}/{name}")
            evaluation = root / scope / "evaluation/train/best"
            if read_json(evaluation / "status.json").get("status") != "complete":
                if evaluation.exists():
                    evaluation.rename(evaluation.with_name("incomplete_best_" + datetime.now().strftime("%Y%m%d_%H%M%S")))
                execute(f"evaluate_{scope}", "train.pi05_frs.tools.evaluate_single_hand_ablation", [
                    "--experiment-root", root / scope, "--evaluation-set", "train", "--snapshot", "best",
                    "--batch-size", manifest["batch_size"], "--skip-episode-plots"])
            execute(f"paper_plot_{scope}", "train.pi05_frs.tools.plot_gate_region_paper", [
                "--evaluation-root", evaluation, "--scope", scope])
        state["stage"] = "verify_results"
        update()
        summary = verify_results(root, manifest)
        atomic_json(root / "results_summary.json", summary)
        state.update(status="complete", stage="complete", finished_at=datetime.now(timezone.utc).isoformat())
        update()
    except BaseException as error:
        state.update(status="failed", error=str(error))
        update()
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-root", required=True, type=Path)
    run(parser.parse_args().experiment_root)


if __name__ == "__main__":
    main()
