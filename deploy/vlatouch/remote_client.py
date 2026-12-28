"""VLA-Touch client using the existing pi0.5 robot bridge transport."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .config import load_config, make_server_config, missing_assets, missing_dependencies, resolve_token, validate_config
from .right_arm_adapter import expand_action, project_observation


def check_config(config):
    from .policy import check_artifact

    contract = check_artifact(config["checkpoint"])["contract"]
    validate_config(config, contract)
    return contract


def run(config, *, observe_only=False, max_iterations=None, bridge_factory=None, policy_factory=None):
    contract = check_config(config)
    if bridge_factory is None:
        from .bridge_client import RobotBridgeClient
        bridge_factory = RobotBridgeClient
    if policy_factory is None:
        from .policy import VLATouchPolicy
        policy_factory = VLATouchPolicy
    connection, runtime = config["connection"], config["runtime"]
    token = resolve_token(connection)
    limit = runtime.get("max_iterations", 0) if max_iterations is None else max_iterations
    if type(limit) is not int or limit < 0:
        raise ValueError("max_iterations must be a nonnegative integer")
    policy = policy_factory(
        config["checkpoint"], device=config.get("device", "cuda:0"),
        runtime_paths=config.get("runtime_paths"), planner_config=config.get("planner"),
        octopi_config=config.get("octopi"), diffusion_steps=config.get("diffusion_steps", 10),
        seed=config.get("seed", 42),
    )
    print(f"[VLA-Touch] {contract['state_action_profile']} → bimanual 20D wire; "
          f"horizon={contract['horizon']} execute={config['control']['steps_per_inference']}", flush=True)
    bridge = None
    try:
        bridge = bridge_factory(
            address=connection["address"], port=connection["port"], token=token,
            add_port=connection.get("add_port"), retry_interval_s=connection.get("retry_interval_s", 1.0),
        )
        bridge.send_config(make_server_config(config, contract))
        timeout = float(connection.get("observation_timeout_s", 60.0))
        warmup_sequence, raw = bridge.receive_observation(timeout=timeout)
        projected = project_observation(raw, contract)
        policy.reset(projected, config["observation"]["language_prompt"])
        if observe_only:
            action = policy.predict(projected)
            output = Path(runtime.get("observe_output", "outputs/vlatouch/observe_only.npz"))
            output.parent.mkdir(parents=True, exist_ok=True)
            arrays = {k: v for k, v in projected.items() if isinstance(v, np.ndarray)}
            arrays["actions"] = np.empty((0, contract["action_dim"])) if action is None else action
            np.savez_compressed(output, **arrays)
            print(f"[VLA-Touch] Observation and inference saved: {output}", flush=True)
            return
        if not runtime.get("auto_start", False):
            input("[VLA-Touch] Ready. Press Enter to send START...")
        bridge.send_state("start", obs_seq=warmup_sequence)
        iteration = 0
        while limit == 0 or iteration < limit:
            sequence, raw = bridge.receive_observation(timeout=timeout)
            action = policy.predict(project_observation(raw, contract))
            if action is None:
                print("[VLA-Touch] Planner reports task complete", flush=True)
                break
            bridge.send_action(expand_action(action, raw, contract), sequence)
            iteration += 1
            print(json.dumps({"iteration": iteration, "obs_seq": sequence,
                              "instruction": policy.instruction}, ensure_ascii=False), flush=True)
        if limit and iteration == limit:
            # The legacy bridge signals chunk completion through its next observation.
            bridge.receive_observation(timeout=timeout)
    finally:
        if bridge is not None:
            try:
                bridge.send_state("stop")
            except Exception:
                pass
            finally:
                bridge.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(Path(__file__).parent / "configs" / "deploy_insert.yaml"))
    parser.add_argument("--check", action="store_true", help="Offline checkpoint, asset and dependency check")
    parser.add_argument("--observe-only", action="store_true", help="Infer from warmup observation without START/actions")
    parser.add_argument("--max-iterations", type=int)
    parser.add_argument("--address", help="Override robot bridge address")
    parser.add_argument("--port", type=int, help="Override robot bridge port")
    parser.add_argument("--no-planner", action="store_true", help="Use the fixed task prompt; no DeepSeek calls")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    if args.address:
        config["connection"]["address"] = args.address
    if args.port is not None:
        config["connection"]["port"] = args.port
    if args.no_planner:
        config.setdefault("planner", {})["enabled"] = False
    if args.check:
        contract = check_config(config)
        assets, dependencies = missing_assets(config, contract), missing_dependencies()
        print(json.dumps({
            "checkpoint_valid": True, "profile": contract["state_action_profile"],
            "state_dim": contract["state_dim"], "action_dim": contract["action_dim"],
            "horizon": contract["horizon"], "steps_per_inference": config["control"]["steps_per_inference"],
            "checkpoint": config["checkpoint"], "runtime_paths": config.get("runtime_paths", {}),
            "planner": "deepseek" if config.get("planner", {}).get("enabled") else "disabled",
            "octopi_enabled": bool(config.get("octopi", {}).get("enabled")),
            "missing_assets": assets, "missing_dependencies": dependencies,
        }, indent=2, ensure_ascii=False))
        return 2 if assets or dependencies else 0
    run(config, observe_only=args.observe_only, max_iterations=args.max_iterations)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
