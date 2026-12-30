"""读取 VB3 服务端的真机回放，按整次会话隔离混训与测试。"""

import json
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import yaml

from . import CAMERA_KEYS


def read_sessions(path: Path) -> list[dict]:
    """清单路径相对 YAML，区间两端均为包含在内的 step 编号。"""
    data = yaml.safe_load(path.read_text())
    seen = set()
    result = []
    for entry in data["sessions"]:
        folder = (path.parent / entry["observations"]).resolve()
        if folder in seen:
            raise ValueError(f"重复的真机会话 {folder}")
        seen.add(folder)
        if entry["split"] not in ("train", "test") or entry["mode"] not in ("frs", "pi05"):
            raise ValueError(f"无效的 split 或 mode {folder}")
        if not folder.is_dir():
            raise FileNotFoundError(folder)
        labels = {}
        for side in CAMERA_KEYS:
            if side not in entry:
                continue
            labels[side] = {}
            for name, ranges in entry[side].items():
                if name not in ("positive", "negative"):
                    raise ValueError(f"未知标签 {name}")
                for start, end in ranges:
                    if not 0 <= start <= end:
                        raise ValueError(f"无效标签范围 {start}..{end}")
                    for index in range(start, end + 1):
                        if index in labels[side]:
                            raise ValueError(f"{folder} {side} 第 {index} 帧标签重叠")
                        labels[side][index] = int(name == "positive")
        if not labels:
            raise ValueError(f"{folder} 需要指定 left 或 right")
        trace = path.parent / entry["trace"] if entry["mode"] == "frs" else None
        client = (path.parent / entry["client_observations"]).resolve() if entry.get("client_observations") else None
        result.append(dict(folder=folder, mode=entry["mode"], split=entry["split"], trace=trace, labels=labels, client=client))
    if not result:
        raise ValueError("清单没有真机会话")
    return result


def _scalar(path):
    value = float(np.asarray(json.loads(path.read_text())).ravel()[-1])
    if not np.isfinite(value):
        raise ValueError(f"非有限值 {path}")
    return value


def _frame_numbers(session):
    folder = session["folder"]
    if session["mode"] == "pi05":
        for step in sorted(folder.glob("step_*")):
            yield int(step.name.split("_")[-1])
        return
    # VB3 FRS 每次 build_observation 保存一帧。块首仅供策略建块，不能计作分类请求。
    seen = set()
    with session["trace"].open() as stream:
        for index, line in enumerate(stream):
            row = json.loads(line)
            if row["record_type"] == "frs_chunk":
                timestamp = _scalar(folder / f"step_{index:06d}/timestamp.json")
                if abs(timestamp - row["observation_timestamp"]) > .001:
                    raise ValueError(f"观测和 FRS 日志未对齐 {folder} step {index}")
                continue
            if row["record_type"] != "frs_steer":
                raise ValueError(f"未知 FRS 日志类型 {row['record_type']}")
            key = row["chunk_id"], row["request_id"]
            if key not in seen:
                seen.add(key)
                yield index


def _client_session(session, client_roots):
    """用会话时间和块首图像对应客户端，避免把服务端首帧误当 episode 起点。"""
    if session.get("client") is not None:
        return session["client"]
    try:
        when = datetime.strptime(session["folder"].name.removeprefix("eval_obs_")[:15], "%Y%m%d_%H%M%S")
    except ValueError as exc:
        raise ValueError(f"需要在清单中指定 client_observations：{session['folder']}") from exc
    candidates = []
    for root in client_roots:
        for folder in Path(root).glob("*"):
            try:
                delay = (when - datetime.strptime(folder.name, "%Y%m%d_%H%M%S")).total_seconds()
            except ValueError:
                continue
            if not 0 <= delay < 120:
                continue
            step = folder / "step_000001"
            if not (step / "observation_state.npy").is_file():
                continue
            match = True
            for camera in (0, 1):
                saved = step / f"observation_images_camera{camera}.jpg"
                observed = session["folder"] / "step_000000" / f"camera{camera}_rgb.jpg"
                if not saved.is_file() or not observed.is_file():
                    match = False
                    break
                server_image = cv2.imread(str(observed))
                client_image = cv2.imread(str(saved))
                if server_image is None or client_image is None:
                    raise ValueError(f"无法解码客户端或服务端首帧：{folder}")
                if session["mode"] == "frs":
                    server_image = cv2.cvtColor(server_image, cv2.COLOR_BGR2RGB)
                if server_image.shape != client_image.shape:
                    server_image = cv2.resize(server_image, (client_image.shape[1], client_image.shape[0]))
                if np.mean(np.abs(server_image.astype(np.float32) - client_image.astype(np.float32))) > 5:
                    match = False
                    break
            if match:
                candidates.append(folder)
    if len(candidates) != 1:
        raise ValueError(f"无法唯一匹配现场客户端 {session['folder']}：{len(candidates)} 个候选")
    return candidates[0]


def _pose_matrix(pose):
    pose = np.asarray(pose, dtype=np.float64)
    if pose.shape != (6,) or not np.isfinite(pose).all():
        raise ValueError("姿态必须是有限 xyz 和旋转向量")
    matrix = np.eye(4)
    matrix[:3, :3] = cv2.Rodrigues(pose[3:])[0]
    matrix[:3, 3] = pose[:3]
    return matrix


def _matrix_pose(matrix):
    return np.r_[matrix[:3, 3], cv2.Rodrigues(matrix[:3, :3])[0].ravel()]


def _poses_and_widths(step):
    poses, widths = [], []
    for side in (0, 1):
        pos = np.asarray(json.loads((step / f"robot{side}_eef_pos.json").read_text()), dtype=np.float64).reshape(-1, 3)[-1]
        rot = np.asarray(json.loads((step / f"robot{side}_eef_rot_axis_angle.json").read_text()), dtype=np.float64).reshape(-1, 3)[-1]
        poses.append(_pose_matrix(np.r_[pos, rot]))
        widths.append(_scalar(step / f"robot{side}_gripper_width.json"))
    return poses, widths


def _episode_start(session, client_roots):
    client = _client_session(session, client_roots)
    state_path = client / "step_000001" / "observation_state.npy"
    state = np.asarray(np.load(state_path, allow_pickle=False), dtype=np.float64)
    if state.shape != (20,) or not np.isfinite(state).all():
        raise ValueError(f"客户端状态必须是有限 20 维：{state_path}")
    step = session["folder"] / "step_000000"
    poses, _ = _poses_and_widths(step)
    start = [poses[0] @ np.linalg.inv(_pose_matrix(state[:6])),
             poses[1] @ np.linalg.inv(_pose_matrix(state[7:13]))]
    if not np.allclose(_state(step, start), state, atol=2e-4, rtol=0):
        raise ValueError(f"客户端与服务端首帧状态不一致：{client}")
    return start


def _state(step, start):
    poses, widths = _poses_and_widths(step)
    return np.asarray(np.r_[_matrix_pose(np.linalg.inv(start[0]) @ poses[0]), widths[0],
                            _matrix_pose(np.linalg.inv(start[1]) @ poses[1]), widths[1],
                            _matrix_pose(np.linalg.inv(poses[1]) @ poses[0])], dtype=np.float32)


def _open_frames(session, side, *, client_roots=(), labelled_only=False):
    camera = 0 if side == "left" else 1
    labels = session["labels"][side]
    start = _episode_start(session, client_roots)
    for index in _frame_numbers(session):
        step = session["folder"] / f"step_{index:06d}"
        # VB3 全开约 0.1208 m。首次实际收窄后，回放画面不再代表常开策略。
        if _scalar(step / f"robot{camera}_gripper_width.json") < .116:
            break
        if labelled_only and index not in labels:
            continue
        images = []
        for cam in (0, 1):
            path = step / f"camera{cam}_rgb.jpg"
            image = cv2.imread(str(path))
            if image is None:
                raise ValueError(f"无法解码 {path}")
            # FRS 保存器将 RGB 直接传给 cv2.imwrite；纯视觉先转 BGR。
            if session["mode"] == "pi05":
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            images.append(image)
        yield index, images, _state(step, start), labels.get(index)


def field_samples(sessions, *, side, image_size, client_roots=(), split="train"):
    """只加载 train 会话中明确标注且仍处于全开状态的帧。"""
    from .dataset import Samples

    images, states, labels, episodes, frames = [], [], [], [], []
    for session in sessions:
        if session["split"] != split or side not in session["labels"]:
            continue
        for index, rgb, state, label in _open_frames(session, side, client_roots=client_roots, labelled_only=True):
            images.append(np.stack([cv2.resize(img, (image_size, image_size), interpolation=cv2.INTER_AREA) for img in rgb]))
            states.append(state)
            labels.append(label)
            episodes.append(str(session["folder"]))
            frames.append(index)
    if not images:
        return None
    return Samples(np.stack(images), np.stack(states), np.asarray(labels), np.asarray(episodes), np.asarray(frames))
