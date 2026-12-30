"""从 LeRobot Parquet 构造抓取就绪分类样本。

输入中的 actions[9] 和 actions[19] 分别是左、右夹爪开度，单位为米；
对应的 RGB 图像分别来自 observation.images.camera0 和 camera1。
每个样本同时保留两腕 RGB 和原始 20 维 observation.state，不读取触觉。
"""

from dataclasses import dataclass
import json
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq

from . import CAMERA_KEYS


@dataclass(frozen=True)
class Samples:
    """对齐的双腕 RGB、π0.5 状态、二分类标签、来源轨迹和原始帧号。"""

    images: np.ndarray
    states: np.ndarray
    labels: np.ndarray
    episodes: np.ndarray
    frames: np.ndarray


_WIDTH_INDEX = {"left": 9, "right": 19}


def load_captures(root: Path, *, image_size: int, observation_root: Path | None = None) -> Samples:
    """读取去重人工标注；旧采集通过 obs_seq 和左腕 PNG 匹配客户端双腕观测。"""
    root = Path(root).expanduser()
    if not root.is_dir():
        raise ValueError(f"采集目录不存在：{root}")
    manifests = sorted(root.rglob("labels.jsonl"))
    if not manifests:
        raise ValueError(f"采集目录中没有 labels.jsonl：{root}")
    images, states, labels, episodes, frames = [], [], [], [], []
    client_sessions = sorted(Path(observation_root).expanduser().glob("*")) if observation_root else []
    for manifest in manifests:
        rows = {}
        with manifest.open(encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"无效采集标签 {manifest}:{line_number}") from exc
                if not isinstance(row, dict):
                    raise ValueError(f"无效采集标签 {manifest}:{line_number}")
                if row.get("side") != "left":
                    continue
                label = row.get("label")
                if type(label) is not int or label not in (0, 1):
                    raise ValueError(f"左腕采集标签应为 0 或 1，见 {manifest}:{line_number}")
                image_name, index = row.get("image"), row.get("index")
                if (not isinstance(image_name, str) or not image_name or Path(image_name).is_absolute()
                        or not isinstance(index, int) or isinstance(index, bool) or index < 0):
                    raise ValueError(f"采集图片路径或索引无效 {manifest}:{line_number}")
                if row.get("mode") == "frs":
                    chunk = row.get("chunk_id")
                    request = row.get("request_id")
                    obs_seq = row.get("obs_seq")
                    if type(chunk) is not int or chunk < 0:
                        raise ValueError(f"FRS 采集缺少 chunk_id：{manifest}:{line_number}")
                    if type(request) is int and request >= 0:
                        key = ("steer", chunk, request)
                    elif type(obs_seq) is int and obs_seq >= 0:
                        key = ("chunk", chunk, obs_seq)
                    else:
                        raise ValueError(f"FRS 采集缺少 request_id 或 obs_seq：{manifest}:{line_number}")
                else:
                    key = row.get("obs_seq")
                    if type(key) is not int or key < 0:
                        raise ValueError(f"采集缺少 obs_seq：{manifest}:{line_number}")
                image_path = manifest.parent / image_name
                if not image_path.is_file():
                    raise ValueError(f"无法读取采集图片 {image_path}")
                if key in rows:
                    old = rows[key]
                    if old["label"] != label or (manifest.parent / old["image"]).read_bytes() != image_path.read_bytes():
                        raise ValueError(f"同一观测有冲突的人工标注：{manifest}:{line_number}")
                    continue
                rows[key] = row
        if not rows:
            continue

        def matches_client(folder, row):
            if row.get("mode") == "frs":
                return False
            path = folder / f"step_{row['obs_seq']:06d}" / "observation_images_camera0.jpg"
            if not path.is_file():
                return False
            annotated = cv2.imread(str(manifest.parent / row["image"]))
            saved = cv2.imread(str(path))
            if annotated is None or saved is None:
                return False
            compressed = cv2.imdecode(cv2.imencode(".jpg", annotated)[1], cv2.IMREAD_COLOR)
            return np.array_equal(compressed, saved)

        old_rows = [row for row in rows.values() if not (row.get("right_image") and row.get("state"))]
        client = None
        if old_rows:
            candidates = [folder for folder in client_sessions if folder.is_dir() and matches_client(folder, old_rows[0])]
            if len(candidates) != 1:
                raise ValueError(f"无法唯一匹配客户端观测 {manifest}：{len(candidates)} 个候选")
            client = candidates[0]
        closed = False
        for key, row in rows.items():
            if row.get("right_image") and row.get("state"):
                paths = (manifest.parent / row["image"], manifest.parent / row["right_image"])
                state_path = manifest.parent / row["state"]
            else:
                if not matches_client(client, row):
                    raise ValueError(f"采集图片和客户端观测不匹配 {manifest}：{key}")
                step = client / f"step_{row['obs_seq']:06d}"
                paths = (step / "observation_images_camera0.jpg", step / "observation_images_camera1.jpg")
                state_path = step / "observation_state.npy"
            pair = []
            for path in paths:
                image = cv2.imread(str(path))
                if image is None:
                    raise ValueError(f"无法解码采集图片 {path}")
                image = cv2.resize(image, (image_size, image_size), interpolation=cv2.INTER_AREA)
                pair.append(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            state = np.asarray(np.load(state_path, allow_pickle=False), dtype=np.float32)
            if state.shape != (20,) or not np.isfinite(state).all():
                raise ValueError(f"采集状态必须是有限 20 维：{state_path}")
            closed |= bool(state[6] < .116)
            if closed:
                continue
            images.append(np.stack(pair))
            states.append(state)
            labels.append(row["label"])
            episodes.append(str(manifest.parent.resolve()))
            frames.append(row["index"] if isinstance(key, tuple) else key)
    if not images:
        raise ValueError(f"采集目录没有左腕样本：{root}")
    return Samples(np.stack(images), np.stack(states), np.asarray(labels, dtype=np.int64),
                   np.asarray(episodes), np.asarray(frames, dtype=np.int64))


def load_samples(
    roots: list[Path],
    *,
    sides: tuple[str, ...],
    image_size: int,
    seed: int,
    positive_frames: int = 6,
    negative_gap: int = 15,
    negatives_per_episode: int = 12,
    close_drop_m: float = 0.004,
    confirm_frames: int = 3,
) -> dict[str, Samples]:
    """读取一个或多个数据集根目录，返回各侧可按轨迹划分的样本。

    每个根目录须含 ``data/**/*.parquet``；同一根目录中的同一
    episode_index 即使分布在多个文件中，也会作为一条轨迹处理。
    不同根目录中的同一 episode_index 是不同轨迹。样本保留完整来源和
    episode_index，调用方需要划分时应按整条轨迹隔离。

    每侧以前 10 帧的开度中位数为基准；连续 confirm_frames 帧比基准
    低至少 close_drop_m 米时，第一帧为首次收窄事件。正样本取事件
    前 positive_frames 帧，负样本从事件前至少 negative_gap 帧中抽取；
    只保留开度仍在基准减 close_drop_m 以上的帧。负样本数按轨迹上限
    控制；事件后的帧、事件附近的灰区和明显未打开的帧均不参与训练。
    仅在完成轨迹选择后读取相机列，只解码所选帧。图像全帧缩放为
    image_size x image_size，不裁切。
    """
    if not roots:
        raise ValueError("至少需要一个数据集根目录")
    if not sides or len(set(sides)) != len(sides) or any(side not in CAMERA_KEYS for side in sides):
        raise ValueError("sides 必须是由 left、right 组成的非空不重复元组")
    for name, value in (
        ("image_size", image_size),
        ("positive_frames", positive_frames),
        ("negative_gap", negative_gap),
        ("negatives_per_episode", negatives_per_episode),
        ("confirm_frames", confirm_frames),
    ):
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ValueError(f"{name} 必须是正整数")
    if negative_gap <= positive_frames + 1:
        raise ValueError("negative_gap 必须大于 positive_frames + 1，以保留灰区")
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ValueError("seed 必须是非负整数")
    if not np.isfinite(close_drop_m) or close_drop_m <= 0:
        raise ValueError("close_drop_m 必须是正的有限米数")

    sources = [Path(root).expanduser().resolve() for root in roots]
    if len(set(sources)) != len(sources):
        raise ValueError("数据集根目录重复")
    rng = np.random.default_rng(seed)
    episodes = {}
    seen_files = {}
    for source in sources:
        data_dir = source / "data" if (source / "data").is_dir() else source
        files = sorted(data_dir.rglob("*.parquet")) if data_dir.is_dir() else []
        if not files:
            raise ValueError(f"数据集目录 {source} 下没有 data/**/*.parquet")
        for path in files:
            resolved = path.resolve()
            if resolved in seen_files:
                raise ValueError(f"数据集根目录 {seen_files[resolved]} 与 {source} 包含相同文件 {resolved}")
            seen_files[resolved] = source
            parquet = pq.ParquetFile(path)
            required = {"actions", "episode_index", "frame_index", "observation.state"}
            required.update(CAMERA_KEYS.values())
            missing = required - set(parquet.schema_arrow.names)
            if missing:
                raise ValueError(f"{path} 缺少列：{', '.join(sorted(missing))}")
            for row_group in range(parquet.num_row_groups):
                table = parquet.read_row_group(
                    row_group, columns=["actions", "episode_index", "frame_index"]
                )
                rows = zip(
                    table["episode_index"].to_pylist(),
                    table["frame_index"].to_pylist(),
                    table["actions"].to_pylist(),
                )
                for row, (episode, frame, action) in enumerate(rows):
                    if (not isinstance(episode, int) or isinstance(episode, bool) or episode < 0
                            or not isinstance(frame, int) or isinstance(frame, bool) or frame < 0):
                        raise ValueError(f"{path} 的 episode_index 和 frame_index 必须是非负整数")
                    widths = {}
                    for side in sides:
                        index = _WIDTH_INDEX[side]
                        try:
                            width = float(action[index])
                        except (TypeError, IndexError, ValueError) as exc:
                            raise ValueError(f"{path} 第 {row} 行的 actions[{index}] 无效") from exc
                        if not np.isfinite(width):
                            raise ValueError(f"{path} 第 {row} 行的 actions[{index}] 不是有限数")
                        widths[side] = width
                    key = (source, episode)
                    episodes.setdefault(key, []).append((frame, path, row_group, row, widths))

    # 在选择相机图像之前完成跨文件聚合、事件检测及样本索引选择。
    selections = {side: {} for side in sides}
    events = {side: 0 for side in sides}
    for key, records in sorted(episodes.items(), key=lambda item: (str(item[0][0]), item[0][1])):
        records.sort(key=lambda record: record[0])
        frames = np.array([record[0] for record in records], dtype=np.int64)
        if np.any(np.diff(frames) == 0):
            raise ValueError(f"轨迹 {key[0]}::{key[1]} 存在重复 frame_index")
        if len(records) < 10 + confirm_frames:
            continue
        for side in sides:
            widths = np.array([record[4][side] for record in records])
            initial = widths[:10]
            baseline = float(np.median(initial))
            # 容忍以 float32 存储的米数在阈值边界的舍入误差。
            slack = 2 * np.finfo(np.float32).eps * max(abs(baseline), close_drop_m)
            # 基准期间已发生明显动作、或夹爪已接近全闭时无法可靠标注。
            if baseline <= close_drop_m or np.ptp(initial) > close_drop_m + slack:
                continue
            below = widths <= baseline - close_drop_m + slack
            onset = None
            for start in range(10, len(records) - confirm_frames + 1):
                stop = start + confirm_frames
                if frames[stop - 1] - frames[start] == confirm_frames - 1 and np.all(below[start:stop]):
                    onset = start
                    break
            if onset is None:
                continue
            events[side] += 1
            onset_frame = frames[onset]
            opened = ~below[:onset]
            positive = np.flatnonzero(
                opened & (frames[:onset] >= onset_frame - positive_frames)
            )
            negative = np.flatnonzero(
                opened & (frames[:onset] <= onset_frame - negative_gap)
            )
            if not len(positive) or not len(negative):
                continue
            negative = rng.choice(negative, size=min(len(negative), negatives_per_episode), replace=False)
            selections[side][key] = (
                [(records[int(i)], 0) for i in sorted(negative)]
                + [(records[int(i)], 1) for i in positive]
            )

    for side in sides:
        if not selections[side]:
            raise ValueError(
                f"{side} 侧检测到 {events[side]} 条有收窄事件的轨迹，"
                "没有同时包含正负样本的轨迹"
            )

    keys = sorted(set().union(*(set(selections[side]) for side in sides)), key=lambda key: (str(key[0]), key[1]))
    result = {}
    reads = {}
    for side in sides:
        entries = [(key, record, label) for key in keys for record, label in selections[side].get(key, [])]
        images = np.empty((len(entries), 2, image_size, image_size, 3), dtype=np.uint8)
        states = np.empty((len(entries), 20), dtype=np.float32)
        labels = np.array([label for _, _, label in entries], dtype=np.int64)
        episode_ids = np.array([f"{key[0]}::{key[1]}" for key, _, _ in entries], dtype=str)
        frame_ids = np.array([record[0] for _, record, _ in entries], dtype=np.int64)
        result[side] = Samples(images, states, labels, episode_ids, frame_ids)
        for index, (_, record, _) in enumerate(entries):
            frame, path, row_group, row, _ = record
            reads.setdefault((path, row_group), []).append((row, frame, images, states, index))

    for (path, row_group), requests in reads.items():
        parquet = pq.ParquetFile(path)
        table = parquet.read_row_group(row_group, columns=[*CAMERA_KEYS.values(), "observation.state"])
        decoded_rows = {}
        for row, frame, output, states, index in requests:
            if row not in decoded_rows:
                state = np.asarray(table["observation.state"][row].as_py(), dtype=np.float32)
                if state.shape != (20,) or not np.isfinite(state).all():
                    raise ValueError(f"{path} 帧 {frame} 的 observation.state 必须是有限 20 维")
                images = []
                for side in ("left", "right"):
                    item = table[CAMERA_KEYS[side]][row].as_py()
                    payload = item.get("bytes") if isinstance(item, dict) else None
                    if not payload:
                        raise ValueError(f"{path} 帧 {frame} 的 {side} 相机没有内嵌图像")
                    decoded = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
                    if decoded is None:
                        raise ValueError(f"{path} 帧 {frame} 的 {side} 相机图像无法解码")
                    resized = cv2.resize(decoded, (image_size, image_size), interpolation=cv2.INTER_AREA)
                    images.append(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB))
                decoded_rows[row] = (np.stack(images), state)
            output[index], states[index] = decoded_rows[row]
    return result
