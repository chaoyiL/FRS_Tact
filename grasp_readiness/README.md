# T1 抓取就绪判断

双臂拔管任务使用冻结的 T1 π0.5 和两个独立的二分类输出头。两爪起始保持全开，每侧连续 2 个有效观测的分数达到 0.8 后，该侧交还策略控制，直至会话结束。低于阈值会清零该侧计数。具体闭爪动作仍由策略决定。

T1 默认骨干已从 8k 切换到 6k。使用基于 8k 特征训练的分类头时，需先用 6k 重新提取特征并验证放行时机。

## 使用

从仓库根目录运行。默认分类头是 `grasp_readiness/outputs/best.pt`。部署环境由 `deploy/pi05/.venv` 提供。下面的检查只核对配置、资产路径和输出头，回放会实际加载 π0.5，均不连接机器人。

```bash
bash grasp_readiness/deploy.sh --mode pi05 --check
bash grasp_readiness/deploy.sh --mode frs --check
bash grasp_readiness/deploy.sh --mode pi05 --replay grasp_readiness/outputs/pi05/20261230_121847
```

真机先启动对应的 VB3 服务端，然后二选一启动客户端，确认后按 Enter 发送 START。

| 服务端模式 | 客户端命令 | 计数依据 |
| --- | --- | --- |
| `vision` | `bash grasp_readiness/deploy.sh --mode pi05` | 每个新 `obs_seq`。动作和分类共用一次 π0.5 前缀计算 |
| `frs` | `bash grasp_readiness/deploy.sh --mode frs` | 块内首次有效的转向请求。用该请求的最新双腕图和状态重新提取特征 |

预热、重复请求不计数。FRS 每个待判断的请求会增加一次前缀推理，客户端保存的块首观测无法完整还原块内判断。分类器自动放行夹爪，不使用普通部署的 `keep_gripper_open` 开关及 L/M/R 按键。支持 `--threshold`、`--consecutive`、`--max-iterations`、`--classifier`。

本入口只用于 T1 双臂 20 维状态，从[共享配置](../configs/tacfrs.yaml)读取 T1 资产、连接和控制参数：`pi05` 选择纯视觉，`frs` 选择 TR-07-residual。可用 `--config` 指定另一份同格式的共享配置，资产路径相对该配置文件解析。视觉模式固定每次执行一步，以便每次新观测判断；FRS 使用共享的每块步数和推理参数。观测分别写入 `grasp_readiness/outputs/pi05` 和 `grasp_readiness/outputs/frs`。更换骨干、相机方向、提示词或归一化统计量后需重新提取特征并验证。

## 标注

在客户端交互终端按 **C** 表示左手现在应闭合，按 **N** 表示暂时应保持张开。按键只保存样本。每次记录同一观测的左右腕 PNG、20 维状态和带有来源编号的 `labels.jsonl`，默认写入 `grasp_readiness/outputs/captures/`。同帧同标签去重，冲突标签报错。早期只有左腕 PNG 的记录会使用图像与 `obs_seq` 匹配客户端日志，读取同帧的左右腕 JPEG 和状态。右手没有人工按键标签。

## 训练

根目录环境提供 PyArrow、OpenCV 和 PyTorch，π0.5 部署环境提供 JAX 与模型依赖。脚本依次整理观测、提取特征、训练输出头。默认写入 `grasp_readiness/outputs/`，可通过 `READINESS_OUTPUT` 覆盖。训练会替换该目录的 `features.npz`、`metrics.json` 和 `best.pt`。本机全量训练命令如下。

```bash
bash grasp_readiness/train.sh \
  --data data/lerobot_v30/KaiyueChen/pick_01_vision_sample30 \
         data/pick_two_tube data/lerobot_v30/KaiyueChen/pick_tube_06 \
  --field-manifest grasp_readiness/outputs/sessions.yaml \
  --client-roots outputs/tr07_four/T1_pi05 outputs/tr07_four/T1_residual \
  --captures grasp_readiness/outputs/captures \
  --observation-root grasp_readiness/outputs/pi05
```

只使用示教时仅需 `--data`。特征提取默认同样使用共享配置的 T1 纯视觉资产；单独运行 `python -m grasp_readiness.extract` 时可通过 `--config` 指定共享配置。本地资产、真机日志与标注清单需自行提供。已有同一批观测和同一骨干的特征缓存时，可直接运行 `.venv/bin/python -m grasp_readiness.train --features grasp_readiness/outputs/features.npz`。

- 示教读取 `actions[9]` 和 `actions[19]` 的爪宽，单位为米。以最初 10 帧的中位数为基准，连续 3 帧收窄至少 4 mm 时取第一帧作为事件。事件前 6 帧为候选正例，提前至少 15 帧的区间随机取最多 12 个负例，均要求爪仍张开。
- 真机清单的 `sessions` 每项含 `mode`、`split`、`observations`、`left` 和 `right`。标签格式如 `left: {negative: [[1, 32]], positive: [[48, 56]]}`，区间含两端。FRS 需另给 `trace` 指向 `chunk_trace.jsonl`。路径相对清单，可用 `client_observations` 明确指定对应客户端会话。只用 `train` 中有标注的开爪帧，跳过 FRS 块首和重试。
- 每帧使用同一时刻的 224×224 RGB 双腕图、T1 指令和 20 维状态。现场日志以客户端首条状态还原双臂起始位姿，再计算相对位姿与爪宽。位置和爪宽用米，姿态为弧度旋转向量。状态顺序为左臂相对起点位姿和宽度、右臂相对起点位姿和宽度、左臂在右臂坐标系下的位姿。
- 每侧使用同侧 SigLIP 网格中两指之间的 8 个 patch 均值、最后一个有效融合 token 和归一化连续状态，维数为 2048 + 2048 + 20。每块按训练数据中心化并独立缩放。每侧训练一个带 L2 正则化的线性输出头，sigmoid 后用于门控。各来源按正负类别分配总权重，人工每类的权重是单个弱标注来源同类的两倍。未标注侧不参与训练。
- 本地保留 `tests/` 的工作区可按 `tests/README.md` 验证特征、训练、采集和部署循环。训练损失不能反映真机抓取成功率。
