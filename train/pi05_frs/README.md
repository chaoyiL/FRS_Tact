# π0.5 单任务 TacFRS

[统一配置](../../configs/tacfrs.yaml)内有独立的 `train` 和 `deploy`。训练只读取前者，部署只读取后者。默认均为 TR-04、单右臂、每臂输出 9 维。修改训练版本不会切换在用策略。部署前要给 `deploy.frs.checkpoint` 指定对应权重。

## 版本和动作通道

| `tr_version` | 方法 | 监督与推理 |
| --- | --- | --- |
| TR-04 | `composite_nearest` | 逐腕 Gate 混合示范和冻结 VLA 目标，拟合一个整块速度场。低 Gate 的安全项取到两个端点的较小误差，高 Gate 用 rank 和 repair 约束。 |
| TR-06 | `learned_residual` | 从冻结 VLA 动作、触觉、首帧基线及状态预测有界残差和一个块级 Gate。部署跳过反演。 |
| TR-07 | `aligned_composite` | 整块和随机执行行均用三段 Gate、FM 和端点损失。网络和部署解码步骤与 TR-04 相同。 |

两段分别配置 `num_arms` 和 `output_dim_per_arm`。版本、臂数、动作通道顺序和解码器结构写入 checkpoint。训练和部署共用[规格](../../utils/tacfrs.py)与[解码器](../../utils/tr_decoder.py)。没有对应元数据的历史权重无法直接加载。

| 臂数 | 状态 / 触觉 | 每臂 9 维 | 每臂 10 维 |
| --- | --- | --- | --- |
| 1，右臂 | 7 维 / 右腕两路 | TR 输出 9 维，索引 9 取 VLA | TR 输出 10 维 |
| 2，左腕在前 | 20 维 / 两腕各两路 | TR 输出 18 维，索引 9、19 取 VLA | TR 输出 20 维 |

每腕顺序为位置 3 维、旋转 6 维、夹爪 1 维。9 维网络的输入、输出和动作监督都排除夹爪。双臂 VLA 若带 12 维填充，在相应段显式设置 `model.action_dim: 32`。填充不参与 TR 训练，部署保留 VLA 的值。默认 `camera0` 对应左腕、`camera1` 对应右腕。换臂数时同步使用匹配的 VLA 权重、归一化统计、数据和相机来源。

TR-01（示范 FM 和可选端点）、TR-02（VLA FM）只允许训练入口显式指定 `--ablation`。TR-03、TR-05 不可选。历史单臂消融见 [v2](ABLATION.md) 与 [v4](UNIFORM_LOSS.md)。[四任务共享训练](SHARED_FOUR_TASKS.md)另有原生缓存和活动腕掩码，使用独立入口。

## TR-07 的时间对齐

计划起点为 t，动作长度为 H。每个样本从 0 到 H−1 均匀抽取 k，保持起点的反演结果 Z、VLA 动作 A 和示范块不变。整块分支用起点触觉历史与状态。新增分支读取截止 t+k 的触觉历史和该帧归一化状态，仅用新 Gate 改写目标的第 k 行，速度和解码误差都只计该行。两分支共用流时间与状态丢弃掩码。

默认损失为 `0.5 × (FM + 4 × endpoint) + 0.5 × (FM_k + 4 × endpoint_k)`。`frs_training.sampled_step_weight` 只用于 TR-07，控制抽样行权重，取值在 (0, 1) 内，整块权重为其补数。`aux_decode_weight` 同时控制两个端点项。解码器保留计划内双向注意力，观测不会读取 t+k 之后的帧。

TR-07 只记录 `fm`、`decode`、`row_fm`、`row_decode` 四个损失分量及总和。三段 Gate 仍使用 `rank_low_gate_threshold` 和 `rank_high_gate_threshold`。配置中 Safety、Rank、Repair 的权重和 margin 仅用于 TR-04。从旧版 TR-07 切换时，建议使用新输出目录并关闭续训，避免混用两种训练目标和不同列的 `history.csv`。

## 训练和离线验证

从仓库根目录运行。示例需要本地 LeRobot v3 数据、含 `params/` 的 π0.5 权重、训练使用的 `norm_stats.json` 和冻结的触觉编码器。训练路径以仓库为基准，部署相对路径以 YAML 所在目录为基准。

```bash
bash scripts/setup_env.sh --pi05_frs_train
export PYTHONPATH="$PWD/train/pi05_frs/src:$PWD" PYTHONSAFEPATH=1
PY=train/pi05_frs/.venv/bin/python

# 仅校验训练字段。无需数据和 GPU。
"$PY" -m train.pi05_frs.tools.train_frs --check-schema

# 按实际资产修改配置。检查运行环境和输入，然后依次预计算触觉、冻结计划、训练 TR。
bash train/pi05_frs/scripts/start_frs_pi05_train.sh --check configs/tacfrs.yaml
FRS_FOREGROUND=1 bash train/pi05_frs/scripts/start_frs_pi05_train.sh configs/tacfrs.yaml

# 已有同源完整缓存时可单独训练，结束后复算 best 的离线验证指标。
"$PY" -m train.pi05_frs.tools.train_frs --config configs/tacfrs.yaml
"$PY" -m train.pi05_frs.tools.train_frs --config configs/tacfrs.yaml --evaluate
```

启动脚本会读 `env_path`，可用 `TRAIN_PI05_FRS_PYTHON` 指定训练解释器。不设 `FRS_FOREGROUND=1` 时优先用 tmux。默认示例限定 32 条训练、24 条验证轨迹和 12 轮。该预算限制动作缓存和训练样本，首次触觉预计算仍按数据集逐帧执行。对比不同 TR 时复用同一组缓存，每次改用独立的 `train.frs_training.output`。

- 有效窗口需要完整的历史和 H 步非终止动作。按 LeRobot 原始帧读取 t+k，缓存起点间距不会放大 k。状态与缓存起点不一致会报错。
- 各轮验证用相同的抽样位置和实时条件，记录归一化动作上的 `val_mse_gt`、`val_vla_mse_gt`、`val_mse_vla`。主版本按 `val_mse_gt` 最小值选模。此指标不含客户端旁路、限幅或 TR-04、TR-06 的时间加权。
- 输出包括 `history.csv`、`best` 和 `last`。同一训练中断后设置 `resume: true`，从完整轮次恢复模型与优化器。配置、缓存或版本变化需使用新输出目录。部署使用固定的 checkpoint 目录，复制时解引用软链接。详见[部署说明](../../deploy/pi05/README.md#tacfrs-单右臂与双臂)。

评估时间错配时，用同一批未参与训练的轨迹，固定初始化、批次、训练轮数与后处理。分开比较起点只解码一次、只更新状态、同时更新触觉和状态三种回放，并保留原始 VLA。按执行位置分段计算 MSE，先按轨迹求均值，再按轨迹做配对重采样。进一步对比仅加随机行、刷新条件、再刷新监督 Gate，可区分各项贡献。
