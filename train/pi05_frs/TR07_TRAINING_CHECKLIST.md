# TacFRS 四任务训练清单（历史记录）

本清单记录 2026-12-30 的 16 组消融计划：T1 至 T4 各训练 4 个独立的 `TR-07-residual` 解码器，每组 40 轮，合计 640 轮。冻结 π0.5 和触觉编码器，不额外训练 Full。新训练使用[当前监督规则](README.md#残差版损失消融)；历史 Full 和消融的训练目标与当前规则不同。

## 1. 输入文件地址

| 任务 | 数据集 | 数据集网址 | 初始 π0.5 权重 | 初始权重网址 |
| --- | --- | --- | --- | --- |
| T1 双臂拔试管 | KaiyueChen/pick_01 | [pick_01 · e9121783](https://huggingface.co/datasets/KaiyueChen/pick_01/tree/e9121783bcd7e6a3feb4f9d42328226b6cf09734) | pi05_task1_0902_8k | [8k · 1362eceb](https://huggingface.co/KaiyueChen/pi05_task1_0902_8k/tree/1362eceb5fe3cf00af5c6460bb2c35badf0a76cf) |
| T2 双臂取面包、挤番茄酱 | KaiyueChen/bread_02 | [bread_02 · 41198c2d](https://huggingface.co/datasets/KaiyueChen/bread_02/tree/41198c2da2c23951b4141fdb97b799530d72d658) | pi05_task2_0902_12k | [12k · d9c44f5f](https://huggingface.co/KaiyueChen/pi05_task2_0902_12k/tree/d9c44f5f66c75f75fd66712151249fb22c62924c) |
| T3 右臂取管并插回 | KaiyueChen/insert_01 | [insert_01 · deead636](https://huggingface.co/datasets/KaiyueChen/insert_01/tree/deead6367f0a2d817306a28bcaecc089b5cfe653) | pi05_task3_0830_1w | [10k · bd63237a](https://huggingface.co/KaiyueChen/pi05_task3_0830_1w/tree/bd63237ad2923700b8f50b79fbb5afcab3945d66) |
| T4 右臂按面包机按钮 | KaiyueChen/press_01 | [press_01 · 4762ece7](https://huggingface.co/datasets/KaiyueChen/press_01/tree/4762ece7df747b205c2ac65bad5f3c35da38c867) | pi05_task4_0830_6k | [6k · d69071be](https://huggingface.co/KaiyueChen/pi05_task4_0830_6k/tree/d69071bee996ee600866b5406527f4a72c6cefd9) |

- 共用触觉编码器为 [KaiyueChen/encoder_ckpt_0824](https://huggingface.co/KaiyueChen/encoder_ckpt_0824/tree/1a432a8b9c1a38f75cb40c58a4924a401486d832)。保留 `checkpoint.json` 及其指向的参数文件。
- 使用各自 π0.5 的 `params/` 和 `assets/<asset_id>/norm_stats.json`，启用分位数归一化。T1 至 T4 的 `asset_id` 依次为 `pick_0102`、`bread_01020304`、`insert_0102_train90`、`press_0102`。
- **T3 本轮选用 `insert_01`**，不使用单任务示例中的 `insert_02`。四个原始数据集均为 LeRobot v2.1，保留全部轨迹编号及视觉、状态和触觉，转为 v3.0 后使用动作字段 `action`。

## 2. 训练参数

| 项目 | 历史设置 |
| --- | --- |
| 训练预算 | 沿用每组 40 轮，训练 batch size 32，每 2 轮验证一次。训练种子 42，独立初始化，`resume=false` |
| 数据划分 | 每任务 300 条训练轨迹、35 条验证轨迹，`split_seed=42`。同任务 4 组共用[原始划分](https://huggingface.co/liuchaoyi/TacFRS-TR07-four-tasks-d285331/tree/main/protocol)、动作缓存及触觉缓存 |
| 优化器 | AdamW，学习率 0.0003，预热 2 轮，余弦衰减至峰值的 10%，权重衰减 0.0001，梯度范数上限 1.0 |
| 模型与动作 | 宽度 256、6 层、4 头、MLP 倍率 4。动作块长 50，每臂修正 9 维，夹爪沿用 π0.5。T1、T2 残差为 18 维，T3、T4 为 9 维 |
| 采样与反演 | π0.5 正向采样 10 步，推理种子 0。每 5 帧选一个起点，每条轨迹去掉末尾 1 个动作块。SlerpFlow 反演严格 **15 步**，由仓库 `utils/reversal.py` 统一读取。FireFlow 端点积分和验证解码各 10 步 |
| 触觉和状态 | 图像 224 × 224，512 维特征，float16 缓存，每腕两路，历史 10 帧，间隔 3 帧，状态 dropout 0.1 |
| RTX 4090 调度 | 可按集群资源调整，每组 1 张。建议同时最多 4 张，每任务占 1 张并串行运行 4 组。有 1 至 3 张时按任务排队 |
| 预计算 | 适配 4090 的起始值为动作缓存 batch 4、触觉预计算 batch 32，各用 4 个加载进程。模型训练 batch 固定为 32 |

## 3. 实验范围

当时 Full 仅作为参数参照，`tr_variant=full`、`live_supervision=row`、`aux_decode_weight=4.0`、`sampled_step_weight=0.5`。四组均显式保留 0.5，使块首分支与实时分支等权。每组只改变表中一项，模型和指标按任务与组名独立保存。

| 消融 | 输出目录名 | 与 Full 的差异 | T1 | T2 | T3 | T4 |
| --- | --- | --- | :---: | :---: | :---: | :---: |
| Direct Action Initialization | `action_init` | `tr_variant: action_init`，以冻结 π0.5 动作替代反演初态 | ☐ | ☐ | ☐ | ☐ |
| w/o Tactile Information | `state_only` | `tr_variant: state_only`，解码器只接收状态条件 | ☐ | ☐ | ☐ | ☐ |
| w/o Time-aligned Loss | `loss_no_alignment` | `live_supervision: all`，实时分支由监督执行行改为监督全部 50 行 | ☐ | ☐ | ☐ | ☐ |
| w/o Endpoint Loss | `loss_no_endpoint` | `aux_decode_weight: 0.0`，两路都去掉训练端点损失 | ☐ | ☐ | ☐ | ☐ |

两项损失消融仍用 `tr_variant=full`。它们各自从头训练。每组按最小 `val_mse_gt` 选择 best，再用同一份配置独立复评。保留第 40 轮的指标。

[历史 Full](https://huggingface.co/liuchaoyi/TacFRS-TR07-four-tasks-d285331) 的原始训练缓存为 50 步反演，本轮消融使用 15 步缓存。引用历史结果时标明这一差异，避免把全部变化归因于单项消融。历史 T1/T3 10D 档案也采用两路等权，仅作归档和离线复评，不用于新训练或续训；新 Full 只监督实时行，No Alignment 只用块首观测监督整块。不能将跨训练规则的差异归因于单项修改。

## 4. 历史 Hugging Face 上传目标

- 计划新建私有模型仓库 `liuchaoyi/TacFRS-TR07-residual-ablations`，实验名 `four_tasks_20261230`。使用集群已授权的登录凭据。
- 每组目录为 `TR07-residual/four_tasks_20261230/<任务>/<组名>/`。例如 T1 第一组的权重放在 `TR07-residual/four_tasks_20261230/T1/action_init/best/`。
- 每组训练与复评成功后，上传 **best 完整快照**，在同组目录附 `train.yaml`、`history.csv` 和 `validation.json`。不上传 last、原始数据或缓存。
- 上传后核对文件清单与远端版本，保留 NAS 原件。上传失败时只重试该组的上传，不重复训练。

## 5. 原清单状态

原清单为「只检查清单」，当时的离线校验不启动训练、不创建远端仓库或上传文件。实际训练和上传状态以各组归档为准。
