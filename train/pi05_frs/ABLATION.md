# π0.5 历史单手 FRS 的 decode 与 FM 目标消融

本页记录历史配方，模板为 [ablation_right.yaml](configs/ablation_right.yaml)。通过训练入口复跑时显式传入 `--ablation`。当前单任务的模型、触觉刷新和损失消融见 [TR-07 消融](README.md#tr-07-消融)。

2026-09-17 新增完整去掉触觉自适应监督的独立复跑：
`outputs/pi05_frs_insert02_all_gt_ablation_20260917`。
三组从头训练 30 epochs、batch 64、seed 42；full 和 no_decode 沿用原实验设置。
第三组继续使用目录名 `gt_endpoint`，但设置 `composite_fm_target=gt`、
`composite_decode_target=gt`，FM 与 decode 均监督完整 10 维 GT，decode 权重保持 4，
safety/rank/repair 全部关闭。触觉输入保持不变，gate 用于诊断和原 best 选择规则。
只读复用上一轮缓存，保留相同的训练/内部验证划分和外部前 60,000 个窗口。
目录内 `run_pipeline.py` 使用固定源码快照，自动完成三组训练、best 导出、
train/val/external 的 all10 评估、论文样式图与数值校验；状态记录在 `runtime_status.json`。
创建该消融可使用准备入口的 `--supervision-ablation all_gt`；默认 `endpoint` 保留旧语义。

Task4 press_01 的独立复跑位于 `outputs/pi05_frs_task4_press01_ablation_s10_20260917`。
使用 `pi05_task4_0830_6k` 和 `press_0102` 统计，从头训练普通 FM；提供的
`pi05_frs_right_press_v3_best` 是 learned residual 架构，仅供参考，不用于初始化。
按用户要求恢复 safety=0.5、rank=4、repair=2，三组仍只分别改变 decode 权重或 FM 的 Y。
每隔 10 帧采样一个动作起点：14,467 个训练窗口、1,632 个验证窗口，episode 分别为 720/80。
原 H=50 动作时间分辨率和触觉历史步距 3 保持不变；触觉 cache 仅覆盖这些起点所需的
146,590 个历史/首帧，读取未编码帧会明确报错。原数据 197,500 帧保留。
目录内 `run_pipeline.py` 自动完成缓存、30 epochs 训练、best 导出和 train/val 的 all10 图表。
验证入口新增 `--evaluation-set val`，仅读取该 checkpoint 原始 cache 中的 val split；
图中注明这些 episode 同时用于 best 选择，不能称为独立测试集。

2026-09-17 新增独立的 **FM + decode** 实验：
`outputs/pi05_frs_insert02_fm_decode_ablation_20260917`。
三组统一将 `low_gate_safety_weight`、`rank_weight`、`repair_weight` 设为 0；
full 使用 `FM(Y_gated) + 4*decode`，no_decode 仅使用 `FM(Y_gated)`，
gt_endpoint 使用 `FM(GT_all10) + 4*decode`。其余训练设置及内部验证 best 选择规则沿用上一轮。
本轮为 batch 64、30 epochs、seed 42，重新初始化三组模型，只读复用已完成缓存。
独立目录内的 `run_pipeline.py` 自动完成训练、best 导出、外部 60,000 个窗口及训练 split
的 all10 评估、作图与结果校验；`runtime_status.json` 记录进度。
所有原始记录和上一轮结果保留。创建同类配置可使用准备入口的 `--loss-profile fm_decode`；
默认 `--loss-profile original` 仍生成下述旧配方。

本实验使用 `pi05_task3_0830_1w`，FRS 在 `KaiyueChen/insert_02` 上训练，
`KaiyueChen/insert_01` 只用于外部数值验证。重新训练完整模型作为对照。
已有 `pi05_frs_insert_01_right_two_face_arm9_epoch10` 使用 insert_01 训练，
不能作为本实验的独立对照，也不用于初始化任一组。

## 三组设置

| 名称 | FM 目标 Y | decode 权重 | 其他损失 |
| --- | --- | --- | --- |
| full | 前 9 维 `alpha*GT+(1-alpha)*VLA`，夹爪为 VLA | 4 | safety=0.5，rank=4，repair=2 |
| no_decode | 同 full | 0 | 同 full |
| gt_endpoint | 完整 10 维 GT | 4 | 同 full |

`gt_endpoint` 仅替换 FM 目标；decode 的 GT/VLA 加权保持原设计。
Gate 仍按真实触觉变化计算，不能通过强制 Gate=1 实现消融，否则会改变四项辅助损失。
完整 GT 包括夹爪目标；推理保存完整 decoder 原始输出，以及夹爪替换为 VLA 后的执行动作。
仅输出 `all10` 指标与图，计算完整 10 维 decoder 原始输出（包含原始夹爪）。
所有结果解释统一使用这一口径，原始推理数组及训练记录保留。
训练损失与 best checkpoint 的选择继续使用原有定义，10D 报告不参与优化或 checkpoint 选择。

三组共用 VLA、归一化统计、冻结触觉编码器、数据/cache、episode 划分、训练 seed=42、
初始化、batch 顺序、采样随机数、网络结构和训练预算。默认训练 30 epochs，batch size 128，
每 5 epochs 内部验证；其余参数来自 `configs/ablation_right.yaml`。
insert_02 按 episode 划分 90% 训练、10% 内部验证。三组采用相同训练预算，
仅评估由 insert_02 内部验证选出的 `best`。训练目录中的 `last` 保留用于恢复训练，不进行外部评估。

## 数据与运行

原始 v2.1 parquet 内嵌图像，转换到独立 v3 目录；原始目录和下载的固定 revision 保留。
转换后的 action key 为 `action`，7D state/10D action，右腕视觉加右手两面触觉。
任务使用完整原始数据，action cache 统一保留可构成完整 horizon 的起点；被排除的尾部仍保留在原始数据中。
外部 cache 的 `frame_stride=1`，评估读取该 cache 的两个 split，覆盖所有有效起点。

准备配置（不会开始训练，也不会覆盖已有实验目录）：

```bash
python -m train.pi05_frs.tools.prepare_single_hand_ablation \
  --output-root train/pi05_frs/outputs/pi05_frs_insert02_ablation_20260916 \
  --vla-checkpoint checkpoints/model/pi05_task3_0830_1w \
  --norm-asset insert_0102_train90 \
  --train-root data/frs_ablation/lerobot_v30/KaiyueChen/insert_02 \
  --eval-root data/frs_ablation/lerobot_v30/KaiyueChen/insert_01 \
  --tactile-encoder checkpoints/encoder/encoder_ckpt_0824
```

在 Python 3.12 训练环境、GPU 驱动和完整转换数据就绪后运行：

```bash
bash train/pi05_frs/scripts/run_single_hand_ablation.sh \
  train/pi05_frs/outputs/pi05_frs_insert02_ablation_20260916
```

已有 best 和训练 cache 时，可以在实际训练 split 上生成相同的 all10 轨迹与 Gate 分组图：

```bash
python -m train.pi05_frs.tools.evaluate_single_hand_ablation \
  --experiment-root train/pi05_frs/outputs/pi05_frs_insert02_ablation_20260916 \
  --snapshot best --evaluation-set train
```

结果写入独立的 `evaluation/train/best`。该入口校验 checkpoint 与训练 cache 的记录哈希，
只读取原始 train split，排除内部验证集，并保存原 cache 索引和逐样本预测。图中标注
`TRAIN split; observations seen during training`，仅输出完整 10 维报告。
省略 `--evaluation-set` 时继续使用原 external 模式。

也可以按生成的 YAML 分阶段运行。默认关闭 resume；若需要恢复中断训练，必须明确使用同一组
的完整配置和 checkpoint。不同 FM 目标、不同 decode 权重的 checkpoint 不能混用作 resume。
源代码快照和配置 SHA256 保存在实验目录；修改配方应新建实验目录。

## 输出与保留策略

```text
experiment/
  experiment.json                 # 条件定义、配置哈希、比较规则
  configs/{full,no_decode,gt_endpoint,external}.yaml
  provenance/                     # 源码快照、源码哈希、git revision/diff
  cache/train_actions/            # VLA 输出、x_base、GT、state、sample/split 索引
  cache/external_actions/
  cache/tactile/                  # 所有模型共享的冻结触觉特征及元数据
  runs/{full,no_decode,gt_endpoint}/
    history.csv                  # 每 epoch 总损失/分项损失/验证指标
    training_batches.jsonl       # 每 batch loss、cache 索引、Gate、PRNG key
    metrics_all10/
      definition.json            # 维度、原始输出、归一化与选择规则说明
      history.csv                # 对应维度的验证指标；共享原训练 loss
      validation_samples_epoch_*.npz # 每次内部验证的逐样本指标与索引
      training_curves.png         # loss 与对应维度的验证 MSE
      training_overview.png
      single_hand_behavior.png
      gate_diagnostics.png
      single_hand_action_examples.png
    .checkpoint-generations/     # 保留训练器写出的不可变 generations
    last/ best/                  # 模型权重、优化器状态、目标与 cache 元数据
  exports/{full,no_decode,gt_endpoint}/best/
  logs/
  evaluation/best/
    inputs/*.npy                 # 全部 GT、VLA、x_base、state、Gate、触觉变化、episode/frame
    {full,no_decode,gt_endpoint}/
      raw_predictions.npy        # [N,H,10] 原始 FRS 输出
      executed_predictions.npy   # [N,H,10] 夹爪保留 VLA 的输出
      raw_physical.npy           # 反归一化后的原始输出
      executed_physical.npy      # 反归一化后的执行动作
      metrics_all10/
        definition.json
        per_sample.csv           # 每个观察起点的全 horizon 指标
        per_episode_region.csv
        groups.json
      checkpoint.json
    metrics_all10/paired_episode_comparisons.csv
    plots/all10/episodes/*.png # 完整 10 维动作曲线及 Gate
    plots/all10/gate_region_comparison.{png,svg}
    norm_stats.json
    cache_manifest.json
    status.json
```

评估拒绝覆盖输出目录；未完成运行保留 `status=running` 与各模型完成样本数，不能作为最终结果。
best checkpoint 导出为独立目录，不依赖会变化的 best 链接。原始训练数据、cache 和日志均不清理。
逐 batch 分项值已乘训练权重；不同消融的总训练 loss 不直接作为方法优劣依据。

## 轨迹与触觉分组分析

这是离线 open-loop 实验：对相同记录观测和相同 VLA 随机种子生成预测，再复用完全相同的
VLA 输出、反向积分起点、触觉和 state 给三组 FRS。GT 只用于监督/计算指标，不作为推理条件。
不会把某模型的预测反馈为下一帧观测，因此这些图不代表机器人闭环 rollout。

保留每个观察起点的完整 H=50 动作 chunk。episode 图取每个观察起点预测的第一步，避免把
重叠 chunk 拼接或平均后误称为真实轨迹；完整 horizon 可从 NPY 重画。图使用数据集原单位，
指标使用共享归一化空间，对完整 10 维计算全 horizon MSE：
`MSE = sum((prediction - target)^2) / (H * 10)`。
图中标明 `10D action (dims 0-9; raw gripper included)`。
训练 loss 沿用实际训练目标，报告复用已保存的推理输出、Gate 分组和 best checkpoint。

“触觉信息多/少”在此操作化为相对 episode 首帧的冻结特征余弦变化，以及其 Gate：
低区 `w<=0.3`、中区 `0.3<w<0.7`、高区 `w>=0.7`。它是触觉变化强度的代理，
不等同于对触觉信息量的直接测量。所有模型使用同一分组，报告样本数和 episode 数。

以下每项仅输出 all10 版本，逐样本 CSV 标明 `metric_dimensions=10`：

- `mse_gt = MSE(FRS, GT)` 与 `mse_vla = MSE(FRS, VLA)`。
- `preference_delta = mse_gt - mse_vla`：负值更靠近 GT，正值更靠近 VLA。
- `gt_gain = MSE(VLA, GT) - mse_gt`：正值表示比 VLA 更准确，负值表示变差。
- 更靠近 GT/VLA 的比例、等距比例、低 Gate 偏离 VLA 超过 0.03 的比例。

分别报告按 sample 和按 episode 平均的结果；配对比较以 episode 为 bootstrap 单位，
给出 2000 次采样的 95% 区间，避免重叠 chunk 造成虚假的样本量。
单个 seed 的区间只反映 episode 采样差异，不反映重复训练的随机性。
分析应同时看偏好和实际 GT 改善，不能把“更接近 GT 而非 VLA”自动解释为修正有效。

VLA 固定为用户指定的 task3 checkpoint；本实验的外部划分是针对 FRS。
并未核实 task3 预训练是否接触过外部数据，不能据此宣称整个系统在完全未见数据上泛化。
