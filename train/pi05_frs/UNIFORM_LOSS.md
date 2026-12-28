# 单臂 FRS 历史 v4 消融

本页保留历史实验的复现说明，运行时使用 `--ablation`。[当前主链路](README.md)使用紧凑动作通道。历史 v4 的各项动作损失共用以下配置。

```yaml
frs_training:
  loss_mode: composite_gated
  loss_action_dim: 9          # 9: dims 0–8；10: dims 0–9
  supervision_mode: tactile_adaptive  # 或 gt
```

| 模型 | FM | Endpoint reconstruction | Safety / rank / repair |
|---|---|---|---|
| full | tactile-adaptive | tactile-adaptive，权重 4 | tactile-adaptive，权重 0.5 / 4 / 2 |
| w/o Endpoint Reconstruction | tactile-adaptive | 关闭 | tactile-adaptive，权重 0.5 / 4 / 2 |
| w/o Tactile-adaptive Supervision | GT | GT，权重 4 | 全部关闭 |

表中的每个启用项都在同一个 `loss_action_dim` 上计算均方误差，分母为 horizon × dimension。
9 维模式还会在 FM 输入、每一步 ODE 速度和解码状态中排除第 10 维，避免无监督夹爪通道漂移影响机械臂。
10 维模式对夹爪使用相同的监督策略，不在主指标中替换为 VLA 的夹爪值。
GT 模式保留触觉和状态输入、固定缓存的 x_base，但训练目标与 gate 数值及 VLA target 无关。

新配置禁止同时设置旧的 `composite_fm_target` / `composite_decode_target`；GT 模式下任何非零 gate 辅助损失都会报错。
checkpoint 使用 objective version 4，记录维度和监督策略；不允许恢复旧混合目标的 checkpoint。
旧接口仅保留用于历史实验兼容，新实验由 `tools/prepare_uniform_ablation.py` 生成。

验证、checkpoint 选择和最终训练集报告使用同一维度。两个维度的 MSE 分母不同，应各自与相同维度的 VLA 基线比较。
各组保留原来的验证选择规则；均完整训练 20 代，最终主报告使用各组的 best checkpoint，并注明实际 best epoch。

本次输出：`outputs/pi05_frs_insert02_uniform_9d10d_20ep_20260917/`。

- 配置：`arm9/configs/`、`all10/configs/`
- 训练：`arm9/runs/`、`all10/runs/`
- 训练集评估：各模式下的 `evaluation/train/best/`
- 统一状态：`runtime_status.json`
- 校验后的汇总：`results_summary.json`（全部完成后生成）
- 自动串行执行：实验目录内 `run.sh`；当前 tmux 会话 `frs_uniform_9d10d_20ep`
- 数值与梯度检查：`tests/test_uniform_supervision.py`；原始检查日志和已知历史测试失败记录在实验的 `provenance/`
