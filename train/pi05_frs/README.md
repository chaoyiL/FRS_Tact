# π0.5 单任务 TacFRS

四个任务分别训练残差模型时，见[四任务训练清单](TR07_TRAINING_CHECKLIST.md)。其中列出了数据和源权重、16 组消融的训练参数及上传范围。本轮不额外训练 Full。

[统一配置](../../configs/tacfrs.yaml)的 `train` 和 `deploy` 独立读取，均以 `TR-07-residual` 为主链路。默认训练单右臂、每臂输出 9 维，输出到 `train/pi05_frs/outputs/insert02/tr07_residual`。[四任务部署](../../deploy/pi05/README.md)默认使用发布的残差权重。部署新训练的模型时，用 `--frs-checkpoint` 指定对应的 `best` 或 `last`。

原版 `TR-07` 已基本弃用，未来可能移除。复现原版时，训练须显式设置 `train.tr_version: TR-07` 并使用独立输出目录，部署须显式选择 `gate` 和对应的原版权重。

反演步数只在 [configs/tacfrs.yaml](../../configs/tacfrs.yaml) 的 `train.action_cache.reverse_steps` 定义，严格固定为 15 步，不得随意修改。训练、缓存和部署均通过 [utils/reversal.py](../../utils/reversal.py) 读取，命令行不能覆盖。使用旧缓存前需确认其反演步数一致。

## 版本和动作通道

| `tr_version` | 方法 | 监督与推理 |
| --- | --- | --- |
| TR-04 | `composite_nearest` | 逐腕 Gate 混合示范和冻结 VLA 目标，拟合一个整块速度场。低 Gate 的安全项取到两个端点的较小误差，高 Gate 用 rank 和 repair 约束。 |
| TR-06 | `learned_residual` | 从冻结 VLA 动作、触觉、首帧基线及状态预测有界残差和一个块级 Gate。部署跳过反演。 |
| TR-07-residual | `aligned_residual_flow` | 主链路。从反演结果出发，默认只监督实时观测对应的随机执行行，预测归一化动作残差。无 Gate，解码后加回冻结的 VLA 动作。 |
| TR-07 | `aligned_composite` | 基本弃用的原版。逐腕三段 Gate 混合示范和 VLA 监督，直接解码完整动作。 |

训练使用 `train.num_arms`，部署臂数由任务决定。两段分别配置 `output_dim_per_arm`。版本、臂数、动作通道顺序和解码器结构写入 checkpoint。训练和部署共用[规格](../../utils/tacfrs.py)与[解码器](../../utils/tr_decoder.py)。没有对应元数据的历史权重无法直接加载。

| 臂数 | 状态 / 触觉 | 每臂 9 维 | 每臂 10 维 |
| --- | --- | --- | --- |
| 1，右臂 | 7 维 / 右腕两路 | TR 输出 9 维，索引 9 取 VLA | TR 输出 10 维 |
| 2，左腕在前 | 20 维 / 两腕各两路 | TR 输出 18 维，索引 9、19 取 VLA | TR 输出 20 维 |

每腕顺序为位置 3 维、旋转 6 维、夹爪 1 维。9 维网络的输入、输出和动作监督都排除夹爪。双臂 VLA 若带 12 维填充，在相应段显式设置 `model.action_dim: 32`。填充不参与 TR 训练，部署保留 VLA 的值。默认 `camera0` 对应左腕、`camera1` 对应右腕。换臂数时同步使用匹配的 VLA 权重、归一化统计、数据和相机来源。

历史单臂消融见 [v2](ABLATION.md) 与 [v4](UNIFORM_LOSS.md)，复跑这些配方时才使用 `--ablation`。[四任务共享训练](SHARED_FOUR_TASKS.md)另有原生缓存和活动腕掩码，使用独立入口。

## 两版 TR-07 的目标和时间对齐

在选定的归一化通道上，A 为冻结的 VLA 动作块，G 为同帧示范，Z 为 Full 的反演起点。每个样本均匀抽取执行位置 k ∈ [0, H−1]。实时分支使用截至 t+k 的触觉历史和该帧状态。解码器保留整块双向注意力，流输入为 `(1 − u) Z + u Y`，目标速度为 `Y − Z`。

- **TR-07-residual** 默认只计算第 k 行的 `FM_k + 4 × endpoint_k`，记录 `row_fm` 和 `row_decode`。目标 `Y = G − A`，端点项为预测残差与 Y 的均方误差。旋转在 6D 表示上逐分量做差。训练跳过块起点条件的前向计算，不使用 Gate 或首帧基线。验证和推理将残差加回 A。
- **TR-07** 默认使用 `0.5 × (FM + 4 × endpoint) + 0.5 × (FM_k + 4 × endpoint_k)`。整块分支使用起点 t 的观测，以首帧触觉为基线，用逐腕三段 Gate 构造 `Y = g G + (1 − g) A`。实时分支只用当前 Gate 重算第 k 行的 Y。端点项分别计算对 G、A 的 MSE，再按 g 和 1 − g 加权。

`frs_training.sampled_step_weight` 是实时分支权重，块首分支权重为其补数。残差版取值 (0, 1]，默认 1.0。原版取值 (0, 1)，默认 0.5。启用块首分支时额外记录 `fm`、`decode`，两路共享 A、Z、流时间 u 和状态丢弃掩码。`aux_decode_weight` 控制端点项系数，默认为 4。Safety、Rank、Repair 仅用于 TR-04。

续训要求完整优化器状态和相同的实际监督权重。复现或续训原先两路等权的残差模型时，显式设置 `sampled_step_weight: 0.5`。已有残差权重仍可离线评估和部署。旧残差配置需将版本名从 `TR-07` 改为 `TR-07-residual`，保留原路径。加载时按 `loss_mode=aligned_residual_flow` 或 `aligned_direct_residual` 识别残差版，两版权重不可混用。

## TR-07 消融

主链路 `TR-07-residual` 支持四个模型变体、一项触觉刷新消融和[两项损失消融](#残差版损失消融)，均使用普通训练入口，无需 `--ablation`。原版 `TR-07` 仍支持前五项，可显式选择以复现历史实验。

### 模型变体与触觉刷新

在[统一配置](../../configs/tacfrs.yaml)中设置 `train.tr_version` 和 `train.tr_variant`，两版均使用普通训练入口。T3 残差消融部署用 `start_task.sh T3 residual --ablation <实验名>`，选择与权重相符的变体、臂数和维度。

| `tr_variant` | 初态和网络条件 | 主链路 `TR-07-residual` | 原版 `TR-07` |
| --- | --- | --- | --- |
| `full` 对照 | 反演 Z，触觉和状态 | 积分到残差 | 积分到动作 |
| `action_init` | 用 A 替换 Z，触觉和状态 | 积分到残差 | 积分到动作 |
| `direct_residual` | A、触觉和状态，跳过流积分 | 单次回归残差 | 单次回归动作 |
| `state_only` | 反演 Z，网络只接收状态条件 | 无 Gate | 保留训练标签的 Gate |
| `random_action_cond` | 独立高斯初态，触觉、状态和 A | 积分到残差 | 积分到动作 |
| `full` 触觉刷新消融 | 复用对应版本的 Full 权重，状态始终实时更新 | 只改变可见触觉 | 只改变可见触觉 |

`direct_residual` 也遵循上述实时行权重，不使用 FM 或 `aux_decode_weight`。残差版默认只记录抽样行残差 MSE（`row_residual`），开启整块监督时增加 `residual`。原版记录 Gate 加权的动作端点 MSE（`action`、`row_action`）。对应的 `loss_mode` 分别为 `aligned_direct_residual` 和 `aligned_direct_composite`。

`action_init`、`direct_residual`、`random_action_cond` 在线跳过反演，训练可复用 Full 的冻结计划缓存。随机初态在同一计划内共享，训练时每轮重新采样，验证时固定。部署用 `deploy.frs.noise_seed`（默认 0）、`noise_trial_id`（默认 `default`）和块编号确定初态。配对比较用相同种子和试次标识。

五项消融均可离线计算误差。每个版本分别训练 `full` 和四个非默认变体，使用独立的 `train.frs_training.output`。对各自的 `best` 执行 `--evaluate`，固定验证集、动作通道和种子以便比较。触觉刷新只需复用 `full` 的权重，合计 5 份权重、7 组评估（含实时对照）。

触觉刷新消融只适用于两版 `full`。部署设置 `deploy.frs.tactile_refresh`，离线用 `--evaluate --eval-tactile-refresh live|frozen|every_6`。离线评估时，执行行 k 对应的触觉窗口分别截至第 k 行、第 0 行或第 `(k // 6) * 6` 行，状态始终取第 k 行。部署冻结模式取块内首次请求的触觉，原版若启用低 Gate 旁路，Gate 使用同一可见窗口。训练期间验证始终使用实时触觉。离线验证只对抽样行评分。

### 残差版损失消融

T3 插管沿用 [Residual Full 配方](configs/t3_residual_full.yaml)。三组均为 `TR-07-residual`、`tr_variant: full`，显式写入 `sampled_step_weight: 0.5`，匹配 `d285331` 的两路等权训练。块首分支始终监督整块，实时分支始终使用 t+k 的触觉和状态。下表的开关均位于 `train.frs_training`。

| 输出目录 | `live_supervision` | `aux_decode_weight` | 实时分支的监督 |
| --- | --- | ---: | --- |
| `full`（配对对照） | `row`（默认） | 4 | 第 k 行 FM 和端点 |
| `loss_no_alignment`（L1） | `all` | 4 | 全部 H 行分别对齐各自的速度和残差目标，按位置取均值 |
| `loss_no_endpoint`（L2） | `row` | 0 | 第 k 行 FM。两路均跳过训练端点积分，`decode`、`row_decode` 记零 |

`row_fm` 和 `row_decode` 始终记录实时分支的加权均值。两项消融各自从头训练，不叠加，不从 Full 续训。旧快照缺少 `live_supervision` 时按 `row` 识别。监督范围或端点系数不同的断点不能混用。

先核对 Full 的资产路径、`insert_01` 的 300 条训练和 35 条验证轨迹，以及动作和触觉缓存。历史发布权重的反演步数与当前训练不同，配对条件见[四任务训练清单](TR07_TRAINING_CHECKLIST.md)。默认模板使用仓库相对路径，已有同条件 Full 可用 `--full-config` 指定其训练 YAML。生成器只写新配置，默认放在 Full 输出的同级 `configs/`。加 `--include-variants` 可一次生成两项损失消融和上述四个模型变体。

```bash
export PYTHONPATH="$PWD/train/pi05_frs/src:$PWD" PYTHONSAFEPATH=1
PY=train/pi05_frs/.venv/bin/python
ROOT=train/pi05_frs/outputs/T3/residual
"$PY" -m train.pi05_frs.tools.prepare_tr07_ablation --output-root "$ROOT"

# 复用已准备好的同源缓存，先 L1 后 L2。每组训练完成后独立重载 best。
for name in loss_no_alignment loss_no_endpoint; do
  cfg="$ROOT/configs/$name.yaml"
  "$PY" -m train.pi05_frs.tools.train_frs --config "$cfg" --check-schema || break
  "$PY" -m train.pi05_frs.tools.train_frs --config "$cfg" || break
  "$PY" -m train.pi05_frs.tools.train_frs --config "$cfg" --evaluate || break
done
```

三组均从反演 Z 出发，验证和部署保持 10 步 FireFlow、实时反馈和当前行执行。单臂 9 维动作取 `A_k + 预测残差_k`，夹爪沿用 VLA。按最小 `val_mse_gt` 选择 best，另报 `history.csv` 第 40 轮的 last。35 条验证轨迹参与选模，比较验证误差时使用 `100 × (消融 / Full − 1)%`，实机成功率单独报告。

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

启动脚本会读 `env_path`，可用 `TRAIN_PI05_FRS_PYTHON` 指定训练解释器。不设 `FRS_FOREGROUND=1` 时优先用 tmux。默认示例限定 32 条训练、24 条验证轨迹，训练 40 轮，每两轮验证一次。该预算限制动作缓存和训练样本，首次触觉预计算仍按数据集逐帧执行。对比不同 TR 时复用同一组缓存，每次改用独立的 `train.frs_training.output`。

- 有效窗口需要完整的历史和 H 步非终止动作。按 LeRobot 原始帧读取 t+k，缓存起点间距不会放大 k。状态与缓存起点不一致会报错。
- 训练时 JAX 在批次间传递模型和优化器的数组，轮末再还原完整状态供验证和保存。当前批计算期间预取下一批，检查当前损失为有限值后再更新下一批。末批按实际样本数计入均值。
- 单源 `TR-07-residual` 的 `full` 和 `action_init` 可在 Python 训练命令或启动脚本前加 `FRS_DEVICE_STEPS_PER_CALL=16`。需要完整的逐帧触觉缓存和额外显存。训练数据常驻设备，每轮按原随机顺序和 k 一次组装全部输入，此时每组最多顺序执行 16 次独立更新。设备端每步检查损失，短尾批单独更新。验证和断点格式不变。
- `FRS_DEVICE_STEPS_PER_CALL` 取 1 到 16，未设置或设为 0 时沿用逐批输入。组大小只影响提交频率，不改变 batch、学习率和每轮更新次数。显存主要取决于帧缓存及整轮展开的触觉窗口，减小组大小仍需容纳整轮数据。
- 单任务训练默认使用 FP32。设置 `train.frs_training.bf16: true` 后，Transformer 的前馈层、自注意力与交叉注意力使用 BF16 混合精度，主权重、优化器浮点状态、积分、损失与验证保持 FP32。
- BF16 训练时，使用触觉的双路残差流模型将起点和实时条件沿批次维拼接，沿用同一组样本、随机时间和状态掩码。两路分别计损失，每批仍只更新一次。只监督实时行时只计算实时分支。10 步 FireFlow 将首步之后的 9 次循环展开，仍计算 11 次速度并完整反传。该优化不改变动作反演、验证和部署。
- 可以在完整轮次断点切换 BF16。快照记录当轮配置。精度、计算形状及循环展开方式可能改变浮点舍入和训练轨迹，配对实验应记录切换轮次和运行版本。
- 各轮验证用相同的抽样位置和实时条件。提交下一批后按顺序取回上一批预测行，保留尾批并按全部窗口以 FP64 求均值。原版直接使用解码动作，残差版先用 `A + 预测残差` 还原归一化动作，再计算 `val_mse_gt`、`val_vla_mse_gt`、`val_mse_vla`。主版本按 `val_mse_gt` 最小值选模。此指标不含客户端旁路、限幅或 TR-04、TR-06 的时间加权。
- 输出包括 `history.csv`、`best` 和 `last`。同一训练中断后设置 `resume: true`，从完整轮次恢复模型与优化器。除上述精度选项外，训练超参数、缓存或版本变化需使用新输出目录。部署使用固定的 checkpoint 目录，复制时解引用软链接。详见[部署说明](../../deploy/pi05/README.md#tacfrs-单右臂与双臂)。

评估时间错配时，用同一批未参与训练的轨迹，固定初始化、批次、训练轮数与后处理。分开比较起点只解码一次、只更新状态、同时更新触觉和状态三种回放，并保留原始 VLA。按执行位置分段计算 MSE，先按轨迹求均值，再按轨迹做配对重采样。
