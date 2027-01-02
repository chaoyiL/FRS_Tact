# π0.5 TacFRS 训练

四项任务共用一个 TR-07 残差网络时，见 [Q6 联合训练](SHARED_FOUR_TASKS.md#q6)。每个任务保留自己的冻结 π0.5 和 300 条训练轨迹。

[四任务训练清单](TR07_TRAINING_CHECKLIST.md)保留了历史 16 组消融的数据、源权重和训练参数。新训练使用本页的监督规则。

[统一配置](../../configs/tacfrs.yaml)的 `train` 和 `deploy` 独立读取，均以 `TR-07-residual` 为主链路。默认 Full 使用时间对齐，只监督抽样行，端点系数为 1。统一训练示例使用单右臂、每臂 10 维，输出到 `train/pi05_frs/outputs/insert02/tr07_residual`。T3 插管使用下方的 [10 维 Full 配方](#残差版损失消融)。[T3 部署](../../deploy/pi05/README.md#t1t3-的-10-维残差权重)默认读取独立保存的最佳快照，可用 `--frs-checkpoint` 临时指定其他权重。

对照组 `TR-07-gate` 使用三段 Gate 构造动作监督目标。训练时设置 `train.tr_version: TR-07-gate`，将 `train.frs_training.output` 改为独立目录，例如 `train/pi05_frs/outputs/insert02/tr07_gate`，并将统一配置中显式的 `aux_decode_weight` 改为 4 或删除以使用 Gate 默认值。部署时选择 `gate` 和对应权重。

反演步数只在 [configs/tacfrs.yaml](../../configs/tacfrs.yaml) 的 `train.action_cache.reverse_steps` 定义，严格固定为 15 步，不得随意修改。训练、缓存和部署均通过 [utils/reversal.py](../../utils/reversal.py) 读取，命令行不能覆盖。使用旧缓存前需确认其反演步数一致。

## 版本和动作通道

| `tr_version` | 方法 | 监督与推理 |
| --- | --- | --- |
| TR-07-residual | `aligned_residual_flow` | 主链路。从反演结果出发，Full 和其他常规变体只监督实时观测对应的随机执行行；No Time Alignment 消融用块首观测监督整块。预测归一化动作残差，无 Gate，解码后加回冻结的 VLA 动作。 |
| TR-07-gate | `aligned_composite` | 对照组。逐腕三段 Gate 混合示范和 VLA 监督，直接解码完整动作。 |

训练使用 `train.num_arms`，部署臂数由任务决定。两段分别配置 `output_dim_per_arm`。版本、臂数、动作通道顺序和解码器结构写入 checkpoint。训练和部署共用[规格](../../utils/tacfrs.py)与[解码器](../../utils/tr_decoder.py)。没有对应元数据的历史权重无法直接加载。

| 臂数 | 状态 / 触觉 | 每臂 9 维 | 每臂 10 维 |
| --- | --- | --- | --- |
| 1，右臂 | 7 维 / 右腕两路 | TR 输出 9 维，索引 9 取 VLA | TR 输出 10 维 |
| 2，左腕在前 | 20 维 / 两腕各两路 | TR 输出 18 维，索引 9、19 取 VLA | TR 输出 20 维 |

每腕顺序为位置 3 维、旋转 6 维、夹爪 1 维。9 维网络的输入、输出和动作监督都排除夹爪。双臂 VLA 若带 12 维填充，在相应段显式设置 `model.action_dim: 32`。填充不参与 TR 训练，部署保留 VLA 的值。默认 `camera0` 对应左腕、`camera1` 对应右腕。换臂数时同步使用匹配的 VLA 权重、归一化统计、数据和相机来源。

[四任务共享训练](SHARED_FOUR_TASKS.md)同时介绍了 Q6 残差版和早期门控版。两者有各自的检查点格式。

## 两版 TR-07 的目标和时间对齐

在选定的归一化通道上，A 为冻结的 VLA 动作块，G 为同帧示范，Z 为 Full 的反演起点。时间对齐训练时，每个样本均匀抽取执行位置 k ∈ [0, H−1]，使用截至 t+k 的触觉历史和该帧状态，只监督第 k 行。解码器保留整块双向注意力，流输入为 `(1 − u) Z + u Y`，目标速度为 `Y − Z`。

- **TR-07-residual** 的 Full、使用流的模型变体和 No Endpoint 默认按上述方式监督，Full 默认损失为 `FM_k + endpoint_k`，记录 `row_fm` 和 `row_decode`。目标 `Y = G − A`，端点项为预测残差与 Y 的均方误差。旋转在 6D 表示上逐分量做差，不使用 Gate。验证和推理将残差加回 A。
- **TR-07-gate** 仅使用时间对齐监督，默认损失为 `FM_k + 4 × endpoint_k`。用 t+k 的实时 Gate 值构造整块目标 `Y = g G + (1 − g) A`，只监督第 k 行。端点项分别计算对 G、A 的 MSE，再按 g 和 1 − g 加权。

`train.frs_training.time_alignment` 默认为 `true`，使用实时观测监督抽样行。仅残差版 Full 的 No Time Alignment 消融使用 `false`：训练时仅使用块首 t 的触觉和状态，监督整个动作块，记录 `fm`、`decode`；不抽样 k，也不计算实时条件。所有验证仍使用实时观测和抽样行。新版训练不再使用 `sampled_step_weight` 和 `live_supervision`。`aux_decode_weight` 控制端点项系数，残差版默认为 1，Gate 默认为 4。

续训要求完整优化器状态和相同的训练目标。历史 10D Full 和消融使用两路训练，不能作为新配方的续训起点。旧快照缺少对齐开关时，离线复评显示 `time_alignment: null`。新配置必须写完整版本名。加载旧快照时，若 `tr_version` 为 `TR-07`，按 `loss_mode` 识别版本。`aligned_residual_flow` 和 `aligned_direct_residual` 对应残差版，`aligned_composite` 和 `aligned_direct_composite` 对应 Gate 对照组。其他目标会被拒绝，两版权重不可混用。

## TR-07 消融

主链路 `TR-07-residual` 和对照组 `TR-07-gate` 共用四个模型变体和一项触觉刷新消融。残差版另有[两项损失消融](#残差版损失消融)。所有变体均使用普通训练入口。

### 模型变体与触觉刷新

在[统一配置](../../configs/tacfrs.yaml)中设置 `train.tr_version` 和 `train.tr_variant`，两版均使用普通训练入口。部署时按[四任务消融说明](../../deploy/pi05/README.md#四任务和消融)用 `start_task.sh <任务> residual --ablation <实验名>` 选择权重。

| `tr_variant` | 初态和网络条件 | 主链路 `TR-07-residual` | 对照组 `TR-07-gate` |
| --- | --- | --- | --- |
| `full` 对照 | 反演 Z，触觉和状态 | 积分到残差 | 积分到动作 |
| `action_init` | 用 A 替换 Z，触觉和状态 | 积分到残差 | 积分到动作 |
| `direct_residual` | A、触觉和状态，跳过流积分 | 单次回归残差 | 单次回归动作 |
| `state_only` | 反演 Z，网络只接收状态条件 | 无 Gate | 保留训练标签的 Gate |
| `random_action_cond` | 独立高斯初态，触觉、状态和 A | 积分到残差 | 积分到动作 |
| `full` 触觉刷新消融 | 复用对应版本的 Full 权重，状态始终实时更新 | 只改变可见触觉 | 只改变可见触觉 |

`direct_residual` 不使用 FM 或 `aux_decode_weight`。残差版只记录抽样行残差 MSE（`row_residual`）；对照组记录 Gate 加权的抽样行动作端点 MSE（`row_action`）。对应的 `loss_mode` 分别为 `aligned_direct_residual` 和 `aligned_direct_composite`。

`action_init`、`direct_residual`、`random_action_cond` 在线跳过反演，训练可复用 Full 的冻结计划缓存。随机初态在同一计划内共享，训练时每轮重新采样，验证时固定。部署用 `deploy.frs.noise_seed`（默认 0）、`noise_trial_id`（默认 `default`）和块编号确定初态。配对比较用相同种子和试次标识。

残差版的完整实验包含 **7 份权重、9 组评估**。Full、四个非默认变体和两项损失消融各自从头训练，使用独立的 `train.frs_training.output`。对各自的 `best` 执行 `--evaluate`，固定验证集、动作通道和种子。另两项触觉刷新实验复用同一个 Full 的 best。

触觉刷新消融只适用于两版 `full`。部署设置 `deploy.frs.tactile_refresh`，离线用 `--evaluate --eval-tactile-refresh live|frozen|every_6`。离线评估时，执行行 k 对应的触觉窗口分别截至第 k 行、第 0 行或第 `(k // 6) * 6` 行，状态始终取第 k 行。部署冻结模式取块内首次请求的触觉，对照组若启用低 Gate 旁路，Gate 使用同一可见窗口。训练期间验证始终使用实时触觉。离线验证只对抽样行评分。

### 残差版损失消融

T3 插管可使用 [Residual Full 配方](configs/t3_residual_full.yaml)。三组均为 `TR-07-residual`、`tr_variant: full`。下表的开关均位于 `train.frs_training`，`w` 为 Full 的正端点系数，模板默认为 1。

| 输出目录 | `time_alignment` | `aux_decode_weight` | 训练监督 |
| --- | --- | ---: | --- |
| `full`（配对对照） | `true`（默认） | w | 使用 t+k 观测，仅监督第 k 行的 FM 和端点 |
| `loss_no_alignment`（L1） | `false` | w | 仅使用块首 t 观测，FM 和端点均监督全部 H 行 |
| `loss_no_endpoint`（L2） | `true` | 0 | 使用 t+k 观测，仅监督第 k 行 FM，跳过训练端点积分，`row_decode` 记零 |

对齐训练记录 `row_fm`、`row_decode`，未对齐训练记录 `fm`、`decode`。两项消融各自从头训练，不叠加，不从 Full 续训。监督范围或端点系数不同的断点不能混用。

Full 与两项损失消融均从反演 Z 出发。只有 No Time Alignment 在训练中使用块首观测。验证时三者均采用实时反馈和 10 步 FireFlow，只对当前执行行计分。历史实验的差异见[四任务训练清单](TR07_TRAINING_CHECKLIST.md)。

### T3 10D 全部消融

先核对 Full 的资产路径、`insert_01` 的训练与验证轨迹，以及动作和触觉缓存。T3 模板启用 BF16。有同条件 Full 时，直接将下方 `FULL` 设为其训练 YAML 并跳过 Full 训练。选择尚未生成过消融配置的输出根目录，已有配置不会被覆盖。生成器默认只生成两项损失消融，加 `--include-variants` 同时生成四个模型变体。

```bash
export PYTHONPATH="$PWD/train/pi05_frs/src:$PWD" PYTHONSAFEPATH=1
PY=train/pi05_frs/.venv/bin/python
FULL=train/pi05_frs/configs/t3_residual_full.yaml
ROOT=train/pi05_frs/outputs/T3/residual_10d

# 已有同源缓存时从头训练 Full，并独立复评 best。
"$PY" -m train.pi05_frs.tools.train_frs --config "$FULL"
"$PY" -m train.pi05_frs.tools.train_frs --config "$FULL" --evaluate

# 六组沿用 Full 的输入和训练预算，每组完成后独立重载 best。
"$PY" -m train.pi05_frs.tools.prepare_tr07_ablation --full-config "$FULL" --output-root "$ROOT" --include-variants
for name in loss_no_alignment loss_no_endpoint action_init direct_residual state_only random_action_cond; do
  cfg="$ROOT/configs/$name.yaml"
  "$PY" -m train.pi05_frs.tools.train_frs --config "$cfg" --check-schema || break
  "$PY" -m train.pi05_frs.tools.train_frs --config "$cfg" || break
  "$PY" -m train.pi05_frs.tools.train_frs --config "$cfg" --evaluate || break
done

# 两种刷新实验只在复评时改变可见的触觉窗口。
for mode in frozen every_6; do
  "$PY" -m train.pi05_frs.tools.train_frs --config "$FULL" --evaluate --eval-tactile-refresh "$mode" || break
done
```

单臂 10 维动作取 `A_k + 预测残差_k`，包括夹爪。按最小 `val_mse_gt` 选择 best，另报 `history.csv` 第 40 轮的 last。35 条验证轨迹参与选模，比较验证误差时使用 `100 × (消融 / Full − 1)%`，实机成功率单独报告。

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
- 单源 `TR-07-residual` 的 Full 和全部六组训练消融都可在 Python 训练命令或启动脚本前加 `FRS_DEVICE_STEPS_PER_CALL=16`。需要完整的逐帧触觉缓存和额外显存。训练数据常驻设备，每轮按原随机顺序组装输入。对齐时抽样 k，随机初态按轮次和计划确定，与逐批输入保持一致。每组最多顺序执行 16 次独立更新。设备端每步检查损失，短尾批单独更新。验证和断点格式不变。
- `FRS_DEVICE_STEPS_PER_CALL` 取 1 到 16，未设置或设为 0 时沿用逐批输入。组大小只影响提交频率，不改变 batch、学习率和每轮更新次数。显存主要取决于帧缓存及整轮展开的触觉窗口，减小组大小仍需容纳整轮数据。
- 单任务训练默认使用 FP32。设置 `train.frs_training.bf16: true` 后，Transformer 的前馈层、自注意力与交叉注意力使用 BF16 混合精度，主权重、优化器浮点状态、积分、损失与验证保持 FP32。
- 10 步 FireFlow 将首步之后的 9 次循环展开，仍计算 11 次速度并完整反传。该优化不改变动作反演、验证和部署。
- 可以在完整轮次断点切换 BF16。快照记录当轮配置。精度、计算形状及循环展开方式可能改变浮点舍入和训练轨迹，配对实验应记录切换轮次和运行版本。
- 各轮验证用相同的抽样位置和实时条件。提交下一批后按顺序取回上一批预测行，保留尾批并按全部窗口以 FP64 求均值。Gate 对照组直接使用解码动作，残差版先用 `A + 预测残差` 还原归一化动作，再计算 `val_mse_gt`、`val_vla_mse_gt`、`val_mse_vla`。按 `val_mse_gt` 最小值选模。此指标不含客户端旁路和限幅。对照实验应保持动作维度、数据划分和验证窗口一致，离线误差与实机成功率分开报告。
- 输出包括 `history.csv`、`best` 和 `last`。同一训练中断后设置 `resume: true`，从完整轮次恢复模型与优化器。除上述精度选项外，训练超参数、缓存或版本变化需使用新输出目录。部署使用固定的 checkpoint 目录，复制时解引用软链接。详见[部署说明](../../deploy/pi05/README.md#tacfrs-单右臂与双臂)。

评估时间错配时，用同一批未参与训练的轨迹，固定初始化、批次、训练轮数与后处理。分开比较起点只解码一次、只更新状态、同时更新触觉和状态三种回放，并保留原始 VLA。按执行位置分段计算 MSE，先按轨迹求均值，再按轨迹做配对重采样。
