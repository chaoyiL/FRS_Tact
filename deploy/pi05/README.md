# Pi0.5 纯视觉与 FRS 部署

客户端从本地 YAML 加载模型，在鉴权后的 WebSocket 连接上先发送 `config`。服务端校验收到的推理参数，绑定同一连接后才初始化设备并发送预热观测。客户端完成预热后，等待操作者按 Enter 发送 START。两端都要更新到这一版协议。

## 四任务和消融

在仓库根目录用同一份 [configs/tacfrs.yaml](../../configs/tacfrs.yaml) 切换任务。下列示例只做离线检查。

```bash
bash deploy/pi05/scripts/start_task.sh T1 pi05 --check
bash deploy/pi05/scripts/start_task.sh T2 --check
bash deploy/pi05/scripts/start_task.sh T3 residual --ablation state_only --check
bash deploy/pi05/scripts/start_task.sh T4 residual --check
```

**四任务默认使用 `TR-07-residual`。** 省略策略名等同于传入 `residual`。显式传 `pi05` 选择纯视觉。原版 `TR-07`（`gate`）已基本弃用，只用于历史复现和对照，后续可能移除。

运行 `start_task.sh` 时，用 `--check` 查看客户端的 `tacfrs` 和 `variant`。默认应显示 `tacfrs=TR-07-residual variant=full`。服务端 `--mode frs` 只指定通信模式。

`deploy.tasks` 保存每个任务的臂数、π0.5 路径、归一化资产名和提示词。普通 TacFRS 权重位于 `<tr07_root>/<任务>/<策略>/full/best`。配置在内存中组合，启动和检查都读取同一份 `deploy.control`、`connection`、`runtime` 和日志设置。修改后重启客户端生效。

T3 的 `--ablation` 可选 `full`、`action_init`、`direct_residual`、`state_only`、`random_action_cond`、`full_frozen`、`full_every_6`。将前五个模型的权重目录或符号链接按同名放在 `deploy.tasks.T3.ablation_root` 下。最后两项复用该目录的 `full`。省略 `--ablation` 时使用普通四任务权重。详见[运行指令](../../TASK_RUN_COMMANDS.md)。

## 右臂 Insert

在客户端仓库根目录先做离线检查。它会解析配置、打印握手字段并核对权重目录和归一化文件，不加载模型、不连接机器人。

```bash
cd /path/to/FRS_Tact
bash deploy/pi05/scripts/start_pi05_insert.sh --config deploy/pi05/configs/deploy_pi05_insert.yaml --check
```

在机器人端检查相机画面和控制器状态，退出检查窗口释放相机后启动服务。连接后服务端就可能初始化双臂控制器，启动客户端前先确认工作空间和急停状态。

```bash
cd /path/to/vb3_robot_server
bash scripts/check_robot.sh --profile pi05
bash scripts/bimanual_pi05.sh --mode vision
```

另开客户端终端。若本机使用默认 openpi 缓存，可按下例指定路径。

```bash
cd /path/to/FRS_Tact
export OPENPI_DATA_HOME="$HOME/.cache/openpi"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
bash deploy/pi05/scripts/start_pi05_insert.sh --config deploy/pi05/configs/deploy_pi05_insert.yaml --max-iterations 1
```

确认启动日志显示 `single-right-arm-7x10`、`insert_0102_train90` 和右腕 `camera1` 后再按 Enter。一个迭代发送一整块 50 步动作，10 Hz 下约 5 秒，可能只覆盖任务的一部分。默认只运行一块，设置 `--max-iterations 0` 才会持续循环。物理接口仍是双臂，客户端抽取 20 维状态的 `[7:14]`，将 10 维右手动作补为 20 维，保留左臂姿态和实测夹爪宽度。服务端校验左臂保持条件。

## 配置归属

| 设置 | 修改位置 |
| --- | --- |
| 权重、归一化、语言提示、模型规格、`control_frequency`、预测和执行步数 | 下表对应的客户端 YAML |
| 相机设备顺序 | 服务端 `configs/camera_config.py` 的 `CameraConfig.devices`，左 `/dev/video0`、右 `/dev/video2`。临时覆盖只在服务端连续给两次 `--cam-path`，先左后右 |
| 采集帧率、标定、控制器频率、限幅、任务保护与夹爪 | 服务端 `configs/pi05_server_config.py` 和 `configs/pi05_frs_server_config.py` |
| 监听地址和端口 | 服务端默认 `127.0.0.1:26421`，更改 `--port` 后客户端 `connection.port` 要相同 |

物理相机由服务端输出为 `camera0` 和 `camera1`。模型输入按训练规格固定，客户端不接受相机设备映射。网络消息只包含推理协商字段，省略权重、YAML 路径、认证文件、标定和设备参数。服务端不接受 `--config`，遇到硬件字段或错误模式会拒绝握手。纯视觉按观测序号交换完整动作块，FRS 使用 `frs_steering_v1` 逐步确认。

| 任务 | 客户端配置（相对仓库根目录） | 启动脚本（位于 `deploy/pi05/scripts/`） |
| --- | --- | --- |
| 双臂 Pick 6k | `deploy/pi05/configs/deploy_pi05.yaml` | `start_pi05.sh` |
| 右臂 Insert 10k | `deploy/pi05/configs/deploy_pi05_insert.yaml` | `start_pi05_insert.sh` |
| 右臂 Press 6k | `deploy/pi05/configs/deploy_pi05_right.yaml` | `start_pi05_right.sh` |
| 单任务 TacFRS | `configs/tacfrs.yaml` 的 `deploy` 段 | `start_pi05_frs.sh` |
| 四任务共享 FRS | `configs/tacfrs_shared.yaml` 的 `deploy` 段 | `start_pi05_frs.sh --config configs/tacfrs_shared.yaml` |

资产相对路径均以 YAML 所在目录为基准。切换任务时同时匹配权重、归一化资产、语言提示和臂数。`task` 是动作处理方式，0 表示通用策略，1 和 2 分别为双臂管件和面包专项保护，不是训练任务编号。右臂模型必须用 0。纯视觉服务端默认对右臂模型关闭夹爪滞回，对双臂模型开启。需要改变时在服务端用 `--gripper-hysteresis` 或 `--no-gripper-hysteresis`。专项保护 2 要求启用滞回。

## 首次安装

推荐从仓库根目录执行统一安装脚本。下面的 `--pi05_deploy` 选择器只同步本目录的
Pi0.5 环境，不会同步根 SmolVLA/FRS 环境，两者也不会混装。在本机路径下，默认目录分别是
`<仓库根目录>/.venv` 和 `<仓库根目录>/deploy/pi05/.venv`；
脚本会拒绝把两者设置成同一路径：

```bash
cd /path/to/FRS_Tact
bash scripts/setup_env.sh --pi05_deploy
```

省略 `--pi05_deploy` 时，统一脚本会保持旧行为，同时安装根项目环境和 Pi0.5
部署环境。只部署 Pi0.5 时使用上述选项，可跳过根 SmolVLA/FRS 依赖同步和验证。

如果通过 `PI05_VENV_DIR` 把 Pi0.5 环境放到其他位置，启动前先执行
`source env_path`，让启动器读取生成的 Python 路径。

也可以只在本目录手动同步 Pi0.5 环境：

```bash
cd /path/to/FRS_Tact/deploy/pi05 && uv sync --frozen
```

这会创建/更新 `deploy/pi05/.venv`，并依据本目录的 `pyproject.toml` 和
`uv.lock` 安装 Pi0.5 所需的固定 JAX 依赖，同时安装本目录私有的最小推理包。
不要在 `FRS_Tact` 根目录运行该命令或将这些依赖合并到根目录的 `.venv`。

## 保持夹爪张开与手动解除

在[单任务配置](../../configs/tacfrs.yaml)中设 `deploy.control.keep_gripper_open: true`，独立纯视觉 π0.5 使用 `control.keep_gripper_open`。设为 `false` 或省略时不锁定夹爪或右臂，不显示解除提示，也不监听解除按键。

启用后，**纯视觉 π0.5 和所有 TacFRS 模型**共用以下三个按键。START 后受控夹爪保持全开（标定宽度 0.1208 m），右臂保持不动。双臂任务的左臂照常运动。单右臂任务保持左臂和左爪实测状态，忽略 **L**，先按 **M** 才能移动右臂，按 **R** 单独放行右爪。

| 按键 | T1 建议时机 | 作用 | 无头标记文件 |
| --- | --- | --- | --- |
| **L** | 左爪对准蓝管 | 允许左爪按策略闭合 | `release-left` |
| **M** | 左手拔出蓝管后 | 允许右臂移动，右爪权限不变 | `release-motion` |
| **R** | 右爪对准绿管 | 允许右爪按策略闭合 | `release-right` |

三个键互相独立。**L / R** 只把相应夹爪交还策略，不强制闭合。**M** 只放行右臂运动，右爪权限不变。各项授权只对本次会话有效，重复按键不会重新锁定。

- 纯视觉按整块发送。锁定时每一步的右腕都是零平移、单位旋转，基准为该块执行前的实测位姿。已发出的块继续执行。推理期间收到 **M** 时，本块仍保持右臂，从下一次新观测规划后放行。
- TacFRS 每步处理指令。服务端跨块保持首次锁定的右腕实测位姿。收到 **M** 后保持当前步并提前结束旧块，从新观测重新规划，重试复用原指令。双臂和单右臂都需要支持对应 `right_arm_mode` 的 `vb3_robot_server`，使用相对位姿和 `block` 执行模式。

按键在客户端终端操作，大小写均可，无需回车，SSH 可用 `ssh -t`。**没有交互终端** 时，在客户端主机另开会话，按需要执行日志中对应的 `touch` 命令。标记路径每次启动都会变，退出后自动清理。也可通过标准输入发送单独一行对应的字母。原有 START 确认流程保持不变。

## 手动倾转

在机器人端运行 `bash scripts/bimanual_pi05.sh --mode vision --no-gripper-hysteresis`。倾转使用服务端随预热观测提供的左手标定矩阵，满足 `T_quest = T_ee @ C`。客户端不再配置标定，缺失矩阵或未关闭滞回时会在 START 之前报错。

独立测试用 `bash deploy/pi05/scripts/start_manual_tilt_test.sh`，只加载 [倾转配置](configs/test_manual_tilt.yaml)，不加载 Pi0.5。若要抓取后再倾转，把示例的 `manual_tilt` 段复制到双臂纯视觉配置，使用 `task: 0`，通过客户端 `--config` 指定。角度、旋转轴、持续时间与平移向量是客户端轨迹参数。`translation_in_tool_m` 与 `translation_in_base_m` 只能有一个非零。基座平移还需要 `observation.left_episode_start_pose`。

按 Enter 启动后，独立测试保持当前姿态。输入 `t` 再按 Enter，于下一个动作块开始倾转，结束后保持终点，不自动回正或恢复模型。输入 `q` 再按 Enter 或 Ctrl+C 退出。重新启动以当前姿态为起点，角度可能累积。该轨迹只做过离线验证。

## 环境变量覆盖

- `VB_ROBOT_TOKEN`：优先使用的机器人认证 token；绝不提交或打印它。
- `VB3_TOKEN_FILE`：未设置 `VB_ROBOT_TOKEN` 时读取的 token 文件，默认
  客户端仓库同级的 `vb3_robot_server/token_list.txt`。
- `PI05_DEPLOY_CONFIG`：纯视觉与 FRS 共用的配置路径覆盖，显式传入的 `--config` 优先。切换模式时检查启动日志中的配置路径。纯视觉配置的 `model` 位于顶层，`configs/tacfrs.yaml` 的 `deploy.model` 由 `start_pi05_frs.sh` 读取。
- `PI05_FRS_DEPLOY_CONFIG`：仅 FRS 启动脚本的兼容性覆盖；优先级低于
  `PI05_DEPLOY_CONFIG`。
- `PI05_PYTHON` / `PI05_FRS_PYTHON`：分别覆盖纯视觉 / FRS 的 Python 解释器。
- `VB3_PYTHON`：以上二者未设置时的共享解释器覆盖。
- `OPENPI_DATA_HOME`：可选的 openpi checkpoint/tokenizer 缓存目录。

若没有解释器覆盖，公共启动脚本依次选择本目录的 `.venv/bin/python` 和系统
`python3`。脚本将私有 `src` 和仓库根目录放在 `PYTHONPATH` 前面，避免导入
`FRS_Tact` 根目录的 SmolVLA 版本依赖。

纯视觉启动脚本在 `deploy/pi05` 运行，因此相对日志目录位于该目录下。
TacFRS 启动脚本从仓库根目录运行，相对日志目录位于仓库根目录下。

## 外部资产

部署 YAML 只保存资产的路径；运行前确认这些路径存在且来自同一个训练版本：

- Pi0.5 checkpoint 与其 `assets/<asset_id>/norm_stats.json`；
- FRS checkpoint（仅 FRS 模式）；
- tactile encoder checkpoint（仅 FRS 模式）；
- 模型所需的 tokenizer / openpi 缓存（如配置允许下载）；
- `vb3_robot_server` 的 token 与已启动服务。

纯视觉示例路径在 `configs/deploy_pi05*.yaml` 中；TacFRS 路径在统一 YAML 的 `deploy` 段中。请按实际部署环境改写。
本目录不提供 FRS 训练、cache 准备或 encoder 训练入口；这些工作应使用
`FRS_Tact` 根目录对应的独立工程与工作流。

## 四任务共享 FRS

在仓库根目录使用以下命令检查 [shared-v1 配置](../../configs/tacfrs_shared.yaml)。该入口与单任务共用启动脚本，默认仍读取单任务配置。

```bash
PI05_FRS_DEPLOY_CONFIG=configs/tacfrs_shared.yaml bash deploy/pi05/scripts/start_pi05_frs.sh --check
```

示例以 `insert` 为源任务，读取 `checkpoints/model/4_ckpt`。切换任务时同时修改
`deploy.num_arms`、源策略 `checkpoint`、`norm_stats` 及提示词。客户端按源策略目录名和
`norm_stats.asset_id` 在共享权重的 `sources` 中匹配唯一任务。启动日志会显示匹配的任务名和活动手腕。

`insert`、`press` 使用右臂，`bread`、`pick` 使用双臂。共享解码器把 10、20 或 32 维的原始反演结果映射到
20 维和四个触觉槽位，屏蔽未启用的腕部，保留 VLA 的夹爪、闲置手臂与填充通道。每臂生效 9 维。
共享 v1 不支持单任务的低 Gate 旁路或源权重指纹校验。训练和权重格式见[四任务训练说明](../../train/pi05_frs/SHARED_FOUR_TASKS.md)。

## TacFRS 单右臂与双臂

动作反演统一使用 [configs/tacfrs.yaml](../../configs/tacfrs.yaml) 中的 `train.action_cache.reverse_steps`。部署通过 YAML 锚点复用该值，严格固定为 15 步，不得随意修改。命令行和历史权重不能覆盖它。前向采样、TR 解码和动作长度独立设置。

要调整每次重新推理前执行的步数，只改[单任务配置](../../configs/tacfrs.yaml)中的 `deploy.control.steps_per_inference`（整数 1～50）。默认预测 50 步，服务端依次请求配置步数的触觉修正动作，然后用新观测开始下一块。10 Hz 下执行 20 步名义上约 2 秒，实际间隔还受推理和通信耗时影响。设为 50 可执行整块。保持模型和控制两处 `action_horizon` 为 50。使用支持短块的 `vb3_robot_server` 后，步数由客户端连接时发送，改值后重新建立会话即可。

`start_task.sh T3` 默认读取[统一配置](../../configs/tacfrs.yaml)的 `deploy` 段，使用 `insert_01` 上训练的 `TR-07-residual` Full 权重。若要部署默认训练段的 `insert_02` 结果，请用 `--frs-checkpoint` 指定对应的 `best` 或 `last`。

切换版本或[消融变体](../../train/pi05_frs/README.md#tr-07-消融)时，保持策略、变体和权重一致。两项残差损失消融都使用 `full`。加载时核对训练目标、臂数、动作通道和解码器规格。旧快照的 `tr_version` 即使标为 `TR-07`，若 `loss_mode` 为 `aligned_residual_flow` 或 `aligned_direct_residual`，部署仍选 `residual`。

`num_arms` 为 1 或 2，`output_dim_per_arm` 为 9 或 10。每臂输出 9 维时，
位置和旋转默认使用 TacFRS 修正，夹爪沿用 VLA。输出 10 维时，夹爪也使用 TacFRS 修正。
双臂按左、右各 10 维排列，VLA 若输出 32 维则保留其余 padding。

需要暂时覆盖夹爪目标时，见[保持夹爪张开与手动解除](#保持夹爪张开与手动解除)。

两版 TR-07 都在块内固定 VLA 计划 A 和该变体的初态。每次请求按变体读取可见的触觉历史与当前状态。残差版将解码残差加回 A，原版直接解码动作。两者都将相对 A 的差逐维限幅到 `±frs.max_normalized_residual_abs`（默认 ±0.5）。客户端只取本次请求的第 `action_index` 行，再反归一化。相同请求重试时返回缓存结果。
`frs.hard_low_gate_bypass` 仅单臂 TR-04 和使用触觉条件的单臂原版 TR-07 可开启，默认为关闭。`state_only` 不允许开启旁路。开启后，低 Gate 时直接采用 VLA。
`deploy.frs.temporal_ensemble_coeff` 只用于 TR-04 和 TR-06，两版 TR-07 都会从生效配置中移除该字段。

单臂 profile 的两路触觉为 `tactile_left_1`、`tactile_right_1`，双臂在此前按顺序
增加 `tactile_left_0`、`tactile_right_0`。单臂客户端将服务器 20D state 的 `[7:14]`
投影给右手模型，再把 10D 右手动作扩展为 20D wire 动作；左臂保持当前姿态和夹爪
宽度。服务端仍以双臂模式运行机器人，不要启用旧的物理 `single_arm_mode=True` 路径。

FRS 服务端用 `bash scripts/bimanual_pi05.sh --mode frs`。单任务需要先准备所选 TR 解码器，四任务共享 Insert 使用独立权重。示例命令如下。

```bash
bash deploy/pi05/scripts/start_pi05_frs.sh --config configs/tacfrs_shared.yaml --check
bash deploy/pi05/scripts/start_pi05_frs.sh --config configs/tacfrs_shared.yaml --max-iterations 1
```

FRS 只支持 `task: 0` 或双臂 `task: 1`。后者在客户端 `task1` 设置推理增益和 VLA 平移选择阈值 `left_close_threshold`、`left_reopen_threshold`、`right_close_threshold`、`right_reopen_threshold`。夹爪实际闭合命令、硬件阈值、调度提前量和 FRS 保护间隔 `steering_protection_interval_s` 由服务端管理。默认保护间隔为一个动作周期。旧的 `start_pi05_right_frs.sh` 和 `start_pi05_right_frs_v3.sh` 已停用。
