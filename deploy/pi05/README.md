# Pi0.5 部署：纯视觉与 FRS

本目录提供纯视觉 Pi0.5、单任务 TacFRS 和四任务共享 FRS 客户端。
TacFRS 解码器与训练共用仓库根目录的 `utils/` 模块，不导入训练入口。
导入模块不会连接设备或触发运动。部署使用单独的 Pi0.5 环境。

本目录不复制 checkpoint、token、tokenizer 缓存或机器人端文件。
`vb3_robot_server` 需要包含与本客户端匹配的 Pi0.5/FRS profile 校验与 wire 安全适配；
机器人端必须由操作者使用已验证的启动流程启动。

## 目录和模式

| 模式 | 配置 | 启动脚本 | 服务器协议 |
| --- | --- | --- | --- |
| 纯视觉 Pi0.5 | `configs/deploy_pi05.yaml` | `scripts/start_pi05.sh` | 旧版 `obs` / `action` 交换，无通用 ACK |
| 纯视觉右手 Pi0.5 | `configs/deploy_pi05_right.yaml` | `scripts/start_pi05_right.sh` | 双臂 20D wire，客户端适配右手 7D/10D |
| Pi0.5 + TacFRS，单右臂或双臂 | 仓库根目录 `configs/tacfrs.yaml` 的 `deploy` 段 | `scripts/start_pi05_frs.sh` | `frs_steering_v1` |
| Pi0.5 + 四任务共享 FRS | 仓库根目录 `configs/tacfrs_shared.yaml` 的 `deploy` 段 | 同一 FRS 入口，显式指定配置 | `frs_steering_v1` |

纯视觉配置是独立的 YAML，使用 `observation.data_type: vision`。TacFRS
使用统一 YAML 的 `deploy` 段，训练只读取 `train` 段；部署相对资产路径以该 YAML
所在目录为基准。双臂与单右手 profile 必须使用各自匹配的 Pi0.5 checkpoint、
归一化统计、相机映射、触觉输入和 TacFRS checkpoint。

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

## 启动顺序

1. 在独立终端先启动并确认 `vb3_robot_server` 已就绪、地址和 token 与客户端配置
   一致。对于 FRS，服务器必须已验证支持 `frs_steering_v1`。
2. 在另一个终端进入 `仓库根目录`，设置认证 token。
3. 先运行客户端 `--check`；确认 mode、config、Python 解释器和 token 来源正确。
4. 仅在机器人、服务器协议和安全条件全部确认后，启动一个有界客户端运行。

```bash
cd /path/to/FRS_Tact
export VB_ROBOT_TOKEN='...'

# 纯视觉 Pi0.5
bash deploy/pi05/scripts/start_pi05.sh --check
bash deploy/pi05/scripts/start_pi05.sh --max-iterations 2

# 纯视觉右手 Pi0.5（7D/10D model，20D 双臂 wire）
bash deploy/pi05/scripts/start_pi05_right.sh --check
bash deploy/pi05/scripts/start_pi05_right.sh --max-iterations 1

# Pi0.5 + FRS：只在支持 frs_steering_v1 的真实 server 上运行
bash deploy/pi05/scripts/start_pi05_frs.sh --check
bash deploy/pi05/scripts/start_pi05_frs.sh --max-iterations 2
```

`--check` 不连接机器人，也不会打印 token 内容；它只显示模式、配置路径、解释器、
入口模块和 token 来源。一次只启动一种客户端模式。

## 抓取后手动倾转（纯视觉双手）

默认部署配置不启用手动倾转。需要时，复制 `configs/deploy_pi05.yaml` 为单独的
YAML，将 `configs/test_manual_tilt.yaml` 的完整 `manual_tilt` 段复制进去，并显式
设置 `manual_tilt.enabled: true`。配置必须保持 `task: 0`、双臂 20D 和 vision 状态。
根据现场调整转轴、角度、平移、速度和标定矩阵；服务端与客户端使用同一份 YAML：

```bash
# Terminal A: robot server
cd /path/to/vb3_robot_server
bash scripts/bimanual_pi05.sh --mode vision --config /path/to/pi05_manual_tilt.yaml

# Terminal B: policy client
cd /path/to/FRS_Tact
PI05_DEPLOY_CONFIG=/path/to/pi05_manual_tilt.yaml bash deploy/pi05/scripts/start_pi05.sh --check
PI05_DEPLOY_CONFIG=/path/to/pi05_manual_tilt.yaml bash deploy/pi05/scripts/start_pi05.sh
```

确认两端配置的 SHA256 一致。抓持后在客户端输入 `t` 并按 Enter，客户端在下一次
观测时接管，已开始执行或推理的动作块可能先完成。接管后左末端沿配置轨迹倾转和平移，
到位停留后继续保持，不回正、不恢复模型，重复输入 `t` 不会增加角度。输入 `q` 并按
Enter 或 Ctrl+C 停止客户端；按键在观测或推理边界处理，不替代硬件急停。

`axis_in_tool` 是接管瞬间物理左末端坐标系中的转轴，负角度反向；
`translation_in_base_m` 是机器人基座坐标系中的米制平移，若改用工具坐标系平移，
使用 `translation_in_tool_m`，两者不能同时非零。`quest_to_ee_matrix` 必须与服务端
实际左手标定一致（`T_quest = T_ee @ C`）。基座平移还要求服务端在观测中提供
`observation.left_episode_start_pose`；缺失时客户端拒绝接管。运动及停留时间按
执行步数计算，通信和动作块间隔可能使墙钟时间更长；位置误差超限或到位超时会停止。

## 独立倾转测试（不加载模型）

`scripts/start_manual_tilt_test.sh` 使用 `configs/test_manual_tilt.yaml` 和
`--manual-tilt-only`，不加载 checkpoint 或初始化 JAX。该测试配置当前为左末端 Y 轴
60° / 5 秒，同时沿基座 −Y 平移 0.10 m，停留 2 秒，30 Hz 下每个动作块执行 5 步；
夹爪滞回关闭，保持当前反馈宽度。运行前必须核对并按现场修改参数与标定。

```bash
# Terminal A: robot server
cd /path/to/vb3_robot_server
bash scripts/bimanual_pi05.sh --mode vision \
  --config /path/to/FRS_Tact/deploy/pi05/configs/test_manual_tilt.yaml

# Terminal B: standalone test client
cd /path/to/FRS_Tact
bash deploy/pi05/scripts/start_manual_tilt_test.sh --check
bash deploy/pi05/scripts/start_manual_tilt_test.sh
```

确认两端配置一致后，按 Enter 发送 START，此时保持姿态；输入 `t` 并按 Enter 才开始
轨迹，`q` 或 Ctrl+C 停止。重新启动会以当时姿态为起点，角度可能累积。先空夹爪确认
轴向和正负方向；本迁移尚未经真机验证。

## 环境变量覆盖

- `VB_ROBOT_TOKEN`：优先使用的机器人认证 token；绝不提交或打印它。
- `VB3_TOKEN_FILE`：未设置 `VB_ROBOT_TOKEN` 时读取的 token 文件，默认
  `/home/typhon/vb3_robot_server/token_list.txt`。
- `PI05_DEPLOY_CONFIG`：两个模式都使用的最高优先级 YAML 覆盖。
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

## 协议与 dry-run 边界

纯视觉路径与旧版 ManiSkill-vitac 部署保持一致：发送完整 action chunk 后直接等待
下一帧观测，不消费通用 `action_ack`。如果你的旧版
`vb3_robot_server` 提供 `bimanual_smolvla.sh --dry-run`，它只能覆盖这条 legacy
纯视觉 `obs` / `action` 流程：

```bash
# Terminal A：legacy 纯视觉 dry-run（仅当该 server revision 提供此脚本）
cd /home/typhon/vb3_robot_server
bash scripts/bimanual_smolvla.sh --dry-run

# Terminal B：本目录的纯视觉客户端
cd /path/to/FRS_Tact
export VB_ROBOT_TOKEN='...'
bash deploy/pi05/scripts/start_pi05.sh --max-iterations 2
```

该 dry-run **不实现** `frs_steering_v1`，因此不存在可信的 FRS 硬件外 dry-run。
它不能用来验证 FRS 客户端，也不能替代真实服务器协议协商。

## 硬件安全

`--check` 和纯视觉 dry-run 都不是 FRS 机器人验证。开始真实 FRS 运行前，必须确认：

1. 已连接的真实 `vb3_robot_server` 明确协商为 `frs_steering_v1`；
2. checkpoint、norm stats、FRS checkpoint 和 tactile encoder 路径与任务匹配；
3. 只启动一个客户端，并使用小的 `--max-iterations`；
4. 受训操作员全程在场，急停可立即使用。

若发生断连、意外观测或动作错误，立即停止客户端并重新检查服务器和机器人状态；
客户端不会自动重连。

## 纯视觉右手 Pi0.5

右手模式复用 DECO 的状态/动作适配策略：`vb3_robot_server` 仍以双臂模式发布 20D
state、接收 20D action。客户端取 state 的 `[7:14]` 作为右手 7D 输入，并且只把真实
右腕 `camera1` 映射到模型的 `right_wrist_0_rgb`；不会创建或传入左腕黑图 token。
模型产生的 10D action 放入 wire action 的右手块；左手块使用零平移、单位
Rotation6D 和当前左夹爪宽度保持。

服务端与客户端必须显式使用同一份右手 YAML：

```bash
# Terminal A: robot server
cd /home/typhon/vb3_robot_server
bash scripts/bimanual_pi05.sh --mode vision \
  --config /path/to/FRS_Tact/deploy/pi05/configs/deploy_pi05_right.yaml

# Terminal B: policy client
cd /path/to/FRS_Tact
bash deploy/pi05/scripts/start_pi05_right.sh --check
bash deploy/pi05/scripts/start_pi05_right.sh --max-iterations 1
```

两端会打印同一 YAML 的 SHA256；发送 START 前必须确认完全一致。不要给该模式启用
现有 `single_arm_mode=True` 的机器人底层路径：那条旧路径表示物理左臂。右手模型的
单臂语义只存在于客户端，服务端硬件和安全校验仍是双臂模式。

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

统一配置的 `deploy.tr_version` 支持 `TR-04`、`TR-06` 和 `TR-07`；
`num_arms` 为 1 或 2，`output_dim_per_arm` 为 9 或 10。每臂输出 9 维时，
位置和旋转来自 TacFRS、夹爪来自 VLA；输出 10 维时，夹爪也使用 TacFRS 输出。
双臂按左、右各 10 维排列，VLA 若输出 32 维则保留其余 padding。部署会核对
checkpoint 中的版本、臂数、通道顺序、动作宽度和解码器规格；旧格式权重需要
重新训练。`frs.hard_low_gate_bypass` 默认关闭，仅支持单臂 TR-04 或 TR-07。

TR-07 用执行时刻的触觉历史和状态更新预测，只取本次请求的第 `action_index` 行。
相同请求重试时返回缓存结果。历史请求的预测不参与新请求的动作计算。
`deploy.frs.temporal_ensemble_coeff` 只用于 TR-04 和 TR-06，切换到 TR-07 时该字段从生效配置中移除。

单臂 profile 的两路触觉为 `tactile_left_1`、`tactile_right_1`，双臂在此前按顺序
增加 `tactile_left_0`、`tactile_right_0`。单臂客户端将服务器 20D state 的 `[7:14]`
投影给右手模型，再把 10D 右手动作扩展为 20D wire 动作；左臂保持当前姿态和夹爪
宽度。服务端仍以双臂模式运行机器人，不要启用旧的物理 `single_arm_mode=True` 路径。

`deploy.task: 0` 是通用行为，`task: 1` 启用双臂管件任务的夹爪锁存和平移保护，
并要求配置与服务端使用匹配的控制频率和任务参数。两种任务都按 checkpoint 对应
的 TR 规格处理动作。服务端须支持 `frs_steering_v1` 且能从统一 YAML 读取
`deploy` 段，两端必须使用同一文件，并在发送 START 前核对打印的 SHA256。

```bash
# Terminal A: robot server（服务端需支持统一 YAML 的 deploy 段）
cd /home/typhon/vb3_robot_server
bash scripts/bimanual_pi05.sh --mode frs \
  --config /path/to/FRS_Tact/configs/tacfrs.yaml

# Terminal B: policy client（先检查，再只运行一个 chunk）
cd /path/to/FRS_Tact
bash deploy/pi05/scripts/start_pi05_frs.sh --check
bash deploy/pi05/scripts/start_pi05_frs.sh --max-iterations 1
```

`PI05_DEPLOY_CONFIG` 或 `PI05_FRS_DEPLOY_CONFIG` 可覆盖默认 YAML，文件必须采用
同样的 `train` / `deploy` 结构。旧的 `start_pi05_right_frs.sh` 和
`start_pi05_right_frs_v3.sh` 已停用；请设置统一配置中的臂数并使用统一入口，
避免旧脚本启动错误的臂配置。
