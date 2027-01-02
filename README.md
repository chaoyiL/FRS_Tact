# FRS_Tact

训练代码集中在 `train/`，部署客户端集中在 `deploy/`。各项目的环境、配置和启动命令见下表。Pi0.5 和 SmolVLA 各自的纯视觉与 FRS 客户端共用一个部署目录。

**π0.5 单任务 TacFRS 的主链路是 `TR-07-residual`。** [统一配置](configs/tacfrs.yaml)和[四任务部署](TASK_RUN_COMMANDS.md)均默认使用残差版。对照组 `TR-07-gate` 使用三段 Gate 监督，部署时选择 `gate`。

| 功能 | 训练 | 部署 |
| --- | --- | --- |
| Pi0.5 | [pi05](train/pi05/README.md) · [pi05_frs](train/pi05_frs/README.md) | [pi05](deploy/pi05/README.md) |
| SmolVLA | [smolvla](train/smolvla/README.md) · [smolvla_frs](train/smolvla_frs/README.md) | [smolvla](deploy/smolvla/README.md) |
| RDP | [RDP](train/RDP/README.md) | [RDP](deploy/RDP/README.md) |
| DECO | [deco](train/deco/README.md) | [deco](deploy/deco/README.md) |
| 动作基线 | [baseline_act_inter](train/baseline_act_inter/README.md) | [baseline_act_inter](deploy/baseline_act_inter/README.md) |
| 状态基线 | [baseline_state](train/baseline_state/README.md) | [baseline_state](deploy/baseline_state/README.md) |
| 触觉编码器 | [encoder](train/encoder/README.md) | 由各客户端加载 |

## 部署约定

所有部署由客户端加载本地 YAML，连接后发送推理所需的任务、输入输出规格、动作频率和步数。机器人服务端不读取客户端文件，统一在 `vb3_robot_server/configs/camera_config.py` 的 `CameraConfig.devices` 指定左右腕设备。控制器频率、标定、夹爪、动作限幅与调度参数也只在服务端配置。模型权重、归一化文件和令牌路径留在客户端。

[右臂 Insert 运行说明](deploy/pi05/README.md#右臂-insert)使用四任务启动器。纯视觉插管选 `T3 pi05`，按键选 `T4 pi05`。

π0.5 单任务 TacFRS 的 `train` 和 `deploy` 独立配置。默认训练单右臂，[Residual Full](train/pi05_frs/README.md#两版-tr-07-的目标和时间对齐) 只监督实时观测对应的执行行，端点系数为 1。T3 默认部署 10 维 Full，夹爪也由 TR 修正。其他任务的可用权重见[部署说明](deploy/pi05/README.md#四任务和消融)。

四任务共享 FRS 使用[独立的训练入口](train/pi05_frs/SHARED_FOUR_TASKS.md)，[部署时选择 `shared`](deploy/pi05/README.md#四任务共享-frs)。

其他部署入口见 [Pi0.5 直接解码基线](deploy/baseline_pi05/README.md) 和 [VLA-Touch](deploy/vlatouch/README.md)。

从仓库根目录运行脚本时使用新路径，例如 `bash train/RDP/scripts/train_rdp_baseline.sh --help`。使用 Python 模块入口时按包名调用，例如 `python -m train.encoder.download_data --help`。

已有环境迁移后，请检查本地 `env_path`、外部启动脚本和配置中的绝对路径。需要重新生成环境时，按对应项目的安装说明操作。

[部署配置测试](tests/README.md)可在检出后离线运行。其余旧实验测试仅在本地保留。干净检出后可用根环境运行 `python -m train.smolvla_frs.prepare_frs_caches --help` 检查缓存入口。
