# FRS_Tact

训练代码集中在 `train/`，部署客户端集中在 `deploy/`。各项目的环境、配置和启动命令见下表。Pi0.5 和 SmolVLA 各自的纯视觉与 FRS 客户端共用一个部署目录。

| 功能 | 训练 | 部署 |
| --- | --- | --- |
| Pi0.5 | [pi05](train/pi05/README.md) · [pi05_frs](train/pi05_frs/README.md) | [pi05](deploy/pi05/README.md) |
| SmolVLA | [smolvla](train/smolvla/README.md) · [smolvla_frs](train/smolvla_frs/README.md) | [smolvla](deploy/smolvla/README.md) |
| RDP | [RDP](train/RDP/README.md) | [RDP](deploy/RDP/README.md) |
| DECO | [deco](train/deco/README.md) | [deco](deploy/deco/README.md) |
| 动作基线 | [baseline_act_inter](train/baseline_act_inter/README.md) | [baseline_act_inter](deploy/baseline_act_inter/README.md) |
| 状态基线 | [baseline_state](train/baseline_state/README.md) | [baseline_state](deploy/baseline_state/README.md) |
| 触觉编码器 | [encoder](train/encoder/README.md) | 由各客户端加载 |

π0.5 单任务 TacFRS 使用[统一配置](configs/tacfrs.yaml)。`train` 和 `deploy` 分别选择 TR-04、TR-06 或 TR-07、臂数和每臂输出维度。详见[版本和动作通道](train/pi05_frs/README.md#版本和动作通道)。

四任务共享 FRS 使用[独立的训练入口](train/pi05_frs/SHARED_FOUR_TASKS.md)和[共享部署配置](configs/tacfrs_shared.yaml)。

本地可选扩展包括 Pi0.5 直接解码基线（`train/baseline_pi05/`、`deploy/baseline_pi05/`）、VLA-Touch（`deploy/vlatouch/`）和离线延迟测试（`tools/PI05_TACFRS_LATENCY.md`）。这些扩展需单独提供。

从仓库根目录运行脚本时使用新路径，例如 `bash train/RDP/scripts/train_rdp_baseline.sh --help`。使用 Python 模块入口时按包名调用，例如 `python -m train.encoder.download_data --help`。

已有环境迁移后，请检查本地 `env_path`、外部启动脚本和配置中的绝对路径。需要重新生成环境时，按对应项目的安装说明操作。

各级 `tests/` 目录仅在本地保留。模块文档中引用这些目录的测试命令需要本地测试文件。干净检出后可用根环境运行 `python -m train.smolvla_frs.prepare_frs_caches --help` 检查缓存入口。
