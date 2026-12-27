# 纯视觉 pi0.5 JAX 训练

这是独立的纯视觉 pi0.5 微调项目，目录结构与 `train/pi05_frs` 对齐：

- `configs/train_pi05.yaml`：数据集、模型档位和训练参数。
- `../../scripts/setup_env.sh --pi05_train`：通过仓库统一入口创建 Python 3.11 训练环境和 Python 3.12 数据转换环境。
- `scripts/start_pi05_train.sh`：配置预检、tmux 和正式训练入口。
- `scripts/start_pi05_right_train.sh`：固定使用右手单臂配置的一键启动入口。
- `train.py`：将 YAML 转成 openpi JAX 训练配置。
- `tools/`：底层训练循环、数据检查和归一化统计。
- `src/openpi`：pi0.5 模型和训练循环。
- `src/lerobot`：项目私有的 LeRobot v3 只读数据运行时。

AnyTouch、触觉模型分支、触觉权重加载器以及 vitac 训练配置均已删除。

## 多数据集

在 YAML 的 `datasets` 中按顺序增加数据集。训练端逐项打开后使用
`ConcatDataset` 组成一个数据流；启用训练 shuffle 时会在合并后的所有帧间打乱。
每个数据集可以有独立的 `repo_id`、本地 `root`、`revision`、`episodes` 和
`action_key`，但必须遵守所选 profile 相同的相机、state 和 action 维度契约。

```yaml
datasets:
  - repo_id: KaiyueChen/pick_tube_05
    root: /workspace/lerobot_v30/KaiyueChen/pick_tube_05
    action_key: action
  - repo_id: KaiyueChen/pick_tube_06
    root: /workspace/lerobot_v30/KaiyueChen/pick_tube_06
    action_key: action
```

下载/转换多个数据集时可重复传参：

```bash
bash scripts/download_data.sh \
  --dataset pick_tube_05 \
  --dataset pick_tube_06
```

本仓库的 v2.1 → v3.0 转换器会在首次生成 Parquet 和统计文件时直接把旧字段
`actions` 写成 LeRobot 标准字段 `action`，转换后只做只读校验，不再逐分片二次 rewrite。

## 环境与训练

建议使用 Linux/WSL2、Python 3.11 和 NVIDIA GPU：

```bash
bash scripts/setup_env.sh --pi05_train
# 训练入口会自动读取仓库根目录的 env_path，无需手动激活虚拟环境。
bash train/pi05/scripts/start_pi05_train.sh --check
bash train/pi05/scripts/start_pi05_train.sh
```

Pi0.5 JAX 训练固定使用 `/workspace/venvs/pi05_train`（Python 3.11）；
`download_data.sh` 固定使用 `/workspace/venvs/lerobot_data_tools`（Python 3.12）。
这是因为当前 LeRobot 转换器包含 Python 3.12 语法，两者不能共用解释器。

如果服务器访问 PyPI 较慢，可以仅在安装时指定镜像；PyTorch CPU wheel 仍从
PyTorch 官方索引获取，JAX CUDA wheel 和其他包从所选 PyPI 镜像获取：

```bash
FRS_PYPI_MIRROR=https://pypi.tuna.tsinghua.edu.cn/simple \
  bash scripts/setup_env.sh --pi05_train
```

不要把 `FRS_PYTORCH_INDEX` 设置为阿里云的 `pytorch-wheels/cpu` 地址；该索引
可能缺少本项目固定的 `torch==2.7.1`。不设置时会使用项目中配置的 PyTorch
官方 CPU wheel 索引。

Pi0.5 使用 JAX 访问 GPU。环境中的 PyTorch 只用于读取 LeRobot 数据，因而固定使用
CPU wheel，避免重复下载 PyTorch CUDA/NVIDIA 运行库。项目已经内置所需的 LeRobot v3
只读运行时代码，不需要在安装时访问 GitHub 克隆另一份 LeRobot。

### 双手 seen / unseen 验证

双手配置对每个数据集分别按 episode 固定拆分 90% 训练和 10% `val_unseen`，
避免相邻frame落入训练和未见验证两侧。`val_seen`从90%训练episode对应的frame中
使用独立固定seed抽样；它不参与梯度，只在关闭 `balanced-light-v2` 后评估。
`val_unseen`同样关闭增强。每2000 step最多评估20个完整batch/分支，并记录：

- `loss`：正常增强训练流上的训练损失；
- `val_seen`：模型见过的训练分布固定子集；
- `val_unseen`：完全留出的episode固定子集；
- `gap = val_unseen - val_seen`：训练分布与未见episode的泛化差距。

双手全局batch为128，因此每个验证分支最多覆盖2560 frames。两个固定验证子集和
固定flow-matching随机数在每次验证中保持不变，跨step趋势可直接比较。归一化统计只从
90%训练episode计算。验证、保存间隔和checkpoint保留周期均为2000，方便按
`val_unseen`最低点选择而不是默认使用最终checkpoint。

### 右手单臂训练

右手训练使用 `configs/train_pi05_right.yaml` 和 `pi05_single` 档位，固定合同为
7D `observation.state`、10D `actions` 和有效右手视觉图像
`observation.images.camera1`。`insert_02` 的 `camera0` 是黑色占位图，训练不会读取它。
训练变换会把 `camera1` 放入模型的
`right_wrist_0_rgb` 槽位，与右手部署配置一致。

配置中的数据必须已经是右手单臂数据。脚本不会自动从双臂 20D state/action
中猜测右手切片；如果手里只有双臂数据，应先按机器人的真实字段定义转换为
7D/10D 单臂数据，再计算对应的归一化统计。

```bash
# 先修改 train/pi05/configs/train_pi05_right.yaml 中的数据路径和 norm_stats。
source env_path
bash train/pi05/scripts/start_pi05_right_train.sh --check
bash train/pi05/scripts/start_pi05_right_train.sh
```

一键入口会检查 YAML 对应的 `norm_stats.json`：不存在时先在同一个后台 tmux
中完整计算 state/action 统计，成功后自动继续训练；已存在时直接训练。统计阶段不会
加载或解码视频，默认使用 batch 1024、8 workers。可通过
`PI05_NORM_BATCH_SIZE` 和 `PI05_NORM_NUM_WORKERS` 覆盖。

最后一条命令默认在后台创建 `pi05_right_train` tmux 会话，不会自动进入。
每次训练都会写入独立的时间戳日志文件，并更新 `latest.log` 链接：

```bash
tail -F /workspace/outputs/pi05_right_press_0102_balanced_light_v2_train90_val10_seen_unseen_logs/latest.log
```

确实需要进入 tmux 时，可显式运行
`bash train/pi05/scripts/start_pi05_right_train.sh --attach`。

`source env_path` 后也可以使用不歧义的快捷命令：`hf`、`wandb`、
`data-python`、`pi05-python`、`pi05-deploy-python` 和 `smolvla-python`。

当前右手配置分别从 `press_01` 和 `press_02` 中按 episode 固定留出 10% 作为
`val_unseen`，其余 90% 合并后统一 shuffle；`val_seen` 从训练 episode 对应 frame 中
固定抽样。两边每 2000 step 最多各评估 20 个完整 batch，并记录 `val_seen`、
`val_unseen` 和 `gap`。验证 episode 不参与训练或归一化统计，验证过程关闭图像增强。
W&B 只记录数值指标，不会上传相机画面。

单手和双手正式配置均启用 `balanced-light-v2`。该预设与 SmolVLA 中面向 DECO
部署场景的版本保持同一合同：每个样本 25% 保持原图，75% 进行亮度
`[0.90, 1.20]`、对比度 `[0.85, 1.10]` 和饱和度 `[0.90, 1.10]` 扰动；
非原图分支另有 20% 概率使用核大小 3 或 5、sigma `[0.1, 1.0]` 的高斯模糊。
双手的左右相机共享一次随机抽样，验证和部署不会执行增强。该预设替代 OpenPI
默认的随机裁剪、旋转和强 ColorJitter，不会与它们叠加。

辅助工具需要时单独调用，例如：

```bash
source env_path
PYTHONPATH="$PWD/train/pi05/src:$PWD${PYTHONPATH:+:$PYTHONPATH}" "$TRAIN_PI05_PYTHON" -m train.pi05.tools.check_dataset --config-name pi05_bi
PYTHONPATH="$PWD/train/pi05/src:$PWD${PYTHONPATH:+:$PYTHONPATH}" "$TRAIN_PI05_PYTHON" -m train.pi05.tools.compute_norm_stats --config-name pi05_bi
```

`training.overwrite` 与 `training.resume` 不能同时为 `true`。正式训练前应确保
`norm_stats` 与所有训练数据的 state/action 定义一致；多数据集共用同一套归一化统计。
