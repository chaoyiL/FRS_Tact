# Task 1–4 真机运行指令

一次只跑一组。先在终端 A 启动服务端，再在终端 B 运行一条客户端命令。**π0.5 配 `vision`，Residual 配 `frs`**，加上 Grasp Readiness 后仍按底层模型配对。

## 终端 A · VB3 服务端

**π0.5**（含 Task 1 π0.5 + Grasp Readiness）

```bash
cd ~/vb3_robot_server
bash scripts/bimanual_pi05.sh --mode vision
```

**Residual**（含 Task 1 Residual + Grasp Readiness）

```bash
cd ~/vb3_robot_server
bash scripts/bimanual_pi05.sh --mode frs
```

如需先看相机画面，在服务端目录运行 `bash scripts/check_robot.sh --profile pi05`，Residual 用 `--profile pi05-frs`。退出检查窗口释放相机后再启动服务。切换模型前先结束上一轮会话。

## 终端 B · 客户端

每次新开客户端终端先执行一次本机环境设置。

```bash
cd ~/FRS_Tact
export OPENPI_DATA_HOME="$PWD/.cache/openpi-cache"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.90
```

**只做离线检查**时，在下方任一客户端命令末尾加 `--check`，无需启动服务端。实机运行时去掉 `--check`。客户端连接后服务端会初始化设备，预热完成后在客户端按 **Enter** 发送 START，按 **Ctrl+C** 停止。默认连续运行，`--max-iterations 1` 会实际执行一个动作块。

### Task 1–4 · 普通部署

> [四任务启动器](temp/tr07_four/run.sh) 每次运行（包括 `--check`）都会重写对应的 `temp/tr07_four/T*_*.yaml`。它从 [configs/tacfrs.yaml](configs/tacfrs.yaml) 读取 `deploy.control`，当前四个任务都按每块 50 步、夹爪常开运行。要保留已有 YAML 的参数，请用[文末的直接启动方式](#直接使用已有配置)。

| 任务 | π0.5 · 服务端 `vision` | TR-07 Residual · 服务端 `frs` |
| --- | --- | --- |
| T1 双臂拔试管 | `bash temp/tr07_four/run.sh T1 pi05` | `bash temp/tr07_four/run.sh T1 residual` |
| T2 双臂取面包、挤番茄酱 | `bash temp/tr07_four/run.sh T2 pi05` | `bash temp/tr07_four/run.sh T2 residual` |
| T3 右臂取管并插回 | `bash temp/tr07_four/run.sh T3 pi05` | `bash temp/tr07_four/run.sh T3 residual` |
| T4 右臂按面包机按钮 | `bash temp/tr07_four/run.sh T4 pi05` | `bash temp/tr07_four/run.sh T4 residual` |

当 `keep_gripper_open: true` 时，π0.5、Gate 和 Residual 都在 START 后保持受控夹爪全开、锁定右臂。**L** 放行左爪，**M** 放行右臂运动，**R** 放行右爪。三个键独立，大小写均可，无需回车。放行后由策略决定何时闭爪。

| 任务 | 建议操作 |
| --- | --- |
| T1 | 左爪对准蓝管按 **L**，拔出后按 **M**，右爪对准绿管按 **R**。 |
| T2 | 按 **M** 允许右臂移动，右爪对准面包按 **R**，左爪对准番茄酱瓶按 **L**。 |
| T3、T4 | 先按 **M** 才能移动右臂，需要策略控制右爪时按 **R**。单右臂任务忽略 **L**，左臂保持原位。 |

纯视觉已发出的动作块会继续执行，**M** 从下一次规划生效。TacFRS 在放行右臂时会结束旧块并重新规划。单右臂 TacFRS 需要重启已更新的 VB3 服务端。详见[按键和无终端操作](deploy/pi05/README.md#保持夹爪张开与手动解除)。

若要让普通部署从一开始就由策略控制，将上述 `keep_gripper_open` 改为 `false` 后重新启动客户端。这个设置会影响表中全部八条命令。

### Task 1 · Grasp Readiness 自动放行

两种模式默认读取 `grasp_readiness/outputs/best.pt`，使用冻结的 T1 π0.5 双腕特征、融合 token 和状态判断是否就绪。左右爪分别连续两次达到权重中的阈值（0.8）后交还策略。这个入口不使用普通部署的常开开关和 **L / M / R** 按键。

**π0.5 + Grasp Readiness** · 终端 A 用 `--mode vision`

```bash
bash grasp_readiness/deploy.sh --mode pi05
```

**Residual + Grasp Readiness** · 终端 A 用 `--mode frs`

```bash
bash grasp_readiness/deploy.sh --mode frs
```

两种模式均可在 START 后用 **C** 标注“左手应闭合”（正样本），用 **N** 标注“左手暂不应闭合”（负样本）。每次按键保存同一观测的双腕图、20 维状态和左爪标签，文件与 `labels.jsonl` 保存在 `grasp_readiness/outputs/captures/` 下。按键只采样，不控制夹爪。详见[分类器说明](grasp_readiness/README.md)。

## 客户端按键速查

下表按本机当前配置整理。交互终端在 START 后监听，大小写均可。普通客户端以启动时的 `[gripper]` 提示为准。服务端的 `vision` 和 `frs` 只选择通信模式。

| 启动方式 | 生效的按键 |
| --- | --- |
| 四任务 `run.sh` 选择 `pi05`、`gate` 或 `residual` | T1、T2 用 L / M / R，T3、T4 用 M / R |
| 直接加载已有 `temp/tr07_four/T*_*.yaml` | 取决于文件里的常开开关 |
| `start_pi05.sh`、`start_pi05_insert.sh`、`start_pi05_right.sh`、`start_manual_tilt_test.sh` 默认配置 | 未启用常开放行 |
| `start_pi05_frs.sh --config configs/tacfrs_shared.yaml` | 未启用常开放行 |
| `grasp_readiness/deploy.sh` 双臂两种模式 | C 正、N 负，自动放行 |

**直接加载 YAML 时**，普通客户端的 `keep_gripper_open` 缺省或为 `false`，就没有放行键。运行四任务启动器会重新生成对应文件，实际开关也会随之改变。

单独运行 `start_pi05_frs.sh` 默认读取 `configs/tacfrs.yaml` 的单右臂 TR-07，按配置使用 **M / R**。本机缺少其默认权重 `pi05_frs_insert02_tr07_epoch40`，无法进入按键阶段。上表的四任务启动器会另选对应权重。

## 直接使用已有配置

需要保留某次实验的执行步数和常开设置时，在终端 B 直接指定文件。以下以 T1 为例，其他任务只替换文件名中的 `T1`。两条命令选一条，服务端仍按模型配对。

**π0.5**

```bash
bash deploy/pi05/scripts/start_pi05.sh --config "$PWD/temp/tr07_four/T1_pi05.yaml"
```

**Residual**

```bash
bash deploy/pi05/scripts/start_pi05_frs.sh --config "$PWD/temp/tr07_four/T1_residual.yaml"
```

## 本机配置说明

- 任务编号由命令中的 `T1` 至 `T4` 选择，生成配置中的 `task: 0` 表示通用控制模式。
- 四个任务的 π0.5 分别用 8k、12k、10k、6k 权重。Residual 加载 `TacFRS-TR07-four-tasks-d285331/checkpoints/T*/residual/full/best`。分类器入口单独读取 [T1 π0.5](grasp_readiness/configs/t1_pi05.yaml) 或 [T1 Residual](grasp_readiness/configs/t1_residual.yaml)。
- 命令按当前工作区编写。`temp/tr07_four/`、`grasp_readiness/outputs/` 和本机权重需要另行保留，仅克隆 Git 仓库无法直接复现。
