# Task 1–4 真机运行指令

一次只跑一组。先在终端 A 启动服务端，再在终端 B 运行一条客户端命令。**π0.5 配 `vision`，默认的 `TR-07-residual` 配 `frs`**，加上 Grasp Readiness 后仍按底层模型配对。

## 终端 A · VB3 服务端

**π0.5**（含 Task 1 π0.5 + Grasp Readiness）

```bash
cd ~/vb3_robot_server
bash scripts/bimanual_pi05.sh --mode vision
```

**TR-07-residual**（含 Task 1 Residual + Grasp Readiness）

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

[四任务启动器](deploy/pi05/scripts/start_task.sh) 每次读取 [configs/tacfrs.yaml](configs/tacfrs.yaml) 的 `deploy` 段，在内存中选择任务、模型、归一化资产和提示词。切换任务无需保存或切换 YAML。本机旧命令 `bash temp/tr07_four/run.sh` 仍可用，参数相同。

| 任务 | π0.5 · 服务端 `vision` | TR-07-residual · 服务端 `frs` |
| --- | --- | --- |
| T1 双臂拔试管 | `bash deploy/pi05/scripts/start_task.sh T1 pi05` | `bash deploy/pi05/scripts/start_task.sh T1 residual` |
| T2 双臂取面包、挤番茄酱 | `bash deploy/pi05/scripts/start_task.sh T2 pi05` | `bash deploy/pi05/scripts/start_task.sh T2 residual` |
| T3 右臂取管并插回 | `bash deploy/pi05/scripts/start_task.sh T3 pi05` | `bash deploy/pi05/scripts/start_task.sh T3 residual` |
| T4 右臂按面包机按钮 | `bash deploy/pi05/scripts/start_task.sh T4 pi05` | `bash deploy/pi05/scripts/start_task.sh T4 residual` |

省略策略名时默认选择 `residual`，如 `bash deploy/pi05/scripts/start_task.sh T3`。运行对照组 `TR-07-gate` 时将策略名换为 `gate`，服务端同样使用 `frs`。可先用 `bash deploy/pi05/scripts/start_task.sh T3 gate --check` 核对对应任务的 Gate 权重。

T1 至 T4 是任务编号，`deploy.task` 是动作处理模式。四任务对应的 π0.5 权重分别为 8k、12k、10k、6k。

### T3 · Residual 消融

在 `T3 residual` 后加 `--ablation` 和实验名。省略该选项选择四任务权重包的 Full，明确传入 `--ablation full` 才会选择与消融配对的基线。

```bash
bash deploy/pi05/scripts/start_task.sh T3 residual --ablation full --check
bash deploy/pi05/scripts/start_task.sh T3 residual --ablation state_only --check
```

可选 `full`、`action_init`、`direct_residual`、`state_only`、`random_action_cond`、`full_frozen`、`full_every_6`。每组执行参数均来自共享配置。旧的独立 YAML 是历史快照，直接加载会绕过当前共享设置。

### 夹爪和右臂

检查输出会显示 `keep_gripper_open`。当 `deploy.control.keep_gripper_open: false` 时，按 **Enter** 后策略立即控制受控臂和夹爪，无需手动放行。修改开关后重新启动客户端。

当 `keep_gripper_open: true` 时，π0.5、Gate 和 Residual 都在 START 后保持受控夹爪全开、锁定右臂。**L** 放行左爪，**M** 放行右臂运动，**R** 放行右爪。三个键独立，大小写均可，无需回车。放行后由策略决定何时闭爪。

| 任务 | 建议操作 |
| --- | --- |
| T1 | 左爪对准蓝管按 **L**，拔出后按 **M**，右爪对准绿管按 **R**。 |
| T2 | 按 **M** 允许右臂移动，右爪对准面包按 **R**，左爪对准番茄酱瓶按 **L**。 |
| T3、T4 | 先按 **M** 才能移动右臂，需要策略控制右爪时按 **R**。单右臂任务忽略 **L**，左臂保持原位。 |

纯视觉已发出的动作块会继续执行，**M** 从下一次规划生效。TacFRS 在放行右臂时会结束旧块并重新规划。单右臂 TacFRS 需要重启已更新的 VB3 服务端。详见[按键和无终端操作](deploy/pi05/README.md#保持夹爪张开与手动解除)。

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
