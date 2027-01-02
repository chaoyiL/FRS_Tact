# Pi0.5 + TacFRS 离线延迟实验

此实验只读取部署配置、本地权重与已保存的观测，计算结果保留在进程内；不导入机器人客户端，不连接服务器，不发送 START 或动作。不需要机器人 token。

在仓库根目录运行。离线计时默认读取 [configs/tacfrs.yaml](../configs/tacfrs.yaml)，按四任务部署入口的 `T3 shared` 组合加载右臂插管任务。源策略、归一化资产和提示词来自 `deploy.tasks.T3`，共享模型权重来自 `deploy.tasks.shared_checkpoint`。训练和常规部署仍默认使用 `TR-07-residual`。

默认观测目录为 `deploy/pi05/outputs/observations`。已有观测会话可通过 `--observations` 指定。

```bash
# 只核对配置与数据，不初始化 JAX、不加载模型。
PYTHONSAFEPATH=1 PYTHONPATH="$PWD/deploy/pi05/src:$PWD" \
  deploy/pi05/.venv/bin/python -m tools.benchmark_pi05_tacfrs_latency \
  --observations /path/to/saved-observations --inspect

# 真实模型计算：先暖机 2 个完整 chunk，再分别测连续计算和 30 Hz 定时回放。
# 每种模式默认 10 个 chunk；每个 chunk 按配置修正 50 次，即各 500 次 revision。
PYTHONSAFEPATH=1 PYTHONPATH="$PWD/deploy/pi05/src:$PWD" \
  deploy/pi05/.venv/bin/python -m tools.benchmark_pi05_tacfrs_latency \
  --observations /path/to/saved-observations \
  --target-hz 30 \
  --mode both \
  --output-dir outputs/pi05_tacfrs_latency/reviewer_q5
```

通过 `--config` 指定其他 YAML 时，含 `deploy.tasks` 的配置同样选择 `T3 shared`，已展开的单任务配置直接使用其 `deploy` 段。观测支持 `step_######/observation_state.npy` 和 `observation_images_*.jpg`，也支持旧的点分文件名。输入必须包含配置要求的视觉与触觉图像。20D 状态在单右臂模式下按部署规则投影为 7D。

首次运行可缩短为 `--chunks 1 --warmup-chunks 1 --revisions-per-chunk 3 --mode asap`。正式报告建议保留完整 horizon，并增加 `--chunks` 获得更多样本。

默认要求 JAX 使用 GPU；无 GPU 时直接报错，不会悄悄用 CPU 生成性能结果。`--allow-cpu` 仅用于明确标记为 CPU 的离线诊断。所有权重与 tokenizer 必须已在本地；若 tokenizer 缓存不在默认位置，设置 `PI05_TOKENIZER_PATH=/path/to/paligemma_tokenizer.model`。

## 输出和计时口径

输出目录包含 `report.md`、`summary.json`、`samples.csv` 和 `samples.jsonl`。报告提供样本数、均值、标准差、P50/P95/P99、最小和最大值；原始文件保留每次调用的时间、输入快照索引、chunk/request/action 索引和阶段调用次数。模型初始化、文件读取、观测预处理与暖机不进入测量结果。

| 字段 | 实际测量内容 |
|---|---|
| `source_sampling_ms` | 源模型输入准备、一次共享前缀编码和动作采样 |
| `reverse_preparation_ms` | 复用采样前缀后无独立准备阶段，此项无样本 |
| `reverse_integration_ms` | 使用采样阶段的前缀执行反演，等结果就绪后停止计时 |
| `reverse_total_ms` | 复用前缀后与 `reverse_integration_ms` 为同一次测量 |
| `prepare_chunk_total_ms` | 整个 `begin_chunk`，包括 π0.5 采样、逆积分及缓存建立 |
| `tactile_encode_ms` | 触觉图像预处理、ResNet 编码及设备传输 |
| `revision_network_ms` | 一次完整 TacFRS decode 求解器调用，包括 condition 编码与全部积分步骤 |
| `revision_total_ms` | 已准备好的观测进入 `steer_action`，到选定动作在内存中就绪，包括触觉编码、TacFRS 修正与输出检查 |

各阶段使用单调高精度时钟，实例包装的阶段先同步已排队的输入，再开始计时，并在结束前同步 JAX 输出。输入传输等待仍包含在外层完整调用的耗时中。`prepare_chunk_total` 已包含采样和反演，`reverse_total` 与 `reverse_integration` 只计一次。阶段同步会产生少量 profiling 开销；两种模式均使用相同计时路径。

当前 shared TacFRS 使用 `decode_steps=10 / fireflow`，每次完整修正有 **11 次速度场评估**。`revision_network_ms` 是完整修正调用的延迟，不是一个速度场 forward 的延迟，不能除以 11 后称为单次 forward 实测值。结果元数据保存 solver、步数、NFE、配置摘要与设备信息。跳过逆积分的残差模式或绕过 decoder 的配置会被拒绝。

## 如何解读 30 Hz

- `asap`：尽快逐次运行，测量同步计算吞吐量。
- `paced`：chunk 准备完成后，用绝对释放时间 `t0 + i / target_hz` 发送本地函数调用；deadline 为释放时间加一个周期。所有调用都会处理，迟到后不重置时钟、不丢帧。每个 chunk 的计频窗口包含最后一个周期，避免短窗口高估频率。
- `offline_revision_hz`：只计 chunk 内 revision 时间窗口的实测完成率。
- `offline_rollout_hz_including_chunk_preparation`：加入 π0.5 采样和逆积分等待后的离线整体完成率。
- `revision_compute_capacity_hz`：`1000 / mean(revision_total_ms)`，是计算容量估算，不能代替实际完成率。
- `deadline_miss_fraction`：定时回放中未在释放后一个周期内完成的比例；30 Hz 的周期为 33.333 ms。另提供开始迟到量、响应时间和单次计算超预算比例。

`--target-hz 30` 只控制实验回放，不修改部署 YAML。基准默认选择的 T3 `shared` 部署目标为 10 Hz，四任务通用模式的 TR-07 默认为 30 Hz。报告同时记录回放目标和所选部署的配置频率。见[TR 修正频率与动作块](../deploy/pi05/README.md#tr-修正频率与动作块)。

保存的输入是 chunk 起始快照，没有原始的 30 Hz 触觉时间戳；实验会按顺序循环这些快照。它可以回答**同一模型、设备和输入形状下的计算延迟及离线 30 Hz 可行性**。网络传输、相机采集、ACK 和机器人执行不在本实验中，结果始终标记 `on_robot_measured: false`，不能写成真机闭环已实测达到 30 Hz。
