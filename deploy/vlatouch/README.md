# deploy/vlatouch

使用已下载的 VLA-Touch 权重：DeepSeek 视觉规划 → RDT 动作先验 → DINO/触觉控制器修正 → 现有 `deploy.pi05` 机器人桥。
代码由权重仓库中配套的推理源码适配，模型结构、EMA、两套归一化统计和动作格式保持一致。

| 任务 | 模型输入／输出 | 机器人通信 |
| --- | --- | --- |
| `insert` | 右臂 7D 状态、32×10 动作；camera0 置黑，右臂两路触觉 | 双臂 20D wire；左臂保持当前夹爪宽度、零位移和单位旋转 |
| `two_tubes` | 双臂 20D 状态、32×20 动作；两相机、四路触觉 | 双臂 20D wire |

两者均为 30 Hz、预测 32 步、每次执行 8 步，图像历史间隔与训练一致。动作含 TCP 局部位移增量、按列排列的 rotation6d、绝对夹爪宽度（米）。

## 1. 安装独立部署环境

```bash
cd /path/to/FRS_Tact
bash deploy/vlatouch/scripts/setup_env.sh
```

该脚本用 `uv` 创建 Python 3.12 的 `deploy/vlatouch/.venv`，与复用的 Pi0.5 通信代码语法匹配。训练环境和 Pi0.5 环境无需更换。
`VLATOUCH_PYTHON=/path/to/python` 可覆盖客户端和下载工具的解释器。

## 2. 准备骨干模型

任务权重默认位置如下；可在对应 YAML 中按实际位置修改：

```text
~/ckpt/VLA-Touch-FRS-Tact/tasks/insert/{controller,rdt/best}
~/ckpt/VLA-Touch-FRS-Tact/tasks/two_tubes/{controller,rdt/best}
```

完整推理还需要 DINOv2-small、SigLIP-SO400M-patch14-384、T5-v1_1-xxl。它们不包含在上述两个任务的 checkpoint 里。T5 XXL 的原始 PyTorch 文件约 44.5 GB；先查看下载大小，再下载：

```bash
bash deploy/vlatouch/scripts/download_backbones.sh --dry-run
bash deploy/vlatouch/scripts/download_backbones.sh
```

下载默认使用 `https://hf-mirror.com`，只选一套权重格式，写到
`~/ckpt/VLA-Touch-FRS-Tact/pretrained/`。可通过 `HF_ENDPOINT` 或 `--endpoint` 指定下载源，通过 `--asset-root` 修改目标。改变目标后同步修改 YAML 的 `runtime_paths`。

配置中的 `runtime_paths` 替换原训练机的 `/DATA/...` 路径。原 checkpoint 与 `frs_adapter.json` 不会被改写；加载时仍校验原契约及校验和。

本地 T5 单文件 PyTorch 权重使用只读映射，只将编码器参数复制为 BF16 用于推理，避免为整个 44.5 GB 文件申请可写内存映射。

## 3. 离线检查

```bash
bash deploy/vlatouch/scripts/start_insert.sh --check
bash deploy/vlatouch/scripts/start_two_tubes.sh --check
```

这两条命令不连接机器人、不调用 DeepSeek、不下载模型。输出 checkpoint 校验结果、缺失依赖和骨干文件；全部齐备时退出码为 0，缺少依赖或骨干时为 2。

修改对应 YAML 的 `connection.address`、`connection.port` 和任务指令。默认机器人桥地址为 `127.0.0.1:26421`；也可用 `--address` / `--port` 覆盖。

## 4. 启动服务器与客户端

机器人端使用已有 `~/vb3_robot_server` 环境，在运行机器人服务器的机器执行：

```bash
cd /path/to/vb3_robot_server
bash scripts/bimanual_vlatouch.sh
```

这个入口使用服务端 VLA-Touch 硬件配置和标定；推理频率、动作长度与每次执行步数由客户端发送。等待动作的超时为 180 秒，覆盖规划重试和推理时间；可用 `--action-timeout-s` 调整。它使用服务器现有 token 文件；可传入 `--token-file /path/to/tokens.txt`。`VB3_SERVER_PYTHON` 可覆盖服务器环境。客户端仓库的 `deploy/vlatouch/scripts/start_server.sh` 也可通过 `VB3_SERVER_ROOT` 指向服务端入口。

相机顺序在 VLA-Touch 专用服务端配置中固定为：左侧 `camera0 = /dev/video0`，右侧 `camera1 = /dev/video2`。按上面的入口启动即可。该入口使用 `bimanual_smolvla_online.py` 的整块动作协议；`bimanual_pi05_frs_online.py` 使用逐步 FRS 协议，不能与本客户端混用。客户端 START 会回传预热观察序号，并在收到下一帧观察后生成动作。

在客户端终端设置密钥，机器人 token 应是服务器允许的同一个值：

```bash
export DEEPSEEK_API_KEY='<你的 DeepSeek API key>'
export VB_ROBOT_TOKEN='<服务器允许的 robot token>'

cd /path/to/FRS_Tact
bash deploy/vlatouch/scripts/start_insert.sh --observe-only
```

`--observe-only` 接收 warmup 观察、运行推理并保存 NPZ，不发送 START 或动作；规划开启时会向 DeepSeek 发送相机图像并使用 API。它需要服务器已启动。首次触觉参考帧应在接触物体前采集，与训练时的参考帧方式一致。

`--observe-only` 结束时会发送 STOP，现有服务器随之退出。每次观察或限次运行结束后，下一次客户端连接前都需要在服务器终端重新执行 `start_server.sh`。

重启服务器后，执行一次动作块：

```bash
bash deploy/vlatouch/scripts/start_insert.sh --max-iterations 1
# 或双臂任务：
bash deploy/vlatouch/scripts/start_two_tubes.sh --max-iterations 1
```

客户端默认等待 Enter 后发送 START。省略 `--max-iterations` 时持续运行，直到 DeepSeek 返回完成或用户 Ctrl+C；异常会走 STOP 和关闭连接流程。最后一个动作块完成后才退出。未连接实物时不要把离线测试通过当作已经完成硬件验证。

## DeepSeek 和触觉反馈

默认 `base_url=https://api.deepseek.com`、`model=deepseek-flash`、`input_mode=vision`，关闭 thinking，每 8 个动作块更新一次自然语言指令。DeepSeek 不输出坐标或机器人代码。支持 `DEEPSEEK_MODEL` / `DEEPSEEK_BASE_URL` 覆盖，密钥只从 `DEEPSEEK_API_KEY` 读取，不写入配置。

当前模型能力见 [DeepSeek 模型说明](https://api-docs.deepseek.com/quick_start/pricing/) 和 [视觉接口](https://api-docs.deepseek.com/guides/vision/)。请求采用 JSON 输出并验证结果结构。API 出错会停止当前运行，不静默执行过期规划。

用 `--no-planner` 可改用 YAML 的固定任务指令，不调用 API。规划请求同步发生在动作块边界，延迟计入控制等待时间。

**默认启用训练对应的 reference-flow 触觉输入；Octopi 属性描述分支默认关闭。** 两个任务权重不包含 Octopi 的模型和 CLIP 依赖。要启用完整 Octopi 语义反馈，需另备上游源码和 `run.yaml`、`tactile_vificlip.pt`、两类触觉 adapter、`property_classifier.pt`，再设置 YAML 的 `octopi.enabled/source_root/checkpoint_dir`。光流不被解释为已校准的牛顿力或材料硬度。

可通过 `runtime_paths.text_embeddings` 提供预计算 T5 NPZ：`instructions[N]`、`embeddings[N,L,4096]`、可选 `attention_mask[N,L]`。只有指令完全匹配才使用缓存；动态 DeepSeek 指令通常仍需 T5。

## 测试与来源

```bash
bash deploy/vlatouch/scripts/setup_env.sh --test
deploy/vlatouch/.venv/bin/python -m pytest -q deploy/vlatouch/tests
```

测试覆盖真实 controller 加载及合成输入、动作映射、RDT 归一化和历史、DeepSeek 请求/错误、桥接 START/STOP/observe-only，以及本地服务器的 8 步配置兼容性。完整 RDT+视觉+T5 推理、真实 API 和实物动作仍需要对应资源及现场验证。

适配来源为 [VLA-Touch-FRS-Tact](https://huggingface.co/wjstx/VLA-Touch-FRS-Tact) 固定 revision `0e3547c20ce81eaf31cbe9de4823ec4ea014988c`；原始项目为 [VLA-Touch](https://github.com/jxbi1010/VLA-Touch) 和 [RDT](https://github.com/thu-ml/RoboticsDiffusionTransformer)。来源版本见 `SOURCE.md`，许可证保留在 `inference/LICENSE.VLA-Touch` 和 `vendor/rdt/LICENSE`。
