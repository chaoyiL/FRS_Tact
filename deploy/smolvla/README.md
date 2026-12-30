# SmolVLA 部署

客户端入口按模型类型拆分，脚本会固定选择对应 YAML，不接受 `--mode`：

| 模式 | 启动脚本 | 固定配置 |
| --- | --- | --- |
| 双手纯视觉 PyTorch SmolVLA | `scripts/start_smolvla.sh` | `configs/deploy_smolvla_pytorch.yaml` |
| 双手 SmolVLA + FRS | `scripts/start_smolvla_frs.sh` | `configs/deploy_frs.yaml` |
| 右手纯视觉 PyTorch SmolVLA | `scripts/start_smolvla_right.sh` | `configs/deploy_smolvla_pytorch_right.yaml` |

FRS 动作反演统一读取[全仓配置](../../configs/tacfrs.yaml)，固定为 15 步。正向采样和解码步数分别由 `num_steps`、`frs.decode_steps` 控制。

从仓库根目录启动：

```bash
bash deploy/smolvla/scripts/start_smolvla.sh
bash deploy/smolvla/scripts/start_smolvla_frs.sh
```

快速检查配置和环境：

```bash
bash deploy/smolvla/scripts/start_smolvla.sh --check
bash deploy/smolvla/scripts/start_smolvla_frs.sh --check
```

需要限制循环次数时，可直接追加 `--max-iterations N`。底层
`scripts/start_remote_client.sh` 仍接受显式 `--config`，供内部调试使用。

策略控制频率和动作窗口由客户端发送。控制器频率、相机设备、夹爪阈值及硬件限幅由机器人服务端配置，客户端 YAML 不包含这些硬件参数。右臂 FRS 模型必须使用右腕 `camera1` 和右手两路触觉 `tactile_left_1`、`tactile_right_1`，对应训练权重也必须采用相同的输入顺序；旧跨臂输入权重不能只改映射后使用。
