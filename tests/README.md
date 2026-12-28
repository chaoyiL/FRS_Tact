# 测试入口

从客户端仓库根目录运行。以下命令使用各模块环境，不需要权重、令牌或机器人。π0.5 FRS 测试还验证单任务消融的损失、条件输入及训练和部署求解器一致性。现有工作区与干净检出目录均需先按模块说明准备对应环境。

```bash
PYTHONPATH="$PWD/train/pi05_frs/src:$PWD" PYTHONSAFEPATH=1 train/pi05_frs/.venv/bin/python -m unittest discover -s tests/pi05_frs -p 'test_*.py' -t .
deploy/pi05/.venv/bin/python -m unittest discover -s tests/pi05 -p 'test_*.py' -t .
deploy/RDP/.venv/bin/python -m unittest discover -s tests/rdp -p 'test_*.py' -t .
deploy/RDP/.venv/bin/python -m unittest discover -s tests/deco -p 'test_*.py' -t .
.venv/bin/python -m unittest discover -s tests/baseline_state -p 'test_deployment_handshake.py' -t .
PYTHONPATH=.:src .venv/bin/python -m pytest -q tests/smolvla
```

这些测试验证客户端发送的推理字段和逻辑输入。各模型的 `--check` 还可能要求本机资产。其他被忽略的旧测试只在原工作区可用。

机器人端测试在 `vb3_robot_server` 仓库根目录运行，使用该仓库的 Python 环境。

```bash
.venv/bin/python -m pytest -q tests deploy_scripts/bimanual_smolvla_online_test.py
```
