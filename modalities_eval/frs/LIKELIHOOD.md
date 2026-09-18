# FRS 的 logp：独立解码器与完整系统是两个不同分布

本实现新增 `python -m modalities_eval.frs.loglike_evaluate`，不替换原来的
`modalities_eval.frs.evaluate`（固定缓存起点、比较动作 MSE）。

## 当前实现的概率模型

固定触觉历史 T 和当前 state s，把 FRS 的连续 ODE 记为 G(T,s)：

```
z ~ N(0,I) -> FRS flow G(T,s) -> a
```

这定义了一个独立的 `p_FRS(a | T,s)`。标准高斯是此评估明确选择的基分布，
不是对训练/部署缓存中实际 `x_base` 分布的验证结论。FRS 用缓存 latent 训练，
训练并不保证这些 latent 在每个视觉/语言条件下恰好服从标准高斯。
本指标也不是完整部署系统的 `p_pipeline(a | vision,language,T,s)`。

FRS 的时间约定为 base t=0、action t=1，与顶层 SmolVLA/DECO likelihood 相反。
对每个 GT 动作 a，在固定条件下从 t=1 积分到 t=0，得到 z*=G(T,s)^(-1)(a)：

```
dx = v_FRS(x,t;T,s) * dt                  (dt < 0)
dr = div_x(v_FRS(x,t;T,s)) * dt           (dt < 0)
log p_FRS(a | T,s) = log N(z*;0,I) + r
r = integral_1^0 div_x(v_FRS) dt
```

负 dt 已处理方向，不再额外给速度或散度乘负号。等价写法是
`logN(z*) - integral_0^1 div(v_FRS) dt`，该正向积分沿同一条轨迹计算。
有限步反推的 z* 再正向求解会有重建误差；不能将另一条数值轨迹上的积分
无条件视为完全相同。报告默认同时计算每个条件的 GT 往返重建 MSE。

每个条件都从同一个 GT 重新反推，得到各自的 z*，不能固定完整条件的 z*
去代替消融条件的逆像；更不能使用从 VLA 预测反推的缓存 `x_base` 来评分 GT。

散度使用 Rademacher Hutchinson JVP。完整/消融条件共用由
`seed + sample identity + step identity + probe identity` 确定的配对探针
（实现为逐层 fold_in），改变 batch size 不会改变同一样本的探针。
FireFlow 使用复用上一中点速度的 modified midpoint；Euler 也可选。
该值是连续 ODE 密度的数值近似，不是有限步求解器离散映射的精确 log determinant。
步数、探针数和随机种子需做收敛/稳定性检查；往返误差小不保证散度估计已收敛。

## 模态干预和解释

完整条件编码一次，然后对最终条件 token 做固定 null 干预：

- tactile：将四个经过 GRU/投影的触觉 token 置零，保留 state。
- state：将经过 LayerNorm/MLP 的 state token 置零，保留触觉。
- token 数目和位置不变，零 token 仍占据 cross-attention 槽位。
- 这些操作不是对缺失模态的概率边缘化，也不等同于物理关闭传感器。
- checkpoint 没有 state 路径、已将触觉置零时，对应模态记为不适用。
- vision/language_prompt 没有直接 FRS 输入通路，记为 N/A，不生成测量值 0。

`contribution = logp_GT_full - logp_GT_ablated`。正数说明完整条件给 GT
更高的密度；负数说明 null 干预条件给 GT 更高的密度。这不是实际任务成功率，
不自动构成因果效应或互信息，也不保证不同模态贡献可相加。
state 这里只评价直接进入 FRS 的通路，不包含 state 对上游 VLA 的影响。

支持缓存 embedding 和训练过触觉编码器的原始图像路径。后者先用 checkpoint
中的 ResNet 编码，再消融 token；uint8 图像保持原 dtype，交由编码器 /255。
不依赖原 MSE 干预代码的 embedding-only gate/baseline 运算。

## 视觉、语言通过哪里影响完整系统的密度？

令 c 是上游 VLA 观察条件（视觉、语言以及其使用的 state 等），实际流程为：

```
epsilon -> VLA sampling F_c -> a_VLA -> source reverse R_c -> z -> FRS G_(T,s) -> a
```

若进入 FRS 的 latent 有条件密度 q(z|c)，则在 G 可逆且条件固定时：

```
z* = G_(T,s)^(-1)(a)
log p_pipeline(a|c,T,s)
    = log q(z*|c) + log |det D_a G_(T,s)^(-1)(a)|
```

视觉/语言虽然不输入 G，仍可能通过 q(z|c) 影响最终密度。但只有知道或能计算
这个实际条件基分布，才能量化影响。直接把 q 替换为不依赖 c 的 N(0,I)，
就定义了一个没有视觉/语言条件通路的独立 FRS 分布。
单个缓存 z 不是 q 的密度；固定 z 后确定性 FRS 的条件输出是一个点，不能用
普通连续密度 `logp(a|z,c,T,s)` 代替对 latent 分布的积分。

### 精确互逆时存在条件抵消

若 F_c 和 R_c 是同维、同一条件下的精确逆映射，则：

```
R_c(F_c(epsilon)) = epsilon
q(z|c) = N(0,I)
a_final = G_(T,s)(epsilon)
```

此时在固定 T,s 的干预比较里，上游视觉/语言对该理想化最终分布的直接影响确实
消失。这是当前连接方式在这些假设下的数学推论，不是“FRS 测不出来但贡献一定存在”。
现实任务中视觉与触觉/state 可能相关；这种相关性不等于固定其余条件下的模型通路。

当前源码 `utils/source_model.py:sample_and_reverse` 用同一 context 先生成再反推，
但实现不是上述精确互逆的保证：前向与反向有限步求解器可能不同；前向会扩到
max_action_dim、演化后裁剪，反向则在每次速度调用时重新补零；若被裁维度与有效
动作维度耦合，差异并非仅靠增加步数就一定消除。实际部署还应检查预处理、裁剪、
安全回退以及异步观察条件等。不能把这些因素造成的 latent 差异直接命名为语义贡献。

不能直接相加 `logp_VLA(a_GT)` 和 `logp_FRS(a_GT)`，也不能只额外加一段任意
VLA 轨迹的散度：完整串联密度必须沿真正的逆像逐段应用变量替换。

## 若要让四种模态进入同一个可解释的最终 logp

以下方案尚未实现，需要先选择模型定义：

1. 保持当前部署：建模/计算实际 q(z|c)，包括前向/反向求解器与维度处理，
   再与 FRS 逆映射的 Jacobian 合成。不能用无条件高斯替代后还声称保留视觉/语言贡献。
2. 给 FRS 增加视觉/语言条件或其编码：定义 `G(z;V,L,T,s)`，需要改模型并训练。
3. 将修正流训练为从 VLA 动作出发的可逆变换 `H_(T,s)(a_VLA)`。此时
   `logp_final(a)=logp_VLA(H^(-1)(a)|c)+log|det D H^(-1)(a)|`。
   现有从 latent 出发训练的 FRS 不能直接冒充这个 H；通常需要重新训练。

分别报告 VLA 的视觉/语言 logp 消融与 FRS 的触觉/state logp 消融可以作为分模块
诊断，但它们是不同条件模型的指标，不能拼成“完整系统四模态贡献排名”。

## 使用

```bash
uv run --frozen python -m modalities_eval.frs.loglike_evaluate \
  --config /path/to/original_training.yaml \
  --checkpoint-dir /path/to/frs/best \
  --allow-unverified-provenance \
  --modalities tactile state \
  --ode-solver fireflow --num-steps 80 \
  --hutchinson-samples 4 --batch-size 4 --max-samples 100 \
  --output-dir eval_outputs/frs_loglike
```

仍使用现有 FRS checkpoint/cache 身份校验；当前加载器要求
`loss_mode=gated`、`decoder_input_version=2`，尚不支持 `bimanual_gated`。
`--allow-unverified-provenance` 仅显式接受缺失强内容哈希，不跳过其他兼容性检查。
不能为了跑旧 checkpoint 而伪造其元数据。

默认 val，按匹配缓存样本均匀限量到 100 条；`--max-samples 0` 使用全部。
单 episode 可加 `--episode-index N --source-name repo/id`，按真实 episode 帧号
使用 `--episode-start-frame 0 --episode-frame-stride 10` 筛选。只评价缓存已有记录，
不会补生成训练缓存未保存的帧。训练缓存的动作坐标和 horizon/padding 策略保持不变。
选样在加载触觉图像之前完成。验证集用于探索，确认性结论应使用独立留出集。

默认四种模态中，视觉/语言会打印 N/A 并在 provenance 中记录原因；
`--strict-modalities` 对任何不可用模态报错。`--no-check-roundtrip` 可关闭重建诊断。
参数清单位于 `modalities_eval/config.yaml` 的 `scripts.frs_loglike_evaluate`；
它是参数库存，CLI 的 `--config` 仍指原训练 YAML，不直接读取这个库存。

输出包括逐样本/逐 episode CSV、summary JSON，以及一张合并的 `contribution.png`。
每行一个模态：左侧为总贡献曲线和总体均值虚线，右侧为同一样本的总体/正样本/负样本
均值柱状图，总体均值带 95% CI。只画总贡献，不再单独保存 logp、分量或重复贡献图；
原始 logp 与分量数值仍保留在 CSV 中。
均值按样本加权；正/负均值分别只在相应符号样本中计算；95% CI 按 source+episode
整组 bootstrap。报告明确记录 `evaluation_scope=frs_only_gaussian_base` 和
`is_deployment_pipeline_likelihood=false`。无真实 checkpoint/data 运行时，测试或
合成示例图不能当作实验结果。

## 数学参考

- [Neural ODEs](https://arxiv.org/abs/1806.07366)：连续流的瞬时变量替换。
- [FFJORD](https://arxiv.org/abs/1810.01367)：用 Hutchinson trace 估计散度。
