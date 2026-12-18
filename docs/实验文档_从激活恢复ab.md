# 实验文档：在 TabPFN-3.5-fast 上从激活中线性恢复中间积 `a·b`

> **版本说明**：本文档记录的是最初基线版本（5 个 DGP seed，按阶段展平全部 token 的 Ridge 探针）。后续评审改进实验见 [实验文档_从激活恢复ab_改进实验.md](实验文档_从激活恢复ab_改进实验.md)（20 seeds、token-level、probe 复杂度/维度/fingerprint/原始输入对照与跨拟合验证）。基线结果保留不改，用于对照；其中“FD1 阶段形成乘法”等早期表述在改进版文档中已按新证据收紧。

> 本步骤对应 Gupta (2026)《TabPFN Through The Looking Glass: An Interpretability Study of TabPFN and Its Internal Representations》（arXiv:2601.08181；下文简称 TTLG，取自标题中的 “Through The Looking Glass”）§3.3 的 **intermediary probe（中间量探针）**：模型换成本机 `tabpfn==10.3.0` 加载的 `tabpfn-v3.5-fast-20260909.safetensors`。只做相关性线性探针，不包含消融/steering 等因果验证。

- 脚本：[probe_ab_activation.py](../experiments/ab_plus_c/probe_ab_activation.py)
- 结果：[probe_ab_results.json](../experiments/ab_plus_c/probe_ab_results.json)
- 图：[fig_probe_ab_layers.png](../figures/fig_probe_ab_layers.png)
- 前置公式复原：[实验文档_公式复原.md](实验文档_公式复原.md)

---

## 1. 模型结构与 token 布局（由本地源码与本机模型实测确定）

检查了本机 `tabpfn==10.3.0` 的 `tabpfn/architectures/tabpfn_v3_5.py`，并用 forward hook 打印了实际张量形状。**TabPFN-3.5-fast 与论文使用的 TabPFN v2 在 token 布局上有本质差异**：v2 保留逐特征 token 和单独的 dummy label token，而 v3.5 在进入 ICL 层之前先把整行压缩成一个 `1024` 维 token。

### 1.1 实际加载的超参数

| 项目 | 实测值 |
|---|---|
| ICL blocks | **8**（标准版默认 24） |
| ICL 宽度 `icl_emsize` | **1024** |
| ICL 头数 / head_dim | **16 / 64** |
| 回归头 | `mlp_regression` + `Linear(1024 → 5000)` bucket logits |
| 列嵌入宽度 `embed_dim` | 128 |
| 每行 CLS token 数 | 8（`CA3` 输出 `(8, 128)` 展平为 1024） |
| `column_aggregator` blocks | 3 |
| `feature_distribution_embedder` blocks | 3（每层 8 头、128 inducing points） |
| `feature_group_size` | 3（循环移位分组） |
| ECDF 桶数 | 8192 |
| 本次实验设置 | `TabPFNRegressor(n_estimators=1, random_state=42, device="cuda")` |

### 1.2 前向各阶段的 token 形状

以下形状均省略前导的 batch 维 `B=1`；`R = num_train + num_test = 512 + 2048 = 2560`。

| 阶段 | 模块 | 张量形状（单样本/全部行） | token 含义 |
|---|---|---|---|
| 预处理 | 标准化 + ECDF 秩 | `R × 4` | 3 个原始特征 + 1 个按行哈希的 fingerprint 特征（`add_fingerprint_feature=True`） |
| 单元格嵌入 `E0` | `x_embed` | `(R, 4, 128)` | 每列一个 token；每个 token 的输入是 `feature_group_size=3` 个循环移位值的 Fourier 编码 + NaN 指示 + ECDF 秩编码。**每个列 token 已包含 3 列的值** |
| 目标感知 | `y_col_emb` | 仅加到训练行 | 训练行的 4 个列 token 都加上列级 `y` 嵌入；查询行不加 |
| 特征分布嵌入 `FD1–FD3` | `feature_distribution_embedder` 3 层 | `(R, 4, 128)` | **按列独立**做 induced self-attention：inducing points 只看训练行，所有行再 attend 到 inducing hidden |
| 列聚合器 `CA1–CA2` | `column_aggregator.blocks[0:2]` | `(R, 12, 128)` | 在每行前拼 8 个 CLS token → `[8 CLS, 4 列]` 共 12 个 token，做全自注意力（带 RoPE） |
| 列聚合读出 `CA3` | `blocks[2].forward_cross` + `out_ln` | `(R, 8, 128)` | 仅 CLS 作为 query、12 token 作为 key/value 的交叉注意力，输出 8 个 CLS token 并归一化 |
| ICL 输入 `L0` | `CA3` 展平 + `y_icl` | `(R, 1024)` | **每行恰好 1 个 ICL token**（8×128 拼接）；训练行再加上 `y_icl` 嵌入，查询行不加 |
| ICL blocks `L1–L8` | `icl_blocks[0..7]` | `(R, 1024)` | 每行一个 token；train-only KV 掩码：查询行与训练行都只 attend 到训练行（查询行之间不互相 attend）。`num_kv_heads=16`、`num_kv_heads_test=1`，即查询行用 MQA 的 1 个 KV 头，训练行用完整 16 个 KV 头；注意力本身无 causal mask |
| 输出归一化 `LN` | `output_norm` | `(R, 1024)` | 最后一个 ICL 残差流经 RMSNorm 后送入回归头 |

### 1.3 与论文 TabPFN v2 布局的关键差别

- **v2（Looking Glass）**：输入是 `(N+1) × (d+1) × k`，每行的每个特征一个 token，另有 dummy label token；每层之间保持 feature token + label token，因此论文可以逐层探测全部 token 的展平激活 `R^{n·d·k}`，并把"答案 token"单独指认为 dummy label 位置。
- **v3.5-fast**：ICL 层里**没有逐特征 token，也没有单独的 dummy label token**。整行特征先经过特征分布嵌入与列聚合器压成 1 个 1024 维 token；"答案位置"的类比物是**查询行（test row）自身的 ICL token** 在 `L1–L8`/`LN` 的表示。前馈之前另有 `E0/FD/CA` 阶段，我们也把它们的 token 展平后一并探测。

> 注：实测预处理后列数 `C=4` 而非 3，是因为 `add_fingerprint_feature=True` 追加了一个按行内容的哈希指纹列，不是目标列；目标 `y` 是通过 `y_col_emb` 与 `y_icl` 单独加到训练行表示上的。

---

## 2. 探针流程

### 2.1 数据与拟合

- 每个种子独立生成：`a, b, c ~ N(0,1)` 独立，`z = a·b + c`（与 Looking Glass 的算术关系 `z = a·b + c` 一致，此处不与 steering 仓库的 `c=|N(0,1)|` 混用）。
- `N_context = 512`，`N_query = 2048`，共 2560 行一次前向。
- 对 5 个种子（0–4）分别重新生成上下文+查询数据，并各拟合一个 `TabPFNRegressor(n_estimators=1, random_state=42)`；**查询行的 `y` 从未传给模型**。
- 一次 `predict(X_query)` 中抓取全部 17 个阶段的激活。脚本里断言每个阶段恰好只发生一次 forward 且行数为 2560（未触发 chunked forward）；只取查询行（索引 `512:`），展平为 `(2048, D)`。

### 2.2 观测阶段

按前向顺序共 17 个阶段：

```
E0, FD1, FD2, FD3, CA1, CA2, CA3, L0, L1, L2, L3, L4, L5, L6, L7, L8, LN
```

对应展平维度：`E0/FD* = 512`（4×128），`CA1/CA2 = 1536`（12×128），`CA3/L*/LN = 1024`（8×128 或 ICL 宽度）。`CA3` 与 `L0` 对查询行数值相同（查询行没有 `y_icl` 相加），所以两者探针结果相同。

### 2.3 目标量与线性探针

- 目标量：`ab = a·b`（主目标）、`z = a·b + c`、原始输入 `a, b, c`，以及**打乱的 `ab` 对照**（把查询行的 `a·b` 标签随机置换）。
- 每个种子对所有阶段用同一个随机置换把 2048 条查询行切为 **probe-train 1536 / probe-test 512**（75/25）。
- 探针：岭回归线性探针（`Ridge`）。对每个阶段的激活在 probe-train 上中心化并按全局 RMS 缩放，做一次 SVD 并复用于该阶段所有目标量；正则系数 α 用 **probe-train 上的闭式 LOOCV** 从 `logspace(-5, 4, 19)` 中选取，再在 probe-test 上计算 `R²` 与 `MSE`。
- 汇总：5 个种子 `R²` 的均值 ± 标准差（总体标准差）。

---

## 3. 结果

### 3.1 模型预测冒烟指标

5 个种子的查询集预测 `z`：**R² = 0.99913 ± 0.00016**（上下文 512 条、`n_estimators=1`）。说明模型确实按 `z = a·b + c` 拟合了该上下文。

### 3.2 逐阶段线性探针（probe-test R²，均值 ± 标准差，5 种子）

| 阶段 | `a·b`（主目标） | `z = a·b + c` | 打乱的 `a·b`（对照） |
|---|---:|---:|---:|
| E0 | 0.001 ± 0.019 | 0.478 ± 0.036 | −0.011 ± 0.014 |
| FD1 | 0.574 ± 0.063 | 0.780 ± 0.042 | −0.011 ± 0.013 |
| FD2 | 0.777 ± 0.096 | 0.882 ± 0.060 | −0.010 ± 0.008 |
| FD3 | 0.773 ± 0.095 | 0.880 ± 0.060 | −0.009 ± 0.007 |
| CA1 | 0.896 ± 0.077 | 0.944 ± 0.047 | −0.012 ± 0.010 |
| CA2 | 0.968 ± 0.014 | 0.983 ± 0.009 | −0.010 ± 0.008 |
| CA3 | 0.960 ± 0.013 | 0.979 ± 0.007 | −0.008 ± 0.006 |
| L0 | 0.960 ± 0.013 | 0.979 ± 0.007 | −0.008 ± 0.006 |
| L1 | 0.982 ± 0.015 | 0.991 ± 0.008 | −0.007 ± 0.006 |
| L2 | 0.989 ± 0.013 | 0.995 ± 0.006 | −0.007 ± 0.007 |
| L3 | 0.989 ± 0.010 | 0.995 ± 0.006 | −0.009 ± 0.007 |
| L4 | 0.989 ± 0.013 | 0.994 ± 0.007 | −0.009 ± 0.007 |
| L5 | 0.988 ± 0.014 | 0.994 ± 0.007 | −0.009 ± 0.007 |
| L6 | 0.990 ± 0.014 | 0.995 ± 0.007 | −0.010 ± 0.007 |
| L7 | **0.992 ± 0.010** | 0.996 ± 0.005 | −0.009 ± 0.009 |
| L8 | 0.985 ± 0.016 | 0.994 ± 0.007 | −0.013 ± 0.010 |
| LN | 0.975 ± 0.028 | 0.990 ± 0.011 | −0.012 ± 0.010 |

原始输入 `a / b / c` 的探针 R² 在所有阶段都接近 1（`E0` 就为 1.000 ± 0.000，`LN` 仍为 0.994–0.996），符合"输入信息贯穿残差流"的预期。

![上下：中间量与最终答案的逐阶段线性探针；右：原始输入对照](../figures/fig_probe_ab_layers.png)

### 3.3 观察

1. **`a·b` 在 `E0` 完全不可线性解码（R²≈0.001），但经过第一个特征分布嵌入块 `FD1` 后跃升到 0.574**；此时还没有经过任何 ICL 注意力层（`L1` 才是第一层 ICL 输出）。到 `FD2/FD3` 约 0.78，`CA2` 达到 0.968，进入 ICL 后缓慢爬升到 `L7` 的 0.992。
2. **ICL 深度上的分布是"全程高、缓慢上升、末层略降"**：`L1 → L7` 从 0.982 升到 0.992，`L8` 降到 0.985，`LN` 0.975；没有出现类似 v2 Looking Glass 中"中层骤升后明显下降"的单峰定位。`z` 的曲线相近但早期更高（`E0` 为 0.478，约等于只用 `c` 解释一半方差：`Var(c)=1`、`Var(z)=2`）。
3. **打乱标签对照在所有阶段 R²≈−0.01**，说明探针性能不是标签顺序或流程泄漏造成的；`a / b / c` 探针全阶段接近 1 也说明激活确实保留了原始输入信息。
4. **架构差异的可能解释（假说，未因果验证）**：TabPFN-3.5-fast 的 `feature_group_size=3` 使 `E0` 每个列 token 已看到 3 列的值，而 `feature_distribution_embedder`（3 层、每层带 MLP）与 `column_aggregator`（3 层、8 个 CLS）都在 ICL 之前完成跨特征交互，因此 `a·b` 在进入 ICL 前就已成为可按行线性读出的表示；ICL 层主要在此表示上继续加工。这与 v2 "逐特征 token 在层间逐步交互、中层才出现中间积"的结构不同，也可能解释了为什么在 v3.5-fast 上探针曲线更平、更早饱和。

---

## 4. 证据边界与注意事项

- **相关性 ≠ 因果**：线性探针 R² 高只说明 `a·b` 在某层激活中**线性可解码**，不能单独证明模型计算时真的使用这个量；还需消融、activation patching 或沿该方向 steering 等因果干预（本步骤未做）。
- **只测了单次拟合内部**：每个种子是一次上下文拟合 + 查询行内 train/test 切分；没有把不同拟合的激活池化起来训练同一个探针（Looking Glass 的系数实验表明"跨 fit 池化"与"单 fit 内部"结论可能不同）。跨 `n_estimators`（默认 4 个集成成员）也未测，本实验固定 `n_estimators=1`。
- **不是对 Looking Glass 数值的直接复现**：论文用 TabPFN v2，层数与 token 布局不同；本实验是结构适配后的新测量，数值不可与论文 Table/Figure 直接对齐。
- **探针形式**：只做了线性探针，未做"增加 MLP 隐藏层复杂度"对照；展平的 token 拼接使 `FD` 阶段探针维度 512、`CA1/CA2` 为 1536、ICL 为 1024，不同维度下岭回归容量略有差异，但同一种子内对所有阶段使用相同划分、正则选择和评估方式。
- **数据分布**：`a,b,c ~ N(0,1)` 对应 Looking Glass 的算术关系设定，与 steering 论文官方代码的 `c=|N(0,1)|` 不同；本实验只针对 `a·b` 探针，不涉及 steering 对照。

---

## 5. 运行

```bash
cd experiments/ab_plus_c
python probe_ab_activation.py
```

依赖：`tabpfn==10.3.0`、`torch`（CUDA）、`numpy`、`matplotlib`、`scikit-learn`（仅 `repro_formula.py` 需要）。模型权重通过环境变量 `TABPFN_MODEL_PATH` 指定（默认 `tabpfn-v3.5-fast-20260909.safetensors`）。脚本会重新生成 `probe_ab_results.json` 与 `fig_probe_ab_layers.png`。
