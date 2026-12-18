# 实验文档：TabPFN-3.5-fast 中间积 `a·b` 探针改进实验（v2）

> 本文档是 [实验文档_从激活恢复ab.md](实验文档_从激活恢复ab.md)（5-seed 基线）的评审改进版。基线脚本与结果保留不动，便于对照。
>
> 目标仍是 DGP `a,b,c ~ iid N(0,1)`、`y = a·b + c` 上，用探针从 `TabPFN-3.5-fast`（`tabpfn==10.3.0`，`tabpfn-v3.5-fast-20260909.safetensors`，`n_estimators=1`，`random_state=42`）的中间激活中恢复中间积 `a·b`。主体（第 1–5 节）属于**相关性探针**，对应 *TabPFN Through The Looking Glass: An Interpretability Study of TabPFN and Its Internal Representations*（Gupta et al., arXiv:2601.08181；下文简称 TTLG，取自标题中的 “Through The Looking Glass”）；第 5.5 节补充了 *Where Computation Lives Inside TabPFN: Causal Localisation of Attention Head Function*（Gupta et al., arXiv:2606.12917；下文简称 WCL，取自标题中的 “Where Computation Lives”）Appendix G 风格的 mean-diff task vector / activation steering 因果干预初探。

## 0. 文件与运行方式

实验目录已整体移动到 `experiments/ab_plus_c`：

- 改进版主实验脚本：[probe_ab_v2.py](../experiments/ab_plus_c/probe_ab_v2.py)
- 主实验结果：[probe_ab_v2_results.json](../experiments/ab_plus_c/probe_ab_v2_results.json)
- 主实验图：
  - [fig_ab_v2_stages.png](../figures/fig_ab_v2_stages.png)（阶段级探针 + fingerprint 消融）
  - [fig_ab_v2_token.png](../figures/fig_ab_v2_token.png)（token-level 线性/非线性探针与 CA 子集拼接）
  - [fig_ab_v2_controls.png](../figures/fig_ab_v2_controls.png)（probe 复杂度、维度控制、fingerprint 消融、原始输入基线）
- 跨拟合脚本：[probe_ab_crossfit.py](../experiments/ab_plus_c/probe_ab_crossfit.py)
- 跨拟合结果与图：[probe_ab_crossfit_results.json](../experiments/ab_plus_c/probe_ab_crossfit_results.json)、[fig_ab_crossfit.png](../figures/fig_ab_crossfit.png)
- Task vector 脚本/结果/图：[probe_ab_taskvector.py](../experiments/ab_plus_c/probe_ab_taskvector.py)、[probe_ab_taskvector_results.json](../experiments/ab_plus_c/probe_ab_taskvector_results.json)、[fig_ab_taskvector.png](../figures/fig_ab_taskvector.png)（见第 5.5 节）
- 基线（保留）：[probe_ab_activation.py](../experiments/ab_plus_c/probe_ab_activation.py)、[probe_ab_results.json](../experiments/ab_plus_c/probe_ab_results.json)、[fig_probe_ab_layers.png](../figures/fig_probe_ab_layers.png)
- 前置公式复原：[实验文档_公式复原.md](实验文档_公式复原.md)

```powershell
cd experiments/ab_plus_c
python probe_ab_v2.py --seeds 20 --mlp-seeds 10
python probe_ab_crossfit.py
python probe_ab_taskvector.py
```

> 性能备注：本机默认 BLAS 线程下 `1536×1024` SVD 约 3.5–3.9 s；在导入 NumPy 前设置 `OPENBLAS_NUM_THREADS=4`（脚本已内置）后约 0.36 s，约 10 倍加速，不改变数值结果。

---

## 1. 相对基线的改进清单

| 评审建议 | 本轮落实情况 |
|---|---|
| 1. Token-level probing | 保留原阶段级（全 token 展平），新增 E0/FD1–FD3 逐 4 个列 token、CA1/CA2 逐 8 CLS + 逐 4 feature token、CA3 逐 8 CLS；CA1/CA2 另做 CLS 拼接 / feature 拼接；并加单 token 2-hidden MLP |
| 2. Probe 复杂度对照 | Ridge(LOOCV α)、OLS、弱正则 Ridge(α=1e-2)、1/2/3-hidden MLP（宽度 128）；MLP 在 10 个 seed 上跑，其余 20 个 seed |
| 3. 阶段输入维度控制 | 原始维度 vs PCA-256 / PCA-128 vs 高斯随机投影-256（3 个投影种子均值），统一接 Ridge |
| 4. DGP seeds 扩展 | 20 个 DGP seed（0–19）；报告 mean、std、95% CI、median、min–max、每 seed 原始值；相邻阶段配对 t 检验 |
| 5. 原始输入基线 | `[a,b,c]` 线性；`[a,b,c,a²,b²,c²,ac,bc]`（不含 `ab`）；全二次项含 `ab`（构造上的恒等校验） |
| 6. Fingerprint 消融 | `FINGERPRINT_FEATURE=True` (C=4) vs `False` (C=3)，同一批 DGP seed，比较各阶段 + token 线性探针 |
| 7. 表述修正 | 将“FD1 形成乘法”改为“FD1 阶段联合隐藏表示中 `ab` 的**线性可解码信号**显著增强”；见第 6 节 |
| 8. 跨拟合 Probe | 20 个独立 fit，4-fold grouped CV 对比 within-fit / pooled-within / cross-fit；见第 5 节 |
| 9. Phase 3 因果验证 | 未做，列为后续工作（activation patching、特征/头消融、steering） |

### 1.1 协议（与基线可比）

- 数据：`a,b,c ~ iid N(0,1)`，`z = a·b + c`；`N_CONTEXT=512`，`N_QUERY=2048`；DGP seed `0..19`，数据 RNG 为 `default_rng(1000+seed)`。
- 单次前向抓取查询行激活；探针把 2048 条查询行按 `default_rng(5000+seed)` 置换切 75/25（1536 train / 512 test）。
- 线性探针：probe-train 中心化 + 全局 RMS 缩放；`alpha ∈ logspace(-5, 4, 19)` 由闭式 LOOCV 在 probe-train 上选择；test 上算 R²/MSE。
- 对照目标：`ab_shuffled` 用 `default_rng(9000+seed)` 置换 `ab`。
- MLP 探针：1/2/3 隐藏层，宽度 128，GELU，AdamW(lr=3e-3, wd=1e-2)，probe-train 内部再切 15% 做早停验证；probe-test 从不参与训练或选参。
- 原始输入/Ols 与探针使用同一 75/25 查询行切分；原始基线只依赖 `a,b,c`，对 `ab` 做 OLS。
- 运行环境：`NVIDIA GeForce RTX 4060`、Python 3.13、NumPy 2.5.1；20 seed 总耗时约 9 分钟（前 10 个 seed 含 MLP 约 42 s/seed，后 10 个约 20 s/seed）。

### 1.2 阶段与 token 形状（fingerprint ON，C=4）

| 阶段 | 激活形状（每条查询行） | 含义 |
|---|---|---|
| E0 | `(4, 128)` | `x_embed` 输出 |
| FD1–FD3 | `(4, 128)` | `feature_distribution_embedder` 3 层输出 |
| CA1/CA2 | `(12, 128)` | `column_aggregator` blocks[0..1] 输出：8 CLS + 4 feature token |
| CA3 | `(8, 128)` | 最后 cross-attn + `out_ln`（仅 8 CLS） |
| L0 | `(1024,)` | `icl_blocks[0]` 输入；查询行与 CA3 展平完全相同（训练行才额外注入 y 嵌入） |
| L1–L8 | `(1024,)` | 8 个 ICL block 输出 |
| LN | `(1024,)` | `output_norm` 输出 |

---

## 2. 关键方法学发现（先于结果解读）

### 2.1 默认列 shuffle 改变了 feature token 语义

`InferenceConfig.FEATURE_SHIFT_METHOD` 默认是 `"shuffle"`，在 `random_state=42` 下内部列顺序被固定置换。通过 hook `x_embed` 输入与预处理张量、并与原始 `a,b,c` 对齐实测得到：

- fingerprint ON（C=4）：内部 `x_BRiC` 列顺序为 `[fp, c, a, b]`。feature token 按循环偏移分组后，**实际语义**为：

| token | 包含的列 | 缺哪一列 |
|---|---|---|
| col0 | `{a, c, fp}` | 缺 b |
| col1 | `{a, b, c}` | 缺 fp |
| col2 | `{a, b, fp}` | 缺 c |
| col3 | `{b, c, fp}` | 缺 a |

- fingerprint OFF（C=3）：内部列顺序为 `[c, a, b]`；偏移模 3 使每个 token 实际只覆盖两列并重复一列：col0 `{a,b}`、col1 `{b,c}`、col2 `{a,c}`。

因此后文 token 图的横轴标签按上述实测语义标注，而不是按原始 `[a,b,c,fp]` 顺序猜的。

### 2.2 Fingerprint 消融不是“只删一列噪声”

关闭 fingerprint 后 C 从 4 变 3，**循环分组覆盖结构也变了**（C=4 时每个 token 覆盖 3/4 列；C=3 时每个 token 只覆盖 2/3 列且有一列重复）。因此 fingerprint ON/OFF 的差异不能单独归因于“fingerprint 特征信息”，还把 token 分组方式作为混杂因素一起改变了；下面只做描述性对比，不作因果结论。

### 2.3 FD1 的 fingerprint OFF 均值受单个极端 seed 影响

fingerprint OFF 的 FD1、全 3 个 token 展平（384 维）在 seed 0 上 test R² = **−3.639**（MSE 5.257，LOOCV 选了最小 α=1e-5）。定位到 probe-test 中一个远离训练分布的点（`a≈4.15, b≈−2.45, c≈2.28, ab≈−10.18`），Ridge 在该点外推预测约 +38.8，单点 SSE≈2398，占整个 test SSE 的约 89%。同一阶段逐个 token 的探针 R² 都正常（col0≈0.31/0.46），说明问题来自高维全 token 在极小 α 下的外推，而非脚本错误。

因此 fingerprint OFF FD1 报告 mean 的同时给出 median 与范围：mean 0.228±0.921，**median 0.443**，min −3.639 ~ max 0.735。下游不把 FP OFF FD1 的均值当作稳定效应量。

### 2.4 高 MLP 探针 R² 不能解读为“模型在早期就算出了乘积”

E0 上线性探针 R²≈0，但 2-hidden MLP 探针在含 `{a,b}` 的 col1/col2 上已达到 **0.975–0.985**，全 512 维也约 0.98。这不是“E0 已算出 `a·b`”，而是：E0 的列 token 仍非线性编码原始 `a,b` 值，MLP 有足够容量自己从 `a,b` 算出乘积。MLP 只能说明**信息可用**，不能说明**任务计算已经发生**；线性探针的特殊性在于线性读出无法自己造出二次交互项，所以“线性可解码性”是更窄、更相关的指标。后文同时展示线性与 MLP 结果，避免把两者混为一谈。

---

## 3. 主结果（20 seeds）

### 3.1 阶段级线性探针（所有 token 展平，Ridge）

![阶段级线性探针](../figures/fig_ab_v2_stages.png)

| 阶段 | a·b mean±std | a·b 95% CI | a·b 中位数 | z mean±std | 打乱 a·b mean |
|---|---|---|---|---|---|
| E0 | -0.012±0.042 | [-0.032, 0.008] | -0.015 | 0.483±0.045 | -0.016 |
| FD1 | 0.596±0.061 | [0.567, 0.624] | 0.595 | 0.795±0.038 | -0.016 |
| FD2 | 0.839±0.070 | [0.806, 0.871] | 0.849 | 0.917±0.041 | -0.012 |
| FD3 | 0.842±0.071 | [0.809, 0.875] | 0.865 | 0.919±0.042 | -0.011 |
| CA1 | 0.929±0.052 | [0.905, 0.954] | 0.943 | 0.964±0.029 | -0.016 |
| CA2 | 0.971±0.013 | [0.965, 0.977] | 0.974 | 0.985±0.007 | -0.015 |
| CA3 | 0.966±0.011 | [0.960, 0.971] | 0.971 | 0.982±0.006 | -0.010 |
| L0 | 0.966±0.011 | [0.960, 0.971] | 0.971 | 0.982±0.006 | -0.010 |
| L1 | 0.989±0.009 | [0.985, 0.993] | 0.991 | 0.994±0.005 | -0.011 |
| L2 | 0.993±0.008 | [0.990, 0.997] | 0.996 | 0.997±0.004 | -0.012 |
| L3 | 0.993±0.006 | [0.990, 0.996] | 0.995 | 0.996±0.003 | -0.012 |
| L4 | 0.992±0.008 | [0.989, 0.996] | 0.995 | 0.996±0.004 | -0.012 |
| L5 | 0.992±0.008 | [0.989, 0.996] | 0.995 | 0.996±0.004 | -0.012 |
| L6 | 0.994±0.008 | [0.990, 0.997] | 0.996 | 0.997±0.004 | -0.012 |
| L7 | 0.995±0.006 | [0.993, 0.998] | 0.997 | 0.998±0.003 | -0.011 |
| L8 | 0.991±0.009 | [0.987, 0.995] | 0.994 | 0.996±0.004 | -0.013 |
| LN | 0.985±0.016 | [0.977, 0.993] | 0.991 | 0.994±0.007 | -0.012 |

预测冒烟：`predict R² = 0.99865 ± 0.00105`（与基线 5-seed 的 0.99913±0.00016 同量级，差异来自 seed 集更大，含个别较低 seed 如 seed11 的 0.9953）。每个 seed 的原始值、MSE、α 列表保存在 JSON 的 `runs` 与 `summary.stage_ridge`。

**相邻阶段配对差异（ab，20 对配对 t 检验）**

| 阶段对 | 均值差 | 95% CI | t | p | 正向比例 |
|---|---|---|---|---|---|
| E0→FD1 | +0.6079 | [+0.5755, +0.6402] | 39.31 | 1.15e-19 | 1.00 |
| FD1→FD2 | +0.2429 | [+0.2133, +0.2724] | 17.19 | 4.92e-13 | 1.00 |
| FD2→FD3 | +0.0032 | [-0.0057, +0.0121] | 0.75 | 0.461 | 0.55 |
| FD3→CA1 | +0.0874 | [+0.0682, +0.1065] | 9.54 | 1.11e-08 | 1.00 |
| CA1→CA2 | +0.0420 | [+0.0220, +0.0620] | 4.40 | 0.000307 | 1.00 |
| CA2→CA3 | -0.0058 | [-0.0093, -0.0022] | -3.40 | 0.00298 | 0.20 |
| CA3→L0 | 0.0000 | [0.0000, 0.0000] | – | – | – |
| L0→L1 | +0.0233 | [+0.0197, +0.0268] | 13.70 | 2.69e-11 | 1.00 |
| L1→L2 | +0.0044 | [+0.0032, +0.0056] | 7.61 | 3.51e-07 | 1.00 |
| L6→L7 | +0.0016 | [+0.0006, +0.0027] | 3.24 | 0.00432 | 0.85 |
| L7→L8 | -0.0044 | [-0.0061, -0.0026] | -5.29 | 4.15e-05 | 0.00 |
| L8→LN | -0.0059 | [-0.0092, -0.0026] | -3.75 | 0.00137 | 0.00 |

说明：CA3 与 L0 对查询行是同一表示的两种视图（展平），数值完全相同，因此该配对差恒为 0，t 检验无定义。其他相邻配对中，FD2→FD3 不显著（p=0.46），L2→L5 之间各步均不显著（详情见 JSON）；显著提升集中在 E0→FD1、FD1→FD2、FD3→CA1、CA1→CA2、L0→L1、L1→L2；L7→L8→LN 有小幅显著回落，但仍保持在 0.985 以上。

### 3.2 Token-level 线性探针与 MLP 探针

![Token-level 探针](../figures/fig_ab_v2_token.png)

**E0/FD 四个列 token（20 seeds，线性 Ridge；MLP 2-hidden 仅前 10 seeds）**

| 阶段 / 探针 | col0 {a,c,fp} | col1 {a,b,c} | col2 {a,b,fp} | col3 {b,c,fp} |
|---|---|---|---|---|
| E0 线性 | -0.017±0.029 | -0.004±0.007 | -0.006±0.014 | -0.007±0.009 |
| E0 MLP2h | -0.031±0.036 | 0.985±0.027 | 0.975±0.039 | -0.023±0.017 |
| FD1 线性 | -0.011±0.019 | 0.079±0.112 | 0.585±0.055 | -0.007±0.008 |
| FD1 MLP2h | -0.035±0.029 | 0.986±0.024 | 0.979±0.026 | -0.022±0.012 |
| FD2 线性 | -0.007±0.009 | 0.738±0.088 | 0.760±0.061 | -0.007±0.008 |
| FD2 MLP2h | -0.026±0.032 | 0.962±0.042 | 0.932±0.058 | -0.035±0.026 |
| FD3 线性 | -0.008±0.009 | 0.770±0.090 | 0.727±0.069 | -0.006±0.006 |
| FD3 MLP2h | -0.030±0.025 | 0.948±0.044 | 0.863±0.069 | -0.031±0.021 |

要点：

- 线性信号只出现在**同时含 a 与 b 的 token**（col1、col2），不含 b 或 a 的 col0/col3 始终在 0 附近；这既验证了 token 语义推断，也说明 FD 阶段并非每个列 token 都独立编码了 `ab`。
- FD1 的线性信号高度集中在 col2 `{a,b,fp}`（0.585），col1 `{a,b,c}` 仅 0.079；到 FD2/FD3 两个 token 都达到约 0.73–0.77。即 FD1→FD2 的整体提升伴随着信号从单 token 扩散到多 token，FD3 没有进一步显著提升（0.770 vs 0.738 / 0.727 vs 0.760）。
- MLP 探针在所有含 a、b 的 token 上从 E0 起就接近 1（注意第 2.4 节 caveat：MLP 可自行从原始 a、b 计算乘积，不能当作模型已计算的证据）。

**CA1/CA2 逐 token 与子集拼接（20 seeds，线性 Ridge）**

- CA1 单 token：CLS0–7 分别 0.504/0.458/0.477/0.591/0.428/0.546/0.526/0.403；col0–3 分别 0.827/0.808/0.706/0.529。
- CA2 单 token：CLS0–7 分别 0.709/0.839/0.820/0.763/0.745/0.703/0.713/0.828；col0–3 分别 0.795/0.820/0.677/0.560。
- CA3 单 token（仅 8 CLS）：CLS0–7 分别 0.797/0.734/0.790/0.820/0.800/0.773/0.793/0.777。

| 阶段 | 8 CLS 拼接 | Feature token 拼接 | 全部 token 拼接 |
|---|---|---|---|
| CA1 | 0.785±0.036 | 0.918±0.068 | 0.929±0.052 |
| CA2 | 0.965±0.023 | 0.922±0.047 | 0.971±0.013 |
| CA3 | 0.966±0.011 | –（CA3 仅 CLS） | –（同 CLS） |

CA1 阶段 feature token 拼接（0.918）明显强于 CLS 拼接（0.785），全部拼接（0.929）只略高于 feature 拼接；到 CA2，CLS 拼接（0.965）已追平 feature 拼接（0.922），全部拼接 0.971。`ab` 信号**分布在多个 token 中**，早期（CA1）主要在 feature token 侧，随后向 CLS token 汇聚；不能用单个“答案 token”概括。

---

## 4. 对照实验

![对照实验](../figures/fig_ab_v2_controls.png)

### 4.1 Probe 复杂度对照（目标`a·b`；表中所有方法均为同一批 10 个含 MLP 的 seed，mean±std）

| 阶段 | Ridge | OLS | 弱正则 Ridge (α=1e-2) | MLP-1h | MLP-2h | MLP-3h |
|---|---|---|---|---|---|---|
| E0 | -0.008±0.023 | -3.826±7.397 | -0.111±0.150 | 0.979±0.024 | 0.978±0.026 | 0.982±0.024 |
| FD1 | 0.577±0.070 | 0.506±0.138 | 0.582±0.064 | 0.974±0.029 | 0.985±0.022 | 0.989±0.020 |
| FD2 | 0.824±0.095 | 0.813±0.076 | 0.822±0.086 | 0.975±0.025 | 0.984±0.025 | 0.989±0.021 |
| FD3 | 0.826±0.096 | 0.815±0.097 | 0.826±0.097 | 0.978±0.023 | 0.987±0.021 | 0.990±0.017 |
| CA1 | 0.914±0.069 | -53.426±97.716 | 0.912±0.075 | 0.976±0.027 | 0.983±0.027 | 0.989±0.019 |
| CA2 | 0.971±0.015 | -210.703±646.151 | 0.962±0.024 | 0.975±0.026 | 0.987±0.017 | 0.990±0.020 |
| CA3 | 0.966±0.013 | 0.961±0.014 | 0.944±0.029 | 0.978±0.027 | 0.988±0.021 | 0.991±0.018 |
| L1 | 0.987±0.012 | 0.987±0.008 | 0.986±0.013 | 0.986±0.020 | 0.990±0.017 | 0.992±0.014 |
| L2 | 0.992±0.010 | 0.992±0.011 | 0.993±0.010 | 0.987±0.013 | 0.992±0.011 | 0.993±0.010 |
| L4 | 0.992±0.011 | 0.991±0.009 | 0.992±0.010 | 0.988±0.016 | 0.993±0.012 | 0.994±0.010 |
| L7 | 0.994±0.008 | 0.994±0.008 | 0.994±0.008 | 0.990±0.015 | 0.994±0.011 | 0.994±0.011 |
| LN | 0.982±0.023 | 0.979±0.019 | 0.980±0.019 | 0.985±0.021 | 0.990±0.014 | 0.990±0.015 |

- OLS 在 CA1/CA2 的输入维度为 `12×128 = 1536`，恰好等于 probe-train 行数 1536（p≈n），病态设计导致测试集极端外推（R² −53 / −211）；Ridge 与弱正则 Ridge 在全部阶段数值接近且稳定。
- MLP 与 Ridge 的差距主要出现在早期 E0–FD3；从 CA1 起所有探针都在 0.98–0.99。结合第 2.4 节，这主要说明**原始 a、b 信息在早期已完整存在且可被非线性读出利用**，而不能说明任务乘积在早期已被模型算出。

### 4.2 维度控制（目标`a·b`，20 seeds）

| 阶段 | 原始维度 | PCA-256 | PCA-128 | 随机投影-256 |
|---|---|---|---|---|
| FD1（512 维） | 0.596±0.061 | 0.419 | -0.000 | 0.369±0.034* |
| FD2（512 维） | 0.839±0.070 | 0.809 | 0.734 | 0.787±0.011* |
| FD3（512 维） | 0.842±0.071 | 0.785 | 0.709 | 0.765±0.014* |
| CA1（1536 维） | 0.929±0.052 | 0.858 | 0.708 | 0.821±0.013* |
| CA2（1536 维） | 0.971±0.013 | 0.884 | 0.726 | 0.834±0.014* |
| CA3（1024 维） | 0.966±0.011 | 0.901 | 0.788 | 0.871±0.010* |
| L1（1024 维） | 0.989±0.009 | 0.975 | 0.942 | 0.960±0.004* |
| L2（1024 维） | 0.993±0.008 | 0.987 | 0.977 | 0.981±0.002* |
| L4（1024 维） | 0.992±0.008 | 0.987 | 0.976 | 0.978±0.002* |
| L7（1024 维） | 0.995±0.006 | 0.993 | 0.989 | 0.988±0.001* |
| LN（1024 维） | 0.985±0.016 | 0.977 | 0.965 | 0.963±0.003* |

\* 随机投影列为 20 seeds 均值 ± 同一 seed 内 3 个投影种子的 R² 标准差均值；完整逐 seed/逐投影值见 JSON。

- FD1 的线性信号对降维非常敏感：PCA-128 降到约 0，PCA-256 保留 0.419、随机投影-256 保留 0.369，均远低于原维度 0.596。说明 FD1 的 `ab` 线性方向并不集中在 top-128 主成分里，而是分布在较多低方差方向上；不能把 FD1 较低（0.596）简单归因于“维度差”（CA1/CA2 维度更高但信号也更高）。
- 到 ICL 阶段（尤其 L2 以后），PCA-128 仍有 0.96–0.99，维度控制后高 R² 依然成立，说明后期的线性可解码性不依赖某个偶然的高维方向。

### 4.3 Fingerprint 特征消融（同 20 DGP seeds，目标`a·b`）

| 阶段 | FP OFF mean±std | FP OFF 中位数 | FP OFF 范围 | FP ON mean±std |
|---|---|---|---|---|
| E0 | 0.001±0.047 | -0.011 | -0.090~0.119 | -0.012±0.042 |
| FD1 | 0.228±0.921 | 0.443 | -3.639~0.735 | 0.596±0.061 |
| FD2 | 0.912±0.077 | 0.923 | 0.601~0.963 | 0.839±0.070 |
| FD3 | 0.921±0.046 | 0.938 | 0.788~0.971 | 0.842±0.071 |
| CA1 | 0.952±0.060 | 0.969 | 0.709~0.988 | 0.929±0.052 |
| CA2 | 0.982±0.017 | 0.987 | 0.918~0.993 | 0.971±0.013 |
| CA3 | 0.980±0.027 | 0.989 | 0.870~0.994 | 0.966±0.011 |
| L1 | 0.994±0.009 | 0.996 | 0.960~0.999 | 0.989±0.009 |
| L2 | 0.996±0.007 | 0.998 | 0.968~0.999 | 0.993±0.008 |
| L7 | 0.996±0.006 | 0.998 | 0.974~0.999 | 0.995±0.006 |
| LN | 0.987±0.018 | 0.992 | 0.911~0.997 | 0.985±0.016 |

（完整 17 阶段在 JSON；图中 FD1 的 FP OFF 均值 0.23、CI 巨大，原因见 2.3。）

- 关闭 fingerprint 后 FD2 反而更高（0.912 vs 0.839；FD1 中位数 0.443 vs 0.596），CA2 以后 FP OFF 也略高约 0.01。预测精度几乎不变：`predict R²` FP ON 0.99865±0.00105 vs FP OFF 0.99876±0.00079；MSE 0.00265±0.00205 vs 0.00244±0.00154。
- 结论：fingerprint 特征对这个 DGP 的任务预测不是必需；它是否存在会改变 FD 早期可解码性的时间分布，但由于 C 从 4 变 3 同时改变了 token 分组覆盖（2.2），**不能**据此断言“fingerprint 帮助/阻碍了乘法计算”。FP OFF 的 3 个 feature token 线性结果（20 seeds mean，median 见 JSON）：FD1 仅 col0 `{a,b}` 有信号（col0 0.434，median 0.487；col1 −0.007、col2 −0.012）；FD2 col0 0.919、col1 −0.007、col2 −0.010；FD3 col0 0.936。即 FP OFF 时仅含 `{a,b}` 的单个 token 就承担了几乎全部信号，且整体可解码性不低于 FP ON。

### 4.4 原始输入基线（目标`a·b`，20 seeds，OLS）

| 特征集 | test R² mean±std | 95% CI | 中位数 |
|---|---|---|---|
| `[a,b,c]` 线性 | -0.0060±0.0086 | [-0.0100, -0.0020] | -0.0067 |
| `[a,b,c,a²,b²,c²,ac,bc]`（不含 `ab`） | -0.0190±0.0202 | [-0.0285, -0.0095] | -0.0230 |
| 全二次项（含 `ab`，平凡） | 1.0000±0.0000 | [1.0000, 1.0000] | 1.0000 |

有限测试集上不含 `ab` 的模型 R² 略小于 0（总体不可超过 0），与理论一致：`ab` 不能由原始输入的一阶项或**不含 ab 的**二次项线性组合得到；含 `ab` 项则 R²=1 是构造上的恒等式，只作为构造上的恒等校验。这给“线性探针 R² 高”提供了必要对照：原始输入本身不存在线性可解码的 `ab`。

---

## 5. 跨拟合（cross-fit）探针

见 [probe_ab_crossfit.py](../experiments/ab_plus_c/probe_ab_crossfit.py) 与 [probe_ab_crossfit_results.json](../experiments/ab_plus_c/probe_ab_crossfit_results.json)、[fig_ab_crossfit.png](../figures/fig_ab_crossfit.png)。

设计：20 个独立 fit（DGP seeds 100–119，模型权重与 `random_state=42` 不变），`N_CONTEXT=512`、`N_QUERY=2048`（与主实验一致），每个 fit 查询行 75/25 切 1536/512；选 10 个关键阶段 `FD1, FD2, FD3, CA1, CA2, CA3, L2, L4, L7, LN`。4-fold grouped CV 按 fit 分组（`group_seed=4242`），每折：

- **within-fit**：每个 fit 单独用自身 1536 行训练、自身 512 行测试（20 个 R²）；
- **pooled-within**（控制样本量但同分布）：用 15 个训练 fits 的 1536 行池化（23040 行）训练 Ridge，测试同一批 15 个 fits 的 512 行（7680 行）；
- **cross-fit**：用同一池化探针测试剩余 5 个未见 fits 的 512 行（2560 行）；
- 三者使用完全相同的 Ridge 协议与 alpha 选择；报告 mean、std、95% CI 中位数与按折配对差（cross-fit − pooled-within）。另为每个 held-out fit 计算测试集内预测与真实 `ab` 的 **per-fit corr²**（去掉 fit 级偏移/尺度后的方向一致性）与 **|bias|**（fit 级平均偏差）。

20 个 fit 的模型预测冒烟：`predict R² = 0.99877 ± 0.00044`（min 0.99783，max 0.99941）。

**跨拟合结果（目标`a·b`，mean；4-fold grouped CV，表中 R² 均为 raw test R²）**

| 阶段 | within-fit R² (20 fits) | pooled-within R² (4 折) | cross-fit R² (4 折) | cross-fit per-fit corr² | pooled-within corr² | cross-fit 平均 \|bias\| |
|---|---|---|---|---|---|---|
| FD1 | 0.581±0.076 | 0.492±0.009 | -2.283±0.826 | 0.399±0.020 | 0.495 | 1.37 |
| FD2 | 0.852±0.044 | 0.708±0.006 | -0.145±0.435 | 0.603±0.022 | 0.720 | 0.60 |
| FD3 | 0.856±0.036 | 0.700±0.004 | -56.026±33.039 | 0.556±0.048 | 0.712 | 6.34 |
| CA1 | 0.946±0.020 | 0.869±0.004 | -39.656±27.906 | 0.599±0.024 | 0.876 | 5.36 |
| CA2 | 0.971±0.014 | 0.959±0.001 | -1.293±1.111 | 0.701±0.013 | 0.962 | 1.13 |
| CA3 | 0.961±0.022 | 0.921±0.004 | 0.467±0.203 | 0.777±0.024 | 0.927 | 0.45 |
| L2 | 0.993±0.007 | 0.988±0.002 | 0.957±0.004 | 0.974±0.005 | 0.989 | 0.10 |
| L4 | 0.992±0.008 | 0.988±0.001 | 0.970±0.007 | 0.982±0.003 | 0.989 | 0.08 |
| L7 | 0.994±0.007 | 0.991±0.001 | 0.978±0.007 | 0.987±0.002 | 0.992 | 0.06 |
| LN | 0.983±0.012 | 0.979±0.002 | 0.966±0.009 | 0.974±0.005 | 0.981 | 0.06 |

（± 在 R²/corr² 列为 std，在 |bias| 列仅给出均值；逐折值、逐 held-out fit 的 corr/bias、`z` 目标结果与完整 JSON 均在 [probe_ab_crossfit_results.json](../experiments/ab_plus_c/probe_ab_crossfit_results.json)。`z` 的形态一致：early raw cross-fit R² 同样极端负，L2–LN raw R² 0.973–0.987、per-fit corr² 0.987–0.995。）

**解读**：

1. **within-fit 复现主结果**：`N_QUERY=2048` 时 20 个新 fits 的 within-fit 曲线与主实验（0–19 seeds）基本重合（FD1 0.581 vs 0.596、FD2 0.852 vs 0.839、CA2 0.971、L7 0.994、LN 0.983），说明协议稳定。
2. **同分布内合并多个 fits（pooled-within）**：测试集仍是训练 fits 的新查询行、但探针必须同时服务 15 个 fits。早期阶段 R² 明显低于 within-fit（FD1 0.492 vs 0.581；FD2 0.708 vs 0.852；FD3 0.700 vs 0.856；CA1 0.869 vs 0.946），到 CA2 以后基本追平（0.959 vs 0.971；L2 0.988 vs 0.993；LN 0.979 vs 0.983）。这说明**早期阶段每个 fit 的 `ab` 线性方向存在 fit 间差异，单个全局线性探针需要折中；后期 ICL 表示收敛到更 fit 共享的方向**。
3. **全新 fits（cross-fit）原始 R² 崩溃**：FD1–CA2 的 raw R² 为大幅负值（FD3 −56.0、CA1 −39.7），并不代表“完全没有信号”，而是**fit 级偏移/尺度**没有被全局探针校准：每个 held-out fit 内的平均偏差 |bias| 高达 1.37（FD1）、6.34（FD3）、5.36（CA1），预测整体平移/翻转几十个单位，SSE 爆炸；而 per-fit corr² 仍有 0.40–0.78，说明各 fit 内部排序信息部分保留。pooled-within 的 |bias| 始终 ≤0.03，因此这种偏差确实是**跨 fit 的全新拟合**才出现的。
4. **L2 起跨拟合迁移恢复**：L2/L4/L7/LN 的 cross-fit raw R² 回到 0.957/0.970/0.978/0.966，per-fit corr² 0.974–0.987，|bias| 降至 0.06–0.10，已接近 pooled-within（0.988–0.991）。即到 ICL 中后期，`ab` 的线性表示不仅同 fit 内可解码，而且**对不同支持集/查询集的 fit 近似不变**；FD1–CA2 的线性可解码性则带有较强的 fit 依赖性（需要每个 fit 自己校准截距/尺度，甚至方向也随 fit 变动）。
5. **注意**：这里只有 4 个折，4 折均值的 CI 较宽；该实验检验的是“固定探针能否跨 fit 迁移”（不变性/稳健性），仍不是因果定位。

---

## 5.5 Task vector / activation steering（WCL Appendix G 适配）

见 [probe_ab_taskvector.py](../experiments/ab_plus_c/probe_ab_taskvector.py)、[probe_ab_taskvector_results.json](../experiments/ab_plus_c/probe_ab_taskvector_results.json)、[fig_ab_taskvector.png](../figures/fig_ab_taskvector.png)。

**参考思路（论文做法）**：WCL（*Where Computation Lives Inside TabPFN*，Gupta et al., arXiv:2606.12917）在 Appendix G（及官方 `activation_steering / steering_v3` 脚本）用对比（mean-diff）构造 task vector：对同一条输入构造“乘法 batch” `X_mult=(a,b,c)` 与“加法对照 batch” `X_add=(a,0,c)`（`b=0` 时目标为 `y=c`），在指定 hook 位置计算激活差

`δ = mean_i h(X_mult_i) − mean_i h(X_add_i)`，

再把 `δ` 按 `X' = X + αδ` 注入 additive batch 的查询行，观察输出是否被拉回乘法目标 `y=a·b+c`。为避免泄漏，模型在 2000 条独立数据（80%=1600 条）上拟合；steering 数据 1024 条切 train 512 / val 256 / test 256，`δ` 只在 train 上估计，`α∈{0,0.1,0.2,0.5,1,1.5,2,3,5,10}` 在 val 上选，test 报告。指标：

- `recovery = mean[(steered_y − baseline_y)/(target_y − baseline_y)]`（逐样本，阈值 `|gap|>1e-6`；`baseline_y=c`）；
- `MSE improvement = (MSE_baseline − MSE_steered)/MSE_baseline × 100%`，其中 `MSE_baseline = mean[(c − target_y)²]`；
- 对照：同范数随机向量 random、逐元素打乱 `δ` 的 shuffled、反号 `−δ`。

论文在 TabPFN-2.5 上的结论是：mean-diff 方向几何上稳定可复现（train/val 余弦 0.71、范数 0.84、单样本差分平均范数塌缩约 300×），但注入后 MSE 改善 `+0.0%`、recovery `−0.8%`，与随机/打乱对照同样平坦，即“consistent but impotent”。

**在 TabPFN-3.5-fast 上的适配**：

- 模型：`TabPFNRegressor(model_path=..., n_estimators=1, random_state=42, device="cuda")`，Fingerprint ON；每次运行用独立 DGP seed 拟合 2000 条取 80%=1600 条作 context（官方划分 `random_state=42`），steering 数据用独立 seed 1024 条切 512/256/256；
- 共 3 次运行，分别使用随机种子对 `(model_seed, steering_seed) = (42,43), (43,44), (44,45)`；
- hook 位置：主位置 `L0` 为进入 `icl_blocks[0]` 的 1024 维逐查询行展平表示（8 个 CLS token ×128 展平；等价于旧图 `L0 pre-icl0`），另扫 `L2`（`icl_blocks[1]` 输出）、`L5`（`icl_blocks[4]` 输出）、`LN`（`output_norm` 输出）；只对每条查询行加 `αδ`，context 行保持不变；`δ` 形状 `(1024,)`（与论文 2.5 的 `(4,192)` 特征-标签块表示不同）；
- 基础校验：full 查询预测 R² `0.99963 ± 0.00012`；additive batch 预测与 `c` 的 MSE `0.00017 ± 0.00009`（说明 `α=0` 时模型对 `b=0` 的零样本预测几乎就是 `c`）；`α=0` 走无 hook 路径；
- 复杂度：每次运行约 7–8 s，3 次共 22.9 s（单 GPU RTX 4060）。

**几何量（3 次运行，mean ± std；`collapse = median_i||h_mult(X_i)−h_add(X_i)|| / ||δ||`）**

| 位置 | train–val 余弦 | ‖δ‖ | per-sample 差分范数中位数 | collapse (median/‖δ‖) |
|---|---|---|---|---|
| L0 | 0.993 ± 0.005 | 14.88 ± 1.86 | 32.6 | 2.20 ± 0.29 |
| L2 | 0.989 ± 0.007 | 16.95 ± 2.01 | 35.3 | 2.10 ± 0.21 |
| L5 | 0.976 ± 0.012 | 19.10 ± 1.83 | 49.0 | 2.58 ± 0.15 |
| LN | 0.870 ± 0.035 | 0.74 ± 0.05 | 4.8 | 6.47 ± 0.36 |

**Steering 结果（mean-diff δ；test 指标均在 val 选出的 α 下）**

| 位置 | val 选出的 α（3 次运行） | val best recovery | test recovery | test MSE improvement (%) |
|---|---|---|---|---|
| L0 | [0.2, 0.0, 0.0] | −0.256 ± 0.103 | −0.119 ± 0.086 | +0.116 ± 0.178（95% CI ±0.443） |
| L2 | [0.2, 0.0, 0.0] | −0.251 ± 0.101 | −0.106 ± 0.063 | +0.124 ± 0.176 |
| L5 | [1.0, 0.0, 0.0] | −0.359 ± 0.234 | −0.138 ± 0.118 | +0.161 ± 0.181 |
| LN | [0.5, 0.0, 0.0] | −0.234 ± 0.098 | −0.083 ± 0.028 | +0.126 ± 0.176 |

L0 对照（同样在 val 选 α，test）：random 选中 α `[0.2,1.5,5.0]`，recovery `−0.469`、MSE `+0.690 ± 0.563%`；shuffled 选中 `[1.0,2.0,1.0]`，recovery `−0.220`、MSE `+0.184 ± 0.739%`；`−δ` 选中 `[0.0,0.0,2.0]`，recovery `−0.449`、MSE `−1.168 ± 2.270%`。LN 对照同样不稳定（random MSE `−1.773 ± 3.246%`、shuffled `+0.074 ± 0.121%`、`−δ` `−0.126 ± 0.556%`）。

**解读**：

1. **几何上与论文一致**：mean-diff 方向在 3.5-fast 上高度稳定，train/val 余弦在 L0–L5 达 0.976–0.993，LN 降到 0.870；`δ` 的方向可复现，不是数据噪声。
2. **但注入没有带来稳健改善**：L0–L5/LN 的 test MSE 改善都只有约 +0.12%～+0.16%，标准差/95% CI 均覆盖 0，且 3 次运行中有 2 次的 val 直接选了 `α=0`（说明在 val 上任何非零 steering 都未优于不干预）；test recovery 为负（约 −0.08 到 −0.14），与论文“consistent but impotent”的定性结论一致。L0–L5 那 0.12% 的正均值主要来自第 1 次运行（种子对 (42,43)）在 `α=0.2` 的 +0.078% 与第 2 次运行（种子对 (43,44)）在 `α=0` 的 +0.31%（additive 预测与 `c` 的微小偏差所致），不能解读为 steering 有效。
3. **大 α 会发散**：L0 第 1 次运行（种子对 (42,43)）的 test α 曲线在 α≥1 后快速恶化（α=3 时 MSE −21%，α=5 −416%，α=10 −5620%），recovery 的逐样本比值也出现重尾/符号翻转，因此图 (a)(b) 使用 symlog 纵轴，val 选择也避免了这些 α；这也说明 steering 对步长极敏感，存在大扰动导致输出失稳的风险。
4. **与论文的数值差异**：论文报告 2.5 上 per-sample 差分平均后范数约 300× 塌缩，本实验按 `median_i||Δ_i||/||δ||` 定义只观察到 2.1–6.5×，两者的模型版本、hook 位置、表示粒度与塌缩定义不同，不宜直接比较；可确认的是“方向一致性高、注入效果近零”这一结论。
5. **范围限制**：只测了 mean-diff 一个方向估计器（没有测 PCA/linear-probe 方向、多层 residual 叠加或 attention 头级 hook），单个任务 `y=a·b+c`，共 3 次运行；因此不能据此断言“所有 steering 方向都无效”，只能说明在这个 3.5-fast 单权重组、L0/L2/L5/LN 的 mean-diff 注入下未观察到可靠恢复。其他公式文件夹中的 task-vector 实验按同一脚本与协议复刻，结果见各文件夹文档。

---

## 6. 结论与表述修正

1. **线性可解码性的时间线（20 seeds）**：E0 完全线性不可解码（R² −0.012±0.042，95% CI [−0.032, 0.008]）；FD1 已出现强线性信号（0.596±0.061，20/20 seed 均高于 E0，配对差 +0.608，p=1.15e-19）；FD2 进一步升至 0.839±0.070（配对 +0.243，p=4.92e-13）；FD3 与 FD2 无显著差异（+0.003，p=0.46）；CA1 0.929、CA2 0.971；进入 ICL 后 L1–L7 达 0.989–0.995，L8/LN 略回落但仍 0.985–0.991。打乱 `ab` 的对照全阶段在 −0.016 左右，排除简单噪声/过拟合解释。
2. **收紧表述**：不应再说“FD1 算出乘积”或“乘法在 FD1 形成”。更准确的说法是：
   - 在 E0 阶段，`a,b` 的原始信息已经存在（MLP 可从含 `{a,b}` 的 token 中以 ~0.98 R² 读出 `a·b`，但该非线性读出可自行完成乘法，不构成模型已计算的证据）；
   - 到 FD1，隐藏表示中出现了**线性可解码的 `a·b` 信号**（联合展平 R² 0.596），且该信号集中在 token col2 `{a,b,fp}`（0.585），col1 `{a,b,c}` 仅 0.079；
   - FD2/FD3 信号扩散到两个含 `{a,b}` 的 token（均约 0.73–0.77），整体 R² 0.839/0.842；
   - 因而线性探针观察到的是**表示逐渐重排/对齐到 `a·b` 的线性方向**，而不是直接定位“乘法运算发生在哪一层”。要回答因果定位，需要 Phase 3 的 activation patching / 消融 / steering。
3. **Token 分布性**：CA 阶段单 token 线性 R² 都不低但都不足以解释全部（CA1/CA2 CLS 与 feature token 均在 0.4–0.84），拼接后更高；`ab` 信息是**多 token 分布表示**，而不是某一个 CLS token 单独承载。
4. **读出复杂度**：Ridge 与弱正则 Ridge 稳定且几乎无差；OLS 在 p≈n 的高维阶段（CA1/CA2）发散，说明必须用正则化；MLP 在早期的高分提示“信息存在 ≠ 已计算”，不能替代线性探针的窄解读。
5. **维度控制**：FD1 的 `ab` 线性方向不在 top-128 主成分内（PCA-128 R²≈0，PCA-256 0.419，RP-256 0.369）；后期 ICL 表示在 PCA-128 下仍有 0.96–0.99，说明高 R² 不依赖高维偶然方向。
6. **Fingerprint 消融**：FP ON/OFF 预测 R² 几乎相同（0.9987 vs 0.9988），FP OFF 在 FD2 及之后可解码性甚至略高（FD2 0.912 vs 0.839）；但 C 从 4 变 3 同时改变 token 分组覆盖，只能描述性报告，不能归因于 fingerprint 的语义信息。FD1 FP OFF 的均值被 1 个极端外推 seed（−3.639）拖低，必须同时看 median 0.443。
7. **显著性/不确定性**：20 seeds 下早期各阶段提升均为 20/20 正向且配对检验 p<1e-7；后期 L2 以后差异在 0.001 量级，部分小幅显著回落（L7→L8、L8→LN），实际意义有限。所有 mean/std/CI/median/每 seed 原始值见 JSON。
8. **跨拟合稳健性（第 5 节）**：FD1–CA2 的线性 `ab` 方向具有明显 fit 依赖：单个全局探针在 pooled-within 下已低于 within-fit，在全新 fits 上 raw R² 因 fit 级偏移而大幅为负（per-fit corr² 0.40–0.78 表明方向信息部分保留）；L2 之后 cross-fit 迁移近乎无损（raw R² 0.96–0.98，corr² 0.97–0.99，|bias| ≤0.10）。即“早期线性可解码”更像 per-fit 重对齐，**越往 ICL 中后期，`a·b` 的线性表示越 fit 共享/稳定**。
9. **Task vector / steering（第 5.5 节）**：按 WCL Appendix G 在 3.5-fast 上构造 mean-diff 方向 `δ = E[h(X_mult)] − E[h(X_add)]` 并在查询行注入。方向几何高度可复现（L0–L5 train/val 余弦 0.976–0.993，LN 0.870），但注入没有可靠恢复：val 在 3 次运行中的 2 次选中 `α=0`，test MSE 改善仅 +0.12%～+0.16%（95% CI 均跨 0），test recovery 为负（−0.08～−0.14），与随机/打乱/`−δ` 对照同样平坦，且 `α≥3` 会使输出发散。这与 WCL 在 TabPFN-2.5 上“consistent but impotent”的定性结论一致；但这只是单一方向估计器（mean-diff）与单任务的初探，不能推广为“所有因果方向都无效”。

---

## 7. 局限与后续（Phase 3）

- **相关性而非因果**：线性/MLP 探针只说明某阶段激活中存在可解码信息，不证明模型前向实际“使用了”该方向。第 5.5 节已按评审建议做了一项**方向级干预**（WCL 的 mean-diff task vector / steering），结果为方向可复现但注入无效；仍未做：
  1. **Activation patching**：clean 与 corrupted（如改变 `ab` 或把 `b` 置零/打乱）两遍前向，在目标阶段/ token / 特征块把 clean 激活回填，测预测恢复率；
  2. **方向级干预**：用探针权重方向做 steering（沿 `ab` 线性方向加减），看输出是否受控；
  3. **消融**：对 CA 的 CLS/feature token 或 ICL 特定头/特征块做消融，区分必要性与可恢复性（注意既有记忆中的教训：消融峰与 patching 峰可能分离，注意力熵不等于因果必要性，特征块 patching 定位不了全局聚合计算）。
- **模型范围**：只测了 `TabPFN-3.5-fast` 单组权重、`n_estimators=1`、固定 `random_state=42`（内部列 shuffle 固定）；未测标准 24 层版、多 estimator 集成或其他种子。
- **DGP 范围**：只测 `a,b,c iid N(0,1)`、`y=a·b+c`；未测相关特征、非高斯/重尾、离散特征、其他公式族。
- **Fingerprint 消融混杂**：C=4→3 同时改变 token 分组覆盖；要单独研究 fingerprint 信息，需要固定 C 或在相同分组下替换/置零 fingerprint 列（后续可做）。
- **FD1 FP OFF 极端外推**：已如实报告并保留原始值；若需更稳的均值估计，可考虑 α 选择加入 1-SE 规则或对极端测试行做 winsorize/报告 trimmed mean，但本轮不改主协议以免破坏与基线的可比性（已有 median/IQR 与 min/max 供判断）。
- **Task vector 范围（第 5.5 节）**：只测了 mean-diff 一个方向估计器与 `y=a·b+c` 单任务；recovery 的逐样本比值在 `|gap|` 很小时呈重尾，需同时看 MSE improvement；只测 L0/L2/L5/LN 四个 hook 点与单层单方向注入，未测 PCA/linear-probe 方向、多头/多层叠加、attention 头级 hook 或 KV cache 干预；3 次运行的 95% CI 不足以排除 ±0.4% 量级的微小效应，但可排除论文语境下的大幅恢复。

---

## 8. 附：关键文件清单

- 脚本：`probe_ab_v2.py`、`probe_ab_crossfit.py`、`probe_ab_taskvector.py`、基线 `probe_ab_activation.py`、前置 `repro_formula.py`
- 数据/结果：`probe_ab_v2_results.json`、`probe_ab_crossfit_results.json`、`probe_ab_taskvector_results.json`、基线 `probe_ab_results.json`、`formula_check.json`
- 图：`fig_ab_v2_stages.png`、`fig_ab_v2_token.png`、`fig_ab_v2_controls.png`、`fig_ab_crossfit.png`、`fig_ab_taskvector.png`、基线 `fig_probe_ab_layers.png`
- 日志：`taskvector_run.log`
- 文档：本文档、基线 `实验文档_从激活恢复ab.md`、前置 `实验文档_公式复原.md`
