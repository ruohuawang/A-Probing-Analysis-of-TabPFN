# 扩展实验说明：实验 A–E 与基础推理控制

**语言 / Language:** [English](README_extended_en.md) · **简体中文（当前）** · [完整补充报告（中文）](reports/report_extended_zh.md) · [主仓库 README](README_zh.md)

本文件说明基于 `TabPFN-3.5-fast`（`tabpfn==10.3.0`，checkpoint `tabpfn-v3.5-fast-20260909.safetensors`）的补充实验包。主报告建立了六个合成组合算术任务上的逐阶段、逐 Token 线性探针基线、跨拟合分析与 Task Vector steering 结果；本补充包围绕五个后续问题开展实验 A–E，并加入两项基础推理控制。它沿用同一模型 checkpoint、独立标准正态特征、支持集与查询集划分以及统计口径。完整方法、表格、图片与边界讨论见 [report_extended_zh.md](reports/report_extended_zh.md)（英文版：[report_extended_en.md](reports/report_extended_en.md)）。

## 统一协议

除特别说明外，每个 seed 使用 512 条支持行与 2048 条查询行，探针在 1536 条训练行上拟合、在 512 条测试行上评估。阶段代号为 `E0`（群组嵌入）、`FD1–FD3`（特征分布嵌入各层）、`CA1–CA2`（列聚合 block）、`CA3`（列聚合输出 LayerNorm）、`L0`（首个 ICL block 输入）、`L1–L8`（ICL block 输出）与 `LN`（输出归一化）。推理设置为 `n_estimators=1`、`random_state=42`、`FINGERPRINT_FEATURE=True`（Fingerprint 消融除外）与 `FEATURE_SHIFT_METHOD="shuffle"`（固定列序对照除外）。

## 实验总览

| 实验包 | 研究问题 | 主要设计 | 主要结果 | 代码与结果 |
| --- | --- | --- | --- | --- |
| **A. 探针复杂度与表征几何** | `E0` 的 $ab$ 信息是不存在，还是存在但无法线性解码？ | 在 `ab_plus_c` 上比较线性、二次多项式核与两类 MLP 探针；Token 对象、原始输入基线、MLP 宽度与权重衰减扫描 | `E0` 线性 $R^2(ab)=-0.031$，二次核 $0.996$，两类 MLP 为 $0.980$ 与 $0.982$；`FD1` 线性 $0.601$，非线性增益从 $1.026$ 降至 $0.388$，`CA2` 后收敛 | `exp_a_probe_complexity.py`；`results/results_a_probe_complexity.json`；图 A1–A5 |
| **B. 低阶项分解** | `CA` 阶段的线性探针读取了 $y$ 的哪一部分？ | `cascade` 目标 $u=ab$、$v=u+c$、$cd$、$abd$、$y$，配原始多项式与嵌套岭回归基线；`hidden_quad` 线性/MLP 探针与按 $|ab|$ 分位误差 | `CA2` 线性 $R^2$：$u$ $0.953$、$v$ $0.976$、$cd$ $0.982$、$abd$ $0.120$、$y$ $0.535$；`L2` 的 $abd$ 为 $0.878$。$q^2$ 在 `FD1` 已达 $0.880$ | `exp_b_cascade_residual.py`；`results/results_b_cascade_residual.json`；图 B1–B4 |
| **C. 固定查询与标签上下文切换** | 仅切换支持集标签系数时，查询表示如何变化？ | 固定输入与查询集，切换 $y_s=\alpha_s ab+c$（$\alpha_s\in\{1,2,-1\}$）；采集 17 阶段，比较 CKA、探针迁移与均值差余弦 | `FD1` 至 `CA2` 激活变化约 $0.108$–$0.200$，CKA 高于 $0.97$，直接线性迁移大幅为负；`L2` 后同号上下文迁移恢复；输出差斜率约 $0.99$ | `exp_c_context_switch.py`；`results/results_c_context_switch.json`；图 C1–C3 |
| **D. 跨拟合表示对齐** | 独立拟合在多大程度上共享读出坐标与子空间？ | 六任务各 20 次拟合；within-fit、pooled-within、4 折 cross-fit、仿射校准；CKA、CCA-32、主角、权重余弦；`context_coeff` 95% 能量子空间检验 | 跨拟合 $R^2(y)$ 在 `L2` 为 $0.817$–$0.990$，`L7` 为 $0.939$–$0.997$；五个任务 CKA 高于 $0.96$，`context_coeff` 在 `L7` 降至 $0.558$；95% 能量定义下 `FD1`–`CA2` 子空间差异区间高于零 | `exp_d_crossfit_alignment.py`；`results/results_d_crossfit_alignment.json`；图 D1–D3 |
| **E. 排列、Fingerprint 与结构控制** | 早期读数对列顺序、冗余特征与内部 Token 分组有多敏感？ | 按实际 Token 分组对 120 种排列分类；选 24 种在 20 个 seed 与两种移位设置下扫描（960 次运行）；Fingerprint 2×2；重复支持行；行顺序与查询批控制 | `FD1` $R^2(ab)$ 在 $-0.043$ 至 $0.563$ 间变化，输出 $R^2(y)$ 为 $0.9976$–$0.9988$；`n_groups_ab=2` 高于 `n_groups_ab=1`；行顺序平均预测变化 $0.00098$；查询批最大变化 $0.0052$ | `exp_e_permutation.py`；`results/results_e_permutation.json`；图 E1–E4 |

## 主要发现

**实验 A。** 乘积信息在 `E0` 已经可被非线性探针解码：线性探针 $R^2(ab)=-0.031$，二次核达到 $0.996$，两类 MLP 探针达到 $0.980$ 与 $0.982$。`FD1` 将线性可读性提高到 $0.601$，并把非线性相对线性的增益从 $1.026$ 降至 $0.388$，`CA2` 时二次核增益降至 $0.018$。`FD1` 的线性提升在同时含 $a,b$ 与 Fingerprint 的 Token 上更高（`col{a,b,fp}` 为 $0.614$，`col{a,b,c}` 为 $0.138$）。原始输入基线与容量扫描表明，MLP 读数没有依赖过大容量。这些探针确定的是逐阶段线性可读性与表示重组，`FD1` 作为乘法计算模块的因果作用尚未检验。

**实验 B。** 在 `cascade` 中，`CA2` 对 $y$ 的线性读数 $0.535$ 与低阶项 $cd$（$0.982$）和 $v$（$0.976$）同步，三次交互 $abd$ 仅为 $0.120$；到 `L2`，$abd$ 升至 $0.878$，$y$ 升至 $0.945$。与显式二次特征的嵌套比较在 `CA2` 给出 $abd$ 增量 $0.132$，在 `L2` 给出 $0.889$；该嵌套增量属于解码增量，本身不能证明某阶段生成了新的高阶信息。`hidden_quad` 中 $q^2=(ab)^2$ 在 `FD1` 已有 $0.880$ 的线性 $R^2$，说明代数交互阶数与线性可读出现的深度并不直接对应。`L2` 的最高 $|ab|$ 分位中，MLP 探针对 $y$ 的误差高于线性探针（MAE $0.498$ 对 $0.374$），这一尾部差异可能涉及探针训练与目标缩放，尚不能说明高阶信息在本质上更难线性表示。

**实验 C。** 只切换支持集标签系数时，`E0` 不变，`FD1`–`CA2` 激活偏移约 $10\%$–$20\%$，成对 CKA 高于 $0.97$，直接跨上下文线性迁移大幅为负。同号上下文在 `L2` 之后逐步恢复迁移（D1→D2 的 $ab$ 迁移从 `L2` 的 $0.459$ 升至 `L7` 的 $0.938$），反号上下文保持约 $-3.0$ 的负迁移。源码审计确认 `tabpfn==10.3.0` 的两条标签注入路径：特征分布嵌入之前的 `col_y_encoder` 加 `col_y_layernorm`，以及 ICL 之前的 `icl_y_encoder` 加 `icl_y_layernorm`。训练行在两条路径都直接加上标签嵌入，查询行都不直接注入标签，但会在特征分布嵌入中读取由训练行构造的诱导隐藏状态。早期激活偏移与“标签条件化的跨行特征分布建模阶段”相符。本实验同时改变两条路径，无法拆分各自的因果贡献，也无法区分标签边际统计与样本级标签配对。

**实验 D。** 最终输出的跨拟合读出随深度提高，在 `L2` 为 $0.817$–$0.990$，在 `L7` 为 $0.939$–$0.997$。五个任务在所有阶段保持高于 $0.965$ 的 CKA，`context_coeff` 从 `FD1` 的 $0.9886$ 降至 `L7` 的 $0.5585$，但其 $y$ 的跨拟合读出在 `L7` 仍达 $0.939$。单拟合探针权重余弦在 `FD2` 后多在 $0.11$–$0.39$，深层共享读出与单拟合权重低余弦可以同时存在。在 95% 能量主子空间定义下，$\mathrm{sim}(S_{\alpha ab},S_y)>\mathrm{sim}(S_{ab},S_y)$ 在 `FD1`、`FD2` 与 `CA2` 的区间高于零（差值 $0.0368$、$0.0640$、$0.0569$）；99% 阈值下三个子空间几乎重合，`L2` 与 `L7` 区间包含零。这些结果尚不足以支持跨任务统一低秩算术计算子空间的说法。

**实验 E 与基础控制。** $C=6$ 时任意两列至少共享一个内部 Token，不存在 `n_groups_ab=0` 条件。$a,b$ 在两个 Token 中共现时 `FD1` 线性 $R^2(ab)$ 高于仅在一个 Token 中共现（固定 $0.501$ 对 $-0.011$，`shuffle` $0.525$ 对 $-0.002$），到 `L2` 与输出层差异消失，全部 960 次运行的输出 $R^2(y)$ 保持在 $0.9976$–$0.9988$。支持集行配对排列的平均预测变化为 $0.00098$，各阶段相对激活变化低于 $0.003$；查询批从 1 增至 2048 时最大预测变化为 $0.0052$，后段激活相对变化约 $0.004$。Fingerprint 与重复行结果受设计限制：在 512 行上追加 51 行精确副本，同时改变支持集规模、经验权重与样本重复，Fingerprint 开启时更大的行级表示变化（相对激活 $0.128$–$0.405$，关闭时为 $0.033$–$0.090$）不能单独归因于样本身份识别。后续可用 $C=8$（7 个变量加 Fingerprint）把 $a,b$ 放入互不相交的 Token 集合。

## 文件与图表

- 报告：[`reports/report_extended_zh.md`](reports/report_extended_zh.md)、[`reports/report_extended_en.md`](reports/report_extended_en.md)。
- 库与脚本：[`experiments/extended/extended_lib.py`](experiments/extended/extended_lib.py)、[`exp_a_probe_complexity.py`](experiments/extended/exp_a_probe_complexity.py)、[`exp_b_cascade_residual.py`](experiments/extended/exp_b_cascade_residual.py)、[`exp_c_context_switch.py`](experiments/extended/exp_c_context_switch.py)、[`exp_d_crossfit_alignment.py`](experiments/extended/exp_d_crossfit_alignment.py)、[`exp_e_permutation.py`](experiments/extended/exp_e_permutation.py)、[`make_figures_extended.py`](experiments/extended/make_figures_extended.py)。
- 结果：[`experiments/extended/results/`](experiments/extended/results/) 包含 `results_a_probe_complexity.json`、`results_b_cascade_residual.json`、`results_c_context_switch.json`、`results_d_crossfit_alignment.json`、`results_e_permutation.json`、`results_a_preds_ab.npz` 与 `metadata.json`。
- 图片：[`figures/`](figures/) 中共有 19 张扩展实验 PNG，文件名为 `fig_ext_a_*.png` 至 `fig_ext_e_*.png`；目录中 61 张图片均使用英文标注。
- 运行日志：`experiments/extended/logs_a.txt` 至 `logs_e.txt`，以及修正 `context_coeff` 子空间检验后的 `logs_d_context_rerun.txt`。

## 复现扩展实验

扩展包沿用主仓库环境。安装 [`requirements.txt`](requirements.txt)，并把 `TABPFN_MODEL_PATH` 指向 `tabpfn-v3.5-fast-20260909.safetensors` 权重文件。可在仓库根目录或 `experiments/extended/` 下运行：

```bash
cd experiments/extended
python exp_a_probe_complexity.py
python exp_b_cascade_residual.py
python exp_c_context_switch.py
python exp_d_crossfit_alignment.py
python exp_e_permutation.py
python make_figures_extended.py
```

各实验脚本支持 `EXT_N_SEEDS` 等环境变量以缩短检查运行；`exp_d_crossfit_alignment.py` 支持 `EXT_D_TASKS` 只重跑指定任务并合并到已有 JSON。完整运行在单张 RTX 4060 上分别耗时约 1429 秒、2272 秒、1423 秒、938 秒与 856 秒，`context_coeff` 单项重跑约 71 秒。记录的 JSON 文件包含逐 seed 或逐 fit 原始指标、均值、标准差、中位数、95% 置信区间与样本数。

## 适用范围与注意事项

结果适用于独立高斯合成特征、单一 checkpoint、20 个 seed 或 20 次支持集拟合以及指定划分上的线性读出统计。线性可解码性具有相关性，线性 $R^2$ 接近零不能排除非线性可解码，正值也不等于因果使用。Token 身份由模型实际内部列序与循环移位重建；$C=6$ 的排列扫描覆盖 24 个选定排列与种子 42 下的一种 `shuffle` 实现。重复行实验混合了样本重复与支持集扩大，`context_coeff` 的子空间结论限于 95% 能量定义。关于内部路径、注意力头与变量表示交换的因果干预需要单独的后续研究。
