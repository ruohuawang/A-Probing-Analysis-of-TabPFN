# A Probing Analysis of TabPFN

**TabPFN 内部表示探针研究：TTLG 流程复现、扩展实验 A–E 与基础推理控制。**

**语言 / Language:** [English](README.md) · **简体中文（当前）**

本仓库是对 Gupta 等（*TabPFN Through The Looking Glass: An Interpretability Study of TabPFN and Its Internal Representations*, arXiv:2601.08181；下文简称 **TTLG**，取自标题中的 “Through The Looking Glass”）机制探针流程的**复现与扩展**，实验在 **TabPFN-3.5-fast**（`tabpfn==10.3.0`）上完成：一方面复现基线的线性探针与跨拟合分析，另一方面在三个方向上做扩展——新增五个机制变体、把跨拟合分析拆成同拟合/组内合并/跨拟合三层来考察、以及专门排查 Task Vector steering 中的条件均值混杂（解析条件均值基线下的净 MSE 增益、去均值残差相关、可见特征正交化方向 $\delta_\perp$、以及中心化和零偏置镜像公式对照）。仓库包含基线任务 $y=ab+c$ 及五个机制变体：

其中逐阶段/逐 Token 探针、跨拟合流程，以及“中间乘积 $ab$ 在哪个阶段变得线性可读”这类结论，来自 **TTLG**（arXiv:2601.08181，使用 TabPFN v2）。均值差 Task Vector / 激活 steering 实验则来自其后续扩展 **Where Computation Lives Inside TabPFN: Causal Localisation of Attention Head Function**（Gupta et al., arXiv:2606.12917；下文简称 **WCL**，取自标题中的 “Where Computation Lives”；使用 TabPFN-2.5）的 Appendix G；这篇工作可以看作对 TTLG 的扩展，与 TTLG 共享作者 Dhruv Kumar。该文 Appendix G 在单一任务上已经报告了 steering 的否定结果（test MSE 改善 +0.0%，recovery −0.8%）。我们把该协议移植到 TabPFN-3.5-fast，并扩展到全部 6 个任务。

| 目录 | 公式 | 研究重点 |
|---|---|---|
| `experiments/ab_plus_c` | $y = ab + c$ | 基线逐阶段/逐 token 探针、复杂度对照、跨拟合、task vector |
| `experiments/hidden_abs` | $y = (ab) - \mathrm{sign}(a)\lvert ab\rvert + c$ | 隐藏/抵消型中间量（$f=a\lvert b\rvert$） |
| `experiments/hidden_quad` | $y = (ab)(ab+1) + c$ | 隐藏非线性中间量（$f=m(m+1)$，四次目标） |
| `experiments/context_coeff` | $y = \alpha_{\text{ctx}}(ab) + \beta_{\text{ctx}}c$ | 支持集相关系数；共享子空间 vs 输出子空间 |
| `experiments/cascade` | $u=ab,\ v=u+c,\ y=vd$ | 多步级联 |
| `experiments/noise` | $y = ab + c + 0\cdot n_1 + 0\cdot n_2$ | 零权重噪声特征 + 输入列重排对照 |

## 模型架构示意

![TabPFN-3.5-fast 模型架构与前向挂钩阶段](figures/fig_model_architecture.png)

依据 `tabpfn/architectures/tabpfn_v3_5.py`（tabpfn 10.3.0）、Fast checkpoint 配置以及 TabPFN-3.5 技术报告（Prior Labs Team, 2026）第 3.1–3.2 节绘制的 TabPFN-3.5-Fast 架构示意。图中按前向传播分为六个面板：输入与特征分组、群组嵌入（`E0`）、特征分布嵌入（`FD1–FD3`）、列聚合（`CA1–CA3`）、ICL Transformer（`L0–L8`、`LN`）和预测头；底部列出报告使用的 17 个挂钩阶段。更详细的早期版本仍保留在仓库中：[`figures/fig_tabpfn_v3_5_architecture.png`](figures/fig_tabpfn_v3_5_architecture.png)。

## 报告与文档

- **中英文综合报告**：[中文](reports/report_zh.md) · [English](reports/report_en.md)
- **补充报告（实验 A–E 与基础推理控制）**：[中文](reports/report_extended_zh.md) · [English](reports/report_extended_en.md)
- **扩展实验说明**（索引、主要发现、图表与运行命令）：[中文](README_extended_zh.md) · [English](README_extended_en.md)
- 详细实验文档（中文）位于 [`docs/`](docs/)：
  - [基线改进版](docs/实验文档_从激活恢复ab_改进实验.md) · [基线初始版](docs/实验文档_从激活恢复ab.md) · [公式复原](docs/实验文档_公式复原.md)
  - [hidden_abs](docs/实验文档_隐藏抵消_abs.md) · [hidden_quad](docs/实验文档_隐藏抵消_quad.md) · [context_coeff](docs/实验文档_上下文系数.md) · [cascade](docs/实验文档_多步级联.md) · [noise](docs/实验文档_噪声冗余.md)
- **英文 README**：[README.md](README.md)
- **全部英文图片**位于 [`figures/`](figures/)，其中包含架构示意图 [`fig_model_architecture.png`](figures/fig_model_architecture.png)。

## 项目结构

```text
github_upload/
├── README.md                    # 英文说明（GitHub 默认首页）
├── README_zh.md                 # 中文说明（本文件）
├── README_extended_en.md        # 扩展实验说明（英文）
├── README_extended_zh.md        # 扩展实验说明（中文）
├── requirements.txt             # Python 依赖
├── .gitignore
├── reports/
│   ├── report_en.md             # 英文综合报告
│   ├── report_zh.md             # 中文综合报告（含全部 33 张展示图与汇总表）
│   ├── report_extended_en.md    # 补充报告：实验 A–E 与基础推理控制（英文）
│   └── report_extended_zh.md    # 补充报告：实验 A–E 与基础推理控制（中文）
├── docs/                        # 详细中文实验文档（8 篇）
│   ├── 实验文档_公式复原.md
│   ├── 实验文档_从激活恢复ab.md
│   ├── 实验文档_从激活恢复ab_改进实验.md
│   ├── 实验文档_隐藏抵消_abs.md
│   ├── 实验文档_隐藏抵消_quad.md
│   ├── 实验文档_上下文系数.md
│   ├── 实验文档_多步级联.md
│   └── 实验文档_噪声冗余.md
├── figures/                     # 61 张英文 PNG 图片，被报告与文档引用
│   ├── fig_model_architecture.png # 模型架构与前向挂钩阶段
│   ├── fig_tabpfn_v3_5_architecture.png   # 早期详细架构示意图（保留）
│   ├── make_architecture_figure.py        # 架构示意图生成脚本
│   ├── fig_probe_ab_layers.png  # 5-seed 基线阶段探针
│   ├── fig_ab_v2_{stages,token,controls}.png
│   ├── fig_ab_{crossfit,taskvector}.png
│   ├── fig_hidden_abs_{stage,token,crossfit,taskvector}.png
│   ├── fig_hidden_abs_taskvector_{net,centered,net_centered,mirror,net_mirror,mirror_compare}.png
│   ├── fig_hidden_quad_{stage,token,crossfit,taskvector}.png
│   ├── fig_hidden_quad_taskvector_{net,centered,net_centered,mirror,net_mirror,mirror_compare}.png
│   ├── fig_context_coeff_{stage,token,crossfit,taskvector}.png
│   ├── fig_cascade_{stage,token,crossfit,taskvector}.png
│   ├── fig_noise_{stage,token,stage_permuted,token_permuted,crossfit,taskvector}.png
│   └── fig_ext_{a_*,b_*,c_*,d_*,e_*}.png   # 补充报告 19 张图
└── experiments/
    ├── ab_plus_c/               # 基线 y = ab + c
    │   ├── repro_formula.py     # 公式/数据生成核对
    │   ├── probe_ab_activation.py   # 早期 5-seed 阶段探针（初始基线）
    │   ├── probe_ab_v2.py       # 20-seed 阶段/token 探针与复杂度对照
    │   ├── probe_ab_crossfit.py # 20-fit 4 折分组跨拟合
    │   ├── probe_ab_taskvector.py   # 3 组随机种子下的均值差 steering
    │   └── *.json               # 结果文件
    ├── hidden_abs/              # y = (ab) - sign(a)|ab| + c
    ├── hidden_quad/             # y = (ab)(ab+1) + c
    ├── context_coeff/           # y = alpha_ctx*(ab) + beta_ctx*c
    ├── cascade/                 # u = ab, v = u + c, y = v*d
    ├── noise/                   # y = ab + c + 0*n1 + 0*n2（含列重排对照）
    │   ├── experiment_suite.py  # --probe / --crossfit / --taskvector / --mirror / --all
    │   ├── config.json          # 公式、目标量、token 语义与绘图配置
    │   ├── results_probe.json
    │   ├── results_probe_permuted.json   # 仅 noise
    │   ├── results_crossfit.json
    │   ├── results_taskvector.json
    │   ├── results_taskvector_centered.json   # 仅 hidden_abs / hidden_quad
    │   └── results_taskvector_mirror.json     # 仅 hidden_abs / hidden_quad
    └── extended/                # 补充报告：实验 A–E 与基础控制
        ├── extended_lib.py      # 统一协议、Hook、探针与统计工具
        ├── exp_a_probe_complexity.py
        ├── exp_b_cascade_residual.py
        ├── exp_c_context_switch.py
        ├── exp_d_crossfit_alignment.py
        ├── exp_e_permutation.py
        ├── make_figures_extended.py
        └── results/             # 补充实验结果 JSON 与 metadata.json
```

五个变体目录（`hidden_abs`、`hidden_quad`、`context_coeff`、`cascade`、`noise`）结构一致：一个自包含的 `experiment_suite.py`、一个 `config.json`，以及记录的 `results_probe.json`、`results_crossfit.json`、`results_taskvector.json`（`noise` 另有 `results_probe_permuted.json`；`hidden_abs` 与 `hidden_quad` 另记录 `results_taskvector_centered.json` 与 `results_taskvector_mirror.json`，由 `--taskvector` 与 `--mirror` 生成）。`docs/` 中所有文档均使用指向 `../figures/` 与 `../experiments/` 的相对链接。

## 环境准备

建议 Python 3.10+ 与 NVIDIA GPU（实测 RTX 4060，CUDA）。

```bash
pip install -r requirements.txt
```

模型权重**未随仓库打包**。请另行下载权重文件（如 `tabpfn` 发布的 `tabpfn-v3.5-fast-20260909.safetensors`），并通过环境变量 `TABPFN_MODEL_PATH` 指定（默认读取当前目录下的 `tabpfn-v3.5-fast-20260909.safetensors`）：

```bash
# Linux/macOS
export TABPFN_MODEL_PATH=/path/to/tabpfn-v3.5-fast-20260909.safetensors
# Windows PowerShell
$env:TABPFN_MODEL_PATH="C:\path\to\tabpfn-v3.5-fast-20260909.safetensors"
```

关键实验设置：`TabPFNRegressor(model_path=..., device="cuda", random_state=42, n_estimators=1, inference_config={"FINGERPRINT_FEATURE": True})`、`FEATURE_SHIFT_METHOD="shuffle"`、原始特征独立服从 $\mathcal N(0,1)$、Fingerprint 开启。

## 快速开始

每个公式目录的套件支持单独或全部运行：探针使用 20 个数据生成种子，跨拟合使用 20 次独立模型拟合，task vector 使用 3 组 (model_seed, steering_seed) 随机种子对 (42,43)、(43,44)、(44,45) 各运行一遍：

```bash
cd experiments/hidden_abs
python experiment_suite.py --all          # 或 --probe / --crossfit / --taskvector / --mirror
```

`hidden_abs` 与 `hidden_quad` 的 `--taskvector` 运行原始 steering 协议及净增益、去均值残差相关、正交化 $\delta_\perp$ 评估，`--mirror` 运行按建议字面实现的中心化 `centered` 公式与修正的零偏置 `mirror` 公式；`--all` 运行全部内容。`noise` 的 `--probe` 会额外运行输入列重排探针并写出 `results_probe_permuted.json`。

基线脚本（在 `experiments/ab_plus_c/` 下）：

```bash
python probe_ab_v2.py --seeds 20 --mlp-seeds 10
python probe_ab_crossfit.py
python probe_ab_taskvector.py
# 可选早期脚本：
python repro_formula.py
python probe_ab_activation.py
```

各脚本在自身目录下写出 JSON 与本地工作图片（如 `fig_stage_probe.png`）；仓库 [`figures/`](figures/) 中统一命名的英文图片即这些输出的重命名副本。现有 `results_*.json` 为本地运行记录；其 config 元数据可能保留运行时使用的本机模型绝对路径。

## 主要结论（摘要）

> **阶段代号说明**：`E0` 是输入嵌入层；`FD1–FD3` 是特征分布嵌入模块的三层；`CA1–CA3` 是列聚合模块的各阶段（`CA1`、`CA2` 为两个聚合 block，`CA3` 为聚合后的输出层归一化）；`L0–L8` 是 ICL 部分（`L0` 为第一个 ICL block 的输入，`L1–L8` 为 8 个 ICL block 的输出，`L2` 即第二个 ICL block 的输出）；`LN` 为最终输出层归一化。

1. **原论文结论在基线任务上的复现情况。** 在 `y = ab + c` 上，沿 17 个前向节点做线性探针可以看到：`E0` 几乎读不出 $ab$（$R^2 \approx -0.012$），信号在 `FD1–FD2` 阶段出现（0.596，随后 0.839），并在 `CA1–CA2` 期间从特征 Token 扩散到 8 个 CLS Token（0.929/0.971），进入中后段 ICL 层后稳定在 0.989–0.995。从 Token 分布看，`FD1` 的早期信号只落在同时包含 `a` 和 `b` 的 Token 上。这些结果与 TTLG 一致，但有两点需要补充说明：第一，不能把“`FD1` 就完成了乘法”当成普遍结论（这是针对 TTLG 早期层读数的修正）；第二，按扩展论文 *Where Computation Lives Inside TabPFN* 的 Appendix G 协议，基线任务上的均值差 steering 并没有带来有意义的因果增益（验证集多选 $\alpha = 0$ 或 0.2，测试集 MSE 只改善约 0.12%），这与该协议在 TabPFN-2.5 上得到的否定结果一致（test MSE +0.0%，recovery −0.8%）。TTLG 中的线性系数探针和 Logit Lens 分析本轮尚未展开。

2. **跨算术公式的中间量学习机制。** 另外 5 个公式都复现出同一条表征演进路径：`E0` 不线性暴露乘积，`FD1–FD2` 在 `a` 与 `b` 共现的 Token 上把信号拉出来，`CA1–CA2` 再把信号汇入 8 个 CLS Token，中后段 ICL 层则把 $ab$ 的线性可读性维持在 0.98–0.995。所有任务的端到端预测精度都很高：除重尾四次项 `hidden_quad` 为 0.974 外，其余都在 0.984–0.999。

3. **中间量计算完成的时机并不固定。** 在原始列序的 `C=6` 噪声任务中，`FD1` 整层的 $ab$ 读出只有约 0.002，到 `FD2` 才升到 0.871；而把输入列重新排列后，`FD1` 读出就提高到 0.561。在级联任务中，$u = ab$ 到 `FD2` 才出现（0.411），`FD1` 上测出的 $v = u + c$ 为 0.483，恰好等于只用原始 $c$ 做线性预测的基线 0.490。因此，早期读数偏高可能反映的是特征个数、Token 分组方式、输入列顺序，或者本来就存在的线性成分，而不一定代表计算已经完成。

4. **级联任务中中间量的形成顺序。** 虽然 `CA1–CA3` 阶段对 $u$ 和 $v$ 的线性读出已经很高（0.885–0.976），最终输出 $y$ 却一直在 0.50 左右，和原始二次基线里的 $cd$ 子项（0.488）差不多；直到 `L1/L2` 才跳升到 0.839/0.945。跨拟合恢复的先后顺序也是 $v \to u \to y$，说明完整的三步交互并不是同时形成的。

5. **来自上下文系数、噪声特征与 Task Vector 干预的方法学警示。** 在 `context_coeff` 中，`L2` 上裸 $ab$ 的跨拟合迁移只有 0.454，而 $\alpha ab$ 为 0.785，$y$ 为 0.856（`L7` 分别为 0.684/0.893/0.923），说明系数主要作用在输出子空间上，裸 $ab$ 方向上的跨上下文通用性较弱。在噪声任务中，$n_1, n_2$ 直到 `L7` 的线性可解码度仍约为 1.0，但 `FD` 阶段依然只在 `{a,b}` 共现 Token 上形成 $ab$。对于 Task Vector steering（协议借自 *Where Computation Lives Inside TabPFN* Appendix G），`hidden_abs` 与 `hidden_quad` 的 29–35% 验证集增益出现在旧 $y(X_0)$ 基线下，此时加性查询 $b=0$ 暴露了可见的条件均值捷径（`c - 0.798a` / `c + a^2`，理论上限 31.8%/30%）。保持协议不变、仅把评估基准换成解析条件均值 $y_{\text{mean}}=\mathbb{E}[y|a,c]$ 后，验证集选参的测试净 MSE 增益转为负值（`hidden_abs` `L0` −7.67%，$\delta_\perp$ −4.92%；`hidden_quad` `L0` −3.66%，$\delta_\perp$ −11.1%），去均值残差相关接近零。按建议字面实现的中心化公式满足 $\mathbb{E}[y|a,c]=c$，但在 $b=0$ 时仍给出 $y(X_0)=c+0.798a$ 或 $c-a^2$，旧基线捷径随符号翻转而保留；修正后的零偏置镜像公式满足 $y(X_0)=\mathbb{E}[y|a,c]=c$，所有站点与方向的净增益都落在 ±1.2% 以内。其余四个任务在验证集上选择 $\alpha = 0$ 或接近 0，测试集没有超过约 ±1% 采样噪声底的增益。

## 注意事项

- 线性探针可解码性是相关性的，不是因果的；`E0` 的 MLP 探针已能读出非线性原始信息。
- TabPFN-3.5-fast 特征分组为 `torch.roll` 移位 $-(1,2,4)$；token $j$ 覆盖内部列 $(j+1,j+2,j+4)\bmod C$，已用逐特征 `E0` 探针验证。$C=4$ 的四个任务与简单三列视角一致；`C=5/6`（cascade/noise）采用修正映射。
- 高维相关表示下 Ridge 权重余弦不可靠，应优先看跨拟合 $R^2$、逐 fit $\mathrm{corr}^2$ 与 $\lVert\mathrm{bias}\rVert$。
- Task vector 结果来自 3 组不同 (model_seed, steering_seed) 随机种子对（(42,43)、(43,44)、(44,45)）各运行一遍，每组 256 条测试行；测试指标固有约 ±1% 噪声底；噪声任务的输入重排只测了一个排列；隐藏任务的净增益、$\delta_\perp$ 与镜像对照排除了可见条件均值捷径，其中岭回归正交化只剔除与可见特征线性相关的方向。
- 结果对应单一 checkpoint（`tabpfn-v3.5-fast-20260909.safetensors`）、`n_estimators=1`、独立标准正态特征，数值不可与原文 TabPFN-2.5/v2 结果直接比较。

## 引用

若使用本仓库代码或结果，请引用两篇来源论文：

> Gupta, A., Sethi, A., & Kumar, D. *TabPFN Through The Looking Glass: An Interpretability Study of TabPFN and Its Internal Representations*. arXiv:2601.08181.

> Gupta, A., Kumar, D., Mandal, M., & Deshpande, S. *Where Computation Lives Inside TabPFN: Causal Localisation of Attention Head Function*. arXiv:2606.12917.（FMSD @ ICML 2026 workshop；Appendix G 均值差 Task Vector / 激活 steering 协议的来源。）
