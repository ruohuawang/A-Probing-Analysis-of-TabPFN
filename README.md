# A Probing Analysis of TabPFN

**Reproduction and extension of the TabPFN Through The Looking Glass interpretability protocol, with supplementary Experiments A–E and inference controls.**

**Language / 语言:** **English (current)** · [简体中文](README_zh.md)

This repository is a **reproduction and extension** of the mechanistic interpretability protocol of Gupta et al. (*TabPFN Through The Looking Glass: An Interpretability Study of TabPFN and Its Internal Representations*, arXiv:2601.08181; **TTLG**, the initials of "Through The Looking Glass") on **TabPFN-3.5-fast** (`tabpfn==10.3.0`). It reproduces the baseline linear-probing and cross-fit analyses, and extends the study in three directions: five mechanism variants beyond $y=ab+c$, a three-level decomposition of cross-fit transfer, and a dedicated investigation of conditional-mean confounding in Task Vector steering (analytic conditional-mean baseline with net MSE gain, residual correlation, visible-feature-orthogonalized direction $\delta_\perp$, and centered plus zero-offset mirror DGPs). It contains the baseline task $y=ab+c$ and five mechanism variants:

The stage/token/cross-fit probing protocol, and the claims about where the intermediate product $ab$ becomes linearly readable, come from the **TTLG** paper (arXiv:2601.08181; TabPFN v2). The mean-difference Task Vector / activation steering experiment follows Appendix G of the later follow-up **Where Computation Lives Inside TabPFN: Causal Localisation of Attention Head Function** (Gupta et al., arXiv:2606.12917; **WCL**, the initials of "Where Computation Lives"; TabPFN-2.5), which can be viewed as an extension of TTLG and shares the author Dhruv Kumar. In that paper, Appendix G already reports a null steering result on a single task (test MSE improvement +0.0%, recovery −0.8%). We port the protocol to TabPFN-3.5-fast and extend it to all six tasks.

| Folder | Formula | Focus |
|---|---|---|
| `experiments/ab_plus_c` | $y = ab + c$ | Baseline stages/tokens, complexity controls, cross-fit, task vector |
| `experiments/hidden_abs` | $y = (ab) - \mathrm{sign}(a)\lvert ab\rvert + c$ | Hidden/cancelled intermediate ($f=a\lvert b\rvert$) |
| `experiments/hidden_quad` | $y = (ab)(ab+1) + c$ | Hidden nonlinear intermediate ($f=m(m+1)$, quartic target) |
| `experiments/context_coeff` | $y = \alpha_{\text{ctx}}(ab) + \beta_{\text{ctx}}c$ | Support-set-dependent coefficients; shared vs output subspace |
| `experiments/cascade` | $u=ab,\ v=u+c,\ y=vd$ | Multi-step cascade |
| `experiments/noise` | $y = ab + c + 0\cdot n_1 + 0\cdot n_2$ | Zero-weight noise features + input-column permutation control |

## Model Architecture

![TabPFN-3.5-fast model architecture and forward hook stages](figures/fig_model_architecture.png)

A compact schematic of TabPFN-3.5-Fast and its forward hook stages, drawn from `tabpfn/architectures/tabpfn_v3_5.py` (tabpfn 10.3.0), the Fast checkpoint configuration, and Sections 3.1–3.2 of the TabPFN-3.5 Technical Report (Prior Labs Team, 2026). Six panels follow the forward pass: input and feature grouping, group embedding (`E0`), the feature-distribution embedder (`FD1–FD3`), the column aggregator (`CA1–CA3`), the ICL transformer (`L0–L8`, `LN`), and the prediction heads; the footer lists the 17 hooked stages used in the reports. A more detailed earlier schematic is retained in the repository as [`figures/fig_tabpfn_v3_5_architecture.png`](figures/fig_tabpfn_v3_5_architecture.png).

## Reports and Documents

- **Full bilingual reports**: [English](reports/report_en.md) · [中文](reports/report_zh.md)
- **Extended supplementary report (Experiments A–E and basic inference controls)**: [English](reports/report_extended_en.md) · [中文](reports/report_extended_zh.md)
- **Extended experiment README** (index, key findings, figures, and run commands): [English](README_extended_en.md) · [中文](README_extended_zh.md)
- **Detailed experiment documents (Chinese)** in [`docs/`](docs/):
  - [Baseline improved](docs/实验文档_从激活恢复ab_改进实验.md) · [Baseline initial](docs/实验文档_从激活恢复ab.md) · [Formula reproduction](docs/实验文档_公式复原.md)
  - [hidden_abs](docs/实验文档_隐藏抵消_abs.md) · [hidden_quad](docs/实验文档_隐藏抵消_quad.md) · [context_coeff](docs/实验文档_上下文系数.md) · [cascade](docs/实验文档_多步级联.md) · [noise](docs/实验文档_噪声冗余.md)
- **Chinese README**: [README_zh.md](README_zh.md)
- **All-English figures** are in [`figures/`](figures/), including the architecture diagram [`fig_model_architecture.png`](figures/fig_model_architecture.png).

## Project Structure

```text
github_upload/
├── README.md                    # English overview (this file; default GitHub landing page)
├── README_zh.md                 # 中文说明
├── README_extended_en.md        # Extended experiments README (English)
├── README_extended_zh.md        # Extended experiments README (中文)
├── requirements.txt             # Python dependencies
├── .gitignore
├── reports/
│   ├── report_en.md             # Full bilingual report (English)
│   ├── report_zh.md             # 完整中文综合报告（含全部 33 张展示图与汇总表）
│   ├── report_extended_en.md    # Supplementary report: Experiments A–E + controls (English)
│   └── report_extended_zh.md    # 补充报告：实验 A–E 与基础推理控制（中文）
├── docs/                        # Detailed Chinese experiment notes (8 files)
│   ├── 实验文档_公式复原.md
│   ├── 实验文档_从激活恢复ab.md
│   ├── 实验文档_从激活恢复ab_改进实验.md
│   ├── 实验文档_隐藏抵消_abs.md
│   ├── 实验文档_隐藏抵消_quad.md
│   ├── 实验文档_上下文系数.md
│   ├── 实验文档_多步级联.md
│   └── 实验文档_噪声冗余.md
├── figures/                     # 61 English PNG figures referenced by reports/docs
│   ├── fig_model_architecture.png # model architecture and forward hook stages
│   ├── fig_tabpfn_v3_5_architecture.png   # earlier detailed schematic (retained)
│   ├── make_architecture_figure.py        # generator for the architecture schematic
│   ├── fig_probe_ab_layers.png  # 5-seed baseline stage probes
│   ├── fig_ab_v2_{stages,token,controls}.png
│   ├── fig_ab_{crossfit,taskvector}.png
│   ├── fig_hidden_abs_{stage,token,crossfit,taskvector}.png
│   ├── fig_hidden_abs_taskvector_{net,centered,net_centered,mirror,net_mirror,mirror_compare}.png
│   ├── fig_hidden_quad_{stage,token,crossfit,taskvector}.png
│   ├── fig_hidden_quad_taskvector_{net,centered,net_centered,mirror,net_mirror,mirror_compare}.png
│   ├── fig_context_coeff_{stage,token,crossfit,taskvector}.png
│   ├── fig_cascade_{stage,token,crossfit,taskvector}.png
│   ├── fig_noise_{stage,token,stage_permuted,token_permuted,crossfit,taskvector}.png
│   └── fig_ext_{a_*,b_*,c_*,d_*,e_*}.png   # 19 figures for the extended report
└── experiments/
    ├── ab_plus_c/               # Baseline y = ab + c
    │   ├── repro_formula.py     # Formula/data-generation parity check
    │   ├── probe_ab_activation.py   # Early 5-seed stage probe (initial baseline)
    │   ├── probe_ab_v2.py       # 20-seed stage/token probes + complexity controls
    │   ├── probe_ab_crossfit.py # 20-fit 4-fold group cross-fit
    │   ├── probe_ab_taskvector.py   # Mean-diff steering, repeated with 3 seed pairs
    │   └── *.json               # Recorded results
    ├── hidden_abs/              # y = (ab) - sign(a)|ab| + c
    ├── hidden_quad/             # y = (ab)(ab+1) + c
    ├── context_coeff/           # y = alpha_ctx*(ab) + beta_ctx*c
    ├── cascade/                 # u = ab, v = u + c, y = v*d
    ├── noise/                   # y = ab + c + 0*n1 + 0*n2 (+ permutation control)
    │   ├── experiment_suite.py  # --probe / --crossfit / --taskvector / --mirror / --all
    │   ├── config.json          # Formula, targets, token semantics, plotting config
    │   ├── results_probe.json
    │   ├── results_probe_permuted.json   # noise only
    │   ├── results_crossfit.json
    │   ├── results_taskvector.json
    │   ├── results_taskvector_centered.json   # hidden_abs / hidden_quad only
    │   └── results_taskvector_mirror.json     # hidden_abs / hidden_quad only
    └── extended/                # Extended report: Experiments A–E and basic controls
        ├── extended_lib.py      # Shared protocol, hooks, probes, summaries
        ├── exp_a_probe_complexity.py
        ├── exp_b_cascade_residual.py
        ├── exp_c_context_switch.py
        ├── exp_d_crossfit_alignment.py
        ├── exp_e_permutation.py
        ├── make_figures_extended.py
        └── results/             # Extended result JSON files and metadata.json
```

Each of the five variant folders (`hidden_abs`, `hidden_quad`, `context_coeff`, `cascade`, `noise`) has the same layout: one self-contained `experiment_suite.py`, one `config.json`, and the recorded `results_probe.json`, `results_crossfit.json`, `results_taskvector.json` (plus `results_probe_permuted.json` for `noise`; `hidden_abs` and `hidden_quad` also record `results_taskvector_centered.json` and `results_taskvector_mirror.json`, generated by `--taskvector` and `--mirror`). All detailed experiment notes in `docs/` use relative links to `../figures/` and `../experiments/`.

## Setup

Python 3.10+ and an NVIDIA GPU (tested on RTX 4060, CUDA) are recommended.

```bash
pip install -r requirements.txt
```

The model checkpoint is **not bundled**. Download it separately (e.g. from the `tabpfn` package's released weights) and point the scripts to it with the environment variable `TABPFN_MODEL_PATH` (default: `tabpfn-v3.5-fast-20260909.safetensors` in the working directory):

```bash
# Linux/macOS
export TABPFN_MODEL_PATH=/path/to/tabpfn-v3.5-fast-20260909.safetensors
# Windows PowerShell
$env:TABPFN_MODEL_PATH="C:\path\to\tabpfn-v3.5-fast-20260909.safetensors"
```

Key experimental setting: `TabPFNRegressor(model_path=..., device="cuda", random_state=42, n_estimators=1, inference_config={"FINGERPRINT_FEATURE": True})`, `FEATURE_SHIFT_METHOD="shuffle"`, raw features i.i.d. $\mathcal N(0,1)$, Fingerprint ON.

## Quick Start

Each formula suite supports selective or complete runs: probes use 20 data seeds, cross-fit uses 20 independent model fits, and the task-vector experiment is repeated with 3 pairs of (model_seed, steering_seed) = (42,43), (43,44), (44,45):

```bash
cd experiments/hidden_abs
python experiment_suite.py --all          # or --probe / --crossfit / --taskvector / --mirror
```

For `hidden_abs` and `hidden_quad`, `--taskvector` runs the original steering protocol plus the net-gain/residual-correlation/orthogonalized-$\delta_\perp$ evaluation, and `--mirror` runs the literal `centered` and corrected zero-offset `mirror` DGPs; `--all` runs everything. For `noise`, `--probe` additionally runs the input-column permutation probe and writes `results_probe_permuted.json`.

Baseline scripts (from `experiments/ab_plus_c/`):

```bash
python probe_ab_v2.py --seeds 20 --mlp-seeds 10
python probe_ab_crossfit.py
python probe_ab_taskvector.py
# optional early scripts:
python repro_formula.py
python probe_ab_activation.py
```

Each script writes JSON and local working figures (for example `fig_stage_probe.png`) relative to its own directory; the curated, consistently named English figures in [`figures/`](figures/) are renamed copies of those outputs. Existing `results_*.json` files are the recorded outputs from the local runs; their config metadata may retain the local absolute model path used at run time.

## Key Findings (Summary)

> **Stage notation**: `E0` is the input embedding stage; `FD1–FD3` are the three layers of the feature-distribution embedder; `CA1–CA3` are the column-aggregation stages (`CA1` and `CA2` are the two aggregator blocks, and `CA3` is the post-aggregation output layer norm); `L0–L8` cover the ICL blocks (`L0` is the input to the first ICL block, `L1–L8` are the outputs of the eight ICL blocks, so `L2` is the output of the second ICL block); and `LN` is the final output layer norm.

1. **How well the original paper reproduces on our baseline.** On `y = ab + c`, linear probes along the 17 forward nodes show that `E0` carries almost no linearly readable $ab$ ($R^2 \approx -0.012$). The signal appears during `FD1–FD2` (0.596, then 0.839), spreads from the feature tokens to the 8 CLS tokens during `CA1–CA2` (0.929/0.971), and stabilizes at 0.989–0.995 in the middle and late ICL layers. At the token level, the early `FD1` signal sits only on tokens containing both `a` and `b`. This agrees with TTLG, but we also note two qualifications. First, "`FD1` completes multiplication" cannot be treated as a universal statement (a point about TTLG's early-layer reading). Second, under the Appendix G steering protocol of *Where Computation Lives Inside TabPFN*, mean-difference steering on the baseline gives no meaningful causal gain (validation mostly chooses $\alpha = 0$ or 0.2; test MSE improves by only about 0.12%), which is consistent with the null result that the same protocol already gave on TabPFN-2.5 (test MSE +0.0%, recovery −0.8%). TTLG's linear-coefficient probes and Logit Lens analyses are not covered in this round.

2. **The same intermediate-learning pattern across arithmetic formulas.** All five added formulas follow the same representation path: `E0` does not linearly expose the product, `FD1–FD2` forms it on tokens where `a` and `b` co-occur, `CA1–CA2` moves the signal into the 8 CLS tokens, and the middle and late ICL layers keep the $ab$ readout high at 0.98–0.995. End-to-end prediction is high on every task: 0.984–0.999, except for 0.974 on the heavy-tailed quartic `hidden_quad`.

3. **The timing of intermediate computation is not fixed.** In the original-order `C=6` noise task, the stage-level `FD1` readout of $ab$ is only about 0.002 and rises to 0.871 at `FD2`; permuting the input columns raises the `FD1` readout to 0.561. In the cascade task, $u = ab$ appears only at `FD2` (0.411), and the `FD1` readout of $v = u + c$ is 0.483, which matches the linear-$c$ baseline of 0.490. High early readouts can therefore reflect the number of features, token grouping, column order, or an already-present linear component, and do not establish a finished computation.

4. **Order of formation in the cascade task.** While `CA1–CA3` already give high linear readouts for $u$ and $v$ (0.885–0.976), the final output $y$ stays near 0.50, the same as the raw quadratic $cd$ sub-term baseline (0.488). It jumps to 0.839/0.945 only at `L1/L2`. Cross-fit recovery also proceeds in the order $v \to u \to y$, so the full three-step interaction is not formed all at once.

5. **Methodological cautions from context coefficients, noise features, and Task Vector steering.** For `context_coeff`, cross-fit transfer at `L2` is only 0.454 for bare $ab$, compared with 0.785 for $\alpha ab$ and 0.856 for $y$ (0.684/0.893/0.923 at `L7`), so the coefficients act on the output subspace and the bare-$ab$ direction shows weak cross-context generality. In the noise task, $n_1, n_2$ stay linearly decodable at about 1.0 through `L7`, yet `FD` still forms $ab$ only on `{a,b}` co-occurrence tokens. For Task Vector steering (protocol from *Where Computation Lives Inside TabPFN* Appendix G), the large validation gains on `hidden_abs` and `hidden_quad` (29–35%) appear under the old $y(X_0)$ baseline, where additive queries with $b = 0$ expose a visible conditional-mean shortcut (`c - 0.798a` / `c + a^2`, theoretical ceilings 31.8%/30%). Keeping the protocol unchanged but replacing the evaluation baseline with the analytic conditional mean $y_{\text{mean}}=\mathbb{E}[y|a,c]$ turns validation-selected test net MSE gains negative (`hidden_abs` `L0` −7.67%, $\delta_\perp$ −4.92%; `hidden_quad` `L0` −3.66%, $\delta_\perp$ −11.1%), with residual correlations near zero. The literal centered formulas satisfy $\mathbb{E}[y|a,c]=c$ yet still give $y(X_0)=c+0.798a$ or $c-a^2$, so the old-baseline shortcut persists; corrected zero-offset mirror tasks with $y(X_0)=\mathbb{E}[y|a,c]=c$ yield net gains within ±1.2% for all sites and directions. The other four tasks select validation $\alpha = 0$ or close to 0 and show no test gain beyond the roughly ±1% sampling noise floor.

## Caveats

- Linear probe decodability is correlational, not causal; an MLP probe at `E0` already reads nonlinear raw information.
- Token grouping in TabPFN-3.5-fast uses cyclic shifts `torch.roll` by $-(1,2,4)$; token $j$ covers internal columns $(j+1,j+2,j+4)\bmod C$, verified by per-feature `E0` probes. For $C=4$ all tasks this coincides with the simple three-column view; for `C=5/6` (cascade/noise) the corrected mapping is used.
- Ridge weight cosine is unreliable in correlated high-dimensional representations; prefer cross-fit $R^2$ with per-fit $\mathrm{corr}^2$ and $\lVert\mathrm{bias}\rVert$.
- Task-vector results come from 3 runs with different (model_seed, steering_seed) pairs—(42,43), (43,44), (44,45)—and 256 test rows per run; the test metric has an inherent $\approx\pm1\%$ noise floor; only one input permutation was tested for noise. Hidden-task net gains, $\delta_\perp$, and mirror controls exclude the visible conditional-mean shortcut, while the ridge orthogonalization removes only linearly visible directions.
- Results are for one checkpoint (`tabpfn-v3.5-fast-20260909.safetensors`), `n_estimators=1`, independent standard-normal features; they are not directly numerically comparable to the TabPFN-2.5/v2 results in the original papers.

## Citation

If you use this code or these results, please cite the two source studies:

> Gupta, A., Sethi, A., & Kumar, D. *TabPFN Through The Looking Glass: An Interpretability Study of TabPFN and Its Internal Representations*. arXiv:2601.08181.

> Gupta, A., Kumar, D., Mandal, M., & Deshpande, S. *Where Computation Lives Inside TabPFN: Causal Localisation of Attention Head Function*. arXiv:2606.12917. (FMSD @ ICML 2026 workshop; source of the Appendix G mean-difference Task Vector / activation steering protocol.)
