# TabPFN through the Looking Glass: Representation Probing, Cross-Fit, and Task Vector Reproduction and Extension on Compositional Arithmetic Tasks

> **Language / 语言:** **English (current)** · [简体中文](report_zh.md) · [README English](../README.md) · [README 中文](../README_zh.md)

## Abstract

In-context learning (ICL) enables tabular foundation models to infer predictive rules from a support set without parameter updates, yet how their internal representations organize intermediate computations still requires systematic characterization. Inspired by *TabPFN Through The Looking Glass: An Interpretability Study of TabPFN and Its Internal Representations* (Gupta et al., arXiv:2601.08181; hereafter **TTLG**, the initials of "Through The Looking Glass"), this study uses a unified experimental protocol on `TabPFN-3.5-fast` (`tabpfn==10.3.0`, checkpoint `tabpfn-v3.5-fast-20260909.safetensors`, 8 ICL blocks, `n_estimators=1`, `random_state=42`, Fingerprint ON) to study six synthetic compositional arithmetic tasks: the baseline $y=ab+c$, and five mechanism variants—hidden/cancelled intermediates (abs version $y=(ab)-\mathrm{sign}(a)|ab|+c$, quad version $y=(ab)(ab+1)+c$), context-dependent coefficients $y=\alpha_{\text{ctx}}(ab)+\beta_{\text{ctx}}c$, a multi-step cascade $u=ab,\ v=u+c,\ y=vd$, and $y=ab+c+0\cdot n_1+0\cdot n_2$ with two zero-weight noise features plus an input-column permutation control. The Task Vector / activation steering experiments adopt the mean-difference protocol from Appendix G of the follow-up *Where Computation Lives Inside TabPFN: Causal Localisation of Attention Head Function* (Gupta et al., arXiv:2606.12917; hereafter **WCL**, the initials of "Where Computation Lives") and port it to all six tasks on `TabPFN-3.5-fast`.

Each task runs 20-seed stage-wise linear probes (17 forward nodes), token-level linear probes, raw-input linear/full-quadratic baselines, 20-fit 4-fold grouped cross-fit (`within-fit` / `pooled-within` / `cross-fit`, within-group $\mathrm{corr}^2$, weight cosine), and 3-replicate mean-difference Task Vector / activation steering (`L0`, `L2`, `L5`, `LN`, `b=0` additive contrast, plus `random` / `shuffled` / `negative` controls). For `hidden_abs` and `hidden_quad`, additional evaluations keep the support set, $b=0$ query, and $\alpha\delta$ injection unchanged while adding an analytic conditional-mean baseline with net MSE improvement, residual correlation, a visible-feature-orthogonalized direction $\delta_\perp$, and centered and zero-offset mirror DGPs. The main findings are:

1. **The intermediate-learning mechanism reproduces across arithmetic formulas**: end-to-end prediction reaches high accuracy on all formulas (except the heavy-tailed quartic `hidden_quad` at $0.974$, the remaining $R^2$ values are $0.984\text{–}0.999$); the linear probe for $ab$ at `E0` stays near $0$; `FD1–FD2` shows a linear signal for $ab$ concentrated on tokens containing both `{a,b}`; at `CA1–CA2` the signal converges from feature tokens to the 8 CLS tokens (`FEAT_all` is higher $\rightarrow$ `CLS_all` catches up or overtakes it); in middle-to-late ICL layers, linear readability of $ab$ stabilizes at $0.98\text{–}0.995$.

2. **The timing at which an intermediate becomes ready depends on task structure and column order**: for `hidden_abs`, $f=a|b|$ at `FD1–FD3` ($0.88\text{–}0.90$) exceeds $ab$ ($0.66\text{–}0.82$), and its early high $y$ score comes from the linear $c$ and $a$ components; for `hidden_quad`, both $ab$ and $y$ are already high at `FD1` ($0.552/0.866$); in `cascade`, the `E0/FD1` scores of $v$ ($0.46\text{–}0.48$) match the linear-$c$ baseline, $u$ and $v$ appear clearly only at `FD2`, while $y=vd$ stays near $\approx 0.50$ at `CA1–CA3` (close to the $cd$ sub-term of the raw quadratic baseline at $0.488$) and jumps to $0.839/0.945$ only at `L1–L2`; in `noise`, the linear readability of $n_1,n_2$ from `E0` to `L7` stays near $1.000$ (`L8/LN` drops slightly to $0.977\text{–}0.996$), while $ab$ still forms only on `{a,b}` co-occurrence tokens.

3. **Single-fit decodability differs from a cross-fit stable subspace**: on all tasks, the raw `cross-fit` $R^2$ at `FD1–CA2` is mostly negative (dominated by fit-level offsets, e.g., `hidden_abs` `FD3` $ab$ is $-168.2$, `context_coeff` `CA1` $ab$ is $-180.9$, `cascade` `CA1` $u$ is $-270.0$), while within-group $\mathrm{corr}^2$ remains $0.2\text{–}0.9$; recovery becomes steady only at `L2` and later. `hidden_quad` recovers latest (`L2` $ab$ is $0.648$, rising to $0.866$ after `L4`, and $0.934$ at `L7`); `noise` follows a trajectory close to the baseline (`L2` $ab$ is $0.958$ versus baseline $0.957$).

4. **Context coefficients mainly modulate the output subspace**: for `context_coeff`, cross-fit transfer at `L2` is $0.454$ for bare $ab$, compared with $0.785$ for $\alpha ab$ and $0.856$ for the final $y$ ($0.684/0.893/0.923$ at `L7`). Within a single seed $\alpha$ is constant, so a linear probe on a single fit gives identical values; comparing across fits and against output targets reveals how coefficients act on the output contribution and the output subspace.

5. **Task Vector interventions require a conditional-mean baseline**: under the original $b=0$ baseline $y(X_0)$, mean-diff steering on `hidden_abs` and `hidden_quad` improves validation MSE by $29\text{–}35\%$ and test MSE by about $+18\text{–}29\%$. For independent $b\sim \mathcal{N}(0,1)$, the visible features $(a,c)$ carry conditional means $E[y|a,c]=c-0.798a$ for `hidden_abs` (theoretical MSE reduction ceiling about $31.8\%$) and $c+a^2$ for `hidden_quad` (ceiling $30\%$), which accounts for this magnitude. With the protocol unchanged, replacing the baseline by $y_{\text{mean}}=E[y|a,c]$ turns the validation-selected test net MSE improvement negative (`hidden_abs` `L0` $-7.67\pm5.06\%$, `hidden_quad` `L0` $-3.66\pm10.90\%$), residual correlation stays near zero, the visible-orthogonalized $\delta_\perp$ also yields negative net gains, and corrected mirror tasks with $y(X_0)=E[y|a,c]=c$ show net gains within $\pm1.2\%$ across all sites and directions. The literals suggested centered formulas satisfy $E[y|a,c]=c$ yet give $y(X_0)=c+0.798a$ (abs) and $c-a^2$ (quad), so the old-baseline shortcut persists with flipped sign until the baseline is replaced. In contrast, the other four tasks, which have no additive conditional-mean shortcut, mostly select $\alpha=0$ (or $0.2$) on validation, with test changes within the roughly $\pm 1\%$ sampling/numerical noise floor.

6. **Methodological findings on feature grouping and column permutation**: feature grouping in `TabPFN-3.5-fast` follows `torch.roll` shifts $-(1,2,4)$, so token $j$ covers internal columns $(j+1,j+2,j+4)\bmod C$; for `C=4` this matches three consecutive columns, while `C=5/6` (`cascade`/`noise`) requires aligning token semantics to this shift rule. In addition, under a single input-column permutation (`perm=[3,1,4,0,2]`), end-to-end accuracy and `L2+` readouts stay close, while the early `FD1` trajectory is sensitive to column order (`noise` original-order `FD1` $ab$ is $0.002$, rising to $0.561$ after permutation; the same `{a,b,n2}` set reads $0.137$ and $0.555$ under the two permutations).

---

## 1. Introduction

Tabular foundation models show strong in-context reasoning on small and medium structured datasets, yet how their internal representations organize intermediate variables and higher-order interactions across the forward pass still needs close analysis. Gupta et al. (arXiv:2601.08181) in TTLG study TabPFN's internal representations through layer-wise linear probes, token-level analysis, and cross-fit evaluation; their follow-up WCL (Gupta et al., arXiv:2606.12917) further applies activation patching, attention-head ablation, and attention entropy for causal localisation, and proposes the contrastive activation-steering protocol in Appendix G. Building on TTLG's representation-probing and localisation framework, this study systematically extends `TabPFN-3.5-fast` along task dimensions and cross-fit error decomposition, ports the mean-difference vector $\delta$ intervention of WCL Appendix G to all six tasks, and investigates conditional-mean confounding.

The six synthetic arithmetic tasks each address specific mechanistic and methodological questions:

* **`ab_plus_c` ($y = ab + c$)**: serves as the basic control task, establishing the stage-probe baseline, token convergence trajectory, cross-fit recovery curve, and task vector intervention baseline when standard multiplicative interactions coexist with an additive term.
* **`hidden_abs` ($y = (ab) - \mathrm{sign}(a)|ab| + c = a(b - |b|) + c$)**: constructs a hidden intermediate $f = a|b|$ and a sign-gated cancellation mechanism to examine linear-decodability differences among the intermediate, the bare product $ab$, and the final output $y$ in early stages, and to test whether steering gains are affected by the conditional-mean shortcut $c - 0.798a$ present under the additive $b=0$ query.
* **`hidden_quad` ($y = (ab)(ab+1) + c$)**: introduces a heavy-tailed nonlinear target with a quartic term $a^2b^2$, to examine delayed cross-fit subspace recovery under higher-order heavy-tailed interactions, the effect of high-dimensional heavy-tailed variance on evaluation metrics, and the confounding effect of the visible conditional mean $c + a^2$ under $b=0$ on steering evaluation.
* **`context_coeff` ($y = \alpha_{\text{ctx}}(ab) + \beta_{\text{ctx}}c$)**: makes coefficients vary across support sets while staying fixed within a support set, to distinguish whether the model shares a stable bare-$ab$ subspace across context fits or modulates the scaled output contribution $\alpha ab$ and the final output $y$ subspace.
* **`cascade` ($u = ab,\ v = u + c,\ y = vd$)**: builds multi-step serial dependence and a cubic interaction structure, to characterize the formation timing of multi-step intermediates and the final output, their cross-fit recovery order, and the exposure of local linear/quadratic terms and the full higher-order interaction at each stage.
* **`noise` ($y = ab + c + 0\cdot n_1 + 0\cdot n_2$, with an input-column permutation control)**: introduces zero-weight redundant features and input-column permutation, to examine the linear readability of redundant features across layers, the selectivity of the feature-distribution and column-aggregation stages for `{a,b}` co-occurrence tokens, and differences in sensitivity of early representation trajectories and end-to-end predictions to input-column permutation.

Section 2 describes methods and experimental design, Section 3 reports per-task results and cross-formula comparisons, Section 4 gives five core conclusions, Section 5 discusses limitations and future work, and Section 6 indexes all artifacts.

---

## 2. Methods and Experimental Design

### 2.1 Model Architecture, Data, and the Six Formulas

![TabPFN-3.5-fast model architecture and forward hook stages](../figures/fig_model_architecture.png)

**Model architecture.** The TabPFN-3.5-Fast architecture and forward hook stages, drawn from `tabpfn/architectures/tabpfn_v3_5.py`, the `tabpfn-v3.5-fast-20260909.safetensors` configuration, and Sections 3.1–3.2 of the TabPFN-3.5 Technical Report (Prior Labs Team, 2026). The figure follows the forward pass in six panels: input and feature grouping, group embedding (`E0`), the feature-distribution embedder (`FD1–FD3`), the column aggregator (`CA1–CA3`), the ICL Transformer (`L0–L8`, `LN`), and the prediction heads; the footer lists the 17 hooked stages. A more detailed earlier architecture diagram is retained at [`figures/fig_tabpfn_v3_5_architecture.png`](../figures/fig_tabpfn_v3_5_architecture.png).

All experiments run on an RTX 4060 using `TabPFNRegressor(model_path=..., device="cuda", random_state=42, n_estimators=1, inference_config={"FINGERPRINT_FEATURE": True})` and `FEATURE_SHIFT_METHOD="shuffle"`. Input features $a,b,c$ and variant-specific additional variables are independently drawn from $\mathcal{N}(0,1)$; the total column count is $C = \text{number of variables} + 1$ (including the fingerprint feature `fp`).

| ID | Folder / ID | Formula | Variables / C | Probe targets |
| --- | --- | --- | --- | --- |
| 0 | `ab_plus_c` | $y=ab+c$ | 3 / 4 | `ab`, `y`, `a,b,c` |
| 1 | `hidden_abs` | $y=(ab)-\mathrm{sign}(a)\lvert ab\rvert+c=a(b-\lvert b\rvert)+c$ | 3 / 4 | `ab`, `f=a\|b\|`, `y`, `a,b,c` |
| 2 | `hidden_quad` | $y=(ab)(ab+1)+c=m(m+1)+c$ | 3 / 4 | `ab`, `f=m(m+1)`, `y`, `a,b,c` |
| 3 | `context_coeff` | $y=\alpha_{\text{ctx}}(ab)+\beta_{\text{ctx}}c$ | 3 / 4 | `ab`, `alpha_ab`, `y`, `c`, `a,b` |
| 4 | `cascade` | $u=ab,\ v=u+c,\ y=vd$ | 4 / 5 | `u`, `v`, `y`, `a,b,c,d` |
| 5 | `noise` | $y=ab+c+0\cdot n_1+0\cdot n_2$ | 5 / 6 | `ab`, `y`, `c,n1,n2,a,b`; plus a `perm=[3,1,4,0,2]` column-permutation control |

Additional variant settings: `hidden_abs` has $y=c$ for $b>0$ and $y=2ab+c$ for $b<0$; both the hidden intermediate $f=\mathrm{sign}(a)|ab|=a|b|$ and $ab$ are probed. `hidden_quad` sets $m=ab$, $f=m(m+1)$, and $y=f+c$; it includes a quartic term $a^2b^2$ and has a heavy-tailed distribution. For `context_coeff`, each fit draws $\alpha_{\text{ctx}}=(\pm)\,\mathrm{Uniform}(0.5,2.0)$ and $\beta_{\text{ctx}}=(\pm)\,\mathrm{Uniform}(0.4,1.6)$ with `default_rng(7000+seed)`; all rows in a fit share the same coefficient pair, and different fits use different pairs. In `cascade`, $y=vd$ is a cubic interaction over $(a,b,c,d)$; the raw-input full-quadratic baseline covers only the linear $cd$ term (theoretical correlation about $0.49$, observed $0.488$). In `noise`, $n_1,n_2$ have true coefficients of $0$; the permutation control sets model input columns to $[n_1,b,n_2,a,c]$ while labels are still computed from the canonical variables, and only stage/token probes are repeated.

### 2.2 Forward Hooks, Probe Protocol, and Token Semantics

Forward hooks capture 17 stages: `E0` (`x_embed`), `FD1–FD3` (`feature_distribution_embedder.layers[0..2]`), `CA1–CA2` (`column_aggregator.blocks[0..1]`, 8 CLS tokens + $C$ feature tokens), `CA3` (`column_aggregator.out_ln`, 8 CLS tokens), `L0` (`icl_blocks[0]` input), `L1–L8` (outputs of the 8 ICL blocks), and `LN` (`output_norm`). Tensor shapes are $(R,C,128)$ for `E0/FD`, $(R,8+C,128)$ for `CA1/CA2`, $(R,8,128)$ for `CA3`, and $(R,1024)$ for `L0–LN`.

The main probe uses 20 DGP seeds (0–19), $N_{\text{context}}=512$, and $N_{\text{query}}=2048$. Query rows are split by `default_rng(5000+seed)` into 1536 `probe-train` and 512 `probe-test`; mean centering and global RMS scaling are fit on `probe-train` and then applied to `probe-test`. A single SVD selects the Ridge regularization parameter by closed-form LOOCV over $\alpha\in\mathrm{logspace}(-5,4,19)$, and test-set $R^2$ is reported. The `shuffled` control uses `default_rng(9000+seed)` to permute the row order of the primary target. Raw-input baselines fit OLS linear and full-quadratic polynomials (including squared terms and pairwise interactions) on the same query split.

At the implementation level, feature grouping is equivalent to shifting the internal column order by $-(2^i)$ ($i=0,1,2$) and concatenating, so token $j$ covers internal columns $(j+1,j+2,j+4)\bmod C$. Verified against per-feature `E0` linear probes, the variable sets actually covered by feature tokens in each setting are:

| Setting | Token semantics |
| --- | --- |
| Four $C=4$ tasks | `col0=a+c+fp`, `col1=a+b+c`, `col2=a+b+fp`, `col3=b+c+fp` |
| `cascade` (original order) | `col0=b+c+d`, `col1=a+c+fp`, `col2=a+b+d`, `col3=b+c+fp`, `col4=a+d+fp` |
| `noise` (original order) | `col0=a+n1+n2`, `col1=b+c+n1`, `col2=c+n2+fp`, `col3=a+b+n2`, `col4=b+n1+fp`, `col5=a+c+fp` |
| `noise` (permuted) | `col0=a+c+n1`, `col1=a+b+n2`, `col2=c+n2+fp`, `col3=b+c+n1`, `col4=a+b+fp`, `col5=n1+n2+fp` |

### 2.3 Cross-Fit and Task Vector Protocol

The cross-fit experiment uses 20 independent fits (DGP seeds 100–119, `N_QUERY=2048`) and 4-fold grouped cross-validation (`group_seed=4242`). Each fold trains a linear probe on rows from 15 fits and evaluates it on unseen fits (`cross-fit`) and on new rows from the same distribution (`pooled-within`), compared against a 75/25 split within a single fit (`within-fit`); it also records within-group prediction $\mathrm{corr}^2$, mean $\|\mathrm{bias}\|$, and cross-fit cosine of raw-space Ridge weights.

The Task Vector / activation steering protocol comes from WCL Appendix G. On TabPFN-2.5 (`tabpfn==6.3.1`, 18 layers) for the single task $y=ab+c$, the original paper injected the mean activation difference $\delta$ between a multiplicative batch and an additive batch with $b=0$ into the Layer 0 residual stream, and on a 512 train / 256 val / 256 test split reported a test MSE improvement of about +0.0% and recovery of about -0.8% at the validation-selected $\alpha$ (train–val direction cosine 0.71). We port it to `TabPFN-3.5-fast` and extend it to all six tasks. We run 3 replicates with `(model_seed, steer_seed)` equal to (42,43), (43,44), and (44,45); independent fit data have 2000 rows (1600 context), and the steering batch has 1024 rows split into 512 train / 256 val / 256 test. The experiment contrasts a multiplicative batch $X$ with an additive batch $X_{\text{add}}$ (setting $b$ to $0$ while keeping other features unchanged), with `target_y = y(X)` and `baseline_y = y(X_add)`. On train, it computes the mean-difference vector $\delta=\mathrm{mean}_i h(X_i)-\mathrm{mean}_i h(X_{\text{add},i})$, injects $\alpha\delta$ into query rows at `L0`, `L2`, `L5`, and `LN` for $\alpha\in\{0,0.1,0.2,0.5,1,1.5,2,3,5,10\}$, selects $\alpha$ by maximal validation MSE improvement, and reports test MSE improvement percentage `mse_impr=100*(baseline_mse-steered_mse)/baseline_mse` and per-sample recovery `recovery`. Controls include a same-norm `random` direction, row-shuffled `shuffled`, and the reversed `negative` direction ($-\delta$).

For `hidden_abs` and `hidden_quad`, the support set, $b=0$ query, and $\alpha\delta$ injection remain unchanged, and four additional controls are applied. First, an analytic conditional-mean baseline $y_{\text{mean}}=E[y|a,c]$ is used: $c-\sqrt{2/\pi}\,a$ for `hidden_abs` and $c+a^2$ for `hidden_quad`, with net MSE improvement
$$\mathrm{MSE}_{\text{net}}=100\times\frac{\mathrm{MSE}(y_{\text{mean}},y_{\text{target}})-\mathrm{MSE}(y_{\text{steer}},y_{\text{target}})}{\mathrm{MSE}(y_{\text{mean}},y_{\text{target}})}.$$
Second, we report the residual correlation $\mathrm{Corr}(y_{\text{steer}}-y_{\text{mean}},\,y_{\text{target}}-y_{\text{mean}})$. Third, for orthogonalization, the 512 training activation differences $D_i=h(X_i)-h(X_{0,i})$ are regressed on standardized visible features $Z=[a,c]$ through multi-output ridge $B=(Z^\top Z+\lambda I)^{-1}Z^\top D_c$, with $\lambda$ chosen by leave-one-out cross-validation over `logspace(-4,4,17)`. The two rows of $B$ span the activation directions linearly predictable from visible features; projecting $\delta=\mathrm{mean}(D)$ onto their orthogonal complement gives $\delta_\perp=(I-VV^\top)\delta$, where $V$ is an orthonormal basis of the row space of $B$. Fourth, besides the original DGP, two mirror formulas are run. The literal centered version `centered` (`hidden_abs`: $y=a(b-|b|)+\sqrt{2/\pi}\,a+c$; `hidden_quad`: $y=m(m+1)-a^2+c$) satisfies $E[y|a,c]=c$ but yields $c+0.798a$ and $c-a^2$ at $b=0$; an additional corrected zero-offset mirror `mirror` (`hidden_abs`: $y=a(b-|b|+\sqrt{2/\pi}\,b^2)+c$; `hidden_quad`: $y=ab(b^2-1)+c$) satisfies both $y(X_0)=c$ and $E[y|a,c]=c$. Validation records both the old MSE-selected $\alpha$ and the net-gain-selected $\alpha$.

---

## 3. Experimental Results and Mechanism Analysis

### 3.1 Baseline Task: $y=ab+c$

On the $y=ab+c$ baseline, end-to-end test $R^2$ is $0.99865\pm0.00105$ and MSE is $0.00265\pm0.00205$. Combining `fig_probe_ab_layers.png` and `fig_ab_v2_stages.png`, the linear-probe trajectory for $ab$ shows a clear three-stage rise: `E0` is near zero ($-0.012\pm0.042$), `E0→FD1` jumps by $+0.6079$ (positive in 20/20 seeds), `FD1→FD2` adds $+0.2429$, `FD2→FD3` stays flat ($+0.0032$), then `CA1/CA2` rises to $0.929/0.971$, and `L1–L7` stabilizes at $0.989\text{–}0.995$.

![5-seed baseline stage probes](../figures/fig_probe_ab_layers.png)

**5-seed baseline stage probes.** Layer-wise linear probe results from the early 5-seed script.

![20-seed stage-level linear probes and fingerprint ablation](../figures/fig_ab_v2_stages.png)

**20-seed baseline stage probes.** Stage readouts for `ab`, `y`, and raw-input components, plus the fingerprint ablation.

| Stage | $ab$ $R^2$ | $ab$ median | $z$ $R^2$ | `shuffled` |
| --- | --- | --- | --- | --- |
| E0 | $-0.012\pm0.042$ | $-0.015$ | $0.483\pm0.045$ | $-0.016$ |
| FD1 | $0.596\pm0.061$ | $0.595$ | $0.795\pm0.038$ | $-0.016$ |
| FD2 | $0.839\pm0.070$ | $0.849$ | $0.917\pm0.041$ | $-0.012$ |
| FD3 | $0.842\pm0.071$ | $0.865$ | $0.919\pm0.042$ | $-0.011$ |
| CA1 | $0.929\pm0.052$ | $0.943$ | $0.964\pm0.029$ | $-0.016$ |
| CA2 | $0.971\pm0.013$ | $0.974$ | $0.985\pm0.007$ | $-0.015$ |
| CA3 / L0 | $0.966\pm0.011$ | $0.971$ | $0.982\pm0.006$ | $-0.010$ |
| L1 | $0.989\pm0.009$ | $0.991$ | $0.994\pm0.005$ | $-0.011$ |
| L2 | $0.993\pm0.008$ | $0.996$ | $0.997\pm0.004$ | $-0.012$ |
| L7 | $0.995\pm0.006$ | $0.997$ | $0.998\pm0.003$ | $-0.011$ |
| LN | $0.985\pm0.016$ | $0.991$ | $0.994\pm0.007$ | $-0.012$ |

`fig_ab_v2_token.png` shows that at `FD1` the linear signal for $ab$ concentrates on `col1` and `col2`, both containing `{a,b}`, and `col2={a,b,fp}` ($0.585$) exceeds `col1={a,b,c}` ($0.079$). At `CA1`, all four feature tokens show a signal, and `FEAT_all` ($0.918\pm0.068$) exceeds `CLS_all` ($0.785\pm0.036$); by `CA2`, `CLS_all` ($0.965\pm0.023$) catches up with and exceeds `FEAT_all` ($0.922\pm0.047$).

![Token-level probes and column-aggregator subsets (ab+c)](../figures/fig_ab_v2_token.png)

**Baseline token-level probes and column-aggregator subsets.** Per-token readouts on feature tokens and CLS tokens.

`fig_ab_v2_controls.png` further shows: when the flattened `CA1/CA2` dimension 1536 equals the number of training rows, unregularized OLS severely overfits (test $R^2$ about $-53.43/-210.70$), while LOOCV Ridge is more robust. At `E0`, a 2-hidden-layer MLP reaches $0.975\text{–}0.985$ on tokens containing `{a,b}`, showing that early raw information remains readable through nonlinear probes. At `FD1`, `PCA-128` is near $0$, `PCA-256` is $0.419$, and `RP-256` is $0.369\pm0.034$, all below the full-dimensional Ridge value of $0.596$; at `L2/L7`, `PCA-128` reaches $0.977/0.989$, indicating a more compact mid-to-late subspace. With fingerprint disabled ($C=4\to3$), overall $R^2$ remains $0.99876\pm0.00079$; the `FD1` mean $0.228\pm0.921$ (median $0.443$) is strongly affected by a single outlier in seed 0 ($R^2=-3.639$, about $89\%$ of the test SSE).

![Probe complexity, subspace controls, raw baselines, and fingerprint ablation](../figures/fig_ab_v2_controls.png)

**Baseline complexity and subspace controls.** OLS/Ridge comparison, MLP and PCA/RP subspace probes, raw-input baselines, and fingerprint ablation.

| Stage | `within-fit` | `pooled-within` | `cross-fit` | `cross` within-group $\mathrm{corr}^2$ | Mean $\lVert\mathrm{bias}\rVert$ |
| --- | --- | --- | --- | --- | --- |
| FD1 | 0.581 ± 0.076 | 0.492 ± 0.009 | -2.283 ± 0.826 | 0.399 ± 0.020 | 1.37 |
| FD2 | 0.852 ± 0.044 | 0.708 ± 0.006 | -0.145 ± 0.435 | 0.603 ± 0.022 | 0.60 |
| FD3 | 0.856 ± 0.036 | 0.700 ± 0.004 | -56.026 ± 33.039 | 0.556 ± 0.048 | 6.34 |
| CA1 | 0.946 ± 0.020 | 0.869 ± 0.004 | -39.656 ± 27.906 | 0.599 ± 0.024 | 5.36 |
| CA2 | 0.971 ± 0.014 | 0.959 ± 0.001 | -1.293 ± 1.111 | 0.701 ± 0.013 | 1.13 |
| CA3 | 0.961 ± 0.022 | 0.921 ± 0.004 | 0.467 ± 0.203 | 0.777 ± 0.024 | 0.45 |
| L2 | 0.993 ± 0.007 | 0.988 ± 0.002 | 0.957 ± 0.004 | 0.974 ± 0.005 | 0.10 |
| L4 | 0.992 ± 0.008 | 0.988 ± 0.001 | 0.970 ± 0.007 | 0.982 ± 0.003 | 0.08 |
| L7 | 0.994 ± 0.007 | 0.991 ± 0.001 | 0.978 ± 0.007 | 0.987 ± 0.002 | 0.06 |
| LN | 0.983 ± 0.012 | 0.979 ± 0.002 | 0.966 ± 0.009 | 0.974 ± 0.005 | 0.06 |

![4-fold group cross-fit results for ab+c](../figures/fig_ab_crossfit.png)

**Baseline 4-fold group cross-fit results.** `within-fit`, `pooled-within`, and `cross-fit` $R^2$, within-group correlation, and bias.

`fig_ab_crossfit.png` shows that negative raw `cross-fit` $R^2$ at `FD1–CA2` comes mainly from a large fit-level offset $\|\mathrm{bias}\|$, while within-group $\mathrm{corr}^2$ remains $0.399\text{–}0.777$. From `L2` onward, raw `cross-fit` $R^2$ recovers to $0.957\text{–}0.978$ and within-group $\mathrm{corr}^2$ reaches $0.974\text{–}0.987$. In `fig_ab_taskvector.png`, the mean-difference direction cosine at `L0–L5` reaches $0.976\text{–}0.993$, while post-injection test MSE improvement is only about $+0.12\%\text{–}+0.16\%$, with no gain clearly above the noise floor.

![Task-vector steering for ab+c](../figures/fig_ab_taskvector.png)

**Baseline Task Vector steering.** Mean-difference direction geometry, validation $\alpha$ selection, and test MSE improvement.

### 3.2 Hidden and Cancelled Intermediates: `hidden_abs` and `hidden_quad`

For `hidden_abs` ($y = a(b-|b|) + c$), end-to-end test $R^2$ is $0.99755\pm0.00158$ and MSE is $0.00754\pm0.00527$. `fig_hidden_abs_stage.png` and `fig_hidden_abs_token.png` show that at `E0`, $f=a|b|$ and $y$ read $0.624$ and $0.549$, close to the raw-input linear baselines ($0.638$ and $0.560$, mainly from the linear $c$ and $a$ components). At `FD1–FD3`, the scores order as $f$ ($0.88\text{–}0.90$) $> y$ ($0.85\text{–}0.91$) $> ab$ ($0.66\text{–}0.82$); from `CA1` all three rise to $0.94\text{–}0.995$, and at `CA1` `CLS_all` ($0.975$) already exceeds `FEAT_all` ($0.906$).

![Stage-level probes (hidden_abs)](../figures/fig_hidden_abs_stage.png)

**`hidden_abs` stage probes.** Linear readouts of $f$, $ab$, $y$, and input components across 17 stages.

![Token-level probes (hidden_abs)](../figures/fig_hidden_abs_token.png)

**`hidden_abs` token-level probes.** Per-token readouts on feature tokens and CLS tokens in early stages.

In `fig_hidden_abs_crossfit.png`, raw `cross-fit` is mostly negative at `FD1–CA1` (`FD3` $ab$ is $-168.2$); at `L2`, $ab$ rises to $0.874$ and $y$ to $0.964$ (weight cosine $0.25\text{–}0.51$ throughout). In `fig_hidden_abs_taskvector.png`, under the old $y(X_0)$ baseline, injecting $\delta$ raises validation MSE improvement at `L0` to $29\text{–}33\%$ and test improvement to $+28.95\pm3.77\%$, consistent with the analytic conditional mean $E[y|a,c]=c-0.798a$. With the protocol unchanged and the baseline replaced by $y_{\text{mean}}$ (`fig_hidden_abs_taskvector_net.png`), the `L0` test net gain is $-7.67\pm5.06\%$, and `L2`, `L5`, `LN` reach $-17.8\%$, $-23.2\%$, $-47.9\%$; under net-$\alpha$ selection, residual correlation at `L0–L5` lies between $-0.039$ and $-0.026$. The orthogonalized direction $\delta_\perp$ also gives negative net gains (`L0` $-4.92\pm4.32\%$, `L2` $-15.4\%$, `L5` $-22.9\%$, `LN` $-47.8\%$), with residual correlation near zero. The literal `centered` formula $y=a(b-|b|+0.798)+c$ yields $y=c+0.798a$ at $b=0$, retains an apparent `L0` gain of $+28.2\%$ under the old baseline, and gives a net gain of $-8.8\%$. On the zero-offset `mirror` formula $y=a(b-|b|+\sqrt{2/\pi}\,b^2)+c$, which satisfies $y(X_0)=E[y|a,c]=c$, all test net gains across `L0–LN` lie within $\pm1.2\%$, and validation generally selects $\alpha=0$ (`fig_hidden_abs_taskvector_mirror_compare.png`). At `L0`, `random` and `shuffled` controls also reach $+15.5\%$ and $+20.0\%$ under the old baseline while giving net gains of $-28.2\%$ and $-21.3\%$.

![Cross-fit results (hidden_abs)](../figures/fig_hidden_abs_crossfit.png)

**`hidden_abs` cross-fit results.** `within-fit` / `pooled-within` / `cross-fit` and within-group correlation across stages.

![Task-vector steering (hidden_abs)](../figures/fig_hidden_abs_taskvector.png)

**`hidden_abs` Task Vector steering.** Old-baseline geometry, validation $\alpha$ selection, and test MSE improvement.

![Task-vector steering on the conditional-mean baseline (hidden_abs)](../figures/fig_hidden_abs_taskvector_net.png)

**`hidden_abs` net-gain evaluation.** Test net MSE improvement and residual correlation with $y_{\text{mean}}=c-0.798a$ for original $\delta$ and orthogonalized $\delta_\perp$ across sites.

![Mirror-DGP comparison (hidden_abs)](../figures/fig_hidden_abs_taskvector_mirror_compare.png)

**`hidden_abs` mirror-DGP comparison.** Old-baseline versus net-gain behavior for the literal `centered` and zero-offset `mirror` formulas across sites and directions.

For `hidden_quad` ($y = (ab)(ab+1) + c$), which includes the heavy-tailed quartic term $a^2b^2$, end-to-end test $R^2$ is $0.97384\pm0.01798$ and MSE is $0.30854\pm0.27598$; the raw full-quadratic baseline reads $0.562\pm0.078$ for $y$. `fig_hidden_quad_stage.png` and `fig_hidden_quad_token.png` show that at `E0`, means of $f$ and $y$ are inflated by a few seeds with LOOCV extrapolation and have large variance, while medians ($0.298$ and $0.409$) are more robust. At `FD1`, $f/y/ab$ read $0.848/0.866/0.552$; after `FD2`, $ab$ rises to $0.886\text{–}0.984$. At `CA1`, `FEAT_all` ($0.955$) exceeds `CLS_all` ($0.719$); at `CA2`, `CLS_all` ($0.972$) exceeds `FEAT_all` ($0.938$).

![Stage-level probes (hidden_quad)](../figures/fig_hidden_quad_stage.png)

**`hidden_quad` stage probes.** Stage readouts of $f$, $ab$, $y$, and input components under the heavy-tailed quartic target.

![Token-level probes (hidden_quad)](../figures/fig_hidden_quad_token.png)

**`hidden_quad` token-level probes.** Per-token readouts on feature tokens and CLS tokens.

In `fig_hidden_quad_crossfit.png`, cross-fit recovery is later: at `L2`, $ab$ is only $0.648$, rising to $0.866$ at `L4` and $0.934$ at `L7`. In `fig_hidden_quad_taskvector.png`, under the old $y(X_0)$ baseline, validation MSE improvement reaches $29.2\text{–}34.5\%$ and test improvement is about $+17\text{–}19\%$, with large dispersion across replicates; the visible conditional mean at $(a,0,c)$ is $c+a^2$, whose theoretical old-baseline MSE reduction ceiling of $30\%$ matches the validation improvement. Replacing the baseline by $y_{\text{mean}}=c+a^2$ (`fig_hidden_quad_taskvector_net.png`) gives an `L0` test net gain of $-3.66\pm10.90\%$ for $\delta$ and $-11.1\pm18.6\%$ for $\delta_\perp$, with `L2`/`L5`/`LN` net gains of $-2.3\%$/$-4.8\%$/$-28.7\%$ for $\delta$ (-1.1%/-8.9%/-29.0% for $\delta_\perp$); residual correlation stays mostly below $0.15$ in magnitude. The literal `centered` formula $y=m(m+1)-a^2+c$ gives $y=c-a^2$ at $b=0$, keeps an apparent `L0` old-baseline test improvement of $+0.62\pm20.52\%$, and yields a net gain of $-25.7\pm19.3\%$. The zero-offset `mirror` formula $y=ab(b^2-1)+c$ satisfies $y(X_0)=E[y|a,c]=c$, and all test net gains across sites and directions stay within $\pm1.2\%$ (`fig_hidden_quad_taskvector_mirror_compare.png`); `random`/`shuffled`/`negative` controls at `L0` likewise remain within this noise floor.

![Cross-fit (hidden_quad)](../figures/fig_hidden_quad_crossfit.png)

**`hidden_quad` cross-fit results.** Cross-fit trajectories recovering gradually in deep ICL stages.

![Task-vector steering (hidden_quad)](../figures/fig_hidden_quad_taskvector.png)

**`hidden_quad` Task Vector steering.** Old-baseline geometry, validation $\alpha$ selection, and test MSE improvement.

![Task-vector steering on the conditional-mean baseline (hidden_quad)](../figures/fig_hidden_quad_taskvector_net.png)

**`hidden_quad` net-gain evaluation.** Test net MSE improvement and residual correlation with $y_{\text{mean}}=c+a^2$ for original $\delta$ and orthogonalized $\delta_\perp$ across sites.

![Mirror-DGP comparison (hidden_quad)](../figures/fig_hidden_quad_taskvector_mirror_compare.png)

**`hidden_quad` mirror-DGP comparison.** Old-baseline versus net-gain behavior for the literal `centered` and zero-offset `mirror` formulas across sites and directions.

### 3.3 Context-Dependent Coefficients: $y=\alpha_{\text{ctx}}(ab)+\beta_{\text{ctx}}c$

For `context_coeff`, end-to-end test $R^2$ is $0.99829\pm0.00146$ and MSE is $0.00522\pm0.00383$. `fig_context_coeff_stage.png` and `fig_context_coeff_token.png` show that within a single seed, probe scores for `ab` and `alpha_ab` are identical, because $\alpha$ is constant within a fit. At `FD1`, $ab$ concentrates on `col2` ($0.595$); at `CA1`, `FEAT_all` ($0.940$) exceeds `CLS_all` ($0.817$); at `CA2`, `CLS_all` ($0.975$) overtakes `FEAT_all` ($0.936$).

![Stage-level probes (context_coeff)](../figures/fig_context_coeff_stage.png)

**`context_coeff` stage probes.** Stage readouts for `ab`, `alpha_ab`, `y`, and input components.

![Token-level probes (context_coeff)](../figures/fig_context_coeff_token.png)

**`context_coeff` token-level probes.** Per-token readouts on feature tokens and CLS tokens.

`fig_context_coeff_crossfit.png` reveals the subspace difference: at `L2`, cross-fit $R^2$ is only $0.454$ for bare $ab$, compared with $0.785$ for $\alpha ab$ and $0.856$ for the final output $y$ ($0.684/0.893/0.923$ at `L7`), showing stronger transfer of the $\alpha$-scaled output contribution and output subspace across context fits. In `fig_context_coeff_taskvector.png`, for the additive query $b=0$, $E[y|a,0,c]=\beta c$; the additive baseline already covers the visible $c$ component, and there is no additional conditional-mean shortcut. Validation selects $\alpha=0$ at `L0/L2/L5`, and the test change is about $-0.24\%$, within the noise floor.

![Cross-fit (context_coeff)](../figures/fig_context_coeff_crossfit.png)

**`context_coeff` cross-fit results.** Cross-fit transfer differences among bare `ab`, `alpha_ab`, and `y`.

![Task-vector steering (context_coeff)](../figures/fig_context_coeff_taskvector.png)

**`context_coeff` Task Vector steering.** Validation selects $\alpha=0$, and test changes stay within the noise floor.

### 3.4 Multi-Step Cascade and Noise Permutation: `cascade` and `noise`

For `cascade` ($u=ab,\ v=u+c,\ y=vd$), end-to-end test $R^2$ is $0.98440\pm0.00730$ and MSE is $0.03176\pm0.01523$. Combining `fig_cascade_stage.png` and `fig_cascade_token.png`, the readout of $v$ at `E0/FD1` is about $0.46\text{–}0.483$, close to the linear baseline using $c$ alone ($0.490$); $u$ rises to $0.411$ only at `FD2` (mainly on `col2={a,b,d}`). At `CA1–CA3`, both $u$ and $v$ are already high ($0.885\text{–}0.979$), while $y$ stays near $\approx 0.50$ (close to the $cd$ sub-term of the raw quadratic baseline at $0.488$) and jumps to $0.839/0.945$ only at `L1/L2`.

![Stage-level probes (cascade)](../figures/fig_cascade_stage.png)

**`cascade` stage probes.** Stage readouts for $u$, $v$, $y$, and input components.

![Token-level probes (cascade)](../figures/fig_cascade_token.png)

**`cascade` token-level probes.** Per-token readouts on feature tokens and CLS tokens.

`fig_cascade_crossfit.png` shows the cross-fit recovery order: $v$ earlier than $u$, and $u$ earlier than $y$ (at `L2`, raw `cross-fit` values are $0.499$, $-0.006$, and $0.779$; at `L7`, they reach $0.911$, $0.838$, and $0.947$). In `fig_cascade_taskvector.png`, setting $b=0$ makes the baseline $y=cd$; the additive baseline contains all visible components, with no additional conditional-mean shortcut. Validation selects $\alpha=0$, and the test improvement is about $-0.16\%$.

![Cross-fit (cascade)](../figures/fig_cascade_crossfit.png)

**`cascade` cross-fit results.** The $v \to u \to y$ cross-fit recovery order.

![Task-vector steering (cascade)](../figures/fig_cascade_taskvector.png)

**`cascade` Task Vector steering.** Validation selects $\alpha=0$, and test improvements stay within the noise floor.

For `noise` ($y=ab+c+0\cdot n_1+0\cdot n_2$), end-to-end test $R^2$ is $0.99863\pm0.00063$ in original column order and $0.99817\pm0.00066$ after column permutation [3,1,4,0,2]. Comparing `fig_noise_stage.png`, `fig_noise_stage_permuted.png`, `fig_noise_token.png`, and `fig_noise_token_permuted.png`, the zero-weight features $n_1,n_2$ stay at linear readability near $1.000$ from `E0` to `L7` (`L8/LN` drops slightly to $0.977\text{–}0.996$) and are not linearly filtered out; meanwhile, the `FD` stage still forms the $ab$ signal only on `{a,b}` co-occurrence tokens. In original order, layer-wide `FD1` $ab$ is $0.002$ (only `col3={a,b,n2}` is $0.137$), rising to $0.871$ at `FD2`; after permutation, layer-wide `FD1` rises to $0.561$ (`col1={a,b,n2}` is $0.555$, `col4={a,b,fp}` is $0.607$), and the two permutations reconverge after `L2` ($0.992$ and $0.988$).

![Stage-level probes (noise)](../figures/fig_noise_stage.png)

**`noise` stage probes (original order).** Linear readouts of zero-weight features, $ab$, and $y$ across all stages.

![Stage-level probes (noise, permuted input columns)](../figures/fig_noise_stage_permuted.png)

**`noise` stage probes (permuted columns).** Stage readouts after input-column permutation [3,1,4,0,2].

![Token-level probes (noise)](../figures/fig_noise_token.png)

**`noise` token-level probes (original order).** Per-token readouts under the original column order.

![Token-level probes (noise, permuted input columns)](../figures/fig_noise_token_permuted.png)

**`noise` token-level probes (permuted columns).** Per-token readouts and `{a,b}` co-occurrence localisation after column permutation.

`fig_noise_crossfit.png` and `fig_noise_taskvector.png` show that the cross-fit trajectory is close to the baseline (`L2` $ab$ is $0.958$); for steering, validation selects $\alpha$ of $0$ or $0.2$, and the test average is $+0.301\%$. At $\alpha=0$, replicates themselves fluctuate by about $\pm 0.9\%$, within the roughly $\pm 1\%$ noise floor.

![Cross-fit (noise)](../figures/fig_noise_crossfit.png)

**`noise` cross-fit results.** Cross-fit trajectories close to the baseline.

![Task-vector steering (noise)](../figures/fig_noise_taskvector.png)

**`noise` Task Vector steering.** Validation mostly selects $\alpha=0$ or $0.2$, and test changes stay within the noise floor.

| Formula | C | End-to-end $R^2$ | $ab$ or $u$ (FD1 / FD2) | $ab$ (CA2 / L2) | L2 cross-fit ($ab$ / $y$) | Task Vector behavior | Additive $b=0$ conditional-mean shortcut |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `ab_plus_c` | 4 | 0.99865 | 0.596 / 0.839 | 0.971 / 0.993 | 0.957 / — | `L0/L2` $\alpha \approx 0.2$, test +0.12% | None ($E[y\mid a,0,c]=c$) |
| `hidden_abs` | 4 | 0.99755 | 0.658 / 0.823 | 0.980 / 0.984 | 0.874 / 0.964 | `L0` old test +28.95%, net MSE $-7.67\%$; $\delta_\perp$ $-4.92\%$; `mirror` net gains within $\pm 1.2\%$ | Present: $c - 0.798a$ (old-baseline ceiling $\approx 31.8\%$) |
| `hidden_quad` | 4 | 0.97384 | 0.552 / 0.886 | 0.977 / 0.977 | 0.648 / 0.871 | `L0` old test +18.50%, net MSE $-3.66\%$; $\delta_\perp$ $-11.1\%$; `mirror` net gains within $\pm 0.7\%$ | Present: $c + a^2$ (ceiling 30%) |
| `context_coeff` | 4 | 0.99829 | 0.589 / 0.868 | 0.977 / 0.995 | bare `ab` 0.454; `αab` 0.785; `y` 0.856 | `L0/L2/L5` $\alpha=0$, test -0.24% | None (baseline $= \beta c$) |
| `cascade` | 5 | 0.98440 | `u` -0.019 / 0.411; `v` 0.483 / 0.704 | `u` 0.953 / 0.916; `v` 0.976 / 0.958 | `u` -0.006, `v` 0.499, `y` 0.779 | `L0/L2/L5` $\alpha=0$, test -0.16% | None (baseline $= cd$) |
| `noise` | 6 | 0.99863 (permuted 0.99817) | 0.002 / 0.871 (permuted 0.561 / 0.820) | 0.960 / 0.992 | 0.958 / 0.976 | `L0` $\alpha=0/0.2$, test +0.30% (within noise floor) | None (baseline $= c$) |

---

## 4. Core Conclusions

### 4.1 Reproduction of the Source Paper's Core Conclusions and Differences

* **Purpose**: Clarify how well this study reproduces the core conclusions of TTLG (Gupta et al., arXiv:2601.08181) on `TabPFN-3.5-fast`, where our focus and experimental settings differ from the source paper, and evaluate the mean-difference steering protocol from WCL Appendix G on the baseline and extended tasks.

* **Design**: Following TTLG's compositional-arithmetic and representation-probing approach, we run 17-stage layer-wise linear probes, feature-column and CLS-token probes, and 20-fit 4-fold grouped cross-fit tests on $y=ab+c$. In parallel, following the protocol in WCL Appendix G, we measure the activation mean difference $\delta$ between multiplicative inputs and the $b=0$ additive contrast (corresponding to $y=c$) and its steering behavior. WCL used TabPFN-2.5; this report ports the protocol to `TabPFN-3.5-fast` and extends it to all six tasks.

* **Observations**: On $y=ab+c$, the $ab$ linear probe is near $0$ at `E0`, rises to $0.596$ at `FD1`, $0.839$ at `FD2`, and $0.929/0.971$ at `CA1/CA2`, and stabilizes at $0.989\text{–}0.995$ in middle-to-late ICL layers. Early `FD1` signals concentrate on tokens containing `{a,b}` and then converge to CLS tokens at `CA1–CA2`. Cross-fit raw $R^2$ turns negative at `FD1–CA2` because of fit-level offsets, recovering to $0.957\text{–}0.978$ from `L2` onward. On the baseline and shortcut-free tasks, mean-difference $\delta$ injection gives test MSE improvements within the noise floor. Hidden tasks show $29\text{–}35\%$ validation improvement under the old $y(X_0)$ baseline; replacing the baseline with the analytic conditional mean makes net gains negative or within noise.

* **Conclusions**: The stage-wise and token-wise signal evolution, the `{a,b}` co-occurrence constraint, the convergence toward CLS, and the cross-fit stability of deep ICL layers corroborate TTLG's observations on gradual representation formation and cross-context subspace alignment. The mean-difference $\delta$ steering from WCL Appendix G and its conditional-mean evaluation controls are ported to `TabPFN-3.5-fast` and extended to all six tasks. Shortcut-free tasks show no significant stable test gain; the old-baseline gains on hidden tasks vanish under the conditional-mean baseline and zero-offset mirror DGPs. Intervention experiments require an evaluation baseline aligned with the visible conditional mean $E[y|a,c]$.

### 4.2 Reproducibility of the Intermediate-Learning Mechanism Across Arithmetic Formulas

* **Purpose**: Test whether the stage and token evolution pattern observed on the single formula $y=ab+c$ reproduces across different arithmetic structures such as hidden intermediates, varying coefficients, multi-step cascades, and zero-weight noise.

* **Design**: Under a unified model configuration and probe protocol, we run 20-seed 17-stage probes and token-level probes on six tasks: `ab_plus_c`, `hidden_abs`, `hidden_quad`, `context_coeff`, `cascade`, and `noise`.

* **Observations**: End-to-end test $R^2$ is high for all six tasks (`hidden_quad` $0.974$; the others $0.984\text{–}0.999$). The $ab$ linear probe at `E0` stays near $0$ on every task; `FD1–FD2` shows linear readability of $ab$ concentrated on tokens containing `{a,b}`; at `CA1–CA2` the signal spreads and converges from feature tokens to the 8 CLS tokens; and middle-to-late ICL $ab$ linear probes stabilize at $0.98\text{–}0.995$.

* **Conclusions**: Across diverse compositional arithmetic structures, the representation-evolution pattern "no early linear product signal $\rightarrow$ `FD1–FD2` forms a signal on `{a,b}` co-occurrence tokens $\rightarrow$ `CA1–CA2` converges toward CLS $\rightarrow$ high and stable in middle-to-late ICL" shows strong reproducibility.

### 4.3 Timing of Intermediate Computation Completion

* **Purpose**: Examine whether a high early linear readout at `FD1` means the model has generally completed multiplication at `FD1`, and how feature count, token grouping, and input-column order affect early readouts.

* **Design**: Combining the `C=6` `noise` task (with the `perm=[3,1,4,0,2]` input-column permutation control and the corrected `torch.roll` grouping semantics) and the `cascade` task, we compare layer-wide probes, single-token probes, and raw-input linear/quadratic baselines.

* **Observations**: In the original-order `C=6` `noise` task, layer-wide `FD1` $ab$ is $0.002$ (only `col3={a,b,n2}` is $0.137$), rising to $0.871$ only at `FD2`; after input-column permutation, layer-wide `FD1` rises to $0.561$. In `cascade`, `FD1` $u=ab$ is $-0.019$ (reaching $0.411$ at `FD2`), while $v=u+c$ reads $0.46\text{–}0.483$ at `E0/FD1`, close to the linear baseline using $c$ alone at $0.490$.

* **Conclusions**: High readouts at `FD1` apply only to some compositional arithmetic tasks. Early-stage readability depends on column count, token coverage structure, input-column order, and pre-existing linear components in the target; interpreting these readouts requires baseline comparisons.

### 4.4 Order and Independence of Intermediate Formation in the Multi-Step Cascade

* **Purpose**: Characterize the linear-decodability rhythm of intermediates and the final output in the three-step cascade $u=ab,\ v=u+c,\ y=vd$, together with their cross-fit recovery order and differences.

* **Design**: On `cascade`, we train 17-stage linear probes and token probes for $u$, $v$, and $y$, compare against the raw-input linear and full-quadratic baselines (especially the $cd$ sub-term), and run 20-fit 4-fold grouped cross-fit evaluation.

* **Observations**: At `CA1–CA3`, linear probes for $u$ and $v$ already reach $0.885\text{–}0.979$, while $y=vd$ stays near $\approx 0.50$ (close to the $cd$ sub-term of the quadratic baseline at $0.488$) and jumps to $0.839/0.945$ only at `L1–L2`. Cross-fit recovery orders as $v$ first, then $u$, then $y$ (for example, at `L2` raw `cross-fit` values are $0.499$, $-0.006$, and $0.779$; at `L7`, they reach $0.911$, $0.838$, and $0.947$).

* **Conclusions**: Multi-step cascade representations come into view in stages. Part of the linear readability of $y$ at `CA` relates to low-order terms such as $cd$; the full three-step interaction jumps markedly in linear probes only in early ICL (`L1–L2`), and different targets align across context fits at different speeds.

### 4.5 Methodological Cautions from Context Coefficients, Noise Features, and Task Vector Interventions

* **Purpose**: Analyze how context coefficients affect subspace transfer, how zero-weight noise features are retained or filtered in internal representations, and whether mean-difference $\delta$ steering gains on hidden-intermediate tasks persist under conditional-mean controls.

* **Design**: On `context_coeff`, compare cross-fit transfer of bare $ab$, $\alpha ab$, and $y$. On `noise`, track linear readability of $n_1,n_2$ across layers and trajectories before and after column permutation. On all six tasks, run 3-replicate mean-difference $\delta$ steering. For `hidden_abs` and `hidden_quad`, keeping the support set, $b=0$ query, and $\alpha\delta$ injection unchanged, add four controls: analytic conditional-mean baseline with net MSE improvement, residual correlation, visible-feature-orthogonalized $\delta_\perp$, and centered and zero-offset mirror DGPs.

* **Observations**: On `context_coeff` at `L2`, cross-fit $R^2$ is $0.454$ for bare $ab$, compared with $0.785$ for $\alpha ab$ and $0.856$ for $y$. On `noise`, the linear probe scores of $n_1,n_2$ through `L7` stay near $1.000$, while the `FD` stage still forms the $ab$ signal only on `{a,b}` co-occurrence tokens; after `L2`, original-order and permuted trajectories are basically identical. Under the old $y(X_0)$ baseline, `hidden_abs` and `hidden_quad` show $29\text{–}35\%$ validation gains; with the conditional-mean baseline, test net MSE improvement becomes negative (`hidden_abs` `L0` $-7.67\pm5.06\%$, $\delta_\perp$ $-4.92\pm4.32\%$, `L5/LN` down to about $-23\%$ and $-48\%$; `hidden_quad` `L0` $-3.66\pm10.90\%$, $\delta_\perp$ $-11.1\pm18.6\%$), residual correlation stays mostly below $0.15$ in magnitude, and visible-feature ridge orthogonalization removes only $4\text{–}30\%$ of the squared $\delta$ norm (leave-one-out $R^2$ $0.002\text{–}0.054$). The literal centered formulas satisfy $E[y|a,c]=c$ but keep $y(X_0)=c+0.798a$ or $c-a^2$, so they show apparent old-baseline gains; the corrected zero-offset mirror tasks satisfy $y(X_0)=E[y|a,c]=c$ and yield net gains within $\pm1.2\%$ for all sites and directions. The other four shortcut-free tasks mostly select $\alpha=0$ or close to $0$ on validation, with test changes within the roughly $\pm 1\%$ noise floor.

* **Conclusions**: Context coefficients mainly act on the output contribution and the output subspace, and the bare-$ab$ direction has weak cross-context generality. Zero-weight noise features remain clearly linearly readable across layers while participating in effective-interaction readouts through co-occurrence and aggregation mechanisms. With the protocol unchanged, replacing the $y(X_0)$ baseline by the analytic conditional mean $y_{\text{mean}}=E[y|a,c]$ removes the apparent steering gains on hidden tasks; those gains reflect shifts in the visible conditional mean, and injected directions show no measurable causal recovery of sample-level hidden-intermediate residuals.

---

## 5. Limitations and Future Work

### 5.1 Limitations

* **Distinction between linear decodability and causal mechanism**: Linear probes indicate whether linearly extractable information exists in a stage's representation; whether the forward computation causally depends on that direction requires intervention experiments. The fact that an MLP probe at `E0` reaches $0.975\text{–}0.985$ also shows that raw information can be extracted through nonlinear transformations.

* **Token-grouping shifts and a single column permutation**: The `torch.roll` shift $-(1,2,4)$ makes most tokens cover 3 of 4 columns with overlap when `C=4`. The `noise` task tests only a single column permutation `perm=[3,1,4,0,2]`; multiple permutations are still needed to separate the effects of token position, fingerprint slot, and internal shuffle random state.

* **Experimental settings and statistical-power boundary**: Experiments focus on `TabPFN-3.5-fast` (`n_estimators=1`, `random_state=42`, Fingerprint ON) with independent standard-normal inputs. Cross-fit uses 4-fold grouped cross-validation; early raw `cross-fit` $R^2$ is strongly affected by $\|\mathrm{bias}\|$, and high-dimensional Ridge weight cosine is affected by non-uniqueness of solutions. Steering has only 3 replicates with 256 test rows (at $\alpha=0$, `noise` shows about $\pm 0.9\%$ replicate-to-replicate fluctuation). Net gains, $\delta_\perp$, and mirror controls on hidden tasks exclude the visible conditional-mean shortcut, yet the ridge orthogonalization removes only linearly visible directions, and the null result on a single checkpoint remains bounded by sample size.

### 5.2 Future Work

* **Intervention designs without conditional-mean confounding**: The four controls (analytic conditional-mean baseline, residual correlation, visible-feature-orthogonalized $\delta_\perp$, and zero-offset mirror tasks) have been completed on `hidden_abs` and `hidden_quad`; sample-level causal recovery remains negative or within the noise floor. Future work can apply the same evaluation protocol to more hidden formulas and other interventions such as activation patching, and estimate minimum detectable effects with larger samples and multiple seeds.

* **Activation patching and circuit localisation**: Under dual forward passes on $X$ and $X_{\text{add}}$, apply activation patching and ablation to key stages, tokens, or CLS blocks to test the $y$ representation that jumps at `L1/L2` in `cascade` and the location carrying $\alpha$ modulation in `context_coeff`.

* **Multiple permutations and task generalisation**: Increase the number of input-column permutations, add `FEATURE_SHIFT_METHOD` controls, and extend to more deeply nested formulas, different noise levels, non-Gaussian/correlated features, and real tabular datasets to test the scope of stage timing and cross-fit recovery patterns.

---

## 6. Reproduction Experiments and Artifact Index

* **Chinese experiment documents**: [实验文档_从激活恢复ab_改进实验.md](../docs/实验文档_从激活恢复ab_改进实验.md), [实验文档_从激活恢复ab.md](../docs/实验文档_从激活恢复ab.md), [实验文档_公式复原.md](../docs/实验文档_公式复原.md), [实验文档_隐藏抵消_abs.md](../docs/实验文档_隐藏抵消_abs.md), [实验文档_隐藏抵消_quad.md](../docs/实验文档_隐藏抵消_quad.md), [实验文档_上下文系数.md](../docs/实验文档_上下文系数.md), [实验文档_多步级联.md](../docs/实验文档_多步级联.md), and [实验文档_噪声冗余.md](../docs/实验文档_噪声冗余.md).
* **Scripts and result files**: [`../experiments/ab_plus_c/`](../experiments/ab_plus_c) (`probe_ab_activation.py`, `probe_ab_v2.py`, `probe_ab_crossfit.py`, `probe_ab_taskvector.py`, `repro_formula.py`, and corresponding JSON files) and the five folders under [`../experiments/`](../experiments): `hidden_abs`, `hidden_quad`, `context_coeff`, `cascade`, and `noise` (each with `experiment_suite.py`, `config.json`, `results_probe.json`, `results_crossfit.json`, `results_taskvector.json`; `noise` also has `results_probe_permuted.json`; `hidden_abs` and `hidden_quad` also have `results_taskvector_centered.json` and `results_taskvector_mirror.json`, generated by `--taskvector` and `--mirror`, with `--all` running everything). Model weights are specified by the environment variable `TABPFN_MODEL_PATH` (default `tabpfn-v3.5-fast-20260909.safetensors`).
* **Architecture diagram and experiment figures**: [`fig_model_architecture.png`](../figures/fig_model_architecture.png) (the earlier detailed architecture diagram [`fig_tabpfn_v3_5_architecture.png`](../figures/fig_tabpfn_v3_5_architecture.png) is retained), [`fig_probe_ab_layers.png`](../figures/fig_probe_ab_layers.png), [`fig_ab_v2_stages.png`](../figures/fig_ab_v2_stages.png), [`fig_ab_v2_token.png`](../figures/fig_ab_v2_token.png), [`fig_ab_v2_controls.png`](../figures/fig_ab_v2_controls.png), [`fig_ab_crossfit.png`](../figures/fig_ab_crossfit.png), [`fig_ab_taskvector.png`](../figures/fig_ab_taskvector.png), variant figures `fig_{hidden_abs,hidden_quad,context_coeff,cascade,noise}_{stage,token,crossfit,taskvector}.png`, `fig_noise_{stage_permuted,token_permuted}.png`, and the added hidden-task task-vector figures `fig_hidden_{abs,quad}_taskvector_{net,centered,net_centered,mirror,net_mirror,mirror_compare}.png`.
* **Chinese version**: [report_zh.md](report_zh.md).
