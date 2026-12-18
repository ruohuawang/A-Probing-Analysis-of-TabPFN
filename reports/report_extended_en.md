# Supplementary Report on TabPFN-3.5-fast Internal Representations: Experiments A–E and Basic Inference Controls

> **Language / 语言:** **English (current)** · [简体中文](report_extended_zh.md) · [Main report (English)](report_en.md) · [README English](../README.md)

## Abstract

This supplementary report follows the main report's model checkpoint, synthetic Gaussian data protocol, and statistical conventions to complete five extended experiment packages (A–E) and two basic inference controls. It summarizes results from 20 DGP seeds or 20 support-set fits using means, standard deviations, 95% confidence intervals, and per-seed and per-fit evidence.

Experiment A shows a linear probe $R^2$ of $-0.031$ for $ab$ at `E0`, while quadratic-kernel and two MLP probes reach $0.996$, $0.980$, and $0.982$. `FD1` raises the linear readout to $0.601$ and lowers the nonlinear gain from $1.026$ to $0.388$; linear and nonlinear probes converge after `CA2`. Experiment B shows that linear readout at `CA2` in `cascade` mainly covers low-order terms $u$, $v$, and $cd$ ($R^2$ $0.953$, $0.976$, and $0.982$), while $abd$, which requires a product of three terms, reaches only $0.120$ and rises to $0.878$ at `L2`. The squared term $q^2$ in `hidden_quad` becomes linearly decodable after `FD1`, and the MLP probe has higher error than the linear probe in the largest $|ab|$ quartile. Experiment C shows that switching label coefficients on a fixed query set shifts query activations from `FD1` through `CA2` by roughly $10\%$–$20\%$; pairwise CKA remains above $0.97$, while direct cross-context linear transfer is strongly negative because the coordinate system changes. After entering the ICL stages, same-sign contexts recover transfer with depth, opposite-sign contexts have opposing readout directions, and prediction differences follow true label differences with slope about $0.99$. Experiment D shows that cross-fit linear readout of the final output is below within-fit from `FD1` through `CA2`, reaches $0.817$ to $0.990$ at `L2`, and reaches $0.939$ to $0.997$ at `L7`. Representation CKA stays above $0.96$ in five tasks and drops to $0.558$ at `L7` for `context_coeff`. A principal-subspace test at 95% cumulative squared singular-value energy gives $\mathrm{sim}(S_{\alpha ab},S_y)>\mathrm{sim}(S_{ab},S_y)$ at `FD1` through `CA2`, with differences of $0.037$ to $0.064$ and 200-resample 95% intervals above zero; the intervals include zero at `L2` and `L7`. Experiment E shows that column permutation changes `FD1` linear $R^2(ab)$ between $-0.043$ and $0.563$, class differences vanish by `L2` and the output layer, and end-to-end $R^2(y)$ stays between $0.9976$ and $0.9988$ across all 960 runs. Fingerprint ablation and duplicate support rows mainly change row-level internal representations and have little effect on accuracy. Support-row permutation keeps stage-wise relative activation changes below $0.003$ and yields a mean absolute prediction change of $0.00098$; increasing query batch size from 1 to 2048 produces a maximum prediction change of $0.0052$. The report closes by integrating the experimental findings and stating the scope limits imposed by synthetic data, one checkpoint, finite seeds, linear readouts, and subspace thresholds.

---

## 1. Introduction and Scope

The main report established stage-wise linear probe baselines, token semantics, cross-fit error decomposition, and Task Vector interventions on `TabPFN-3.5-fast` for six synthetic compositional arithmetic tasks. This supplementary report adds five methodologically focused experiment packages (A–E) and two basic inference controls under the same checkpoint, data protocol, and statistical conventions. Each package isolates one question:

* **Experiment A (probe complexity and representation geometry)**: Is multiplicative information absent at `E0`, or present but not linearly decodable? We compare linear, polynomial-kernel, and two MLP probes under identical train/test splits and add token-level, raw-input, and capacity/regularization controls.
* **Experiment B (low-order term stripping in the cascade task)**: Does the moderate linear readout of $y$ at `CA` stages come from the full cubic interaction $abd$, or only from lower-order subterms such as $cd$? We decompose targets into $u,v,cd,abd$ and the residual, and on `hidden_quad` compare linear/MLP readouts with error structure across $|ab|$ quartiles.
* **Experiment C (fixed query, switched label context)**: Are representations driven by input features, or do they change with label context? We fix the query inputs and model random state while changing only the support-set label coefficient $\alpha\in\{1,2,-1\}$, then compare stage-wise activations, CKA, probe transfer, and mean-difference directions.
* **Experiment D (cross-fit representation alignment)**: Do models fitted on independent context sets use shared computational subspaces? For six tasks we run 20 independent context fits and compare within-fit, pooled-within, 4-fold cross-fit, affine calibration, and pairwise alignment metrics.
* **Experiment E (feature permutation and fingerprint ablation)**: How sensitive are early representations to column position, redundant variables, and the actual internal feature grouping? We classify all 120 column permutations by the actual internal grouping, select 24 representative permutations, scan them under fixed and shuffled `FEATURE_SHIFT_METHOD`, and run a fingerprint 2×2 ablation plus a duplicate-support-row test.

The two basic controls in Section 8 check **support-row order invariance** (10 paired row permutations) and **query-batch composition** (singleton versus batches of 32, 256, and 2048 queries). All numbers are taken from JSON result files; figures are generated by one script, and the text reports means, standard deviations, 95% confidence intervals, and per-fit/per-seed evidence where relevant.

---

## 2. Unified Protocol, Implementation, and Pre-checks

### 2.1 Model, inference configuration, and metadata

All experiments load the `TabPFN-3.5-fast` checkpoint (`tabpfn-v3.5-fast-20260909.safetensors`, SHA256 `14e0b81285bca7a6d1ef121169f27f651f76dff49cad6c0b8779d5c836018550`) through `TabPFNRegressor` from `tabpfn==10.3.0` on an RTX 4060 with `n_estimators=1` and `random_state=42`. The main configuration enables the row-hash fingerprint feature (`FINGERPRINT_FEATURE=True`) and sets `FEATURE_SHIFT_METHOD="shuffle"`; Experiment E additionally compares `FEATURE_SHIFT_METHOD=None` (fixed internal order) with `FEATURE_SHIFT_METHOD="shuffle"` (internal column permutation with fixed random seed 42). Model initialization, preprocessing steps, hook tensor shapes and statistics, module names, DGP hashes, and probe parameters are saved in `experiments/extended/results/metadata.json`.

Unless stated otherwise, input features are i.i.d. $\mathcal N(0,1)$, the support set has $n_{\text{ctx}}=512$ rows, the query set has $n_{\text{query}}=2048$ rows, and the column count is $C=d+1$ including the fingerprint column. Each DGP seed $s\in\{0,\dots,19\}$ uses `np.random.default_rng(1000+s)` for the shared support/query sample; probe train/test rows are `make_split(2048, s, 0.25)` (1536 train, 512 test).

### 2.2 Forward hooks, feature grouping, and token semantics

The 17 hooked stages are `E0` (group embedding), `FD1–FD3` (feature distribution embedder layers), `CA1–CA2` (column aggregator block outputs), `CA3` (column aggregator output LayerNorm), `L0` (input of the first ICL block), `L1–L8` (ICL block outputs), and `LN` (output normalization). In `tabpfn==10.3.0`, `_group_feature_cols` uses `torch.roll` shifts $2^i\ (i=0,1,2)$, so token $j$ covers internal columns $(j+1,j+2,j+4)\bmod C$. For $C=4$ ($d=3$ with fingerprint ON), the `shuffle` internal order is `['fp','c','a','b']`; token $j=1$ covers `{a,b,c}` and token $j=2$ covers `{b,fp,a}`, matching the main report. For $C=6$ ($d=5$) and for fixed/shuffled settings, Experiment E re-reads the `ShuffleFeaturesStep` random state from the actual model, reconstructs the internal column order, and saves the feature-name-to-token mapping; token identities are never inferred from raw column indices alone.

### 2.3 Probes and statistical inference

Experiment A compares four probes sharing the 1536/512 split, with regularization selected inside the training set:

* **P0 linear ridge**: features centered on the training mean and scaled by training RMS; closed-form SVD solution with $\alpha$ selected by closed-form leave-one-out cross-validation (LOOCV) over a 19-point grid $\{10^{-5},10^{-4},\dots,10^{4}\}$;
* **P1 polynomial-kernel ridge**: $K(x,x')=(x^\top x'/d+1)^2$ on standardized features; eigendecomposition of the kernel matrix with LOOCV $\alpha$;
* **P2/P3 MLP probes**: one hidden layer $(64)$ or two hidden layers $(64,32)$, GELU activations, AdamW (learning rate $3\times10^{-3}$, weight decay $10^{-2}$), 15% internal validation split for early stopping, up to 180 epochs; the main experiment averages three probe initialization seeds and records train/validation/test $R^2$ for each run.

For the nonlinear gain $\Delta R^2(ab)$ in Experiment A we use a two-level bootstrap: resample DGP fits in the outer layer and test rows within selected fits in the inner layer (400 replicates, 95% percentile interval). Other experiments report per-seed values with mean, standard deviation, median, and 95% confidence interval; cross-fit results are summarized by task across fits and folds.

### 2.4 Design summary of experiment packages and controls

* **Experiment A**: main task `ab_plus_c`, stages `E0, FD1, FD2, CA2, L2, L7`, targets $t\in\{a,b,c,ab,y-c,y\}$; all-stage linear probes (17 stages), token objects `col_abc`, `col_abfp`, `FEAT_all`, `CLS_all`, `L2-full`, raw-input linear/explicit quadratic/MLP baselines, and a 3-seed MLP capacity and weight-decay sweep.
* **Experiment B**: for `cascade`, targets $u=ab,\ v=u+c,\ cd,\ abd=a\cdot b\cdot d,\ y=v\cdot d$ and residual $y-cd=abd$ at stages `E0, FD1, FD2, CA1, CA2, L2, L4, L7`, with raw degree-1/2/3 polynomial ridge baselines and a nested comparison of $\mathrm{Ridge}(X_{\deg2})$ versus $\mathrm{Ridge}([X_{\deg2},h_s])$; for `hidden_quad`, targets $m=ab,\ q^2=a^2b^2,\ f=q^2+m,\ y=f+c$ and $c$ at stages `E0, FD1, FD2, CA2, L2, L4, L7`, reporting $R^2$, Spearman correlation, MAE, error IQR, and binned MAE/bias by $|ab|$ quartiles.
* **Experiment C**: inputs and queries are fixed per seed; only the support labels switch to $y_s=\alpha_s ab+c$ ($\alpha_s\in\{1,2,-1\}$, coefficient of $c$ fixed at 1). We refit for each context, capture all 17 stages, verify that the internal feature order is identical across contexts, and record paired relative activation changes, linear CKA, mean-difference versus probe-weight cosines, cross-context ridge probe transfer (target $ab$ and source output $y_s$), and paired output-difference regressions.
* **Experiment D**: six tasks each receive 20 independent fits (context seeds 100–119; query inputs shared across fits within a task; fixed split seed 42) at stages `FD1, FD2, CA2, L2, L7`. Each fit contributes a within-fit probe on standardized activations, its training covariance and cross terms for a pooled-within head, and a 4-fold grouped cross-fit (fold seed 4242, 5 held-out fits per fold) with shared-head evaluation. Affine calibration fits either a scale-only factor or scale plus bias on the first half of each held-out fit's test rows and evaluates on the second half. Pairwise alignment uses linear CKA, SVCCA/CCA on top 32 PCs, mean cosine of principal angles for top-32 PCA subspaces, and probe-weight cosine across all 190 fit pairs; `context_coeff` additionally compares 20-fit probe-weight subspaces with a 200-replicate resampling bootstrap of the subspace-similarity difference.
* **Experiment E**: `noise` task $y=ab+c+0n_1+0n_2$ with $d=5$ and $C=6$. The actual internal orders for fixed and shuffled shifts are read from the model; all $5!=120$ external permutations are classified by actual token grouping and structural features; 24 permutations are greedily selected to cover the joint structural combinations (forcing the identity `[0,1,2,3,4]` and the existing control `[3,1,4,0,2]`). The main scan runs 24 permutations × 20 seeds × 2 shift settings; each condition reports linear-probe $R^2(ab)$ at `FD1/FD2/CA2/L2` and final prediction $R^2(y)$. The fingerprint 2×2 compares `{ON, OFF} × {identity, random permutation [3,0,4,1,2]}`. The duplicate-row test appends exact copies of 10% randomly selected support rows (512 → 563 rows) and compares stage-wise relative activation changes and prediction changes for fingerprint ON versus OFF.
* **Basic controls**: the support-row order test permutes $(x_i,y_i)$ pairs with 10 random row permutations per seed, captures all 17 stages, and computes relative activation changes and absolute prediction changes. The query-batch test fixes $x_*=X_0$ and places it first in batches of size $[1,32,256,1024,2048]$ sharing the same fitted context, then compares its activations and prediction.

---

## 3. Experiment A: Probe Complexity and Representation Geometry

### 3.1 Question and design

Experiment A uses the `ab_plus_c` task ($y=ab+c$) to test whether the product information at `E0` is decodable by nonlinear probes and how `FD1` changes linear readability. The four probes share one query split (1536 training rows, 512 test rows, 20 DGP seeds) and targets $a,b,c,ab,y-c,y$. The main stages are `E0, FD1, FD2, CA2, L2, L7`; linear probes are additionally computed on all 17 stages, and the same probe families are evaluated on token-level objects and raw inputs. MLP capacity and weight-decay controls run on `E0, FD1, FD2, L2` with 3 DGP seeds and 3 probe initialization seeds.

### 3.2 Stage-wise probe curves and nonlinear gain

![Experiment A test R² curves of the four probe families at the main stages](../figures/fig_ext_a_probe_curves.png)

**Figure A1.** Test $R^2$ of linear, polynomial-kernel, one-hidden-layer MLP, and two-hidden-layer MLP probes on targets $ab$ and $y$ across six stages of `ab_plus_c` (mean and 95% confidence interval over 20 seeds). Grey reference lines show the raw-input linear and polynomial baselines.

Table A1 lists the mean test $R^2$ of the four probes at the six stages (per-seed values and 95% intervals appear in the result JSON and Figure A1). The linear targets $a,b,c$ stay near $1.000$ across all stages and probes (the lowest value is $0.999$ for linear at `L7`), showing that each stage retains linear information about the original variables.

| Stage | Linear $ab$ | Poly-2 $ab$ | MLP-1 $ab$ | MLP-2 $ab$ | Linear $y$ | Poly-2 $y$ | MLP-1 $y$ | MLP-2 $y$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `E0` | $-0.031$ | $0.996$ | $0.980$ | $0.982$ | $0.493$ | $0.998$ | $0.988$ | $0.985$ |
| `FD1` | $0.601$ | $0.989$ | $0.977$ | $0.988$ | $0.803$ | $0.994$ | $0.986$ | $0.988$ |
| `FD2` | $0.852$ | $0.992$ | $0.977$ | $0.987$ | $0.927$ | $0.996$ | $0.987$ | $0.991$ |
| `CA2` | $0.974$ | $0.992$ | $0.972$ | $0.987$ | $0.987$ | $0.996$ | $0.979$ | $0.990$ |
| `L2` | $0.994$ | $0.997$ | $0.988$ | $0.992$ | $0.997$ | $0.999$ | $0.992$ | $0.995$ |
| `L7` | $0.995$ | $0.998$ | $0.993$ | $0.995$ | $0.997$ | $0.999$ | $0.997$ | $0.998$ |

The `E0` linear $ab$ probe gives $-0.031$ (95% CI half-width $0.023$), the polynomial-kernel probe gives $0.996$ ($0.002$), and the two MLP probes give $0.980$ ($0.005$) and $0.982$ ($0.005$). At `FD1`, linear $ab$ rises to $0.601$ ($0.035$), while the polynomial-kernel and two MLP probes reach $0.989$, $0.977$, and $0.988$, remaining at the `E0` nonlinear level. Linear readability then rises to $0.852$ ($0.017$) at `FD2`, $0.974$ ($0.005$) at `CA2`, and $0.994$ ($0.001$) at `L2`; the nonlinear ceiling stays between $0.97$ and $0.998$. The target $y-c$ yields probe values identical to $ab$ at every entry, confirming the label algebra and probe implementation; the linear reading of $y$ at `E0` is $0.493$, close to the raw-input linear baseline of $0.501$.

![Experiment A nonlinear-minus-linear gains with two-level bootstrap intervals](../figures/fig_ext_a_delta_bootstrap.png)

**Figure A2.** Per-seed mean and two-level bootstrap (400 replicates) 95% intervals of $\Delta R^2(ab)=R^2_{\text{nonlinear}}-R^2_{\text{linear}}$ on `ab_plus_c`.

Figure A2 shows the nonlinear minus linear gain $\Delta R^2(ab)$. At `E0`, the mean gains for the polynomial kernel, MLP-1, and MLP-2 are $1.026$ (95% interval $[0.989, 1.083]$), $1.013$ ($[0.982, 1.076]$), and $1.014$ ($[0.976, 1.064]$); at `FD1` they fall to $0.388$, $0.379$, and $0.389$; at `FD2` to $0.140$, $0.129$, and $0.137$. At `CA2` the three gains are $0.018$ ($[0.013, 0.026]$), $0.002$ ($[-0.006, 0.011]$), and $0.015$ ($[0.008, 0.024]$). At `L2` and `L7` every gain has absolute value at most $0.005$. Nonlinear product information is already decodable at `E0`, and `FD1` and later stages progressively lower the difficulty of linear decoding until nonlinear and linear probes converge.

### 3.3 Token-level controls and raw-input baselines

![Experiment A token-level objects and raw-input baselines](../figures/fig_ext_a_token_raw.png)

**Figure A3.** Test $R^2$ of the four probes on token-level objects at `E0`, `FD1`, and `FD2` (`col{a,b,c}` is internal column $j=1$; `col{a,b,fp}` is $j=2$), on `FEAT_all` and `CLS_all` at `CA2`, and on the full `L2` representation. The dotted line marks the raw-input linear baseline.

Table A2 reports test $R^2$ for token-level and full-layer objects. At `E0`, `col{a,b,c}` reaches $0.993$ with the polynomial kernel and $0.979$ with MLP-1 while its linear probe gives $-0.004$; `col{a,b,fp}`, which omits $c$, is likewise nonlinearly readable (polynomial kernel $0.967$, MLP-2 $0.981$) with a linear probe of $-0.006$. The linear increase at `FD1` is concentrated in `col{a,b,fp}` ($0.614$), while `col{a,b,c}` gives $0.138$. At `FD2` the two token linear readings rise to $0.714$ and $0.783$; at `CA2`, `FEAT_all` and `CLS_all` reach $0.926$ and $0.970$; the full `L2` representation reaches $0.994$.

| Stage and token | Linear $ab$ | Poly-2 $ab$ | MLP-1 $ab$ | MLP-2 $ab$ | Linear $y$ | Poly-2 $y$ | MLP-1 $y$ | MLP-2 $y$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `E0` `col{a,b,c}` | $-0.004$ | $0.993$ | $0.979$ | $0.990$ | $0.485$ | $0.997$ | — | — |
| `E0` `col{a,b,fp}` | $-0.006$ | $0.967$ | $0.922$ | $0.981$ | $-0.005$ | $0.400$ | — | — |
| `FD1` `col{a,b,c}` | $0.138$ | $0.984$ | $0.984$ | $0.991$ | $0.568$ | $0.991$ | — | — |
| `FD1` `col{a,b,fp}` | $0.614$ | $0.953$ | $0.911$ | $0.978$ | $0.259$ | $0.330$ | — | — |
| `FD2` `col{a,b,c}` | $0.714$ | $0.985$ | $0.938$ | $0.962$ | $0.856$ | $0.992$ | — | — |
| `FD2` `col{a,b,fp}` | $0.783$ | $0.971$ | $0.905$ | $0.941$ | $0.350$ | $0.385$ | — | — |
| `CA2` `FEAT_all` | $0.926$ | $0.989$ | $0.971$ | $0.986$ | $0.964$ | $0.994$ | — | — |
| `CA2` `CLS_all` | $0.970$ | $0.997$ | $0.982$ | $0.992$ | $0.985$ | $0.998$ | — | — |
| `L2` full | $0.994$ | $0.997$ | $0.988$ | $0.992$ | $0.997$ | $0.999$ | — | — |

Raw-input baselines (mean over 20 seeds) give $R^2(ab)=-0.005$ for the linear model, $1.000$ for the polynomial-kernel and explicit quadratic models, and $0.975$ and $0.995$ for MLP-1 and MLP-2. For $y$, the raw linear $R^2$ is $0.501$ and the nonlinear probes range from $0.985$ to $1.000$. The `E0` nonlinear readings are consistent with the raw-input quadratic baseline, showing that the product can be recovered from raw inputs by a nonlinear function. In Table A2, the `FD1` linear reading for $y$ is $0.568$ on `col{a,b,c}` and $0.259$ on `col{a,b,fp}`; the former contains the linear component of $c$.

### 3.4 Capacity, regularization, and generalization controls

![Experiment A capacity sweep and weight decay](../figures/fig_ext_a_generalization.png)

**Figure A4.** Left: test $R^2(ab)$ of six MLP structures at `E0, FD1, FD2, L2`. Right: training, validation, and test $R^2$ of the `E0` width-64 one-layer probe at weight decay $0, 0.01, 0.1$.

Across six configurations spanning widths $32, 64, 128$ and one or two hidden layers, test $R^2(ab)$ lies between $0.978$ and $0.982$ at `E0`, with training values of $0.999$ to $1.000$ and internal validation values of $0.988$ to $0.991$. The test range is $0.973$ to $0.988$ at `FD1`, $0.971$ to $0.984$ at `FD2`, and $0.985$ to $0.992$ at `L2`. For the main probes at `E0`, the training, validation, and test means are $0.980$, $0.985$, and $0.980$ for MLP-1 and $0.982$, $0.986$, and $0.982$ for MLP-2, with a training-test gap of about $0.018$. At `E0`, weight decay $0$, $0.01$, and $0.1$ all produce a test $R^2$ of $0.978$ and validation values of $0.987$ to $0.988$. Larger hidden widths or additional layers bring no clear test gain, and the MLP readings do not show the overfitting pattern of a large-capacity probe.

### 3.5 All-stage linear trajectory and conclusions from Experiment A

![Experiment A linear probes across all 17 stages](../figures/fig_ext_a_allstages.png)

**Figure A5.** Linear-probe test $R^2$ for $ab,y,a,b,c$ across 17 stages (mean over 20 seeds).

The all-stage linear $ab$ trajectory is: `E0` $-0.031$, `FD1` $0.601$, `FD2` $0.852$, `FD3` $0.853$, `CA1` $0.939$, `CA2` $0.974$, `CA3` $0.969$, `L0` $0.969$, `L1` $0.988$, `L2` $0.994$, `L4` $0.993$, `L7` $0.995$, `L8` $0.991$, and `LN` $0.984$. The linear $y$ trajectory rises from $0.493$ at `E0` to $0.803$ at `FD1`, $0.927$ at `FD2`, $0.987$ at `CA2`, and $0.997$ at `L2`; $a,b,c$ remain above $0.993$ throughout.

These results support an interpretation in which nonlinear information is already present at `E0` and `FD1` changes the representation geometry: product information at `E0` can be recovered accurately by quadratic-kernel and MLP probes while its linear direction is nearly unreadable; `FD1` raises linear readability by about $0.63$ without changing the nonlinear ceiling; from `FD2` to `CA2` the nonlinear gain converges to zero. Experiment A also shows that claims about when information appears need linear and nonlinear probes reported together, with raw-input baselines and capacity controls establishing that the readings reflect decodable organization in the hidden representation. As for mechanistic attribution, these probes establish only how linear readability changes across stages; they do not prove that multiplication itself occurs at `FD1`, and `FD1` cannot be treated as an established multiplicative module. The `FD1` linear gain concentrates on tokens that contain both $a$ and $b$ (`col{a,b,fp}` $0.614$, `col{a,b,c}` $0.138$), which points to targeted interventions needed to test how computation is divided inside `FD1`.

---

## 4. Experiment B: Low-Order Term Decomposition in the Cascade Task and Residual Readout in hidden_quad

### 4.1 Question and design

Experiment B decomposes the targets read by linear probes in two composite arithmetic tasks and tests whether nonlinear probes recover hidden higher-order components. The `cascade` task uses $d=4$ inputs with targets $u=ab$, $v=u+c$, $cd=c\cdot d$, $abd=a\cdot b\cdot d$, and $y=v\cdot d=abd+cd$; the residual $y-cd$ equals $abd$ up to a maximum absolute difference of $1.8\times10^{-15}$ across 20 seeds, and the identity $y=vd$ holds with maximum absolute difference 0. Each seed uses 512 support rows and 2048 query rows, with probes fitted on 1536 training rows and evaluated on 512 test rows. The stages are `E0, FD1, FD2, CA1, CA2, L2, L4, L7`. Alongside linear ridge probes, each target is fitted with a one-hidden-layer MLP probe (width 64) over 3 initialization seeds; raw-input controls include linear, degree-2, and degree-3 polynomial ridge regression; the nested comparison contrasts $\mathrm{Ridge}(X_{\deg2})$ with $\mathrm{Ridge}([X_{\deg2},h_s])$ at every stage. The `hidden_quad` task uses $d=3$ inputs with targets $m=ab$, $q^2=(ab)^2$, $f=q^2+m$, $y=f+c$, and $c$ at stages `E0, FD1, FD2, CA2, L2, L4, L7`, with 2 initialization seeds per MLP probe. Besides $R^2$, we report Spearman rank correlation, MAE, the interquartile range (IQR) of errors, and MAE and mean bias within quartile bins of $|ab|$. Mean end-to-end prediction $R^2$ of the fitted model is $0.9846$ (per-seed range $0.9460$ to $0.9934$) for `cascade` and $0.9687$ ($0.8653$ to $0.9970$) for `hidden_quad`.

### 4.2 Cascade task: linear readability of low-order terms and ICL readout of $abd$

![Experiment B cascade linear and MLP probes by stage](../figures/fig_ext_b_cascade_stages.png)

**Figure B1.** Test $R^2$ of linear probes (left) and MLP probes (right) for $u,v,cd,abd,y$ in the `cascade` task. Error bars are 95% confidence intervals over 20 seeds. The residual target $y-cd$ is identical to $abd$ and is omitted from the plot.

At `E0` and `FD1`, linear probe $R^2$ for $u$, $cd$, and $abd$ is near zero ($u$: $-0.080$ and $-0.019$; $cd$: $-0.045$ and $-0.036$; $abd$: $-0.012$ and $-0.015$). The linear reading of $v=ab+c$ already reaches $0.460\pm0.056$ and $0.483\pm0.032$, comparable to the raw-input linear baseline of $0.501$ on `ab_plus_c`. By `FD2`, the linear reading of $cd$ rises to $0.873\pm0.024$, $u$ reaches $0.411\pm0.070$, and $v$ reaches $0.704\pm0.035$; over the same stage, $y$ reaches $0.467\pm0.044$ and $abd$ only $0.101\pm0.055$. At `CA1` and `CA2`, low-order targets stabilize at high values: $u$ is $0.933$ and $0.953\pm0.004$, $v$ is $0.966\pm0.006$ and $0.976\pm0.002$, and $cd$ is $0.961\pm0.006$ and $0.982\pm0.007$. Over these stages $abd$ remains at $0.085\pm0.061$ and $0.120\pm0.066$, and $y$ reaches $0.499\pm0.053$ and $0.535\pm0.050$. The linear reading of $y$ at `CA2` coincides with the high reading of $cd$, while the linear reading of $abd$ is lower by about $0.86$; the linearly explainable variance of $y$ at this stage therefore tracks the low-order components represented by $cd$ and $v$.

Inside the ICL blocks, the linear reading of $abd$ jumps from $0.120$ at `CA2` to $0.878\pm0.018$ at `L2`, and $y$ rises to $0.945\pm0.009$. The values are $0.848\pm0.023$ and $0.937\pm0.012$ at `L4`, and $0.938\pm0.017$ and $0.973\pm0.010$ at `L7`. Across the ICL stages, $u$ remains between $0.885\pm0.013$ and $0.956\pm0.006$, and $cd$ stays above $0.985$. The MLP probes follow a different curve. At `E0`, they already read $u,v,cd$ at $0.972$ to $0.984$, $abd$ at $0.370\pm0.071$, and $y$ at $0.710\pm0.032$. At `FD1`, the MLP reading of $abd$ drops to $0.016\pm0.063$ and $y$ to $0.572\pm0.044$. From `FD2` to `CA2`, MLP readings of $abd$ are $0.575\pm0.044$, $0.684\pm0.047$, and $0.638\pm0.047$, and readings of $y$ are $0.783\pm0.032$, $0.801\pm0.029$, and $0.784\pm0.034$. Over the same stages, linear readings range from $0.101$ to $0.120$ for $abd$ and from $0.467$ to $0.535$ for $y$. The MLP probes recover part of $abd$ between `FD2` and `CA2`, and their readings remain $0.19$ to $0.31$ below the post-`L2` linear level. At `L2`, MLP readings of $abd$ and $y$ are $0.875\pm0.019$ and $0.943\pm0.012$, converging with the linear probes; at `L7` they are $0.939\pm0.019$ and $0.977\pm0.010$.

| Stage | Lin $u$ | Lin $v$ | Lin $cd$ | Lin $abd$ | Lin $y$ | MLP $u$ | MLP $v$ | MLP $cd$ | MLP $abd$ | MLP $y$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `E0` | $-0.080$ | $0.460$ | $-0.045$ | $-0.012$ | $-0.018$ | $0.972$ | $0.984$ | $0.973$ | $0.370$ | $0.710$ |
| `FD1` | $-0.019$ | $0.483$ | $-0.036$ | $-0.015$ | $-0.018$ | $0.962$ | $0.981$ | $0.967$ | $0.016$ | $0.572$ |
| `FD2` | $0.411$ | $0.704$ | $0.873$ | $0.101$ | $0.467$ | $0.963$ | $0.982$ | $0.968$ | $0.575$ | $0.783$ |
| `CA1` | $0.933$ | $0.966$ | $0.961$ | $0.085$ | $0.499$ | $0.966$ | $0.981$ | $0.978$ | $0.684$ | $0.801$ |
| `CA2` | $0.953$ | $0.976$ | $0.982$ | $0.120$ | $0.535$ | $0.958$ | $0.975$ | $0.976$ | $0.638$ | $0.784$ |
| `L2` | $0.916$ | $0.958$ | $0.990$ | $0.878$ | $0.945$ | $0.956$ | $0.974$ | $0.988$ | $0.875$ | $0.943$ |
| `L4` | $0.885$ | $0.942$ | $0.985$ | $0.848$ | $0.937$ | $0.952$ | $0.973$ | $0.987$ | $0.879$ | $0.947$ |
| `L7` | $0.956$ | $0.978$ | $0.986$ | $0.938$ | $0.973$ | $0.970$ | $0.985$ | $0.985$ | $0.939$ | $0.977$ |

### 4.3 Raw-input baselines and nested increments

![Experiment B nested comparison](../figures/fig_ext_b_nested.png)

**Figure B2.** Increment in test $R^2$ from adding hidden state $h_s$ to the explicit degree-2 input features $X_{\deg2}$, relative to $X_{\deg2}$ alone. Error bars are 95% confidence intervals over 20 seeds. Increments for low-order targets $u,v,cd$ are approximately 0 at all stages.

Raw-input polynomial baselines provide a clear reference (Table B2). Linear regression gives $R^2$ near zero for $u,cd,abd$, and $y$ ($-0.001$ to $-0.004$), and $0.490\pm0.021$ for $v=ab+c$. Degree-2 polynomials fit $u,v,cd$ perfectly ($1.000$) and capture the quadratic part of $y$ ($0.489\pm0.040$), while $abd$ remains at $-0.002\pm0.003$; degree-3 polynomials reach $1.000$ on every target. In the nested comparison, adding hidden state to $X_{\deg2}$ produces no measurable increment for $u,v,cd$ ($\Delta R^2\approx0$ at all stages). For $abd$ and $y$, the increments are $0.102\pm0.051$ and $0.064\pm0.030$ at `FD2`, $0.083\pm0.066$ and $0.059\pm0.036$ at `CA1`, and $0.132\pm0.064$ and $0.084\pm0.034$ at `CA2`. At `L2`, the increments jump to $0.889\pm0.015$ and $0.456\pm0.035$, with nested $R^2$ of $0.887$ and $0.945$. The increments remain between $0.877$ and $0.948$ for $abd$ and between $0.450$ and $0.484$ for $y$ at `L4` and `L7`. Hidden state in the `CA` stages adds only a small part of the $abd$-related variance that degree-2 inputs miss; from `L2` onward it provides a stable linear reading of the cubic interaction.

| Target | Raw linear | Raw degree-2 | Raw degree-3 |
| --- | ---: | ---: | ---: |
| $u$ | $-0.004$ | $1.000$ | $1.000$ |
| $v$ | $0.490$ | $1.000$ | $1.000$ |
| $cd$ | $-0.004$ | $1.000$ | $1.000$ |
| $abd$ | $-0.001$ | $-0.002$ | $1.000$ |
| $y$ | $-0.004$ | $0.489$ | $1.000$ |

| Stage | $\Delta R^2(abd)$ | $\Delta R^2(y)$ |
| --- | ---: | ---: |
| `E0` | $-0.010$ | $-0.027$ |
| `FD1` | $-0.014$ | $-0.030$ |
| `FD2` | $0.102$ | $0.064$ |
| `CA1` | $0.083$ | $0.059$ |
| `CA2` | $0.132$ | $0.084$ |
| `L2` | $0.889$ | $0.456$ |
| `L4` | $0.877$ | $0.450$ |
| `L7` | $0.948$ | $0.484$ |

### 4.4 hidden_quad: linear and MLP probes with binned errors over $|ab|$

![Experiment B hidden_quad probe curves by stage](../figures/fig_ext_b_quad_stages.png)

**Figure B3.** Test $R^2$ of linear probes (left) and MLP probes (right) for $m,q^2,f,y$ in the `hidden_quad` task. Error bars are 95% confidence intervals over 20 seeds.

Stage-wise readings for `hidden_quad` appear in Table B4. At `E0`, linear probes give $-0.031\pm0.023$ for $m$ and $0.363\pm0.075$, $0.213\pm0.204$, and $0.313\pm0.167$ for $q^2,f,y$; MLP probes give $0.982\pm0.006$, $0.838\pm0.043$, $0.847\pm0.043$, and $0.866\pm0.043$, showing that nonlinear probes already recover most target variance at this stage. By `FD1`, linear readings rise rapidly to $0.552\pm0.060$ for $m$, $0.880\pm0.034$ for $q^2$, $0.848\pm0.032$ for $f$, and $0.866\pm0.029$ for $y$, while MLP readings are $0.980$, $0.900$, $0.894$, and $0.910$. From `FD2` onward, linear and MLP readings of $q^2,f,y$ enter a plateau and creep upward: at `CA2`, linear readings are $0.958$, $0.960$, and $0.964$ and MLP readings are $0.897$, $0.900$, and $0.900$; at `L2`, the linear values are $0.955$, $0.963$, and $0.967$ and the MLP values are $0.926$, $0.934$, and $0.938$; at `L7`, the linear values are $0.961$, $0.967$, and $0.970$ and the MLP values are $0.952$, $0.955$, and $0.958$. After `CA2`, linear probes consistently exceed MLP probes by $0.01$ to $0.06$ on $q^2,f,y$, and the two are close on $m$ ($0.977$ versus $0.974$ at `CA2`; $0.984$ versus $0.981$ at `L7`). After `FD1`, $q^2=(ab)^2$ is read with high accuracy by the linear probe.

| Stage | Lin $m$ | Lin $q^2$ | Lin $f$ | Lin $y$ | MLP $m$ | MLP $q^2$ | MLP $f$ | MLP $y$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `E0` | $-0.031$ | $0.363$ | $0.213$ | $0.313$ | $0.982$ | $0.838$ | $0.847$ | $0.866$ |
| `FD1` | $0.552$ | $0.880$ | $0.848$ | $0.866$ | $0.980$ | $0.900$ | $0.894$ | $0.910$ |
| `FD2` | $0.886$ | $0.858$ | $0.862$ | $0.877$ | $0.980$ | $0.899$ | $0.895$ | $0.910$ |
| `CA2` | $0.977$ | $0.958$ | $0.960$ | $0.964$ | $0.974$ | $0.897$ | $0.900$ | $0.900$ |
| `L2` | $0.977$ | $0.955$ | $0.963$ | $0.967$ | $0.973$ | $0.926$ | $0.934$ | $0.938$ |
| `L4` | $0.967$ | $0.936$ | $0.948$ | $0.954$ | $0.972$ | $0.927$ | $0.938$ | $0.942$ |
| `L7` | $0.984$ | $0.961$ | $0.967$ | $0.970$ | $0.981$ | $0.952$ | $0.955$ | $0.958$ |

![Experiment B hidden_quad binned error and bias at L2](../figures/fig_ext_b_quad_bins.png)

**Figure B4.** MAE (solid lines with circles) and mean bias (dashed lines with squares) by $|ab|$ quartile at stage `L2` of `hidden_quad`, for targets $f$ (left), $y$ (middle), and $m$ (right). Each bin contains 128 test rows on average.

Table B5 summarizes overall error metrics at `L2`, and Figure B4 shows the error structure by $|ab|$ quartile. The mean quartile cutoffs of $|ab|$ are $0.123$, $0.368$, and $0.856$, and each bin contains 128 test rows. Linear and MLP probes have similar MAE in `Q1` through `Q3`, and most of the error sits in `Q4`. For target $y$, linear-probe MAE across the four bins is $0.120$, $0.135$, $0.159$, and $0.374$, with bias $-0.002$, $-0.001$, $0.012$, and $-0.021$; MLP-probe MAE is $0.117$, $0.129$, $0.160$, and $0.498$, with bias $0.003$, $0.007$, $0.009$, and $-0.069$. For $q^2$, the `Q4` MAE is $0.390$ with bias $-0.029$ for linear probes and $0.488$ with bias $-0.080$ for MLP probes. For $f$, the corresponding values are $0.374$ ($-0.021$) and $0.482$ ($-0.061$), and for $m$ they are $0.122$ ($0.010$) and $0.123$ ($0.012$). The same pattern appears at `CA2`, where `Q4` MAE for $y$ is $0.402$ for the linear probe and $0.695$ for the MLP probe. Linear-probe error grows with $|ab|$, and the negative bias and high `Q4` MAE account for the lower overall MLP metrics. At `L2`, the MLP Spearman correlation for $y$ is $0.983\pm0.012$, compared with $0.987\pm0.003$ for the linear probe; MAE is $0.226\pm0.048$ versus $0.197\pm0.022$, and error IQR is $0.161\pm0.042$ versus $0.157\pm0.019$. For $f$ and $q^2$, the two probe families differ by no more than $0.011$ in Spearman correlation, and linear probes have lower MAE and higher overall $R^2$.

| Target | Probe | $R^2$ | Spearman | MAE | Error IQR | Q4 MAE | Q4 bias |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| $m$ | Linear | $0.977$ | $0.992$ | $0.065$ | $0.053$ | $0.122$ | $0.010$ |
| $m$ | MLP | $0.973$ | $0.993$ | $0.061$ | $0.048$ | $0.123$ | $0.012$ |
| $q^2$ | Linear | $0.955$ | $0.831$ | $0.204$ | $0.163$ | $0.390$ | $-0.029$ |
| $q^2$ | MLP | $0.926$ | $0.841$ | $0.221$ | $0.160$ | $0.488$ | $-0.080$ |
| $f$ | Linear | $0.963$ | $0.909$ | $0.197$ | $0.158$ | $0.374$ | $-0.021$ |
| $f$ | MLP | $0.934$ | $0.914$ | $0.215$ | $0.155$ | $0.482$ | $-0.061$ |
| $y$ | Linear | $0.967$ | $0.987$ | $0.197$ | $0.157$ | $0.374$ | $-0.021$ |
| $y$ | MLP | $0.938$ | $0.983$ | $0.226$ | $0.161$ | $0.498$ | $-0.069$ |

Together, the cascade and `hidden_quad` results sharpen the relation between linear probe readings and target structure. In `cascade`, the linear reading of $y$ in the `CA` stages tracks the high linear readability of low-order terms $cd$ and $v$, while the linear reading of $abd$ jumps only after `L2`; nonlinear probes decode part of $abd$ between `FD2` and `CA2` and remain below the linear ICL level. In `hidden_quad`, $q^2$ and $y$ are read with high accuracy by linear probes after `FD1`, nonlinear probes bring no gain in overall $R^2$ or MAE, and they show larger tail errors in the high-$|ab|$ bin.

### 4.5 Interpretation and limits

The nested increment $\Delta R^2$ measures how much $abd$ variance the hidden state can add to a linear readout after explicit degree-2 features are already provided; it is a decoding increment. This increment does not directly prove that the corresponding stage has created new high-order information. Degree-2 features contain no cubic term, and the hidden-state increment can also reflect higher-order functions or coordinate reorganization. The algebraic interaction order and the stage at which linear readability appears need not coincide: $q^2=(ab)^2$ in `hidden_quad` already reaches linear $R^2$ of $0.880$ at `FD1`, while $abd=a\cdot b\cdot d$ in `cascade` reaches only $0.120$ at `CA2` and rises to $0.878$ at `L2`. The algebraic description of combining three factors is insufficient to determine the stage of linear readout.

In the highest $|ab|$ quartile of `hidden_quad`, the MLP probe has higher MAE than the linear probe ($0.498$ versus $0.374$; at `CA2`, $0.695$ versus $0.402$). This tail difference may reflect how MLP training, target standardization, and early stopping adapt to heavy-tailed outputs; it does not support the inference that high-order information is intrinsically harder to represent linearly. Further checks on probe initialization seeds, target standardization, and Huber or quantile losses are needed to separate probe behavior from representation properties.

---

## 5. Experiment C: Fixed Query with Switched Label Context

### 5.1 Design and context-consistency check

Experiment C fixes the support inputs $X_c$, query inputs $X_q$, and train/test split for each seed, and switches only the support labels to $y_s=\alpha_s ab+c$, where $\alpha_s\in\{1,2,-1\}$ indexes contexts D1, D2, and D3 and the coefficient of $c$ stays fixed at 1. The model is refit for each context with the same `random_state=42`; query activations are captured at all 17 stages, and metrics are computed on 512 test rows of the 2048 queries. Across all 20 seeds, the internal column order read from the model is identical for the three contexts, `[3,2,0,1]` under `shuffle` (labels `['fp','c','a','b']`). Query activations at `E0` are elementwise identical across contexts (relative change 0, CKA 1.000), confirming that label switching affects query representations only from the computation after `E0` onward. In the `tabpfn==10.3.0` source, labels enter at two sites, one before the feature-distribution embedder and one before the ICL blocks; Section 5.5 gives the modules, equations, and their implications for interpreting the results.

### 5.2 Output accuracy and paired prediction differences

All three contexts achieve high end-to-end accuracy: D1 gives $R^2=0.9983$ (95% CI half-width $0.0006$) and MSE $0.0036$ ($0.0015$); D2 gives $R^2=0.9983$ ($0.0005$) and MSE $0.0089$ ($0.0026$); D3 gives $R^2=0.9972$ ($0.0030$) and MSE $0.0056$ ($0.0060$). Paired prediction differences across contexts match the true label differences closely (Table C1). For D1→D2, the prediction-difference standard deviation is $1.0018$ versus a true difference of $0.9901$; regressing true differences on prediction differences gives slope $0.9866$, correlation $0.9981$, OLS $R^2=0.9963$, and MSE between predicted and true differences $0.0041$. D1→D3 and D2→D3 give slopes $0.9912$ and $0.9905$, correlations $0.9989$ and $0.9991$, and MSE $0.0106$ and $0.0192$. Intercepts are near $0.001$ (95% CI half-width at most $0.004$). Outputs scale approximately linearly with the label coefficient, with slopes about 1% below unity.

| Context pair | Pred. diff. std | True diff. std | OLS slope | Intercept | Correlation | OLS $R^2$ | Diff. MSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| D1→D2 | $1.0018$ | $0.9901$ | $0.9866$ | $0.0009$ | $0.9981$ | $0.9963$ | $0.0041$ |
| D1→D3 | $1.9966$ | $1.9802$ | $0.9912$ | $0.0012$ | $0.9989$ | $0.9978$ | $0.0106$ |
| D2→D3 | $2.9970$ | $2.9703$ | $0.9905$ | $0.0003$ | $0.9991$ | $0.9982$ | $0.0192$ |

### 5.3 Activation sensitivity and representational similarity

![Experiment C stage-wise activation change and linear CKA under context switching](../figures/fig_ext_c_sensitivity.png)

**Figure C1.** Left: mean relative activation change for the three context pairs; right: linear CKA between contexts. Error bars are 95% confidence intervals over 20 seeds.

Table C2 lists relative activation changes and linear CKA at representative stages. `E0` is identical. `FD1` begins to show mean relative changes of $0.108$ to $0.162$, while CKA stays above $0.994$. At `FD2` and `CA2` relative changes lie between $0.110$ and $0.200$ and CKA stays above $0.971$; at `CA3`, CKA is $0.977$ to $0.997$. Inside the ICL, changes grow with depth and depend on the direction of coefficient change: at `L2`, CKA is $0.9493$ for D1–D2, $0.8205$ for D1–D3, and $0.7382$ for D2–D3; at `L7` these fall to $0.9047$, $0.2459$, and $0.2121$; at `LN` they are $0.8089$, $0.1131$, and $0.0855$. Same-sign contexts (D1 versus D2) retain high representational similarity, whereas the sign-flipped D3 separates most strongly from positive-coefficient contexts in the middle and late ICL; mean relative changes at `LN` reach $0.810$ (D1–D3) and $0.882$ (D2–D3).

| Stage | D1–D2 rel. change | D1–D3 rel. change | D2–D3 rel. change | D1–D2 CKA | D1–D3 CKA | D2–D3 CKA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `E0` | $0.000$ | $0.000$ | $0.000$ | $1.0000$ | $1.0000$ | $1.0000$ |
| `FD1` | $0.108$ | $0.122$ | $0.162$ | $0.9958$ | $0.9985$ | $0.9946$ |
| `FD2` | $0.162$ | $0.129$ | $0.200$ | $0.9861$ | $0.9946$ | $0.9824$ |
| `CA2` | $0.169$ | $0.110$ | $0.195$ | $0.9745$ | $0.9953$ | $0.9714$ |
| `L2` | $0.151$ | $0.193$ | $0.260$ | $0.9493$ | $0.8205$ | $0.7382$ |
| `L4` | $0.169$ | $0.269$ | $0.333$ | $0.9249$ | $0.6284$ | $0.5166$ |
| `L7` | $0.281$ | $0.597$ | $0.670$ | $0.9047$ | $0.2459$ | $0.2121$ |
| `LN` | $0.474$ | $0.810$ | $0.882$ | $0.8089$ | $0.1131$ | $0.0855$ |

The mean activation-difference vector shows distinct patterns in direction and magnitude. The ratio of its norm to the mean per-row change norm is $0.227$ to $0.644$ at `FD1`, $0.555$ to $0.817$ at `FD2`, and $0.826$ to $0.886$ at `CA2`; it falls to $0.128$ to $0.228$ at `L2` and to $0.067$ to $0.124$ at `LN`. The high ratio in the `FD/CA` stages indicates that context switching acts largely as a near-common shift of query activations there; inside the ICL, row-specific differences take up a larger share. Cosines between the mean-difference vector and all context-specific linear probe weights are near zero at all stages, with a maximum absolute value of $0.03$, so the context-induced mean shift is nearly orthogonal to the probe-weight directions for $ab$ and $y_s$.

### 5.4 Cross-context linear probe transfer

![Experiment C cross-context linear probe transfer](../figures/fig_ext_c_transfer.png)

**Figure C2.** Linear-probe $R^2$ when a probe trained in a source context is transferred to a target context. The y-axis uses a symmetric log scale so negative transfers below $10^{-2}$ remain visible.

At `FD1`, `FD2`, and `CA2`, applying a linear probe from one context directly to another context's activations yields strongly negative $R^2$ with wide confidence intervals. For target $ab$, `FD1` gives D1→D2 $-139.3\pm104.5$ and D1→D3 $-25.8\pm14.9$; `FD2` gives $-38.8\pm19.2$ and $-25.0\pm10.7$; `CA2` gives $-181.3\pm89.5$ and $-24.3\pm11.4$. Within-context readouts remain normal (`FD1` $0.601$, `FD2` $0.852$, `CA2` $0.974$). The gap arises because the activation coordinate system used by the probe changes with label context: although linear CKA at `CA2` remains above $0.97$, source probe weights do not match target-context activations and extrapolate strongly.

Inside the ICL, cross-context transfer becomes usable and rises with depth (Table C3). At `L2`, D1↔D2 transfer for $ab$ is $0.459\pm0.164$ (D1→D2) and $0.189\pm0.313$ (D2→D1), and source-output $y_s$ transfer is $0.701\pm0.093$ and $0.350\pm0.253$. At `L4` these increase to $0.807$, $0.789$ for $ab$ and $0.867$, $0.814$ for $y_s$; at `L7` they reach $0.938$, $0.896$ and $0.928$, $0.904$; at `LN` they are $0.935$, $0.900$ and $0.924$, $0.915$. D2→D1 transfer is consistently lower than D1→D2, and source-output $y_s$ transfers better than bare $ab$. Transfers involving D3 ($\alpha=-1$) remain negative from `L2` through `LN`; at `L7`, $ab$ transfer is $-3.05$ (D1→D3), $-3.07$ (D2→D3), $-3.02$ (D3→D1), and $-3.15$ (D3→D2). The linear readout directions for positive and negative coefficients therefore reverse in weight space; probe-weight cosines after `L2` are $0.396$ to $0.489$ for D1–D2 and $-0.162$ to $-0.325$ for D1–D3, consistent with the negative transfer.

| Stage | $ab$ same ctx | $ab$ D1→D2 | $ab$ D2→D1 | $ab$ D1→D3 | $ab$ D3→D1 | $y_s$ same ctx | $y_s$ D1→D2 | $y_s$ D2→D1 | $y_s$ D1→D3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `FD1` | $0.601$ | $-139.3$ | $-115.5$ | $-25.8$ | $-17.9$ | $0.803$ | $-66.5$ | $-88.1$ | $-11.9$ |
| `FD2` | $0.852$ | $-38.8$ | $-34.6$ | $-25.0$ | $-24.3$ | $0.927$ | $-18.4$ | $-27.1$ | $-11.9$ |
| `CA2` | $0.974$ | $-181.3$ | $-79.3$ | $-24.3$ | $-37.3$ | $0.987$ | $-87.9$ | $-61.5$ | $-11.4$ |
| `L2` | $0.994$ | $0.459$ | $0.189$ | $-2.920$ | $-3.463$ | $0.997$ | $0.701$ | $0.350$ | $-0.925$ |
| `L4` | $0.993$ | $0.807$ | $0.789$ | $-3.017$ | $-2.900$ | $0.997$ | $0.867$ | $0.814$ | $-0.965$ |
| `L7` | $0.995$ | $0.938$ | $0.896$ | $-3.047$ | $-3.015$ | $0.997$ | $0.928$ | $0.904$ | $-0.979$ |
| `LN` | $0.985$ | $0.935$ | $0.900$ | $-2.930$ | $-2.883$ | $0.992$ | $0.924$ | $0.915$ | $-0.994$ |

![Experiment C mean-difference direction and paired prediction differences](../figures/fig_ext_c_meandiff.png)

**Figure C3.** Left: cosines between context mean activation differences and source/target probe weights; right: correlation, OLS $R^2$, and slope of paired prediction differences.

These results place the role of label context at two levels. In early stages (`FD1` through `CA2`), query activations shift by roughly 10%–20%, while representational subspaces remain highly aligned; the coordinate system of linear probes has already changed with context, so direct transfer fails. The middle and late ICL gradually aligns readout directions between same-sign contexts, and transfer rises with depth after `L2`; positive and negative coefficient contexts have reversed readout directions, and cross-sign transfer stays negative. At the output, context effects appear as highly accurate near-linear scaling (slopes $0.987$ to $0.991$, correlations above $0.998$).

### 5.5 Architectural location of label injection and interpretation

In regression mode, `TabPFNV3p5` in `tabpfn==10.3.0` defines two label encoders, each a linear layer followed by `LayerNorm`: `col_y_encoder` (`nn.Linear(1,128,bias=True)`) with `col_y_layernorm` before the feature-distribution embedder, and `icl_y_encoder` (`nn.Linear(1,1024,bias=True)`) with `icl_y_layernorm` before the ICL blocks. Let $e^x_{ij}$ be the group feature embedding of training row $i$. The first path adds the label embedding:
$$e^{\text{train}}_{ij}=e^x_{ij}+e^y_i,\qquad e^y_i=\mathrm{col\_y\_layernorm}(\mathrm{col\_y\_encoder}(y_i)),$$
and query rows carry no label term, retaining only $e^x_{ij}$. `FeatureDistributionEmbedder` constructs inducing vectors conditioned on training rows, and both training and query rows then read the same set of inducing hidden states. Although query rows do not directly receive $e^y_i$, they acquire information determined by the support labels through the induced representation. The second path adds another label embedding to training-row ICL representations before the ICL blocks, again with no label term for query rows. The source audit also confirms that the label encoders receive only training labels, and query rows receive no direct label injection on either path.

This architecture describes the feature-distribution embedding stage as a **label-conditioned cross-row feature-distribution modeling stage**. In Experiment C, `E0` is unchanged and a roughly 10%–20% activation shift appears from `FD1`, consistent with the first path injecting labels into training rows before `FD1` and altering the inducing representation. The gradual recovery of linear transfer between same-sign contexts after `L2` is consistent with the second path and computation inside the ICL. Pairwise CKA between contexts remains above $0.97$ from `FD1` through `CA2`, while direct linear probe transfer is strongly negative. These two observations show that the global geometry remains similar while linear readout coordinates and source probe weights are not shared. The first is a property of CKA as a global representation-geometry measure; the second may also involve activation standardization, offset, scale, and rotation mismatch, as well as probe variance inflation and extrapolation. This experiment does not decompose their relative contributions.

The evidence in this section remains correlational between context switching and changes in representations and readouts. The three contexts change both label-injection sites simultaneously, so this experiment cannot determine the causal contribution of each path or decide whether `FD1` relies on label marginal statistics or sample-level label pairing. Subsequent work needs to replace label embeddings or intermediate activations on each path separately, keeping inputs and support size fixed, and compare correct pairing, shuffled pairing, and label scaling to resolve the roles of the two paths.

---

## 6. Experiment D: Cross-Fit Representation Alignment and Shared Readout

### 6.1 Research Question and Design

Experiment D examines the extent to which models fitted on independent support sets share linear readout coordinates and representation subspaces. For each of six tasks (`ab_plus_c`, `hidden_abs`, `hidden_quad`, `context_coeff`, `cascade`, and `noise`), we perform 20 independent support-set fits with context seeds 100 through 119. Query inputs are shared across the 20 fits of a task, and the train/test split is fixed at seed 42. The stages are `FD1, FD2, CA2, L2, L7`, and the targets include each task's final output $y$ together with key intermediates: $ab,y$ for `ab_plus_c`; $ab,f,y$ for `hidden_abs`; $ab,f,y$ for `hidden_quad`; $ab,\alpha ab,y$ for `context_coeff`; $u,v,cd,abd,y$ for `cascade`; and $ab,y$ for `noise`. Each `context_coeff` fit draws its own context coefficients $\alpha\in[-2,-0.5]\cup[0.5,2]$ and $\beta\in[-1.6,-0.4]\cup[0.4,1.6]$ by fit seed.

Linear probes are fitted on per-fit train-standardized activations with the ridge parameter selected by in-fold leave-one-out cross-validation. We report four evaluation settings. **Within-fit** fits a probe on each fit's own training rows and evaluates on its own 512 test rows, averaged over 20 fits. **Pooled-within** pools the 20 fits' training covariances and cross terms (30720 rows) to fit a single shared head, evaluated on each fit's test rows. **Cross-fit** assigns the 20 fits to 4 folds using `rng(4242)`; each fold holds out 5 fits, fits a shared head on the remaining 15 pooled fits, and evaluates on the held-out fits' test rows. **Affine** calibration uses the first 256 rows of a held-out fit's test set to estimate a scale (scale-only) or a scale and bias (scale+bias), then evaluates on the remaining 256 rows; the uncalibrated counterpart is `cross_evalhalf`. Alignment metrics are computed over all 190 fit pairs on the same 512 query rows per fit: linear CKA, the mean canonical correlation over the top 32 principal components (CCA-32), the mean and minimum principal-angle cosine between the top 32-dimensional PCA subspaces, and pairwise cosines between per-target linear probe weights.

### 6.2 Cross-Fit Generalization by Task

![Experiment D cross-fit generalization across six tasks](../figures/fig_ext_d_crossfit.png)

**Figure D1.** Within-fit, pooled-within, 4-fold cross-fit, and affine-calibrated held-out $R^2$ for the primary target ($y$) of the six tasks. Values below $-0.12$ are truncated in the plot; exact values appear in the text and JSON files.

Table D1 summarizes the four evaluation $R^2$ values for the final output $y$ of each task. Within-fit readouts remain high in the middle and late stages of every task: at `CA2`, $0.992$ for `ab_plus_c`, $0.994$ for `hidden_abs`, $0.977$ for `hidden_quad`, $0.983$ for `context_coeff`, $0.986$ for `noise`, and $0.584$ for `cascade`. By `L2` the tasks range from $0.952$ to $0.999$, and by `L7` from $0.985$ to $0.999$. Pooled-within is close to within-fit and falls below it in tasks with larger variation across fits: for `context_coeff`, pooled-within is $0.469$ at `FD1` versus $0.782$ within-fit, and $0.906$ versus $0.983$ at `CA2`; for `cascade`, it is $0.499$ versus $0.584$ at `CA2`.

Cross-fit drops substantially in early and middle stages and recovers at deeper layers. For `ab_plus_c`, cross-fit $R^2$ rises from $0.700\pm0.012$ at `FD1` to $0.791\pm0.022$ at `FD2` and $0.789\pm0.145$ at `CA2`, reaching $0.986\pm0.005$ at `L2` and $0.997\pm0.001$ at `L7`. The corresponding values are $0.709\pm0.033$, $0.708\pm0.039$, $0.942\pm0.009$, $0.981\pm0.002$, and $0.989\pm0.002$ for `hidden_abs`; $0.763\pm0.019$, $0.661\pm0.020$, $0.803\pm0.029$, $0.939\pm0.010$, and $0.972\pm0.004$ for `hidden_quad`; and $0.456\pm0.022$, $0.866\pm0.014$, $0.839\pm0.039$, $0.990\pm0.001$, and $0.997\pm0.000$ for `noise`. For `context_coeff` and `cascade`, cross-fit $R^2$ at `CA2` is $-0.043\pm0.293$ and $-0.672\pm0.275$, recovering to $0.897\pm0.033$ and $0.817\pm0.025$ at `L2`, and to $0.939\pm0.017$ and $0.958\pm0.006$ at `L7`. For `cascade`, the `FD1` cross-fit value of $-0.226\pm0.019$ is consistent with the near-zero within-fit $y$ at that stage ($-0.035$).

Gains from affine calibration concentrate in stages with low cross-fit readouts. For `context_coeff`, `CA2` $y$ rises from $-0.043$ to $0.516$ (scale+bias), `L2` rises from $0.897$ to $0.963$, and `L7` rises from $0.939$ to $0.981$. For `cascade`, `CA2` $y$ rises from $-0.672$ to $0.138$. For `ab_plus_c`, `CA2` $y$ rises from $0.789$ to $0.837$, and its bare $ab$ target rises from $0.598$ to $0.764$. For `hidden_quad`, `FD2` $y$ rises from $0.661$ to $0.762$. Calibration changes are small elsewhere; for example, `ab_plus_c` $y$ at `L2` and `L7` is $0.987$ and $0.997$ before and after calibration, and `noise` at `L2` is $0.990$. The difference between scale-only and scale+bias is at most $0.003$ across all cells, indicating that the error is mainly a scale compression and that the shift term contributes little. Calibration cannot restore the within-fit level when cross-fit readouts are strongly negative: at `CA2`, `context_coeff` $y$ reaches $0.516$ against within-fit $0.983$, `cascade` $y$ reaches $0.138$ against $0.584$, and `ab_plus_c` $ab$ reaches $0.764$ against $0.985$. The uncalibrated `cross_evalhalf` stays close to the full-test `cross-fit` value (for example, $0.786$ versus $0.789$ for `ab_plus_c` `CA2` $y$), indicating that the half-split baseline used for calibration is stable.

| Task | Stage | Within-fit | Pooled-within | Cross-fit | Affine (scale+bias) |
| --- | --- | ---: | ---: | ---: | ---: |
| `ab_plus_c` | `FD1` | $0.820$ | $0.748$ | $0.700$ | $0.699$ |
| `ab_plus_c` | `FD2` | $0.940$ | $0.860$ | $0.791$ | $0.796$ |
| `ab_plus_c` | `CA2` | $0.992$ | $0.983$ | $0.789$ | $0.837$ |
| `ab_plus_c` | `L2` | $0.999$ | $0.996$ | $0.986$ | $0.987$ |
| `ab_plus_c` | `L7` | $0.999$ | $0.998$ | $0.997$ | $0.997$ |
| `hidden_abs` | `FD1` | $0.874$ | $0.798$ | $0.709$ | $0.736$ |
| `hidden_abs` | `FD2` | $0.940$ | $0.843$ | $0.708$ | $0.751$ |
| `hidden_abs` | `CA2` | $0.994$ | $0.989$ | $0.942$ | $0.949$ |
| `hidden_abs` | `L2` | $0.996$ | $0.991$ | $0.981$ | $0.986$ |
| `hidden_abs` | `L7` | $0.998$ | $0.995$ | $0.989$ | $0.993$ |
| `hidden_quad` | `FD1` | $0.836$ | $0.808$ | $0.763$ | $0.812$ |
| `hidden_quad` | `FD2` | $0.866$ | $0.798$ | $0.661$ | $0.762$ |
| `hidden_quad` | `CA2` | $0.977$ | $0.965$ | $0.803$ | $0.835$ |
| `hidden_quad` | `L2` | $0.985$ | $0.974$ | $0.939$ | $0.949$ |
| `hidden_quad` | `L7` | $0.991$ | $0.983$ | $0.972$ | $0.973$ |
| `context_coeff` | `FD1` | $0.782$ | $0.469$ | $0.357$ | $0.471$ |
| `context_coeff` | `FD2` | $0.910$ | $0.788$ | $0.657$ | $0.728$ |
| `context_coeff` | `CA2` | $0.983$ | $0.906$ | $-0.043$ | $0.516$ |
| `context_coeff` | `L2` | $0.998$ | $0.984$ | $0.897$ | $0.963$ |
| `context_coeff` | `L7` | $0.999$ | $0.985$ | $0.939$ | $0.981$ |
| `cascade` | `FD1` | $-0.035$ | $-0.134$ | $-0.226$ | $-0.003$ |
| `cascade` | `FD2` | $0.558$ | $0.459$ | $0.286$ | $0.292$ |
| `cascade` | `CA2` | $0.584$ | $0.499$ | $-0.672$ | $0.138$ |
| `cascade` | `L2` | $0.952$ | $0.907$ | $0.817$ | $0.826$ |
| `cascade` | `L7` | $0.985$ | $0.977$ | $0.958$ | $0.962$ |
| `noise` | `FD1` | $0.512$ | $0.496$ | $0.456$ | $0.416$ |
| `noise` | `FD2` | $0.949$ | $0.914$ | $0.866$ | $0.856$ |
| `noise` | `CA2` | $0.986$ | $0.976$ | $0.839$ | $0.866$ |
| `noise` | `L2` | $0.998$ | $0.995$ | $0.990$ | $0.990$ |
| `noise` | `L7` | $0.999$ | $0.998$ | $0.997$ | $0.997$ |

Table D2 reports non-primary targets at `CA2` and later stages. For `context_coeff`, bare $ab$ and $\alpha ab$ share a within-fit readout of $0.969$ at `CA2`; their cross-fit values are $0.182\pm0.210$ and $-0.997\pm0.710$, rising after affine calibration to $0.574$ and $0.338$. At `L2` and `L7`, cross-fit $ab$ is $0.716\pm0.056$ and $0.761\pm0.075$, and cross-fit $\alpha ab$ is $0.855\pm0.040$ and $0.915\pm0.026$. For `cascade`, cross-fit $v$ and $cd$ at `CA2` are $0.479\pm0.153$ and $0.839\pm0.044$, while $abd$ is $-2.234\pm0.494$; by `L2` and `L7`, $abd$ recovers to $0.602\pm0.056$ and $0.875\pm0.011$, and $y$ reaches $0.817\pm0.025$ and $0.958\pm0.006$. For `ab_plus_c`, cross-fit bare $ab$ at `CA2` is $0.598\pm0.291$, reaching $0.976\pm0.007$ and $0.991\pm0.002$ at `L2` and `L7`. The shared head at deep ICL stages recovers close to within-fit performance for every task and target.

| Task and target | `CA2` within | `CA2` pooled | `CA2` cross | `CA2` affine | `L2` cross | `L2` affine | `L7` cross | `L7` affine |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ab_plus_c` $ab$ | $0.985$ | $0.969$ | $0.598$ | $0.764$ | $0.976$ | $0.975$ | $0.991$ | $0.991$ |
| `hidden_abs` $ab$ | $0.986$ | $0.971$ | $0.794$ | $0.827$ | $0.913$ | $0.928$ | $0.943$ | $0.945$ |
| `hidden_abs` $f$ | $0.990$ | $0.981$ | $0.898$ | $0.919$ | $0.914$ | $0.928$ | $0.942$ | $0.944$ |
| `hidden_quad` $ab$ | $0.979$ | $0.962$ | $0.713$ | $0.780$ | $0.889$ | $0.899$ | $0.945$ | $0.954$ |
| `hidden_quad` $f$ | $0.974$ | $0.959$ | $0.769$ | $0.787$ | $0.929$ | $0.934$ | $0.967$ | $0.964$ |
| `context_coeff` $ab$ | $0.969$ | $0.922$ | $0.182$ | $0.574$ | $0.716$ | $0.764$ | $0.761$ | $0.779$ |
| `context_coeff` $\alpha ab$ | $0.969$ | $0.808$ | $-0.997$ | $0.338$ | $0.855$ | $0.926$ | $0.915$ | $0.961$ |
| `cascade` $u$ | $0.957$ | $0.876$ | $-0.042$ | $0.489$ | $0.511$ | $0.600$ | $0.846$ | $0.862$ |
| `cascade` $v$ | $0.978$ | $0.937$ | $0.479$ | $0.661$ | $0.752$ | $0.758$ | $0.918$ | $0.919$ |
| `cascade` $cd$ | $0.969$ | $0.950$ | $0.839$ | $0.843$ | $0.921$ | $0.921$ | $0.930$ | $0.925$ |
| `cascade` $abd$ | $0.188$ | $0.038$ | $-2.234$ | $0.015$ | $0.602$ | $0.710$ | $0.875$ | $0.906$ |
| `noise` $ab$ | $0.968$ | $0.947$ | $0.651$ | $0.727$ | $0.975$ | $0.977$ | $0.990$ | $0.991$ |

### 6.3 Pairwise Representation Alignment: CKA, CCA, Principal Angles, and Weight Cosines

![Experiment D cross-fit representation alignment metrics](../figures/fig_ext_d_alignment.png)

**Figure D2.** Pairwise representation alignment metrics across stages for the six tasks: linear CKA (left), mean CCA over the top 32 principal components (middle), and pairwise cosine between cross-fit probe weights for the primary target (right); all values are means over 190 fit pairs.

Linear CKA remains high across all stages in five tasks: `ab_plus_c`, `hidden_abs`, `hidden_quad`, `cascade`, and `noise` all exceed $0.965$ at every stage (Table D3). `context_coeff` is a clear exception: CKA decreases from $0.9886\pm0.0007$ at `FD1` to $0.9624\pm0.0062$ at `CA2`, $0.8499\pm0.0153$ at `L2`, and $0.5585\pm0.0489$ at `L7`. Low-rank alignment measures show a finer split. Mean CCA over the top 32 principal components falls from $0.9789$ to $0.9905$ at `FD1` to $0.7276$ to $0.8565$ at `L7`. The first canonical correlation stays near 1 ($0.9985$ to $0.9997$ at `L7`), while the minimum principal-angle cosine in the 32-dimensional subspace drops from $0.504$ to $0.932$ at `FD1` to $0.026$ to $0.069$ at `L7`. The highest-variance direction is highly consistent across fits, and the trailing directions of the 32-dimensional subspace diverge with depth.

Cross-fit probe weight cosines are low before the ICL stages. For the primary target $y$, the weight cosine is $0.493$ to $0.825$ at `FD1` and mostly $0.11$ to $0.39$ after `FD2`: `ab_plus_c` declines from $0.550$ at `FD1` to $0.251$ to $0.302$ across `FD2` through `L7`; `hidden_quad` declines from $0.598$ to $0.227$ to $0.267$; `context_coeff` is $0.183$ at `FD1`, $0.107$ and $0.106$ at `FD2` and `CA2`, and $0.232$ and $0.290$ at `L2` and `L7`; `cascade` is $0.825$ at `FD1` and $0.253$ to $0.339$ after `FD2`. Despite substantial differences in single-fit weight directions, the shared head fitted on pooled covariance achieves high cross-fit $R^2$ at `L2` and `L7`. The cross-fit decline from `FD1` to `CA2` coincides with the low weight cosines, and calibration corrects only the scale component.

| Task | CKA `FD1` | CKA `CA2` | CKA `L2` | CKA `L7` | CCA `FD1` | CCA `CA2` | CCA `L2` | CCA `L7` | Weight cosine `FD1` | Weight cosine `CA2` | Weight cosine `L2` | Weight cosine `L7` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ab_plus_c` | $0.992$ | $0.995$ | $0.992$ | $0.995$ | $0.989$ | $0.895$ | $0.859$ | $0.833$ | $0.550$ | $0.302$ | $0.288$ | $0.299$ |
| `hidden_abs` | $0.993$ | $0.994$ | $0.993$ | $0.992$ | $0.986$ | $0.919$ | $0.871$ | $0.846$ | $0.585$ | $0.394$ | $0.331$ | $0.368$ |
| `hidden_quad` | $0.992$ | $0.992$ | $0.986$ | $0.988$ | $0.991$ | $0.906$ | $0.851$ | $0.848$ | $0.598$ | $0.227$ | $0.228$ | $0.267$ |
| `context_coeff` | $0.989$ | $0.962$ | $0.850$ | $0.558$ | $0.989$ | $0.882$ | $0.809$ | $0.728$ | $0.183$ | $0.106$ | $0.232$ | $0.290$ |
| `cascade` | $0.992$ | $0.981$ | $0.965$ | $0.971$ | $0.982$ | $0.918$ | $0.806$ | $0.783$ | $0.825$ | $0.339$ | $0.253$ | $0.338$ |
| `noise` | $0.992$ | $0.993$ | $0.990$ | $0.995$ | $0.979$ | $0.928$ | $0.881$ | $0.856$ | $0.493$ | $0.268$ | $0.374$ | $0.321$ |

### 6.4 Fit-Specific Subspace Test in context_coeff

![Experiment D context_coeff probe-weight subspaces](../figures/fig_ext_d_subspace.png)

**Figure D3.** Fit-specific primary subspace similarity of probe weights across stages in `context_coeff`: blue bars show the mean principal-angle cosine between $S_{ab}$ and $S_y$, red bars show $S_{\alpha ab}$ and $S_y$, and green bars show $S_{ab}$ and $S_{\alpha ab}$; black dots mark the difference $\mathrm{sim}(S_{\alpha ab},S_y)-\mathrm{sim}(S_{ab},S_y)$ and its 95% interval from 200 bootstrap resamples.

The test stacks the 20 standardized probe-weight vectors of each target into a $20\times D$ matrix and extracts the principal subspace $S_t$ ($t\in\{ab,\alpha ab,y\}$) that retains at least 95% of cumulative squared singular-value energy. The exact numerical rank equals 20 for every target when $D>20$, so similarities between full row spaces are identically 1 and cannot separate targets; truncation at 95% energy yields effective ranks of 13 to 18. Table D4 reports subspace similarities, differences, and 95% intervals from 200 resamples (15 fits drawn without replacement per resample). At `FD1`, `FD2`, and `CA2`, $\mathrm{sim}(S_{\alpha ab},S_y)>\mathrm{sim}(S_{ab},S_y)$: at `FD1` the values are $1.0000$ versus $0.9632$ with difference $0.0368$ (95% interval $[0.0055,0.1046]$); at `FD2`, $0.9938$ versus $0.9298$ with difference $0.0640$ ($[0.0037,0.1117]$); and at `CA2`, $0.9919$ versus $0.9350$ with difference $0.0569$ ($[0.0148,0.1252]$). All three intervals lie above zero. At `L2` the difference is $0.0068$ ($[-0.0011,0.0763]$) and at `L7` it is $0.0259$ ($[-0.0504,0.0453]$); both intervals include zero. The ordering of subspace similarities from `FD1` through `CA2` is consistent with the context-modulation hypothesis in `context_coeff`: the fit-specific weight subspace of $\alpha ab$ shares more directions with $y$, while bare $ab$ is slightly less similar to $y$. At `FD2` and `CA2`, the similarity between $S_{ab}$ and $S_{\alpha ab}$ is $0.9349$ and $0.9431$, indicating substantial overlap between the two target weight directions under scalar coefficient modulation; similarity between $S_{\alpha ab}$ and $S_y$ is near 1. At thresholds of 80%, 90%, and 95%, the difference has the same sign at `FD1` through `CA2` (at 80%, the differences are $0.1001$, $0.1567$, and $0.1423$). At a 99% threshold, each principal subspace includes almost all energy, all three similarities approach $0.994$ to $1.000$, and the differences shrink to $0.0007$, $0.0525$, and $0.0000$.

| Stage | $\mathrm{sim}(S_{ab},S_y)$ | $\mathrm{sim}(S_{\alpha ab},S_y)$ | $\mathrm{sim}(S_{ab},S_{\alpha ab})$ | Difference $\alpha ab-ab$ | 95% resampling interval | $P(\text{difference}>0)$ | Effective ranks $(ab,\alpha ab,y)$ |
| --- | ---: | ---: | ---: | ---: | --- | ---: | --- |
| `FD1` | $0.9632$ | $1.0000$ | $0.9632$ | $0.0368$ | $[0.0055,0.1046]$ | $1.000$ | $(16,13,13)$ |
| `FD2` | $0.9298$ | $0.9938$ | $0.9349$ | $0.0640$ | $[0.0037,0.1117]$ | $1.000$ | $(16,16,16)$ |
| `CA2` | $0.9350$ | $0.9919$ | $0.9431$ | $0.0569$ | $[0.0148,0.1252]$ | $0.995$ | $(18,17,17)$ |
| `L2` | $0.9767$ | $0.9835$ | $0.9912$ | $0.0068$ | $[-0.0011,0.0763]$ | $0.965$ | $(18,17,17)$ |
| `L7` | $0.8532$ | $0.8791$ | $0.9453$ | $0.0259$ | $[-0.0504,0.0453]$ | $0.640$ | $(18,16,16)$ |

### 6.5 Interpretation limits of the alignment results

These results support a bounded statement: deep ICL linear readout coordinates have substantial shareability across support-set fits, and the fit-specific weight subspace difference in `context_coeff` is detectable at early and middle stages. They do not establish that all tasks share a unified, low-rank arithmetic computational subspace that transfers across fits. Linear CKA measures global representation geometry; CCA-32 can be dominated by a few high-variance directions; principal subspaces built from PCA or probe weights depend on the cumulative-energy threshold and effective-rank selection. The `context_coeff` early-middle conclusion found under the 95%-energy definition weakens markedly at the 99% threshold. The 20 fits of a task share query inputs, so the 190 fit pairs are not independent samples. Cross-fit linear $R^2$ and pairwise geometric metrics measure different properties; shared deep readout and low single-fit weight cosines can coexist.

---

## 7. Experiment E: Feature Permutations, Fingerprint Ablation, and Structural Controls

### 7.1 Actual internal column order and permutation classification

Experiment E re-reads the actual internal column order from the model on the `noise` task ($y=ab+c+0n_1+0n_2$, $d=5$, $C=6$ with Fingerprint). Under the fixed setting (`FEATURE_SHIFT_METHOD=None`) the internal order is `[0,1,2,3,4,5]`, with column labels `['a','b','c','n1','n2','fp']`; under the `shuffle` setting (random seed 42) the internal order is `[5,0,3,2,4,1]`, with labels `['fp','a','n1','c','n2','b']`. With `torch.roll` shifts $(1,2,4)\bmod 6$, the token grouping in both settings is computed directly from the internal column labels; raw column indices are never used to infer token identity.

For all $5!=120$ external column permutations, structural categories are computed from the actual internal token grouping with priority order C, D, A, B. Under the fixed setting there are 68 category-D, 24 category-A, 28 category-B, and 0 category-C permutations; under `shuffle` there are 68 D, 16 A, 36 B, and 0 C. The absence of category C ($a$ and $b$ sharing no token) follows from the shift structure: with $C=6$, any two internal columns differ by $1$, $2$, or $3$ cyclically, and each three-element group $\{j+1,j+2,j+4\}$ realizes pair differences $\pm1,\pm2,3$, so every pair of columns co-occurs in at least one token. The experiment retains the priority classification and reports structural flags separately: when $a$ and $b$ are three positions apart in the internal order, they co-occur in two tokens (`n_groups_ab=2`); in all other permutations they share one token.

A greedy procedure covering 20 joint structural signatures, with the identity `[0,1,2,3,4]` and the previous control `[3,1,4,0,2]` forced into the selection, chooses 24 permutations. The selected set contains 13 D, 6 B, and 5 A permutations under the fixed setting, and 12 D, 7 B, and 5 A under `shuffle`. The main scan comprises 24 permutations × 20 seeds × 2 internal shift settings, 960 fits in total; every condition reports linear-probe $R^2(ab)$ at `FD1/FD2/CA2/L2` and final output $R^2(y)$ on the test split.

### 7.2 Permutation scan: early sensitivity and end-to-end stability

![Experiment E permutation scatter and stage-wise category curves](../figures/fig_ext_e_perm_scatter.png)

**Figure E1.** Left and right panels show the fixed and `shuffle` settings. The x-axis is the 20-seed mean of linear-probe $R^2(ab)$ at `FD1`; the y-axis is the 20-seed mean of final prediction $R^2(y)$ for the same permutation. Colors mark structural categories. Labeled points include the identity `[0,1,2,3,4]` and the previous control `[3,1,4,0,2]`.

Table E1 summarizes stage-wise means and 95% confidence intervals by category under both shift settings. `FD1` $R^2(ab)$ varies widely across permutations, from $-0.043$ to $0.510$ (fixed) and from $-0.032$ to $0.563$ (`shuffle`). Category means at `FD2` lie between $0.717$ and $0.860$, at `CA2` between $0.965$ and $0.973$, and at `L2` between $0.992$ and $0.993$; the final output $R^2(y)$ stays between $0.9976$ and $0.9988$ for every permutation and every seed.

| Internal shift | Category | Runs | $R^2_{FD1}(ab)$ | $R^2_{FD2}(ab)$ | $R^2_{CA2}(ab)$ | $R^2_{L2}(ab)$ | $R^2_{\text{out}}(y)$ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| fixed | A | 100 | $-0.021\pm0.018$ | $0.746\pm0.026$ | $0.965\pm0.003$ | $0.992\pm0.001$ | $0.999\pm0.000$ |
| fixed | B | 120 | $0.090\pm0.036$ | $0.818\pm0.014$ | $0.972\pm0.002$ | $0.992\pm0.001$ | $0.998\pm0.000$ |
| fixed | D | 260 | $0.064\pm0.025$ | $0.860\pm0.005$ | $0.970\pm0.002$ | $0.992\pm0.000$ | $0.998\pm0.000$ |
| shuffle | A | 100 | $-0.003\pm0.010$ | $0.717\pm0.016$ | $0.965\pm0.003$ | $0.993\pm0.001$ | $0.998\pm0.000$ |
| shuffle | B | 140 | $0.076\pm0.034$ | $0.834\pm0.014$ | $0.973\pm0.002$ | $0.992\pm0.001$ | $0.998\pm0.000$ |
| shuffle | D | 240 | $0.172\pm0.033$ | $0.852\pm0.006$ | $0.967\pm0.002$ | $0.992\pm0.001$ | $0.998\pm0.000$ |

![Experiment E stage curves by permutation category](../figures/fig_ext_e_stage_category.png)

**Figure E2.** Linear-probe $R^2(ab)$ at `FD1, FD2, CA2, L2` for categories A, B, and D under the fixed and `shuffle` settings.

Structural-flag contrasts refine the early-stage differences (Table E2). At `FD1`, `n_groups_ab=2` exceeds `n_groups_ab=1` by a wide margin: $0.501$ over 60 runs versus $-0.011$ over 420 runs under the fixed setting, and $0.525$ over 100 runs versus $-0.002$ over 380 runs under `shuffle`. The gap narrows at `FD2` ($0.85$ versus $0.82$) and disappears at `L2` and output. The raw-adjacency flag `adj_ab_raw=True` corresponds to lower `FD1` means ($-0.026$ versus $0.119$ under fixed, $-0.004$ versus $0.202$ under `shuffle`), consistent with raw-adjacent positions sharing tokens with noise columns in the internal grouping. When $a,b$ share a token with a noise column (`with_noise_in_ab_group=True`), `FD1` means are $0.064$ versus $0.039$ under fixed and $0.172$ versus $0.043$ under `shuffle`; `FD2` values are $0.860$ versus $0.785$ and $0.852$ versus $0.785$.

| Internal shift | Structural flag | Runs | $R^2_{FD1}(ab)$ | $R^2_{FD2}(ab)$ | $R^2_{\text{out}}(y)$ |
| --- | --- | ---: | ---: | ---: | ---: |
| fixed | `n_groups_ab=1` | 420 | $-0.011$ | $0.822$ | $0.998$ |
| fixed | `n_groups_ab=2` | 60 | $0.501$ | $0.848$ | $0.998$ |
| shuffle | `n_groups_ab=1` | 380 | $-0.002$ | $0.815$ | $0.998$ |
| shuffle | `n_groups_ab=2` | 100 | $0.525$ | $0.834$ | $0.998$ |
| fixed | `adj_ab_raw=True` | 220 | $-0.026$ | $0.807$ | $0.999$ |
| fixed | `adj_ab_raw=False` | 260 | $0.119$ | $0.842$ | $0.998$ |
| shuffle | `adj_ab_raw=True` | 220 | $-0.004$ | $0.799$ | $0.998$ |
| shuffle | `adj_ab_raw=False` | 260 | $0.202$ | $0.836$ | $0.998$ |

The earlier single-permutation results are reproduced in the 20-seed scan: under `shuffle`, the identity `[0,1,2,3,4]` gives `FD1` $0.002$ and the control `[3,1,4,0,2]` gives $0.561$. Their `FD2` values are $0.871$ and $0.820$, `CA2` values $0.963$ and $0.958$, `L2` values $0.992$ and $0.988$, and both give output $R^2(y)=0.998$. Early `FD1` sensitivity weakens with depth, and end-to-end predictions remain stable across all 960 runs. The cross-permutation correlation between `FD1` readings and output $R^2$ is $-0.30$ (fixed) and $-0.46$ (`shuffle`), with slopes near zero.

### 7.3 Fingerprint 2×2 ablation and duplicate support rows

![Experiment E fingerprint 2×2 ablation](../figures/fig_ext_e_fp2x2.png)

**Figure E3.** Left: $R^2(ab)$ at `FD1, FD2, CA2, L2` for the four conditions formed by Fingerprint on/off and identity/random permutation `[3,0,4,1,2]`; right: final output $R^2(y)$ under the same conditions.

The Fingerprint 2×2 control uses the `shuffle` setting and random permutation `[3,0,4,1,2]` (Table E3). With Fingerprint on, identity gives `FD1` $0.002$ (95% CI half-width $0.020$) and the random permutation gives $0.558$ ($0.033$); with Fingerprint off, the values are $-0.055$ ($0.103$) and $0.494$ ($0.031$). Both settings show higher `FD1` readability under the random permutation. With Fingerprint on, the random-permutation `FD1` value is higher by $0.064$, while `FD2` is lower by $0.073$ ($0.822$ versus $0.895$); the difference vanishes by `L2` and output ($0.992$ to $0.994$, $0.998$ to $0.999$). Turning Fingerprint off reduces the `FD1` and `CA2` representation dimensions from $768$ to $640$ and from $1792$ to $1664$.

| Fingerprint | Permutation | $R^2_{FD1}(ab)$ | $R^2_{FD2}(ab)$ | $R^2_{CA2}(ab)$ | $R^2_{L2}(ab)$ | $R^2_{\text{out}}(y)$ |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| ON | identity | $0.002\pm0.020$ | $0.871\pm0.019$ | $0.963\pm0.006$ | $0.992\pm0.002$ | $0.998\pm0.001$ |
| ON | `[3,0,4,1,2]` | $0.558\pm0.033$ | $0.822\pm0.017$ | $0.953\pm0.006$ | $0.989\pm0.002$ | $0.998\pm0.001$ |
| OFF | identity | $-0.055\pm0.103$ | $0.870\pm0.020$ | $0.977\pm0.004$ | $0.993\pm0.002$ | $0.999\pm0.000$ |
| OFF | `[3,0,4,1,2]` | $0.494\pm0.031$ | $0.895\pm0.011$ | $0.974\pm0.004$ | $0.994\pm0.002$ | $0.999\pm0.000$ |

The duplicate-row experiment appends exact copies of 10% randomly selected support rows (51 rows, 512 → 563 rows) and compares activations and predictions on the same query set (Table E4). With Fingerprint on, the mean relative activation change is $0.405$ at `E0`, $0.373$ at `FD1`, $0.275$ at `FD2`, $0.164$ at `CA2`, $0.128$ at `L2`, and $0.132$ at `L7`, and the mean row-direction cosine rises from $0.909$ to $0.991$. With Fingerprint off, relative changes are only $0.033$ to $0.090$ and direction cosines are $0.996$ to $0.999$. At the prediction level, the mean absolute change with Fingerprint on is $0.0162$ (mean per-seed maximum $0.477$), and the relative change is $0.0114$; with Fingerprint off the corresponding values are $0.0097$, $0.403$, and $0.0069$. Output $R^2$ on both the original and duplicated support sets is $0.9986$ to $0.9987$ under both settings. Fingerprint mainly changes row-level internal representations after duplicate rows are added, while end-to-end accuracy and mean prediction change remain small.

| Fingerprint | `E0` | `FD1` | `FD2` | `CA2` | `L2` | `L7` | Mean $\lvert\Delta\hat y\rvert$ | Relative prediction change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ON | $0.405$ | $0.373$ | $0.275$ | $0.164$ | $0.128$ | $0.132$ | $0.0162$ | $0.0114$ |
| OFF | $0.033$ | $0.060$ | $0.090$ | $0.088$ | $0.057$ | $0.086$ | $0.0097$ | $0.0069$ |

### 7.4 Interpretation limits of structural conditions and duplicate rows

In the $C=6$ `noise` task, any two columns co-occur in at least one internal token, so no permutation among the 120 has $a$ and $b$ sharing zero tokens, and the `n_groups_ab=0` condition is empty. The scan can compare only two-token co-occurrence with one-token co-occurrence: `n_groups_ab=2` exceeds `n_groups_ab=1` at `FD1` ($0.501$ versus $-0.011$ under fixed, $0.525$ versus $-0.002$ under `shuffle`). This result does not test whether the model can recover the product across tokens when $a$ and $b$ never share a token. A future control can use $C=8$ (seven variables plus Fingerprint) with $a$ and $b$ separated by four internal positions; their token sets are then disjoint, allowing direct tests of cross-token computation and recovery.

The duplicate-row experiment appends 51 exact copies to the 512-row support set, bringing its size to 563. This operation changes the empirical weights of original support rows, the support-set size, and internal attention normalization at once, so the current result mixes sample duplication with support-set expansion. Separating these effects requires comparing an equal-size replacement that keeps 512 rows (replacing randomly selected rows with copies), appending to 563 rows, and appending 51 distinct nonduplicate rows, each with Fingerprint on and off. The current result shows that Fingerprint amplifies the row-level representation change after exact duplicate rows are appended; attributing that effect solely to sample identity recognition remains unsupported.

---

## 8. Basic Inference Controls: Support-Row Order and Query-Batch Composition

![Experiment E summary of control experiments](../figures/fig_ext_e_controls.png)

**Figure E4.** Top left: mean relative activation change across 17 stages over 10 random support-row permutations × 5 seeds (log scale). Top right: stage-wise mean relative activation change when 10% support rows are duplicated, Fingerprint on versus off. Bottom left: summary of absolute prediction changes for row order and duplicate rows. Bottom right: maximum activation change and maximum prediction change relative to a singleton query as the query batch grows from 1 to 2048.

### 8.1 Support-row order permutation

The support-row order control fixes the support pairs $(x_i,y_i)$ for each seed and applies 10 random row permutations, giving 50 paired runs across 5 seeds. All 17 stages are captured and compared on the same query set. The mean absolute prediction change is $0.00098$ (95% CI half-width $3.3\times10^{-5}$), the mean per-permutation maximum change is $0.0236$, the change relative to the prediction standard deviation is $0.00070$, and output $R^2$ is $0.99815$. At the activation level, the mean relative change is $1.2\times10^{-6}$ at `E0`, $0.00157$ at `FD1`, $0.00132$ at `FD2`, $0.00265$ at `CA2`, $0.00281$ at `L7`, and $0.00267$ at `LN`. Stage-wise differences induced by row-order changes remain below $3\times10^{-3}$, and end-to-end prediction differences are on the order of $10^{-3}$.

### 8.2 Query-batch composition

The query-batch control fixes the query $x_*=X_0$, places it first in batches sharing the same fitted model context, and sweeps batch sizes 1, 32, 256, 1024, and 2048 over 5 seeds, using the singleton batch (size 1) as reference. Relative to the singleton query, the maximum absolute prediction changes at batch sizes 32, 256, 1024, and 2048 are $0.00033$, $0.00120$, $0.00509$, and $0.00519$; the mean absolute changes are $0.000108$, $0.000407$, $0.00166$, and $0.00198$. The early stage `E0` shows no change at any batch size, and `FD1` changes by at most $2.2\times10^{-6}$ (batch sizes 1024 and 2048). Changes concentrate in later stages: at batch size 1024 the maximum relative changes are $0.00272$ at `CA2`, $0.00237$ at `L2`, $0.00360$ at `L7`, and $0.00393$ at `LN`; at batch size 2048 the corresponding values are $0.00272$, $0.00235$, $0.00357$, and $0.00417$. For batch sizes 32 and 256, the maximum relative changes across stages are $0.00124$ and $0.00133$, occurring at `L8` and `L7`. Query-batch composition affects query activations increasingly with batch size, with a maximum of about four parts per thousand and prediction changes no larger than $0.0052$.

---

## 9. Integrated Discussion, Boundaries, and Conclusions

### 9.1 Integrated Picture Across Experiments

Across the five experiments and basic controls, the same stage-wise pattern recurs. At `E0`, group embeddings already encode products in a form recoverable by nonlinear functions, while linear readability is absent: in Experiment A, linear $R^2$ for $ab$ is $-0.031$ and the quadratic kernel reaches $0.996$. `FD1` and the subsequent feature-distribution layers raise the linear readability of product information while lowering the nonlinear gain: linear $ab$ rises to $0.601$ at `FD1` and $0.974$ at `CA2`, and the nonlinear gain falls from $1.026$ to $0.018$. The squared term $q^2$ in `hidden_quad` reaches linear $R^2$ of $0.880$ at `FD1` in the same way. This change is accompanied by early readout coordinates that are sensitive to input column permutation and label context: in Experiment E, `FD1` linear $R^2(ab)$ ranges from $-0.043$ to $0.563$ across 24 column permutations, and in Experiment C switching label coefficients shifts activations from `FD1` through `CA2` by roughly $10\%$–$20\%$, producing large negative direct cross-context probe transfer. By `FD1` through `CA2`, activations already carry rich information in context-dependent coordinates, and linear readouts depend on the coordinate system of the training context.

A division of labor between `CA` and `L2` appears consistently in Experiments B and D. In the `cascade` task of Experiment B, linear probes at `FD2` and `CA1`–`CA2` read the low-order terms $u,v,cd$ ($R^2$ at `CA2` is $0.953$, $0.976$, and $0.982$), while $abd$, which requires a product of three terms, reaches only $0.120$ and jumps to $0.878$ at `L2`. In the nested control, adding the hidden representation raises $abd$ by $0.132$ at `CA2` and by $0.889$ at `L2`. In Experiment D, cross-fit linear readouts for `cascade` $y$ and $abd$ are likewise low at `CA2` ($-0.672$ and $-2.234$) and recover to $0.817$ and $0.602$ at `L2`. `L2` and later ICL blocks establish high-order readout coordinates that can be shared across fits and across same-sign contexts: across the six tasks in Experiment D, cross-fit $R^2$ for $y$ is $0.817$ to $0.990$ at `L2` and $0.939$ to $0.997$ at `L7`. In `hidden_quad`, the linear probe has higher error and a negative bias for target $y$ in the largest $|ab|$ quartile (`L2` MAE $0.374$, bias $-0.021$) than in lower quartiles, and the corresponding MLP top-quartile MAE grows to $0.498$. The quadratic residual retains nonlinear components at large amplitudes, and linear and MLP readouts differ in the tail.

Experiments C and D together characterize context-induced coordinate changes and the limits of shared readout. In Experiment C, the same inputs keep high CKA between same-sign contexts D1 and D2 and separate in the middle and late ICL layers under opposite-sign D3. Cross-context transfer is negative from `FD1` through `CA2`; after `L2`, same-sign contexts recover gradually, with D1→D2 $ab$ transfer rising from $0.459$ at `L2` to $0.938$ at `L7`, while transfers involving D3 remain near $-3.0$. After `L2`, probe weight cosines are $0.396$ to $0.489$ for D1–D2 and $-0.162$ to $-0.325$ for D1–D3. In Experiment D, the five tasks other than `context_coeff` maintain high CKA across fits (all above $0.965$), and pairwise weight cosines after `FD2` are mostly $0.11$ to $0.39$. For `context_coeff`, CKA drops from $0.989$ at `FD1` to $0.558$ at `L7`, while cross-fit linear $R^2$ for $y$ still reaches $0.939$ at `L7`. The shared head is fitted on pooled covariance from 15 fits and can identify readout directions stable across support sets; single-fit weight cosines and pairwise CKA measure similarity at another level. The 95%-energy principal-subspace test for `context_coeff` supports $\mathrm{sim}(S_{\alpha ab},S_y)>\mathrm{sim}(S_{ab},S_y)$ at `FD1`, `FD2`, and `CA2` (differences $0.0368$, $0.0640$, and $0.0569$, with resampling intervals above zero), while the difference intervals at `L2` and `L7` include zero. This fit-specific subspace difference is concentrated in early and middle stages; whether deeper layers share more subspace structure requires higher dimension and more fits to resolve.

Experiments E and the basic controls bound the scope of these mechanism conclusions. Column permutation changes how $a$ and $b$ co-occur in early tokens, so `FD1` linear readability depends on structural class (with `n_groups_ab=2`, $0.501$ under fixed and $0.525$ under `shuffle`; otherwise $-0.011$ and $-0.002$). Class differences disappear from `L2`, and output $R^2(y)$ across all 960 runs lies between $0.9976$ and $0.9988$. Toggling the fingerprint changes internal dimension and column order, while output $R^2(y)$ is about $0.998$ to $0.999$ in all four fingerprint 2×2 cells. Duplicating 10% of support rows changes relative activations by $0.128$ to $0.405$ with the fingerprint on and by $0.033$ to $0.090$ with it off, with mean absolute prediction changes of $0.0162$ and $0.0097$. Support-row order and query-batch composition produce maximum effects of about $10^{-3}$ and $5\times10^{-3}$, smaller than the effects of label-context switching and cross-fit variation.

These results point to three properties. Input group embeddings already carry interaction information recoverable by nonlinear probes; query representations change from `FD1` onward with support labels and their context coefficients, showing early dynamic conditioning driven by support labels; representation reorganization spans the feature-distribution embedder, column aggregator, and ICL layers, with linear readability, context-dependent coordinates, and cross-fit shared readout changing at different depths. The source audit shows labels entering training rows through `col_y_encoder` and `icl_y_encoder`; both `FD1` and the ICL may participate in label-information transfer. The relative causal contributions of the two paths, and whether `FD1` uses sample-level pairing or label marginal statistics, are questions for the next stage of experiments.

### 9.2 Established Conclusions and Unproven Questions

| Established experimental conclusion | Unproven question |
| --- | --- |
| `E0` already contains nonlinearly decodable $ab$ information: linear $R^2=-0.031$, quadratic kernel $0.996$ | `FD1` performs multiplication, or `FD1` is a causally sufficient multiplicative module |
| Different mathematical terms have different linear-readability trajectories: $q^2$ in `hidden_quad` reaches $0.880$ at `FD1`; $abd$ in `cascade` is $0.120$ at `CA2` and $0.878$ at `L2` | Algebraic interaction order necessarily maps to deeper internal computation, or high-order information is intrinsically harder to represent linearly |
| Labels enter training rows through `col_y_encoder` and `icl_y_encoder`; query representations depend on context coefficients from `FD1`, and output scales nearly linearly with the coefficient | Relative causal contributions of the two label paths; whether `FD1` relies on label marginal statistics or sample-level label pairing |
| Deep ICL linear readout is substantially shareable across fits and across same-sign contexts; shared deep readout can coexist with low single-fit weight cosines | All tasks share a unified, low-rank, cross-fit-transferable arithmetic computational subspace; an identical set of linear readout coordinates across tasks |
| The fit-specific weight-subspace difference in `context_coeff` is detectable at `FD1` through `CA2` under the 95%-energy definition | Stability of this difference at `L2` and `L7`, across energy thresholds, and under more fits |
| Early structural perturbations (column permutation, Fingerprint) change `FD1` linear readability while end-to-end prediction remains stable | Necessity of CLS tokens or specific attention heads in the column aggregator for cross-feature composition; which layers and heads causally implement the `L2` linear readout of $abd$ |
| Division of labor between early feature-distribution stages and `L2` in high-order linear readout; the `CA2` linear $y$ readout mainly tracks low-order terms | The specific type of algorithm implemented by the model and the complete causal path and circuit from input to output |

### 9.3 Scope and Limitations

The conclusions of this report rest on the following scope. All data are synthetic tasks with independent standard Gaussian features. The model is the single `TabPFN-3.5-fast` checkpoint with random state fixed at 42, and the main conclusions come from 20 DGP seeds or 20 support-set fits. Other checkpoints, real tabular datasets, and other sample sizes are outside this scope.

Probes and alignment metrics describe correlation and decodability. A near-zero linear probe indicates that linear functions fail to read the target for the given features and sample size; it does not exclude nonlinear decodability at higher order or larger sample size. The MLP probes in Experiments A and B cover only finite widths, finite initialization seeds, and finite families of nonlinearities. CKA, CCA, principal-angle cosines, and probe weight cosines describe geometric similarity of representations and readout directions; they do not identify specific circuits or causal sufficiency. Context switching, permutations, duplicate rows, and Task Vector interventions provide intervention-level evidence, but the interventions remain limited to inputs, labels, and Task Vector weights and do not directly ablate internal neurons or attention heads.

The design of Experiment D introduces several limits. Across the 20 fits of one task, query inputs are shared, so the 190 fit pairs are not independent samples. The cross-fit head uses pooled covariance from 15 fits, and omitting 5 fits may reduce sample efficiency. Affine calibration estimates scale and bias from the first 256 held-out test rows, which carry labels; calibration results therefore bound the effect of coordinate and scale mismatch and do not represent label-free ICL adaptation. Principal-subspace similarity depends on the 95% energy threshold and effective-rank selection. At a 99% threshold, the three targets' principal subspaces nearly coincide, and the difference intervals at `L2` and `L7` include zero; early and middle-stage conclusions should be read as fit-specific subspace structure under 95% energy truncation. Each bootstrap draw uses 15 fits, and interval width is constrained by the total of 20 fits.

Experiment C uses only three coefficient levels $\alpha\in\{1,2,-1\}$ and a fixed coefficient of 1 on $c$, with 20 seeds. Negative transfer is large, and its sources include training-row coordinate changes, probe variance inflation, and extrapolation; the report does not decompose their relative contributions. In Experiment B, raw explicit polynomial baselines solve both tasks with $R^2$ near 1. This report examines decodable structure and probe behavior in hidden representations and does not assess intrinsic task difficulty; each error bin contains 128 rows, so bin-level sampling fluctuation in the high-$|ab|$ tail also limits detailed interpretation. Experiment E greedily selects 24 of 120 permutations, and its `shuffle` internal column order is one realization at seed 42; permutation classification and structural-flag results depend on that internal column order.

### 9.4 Conclusions

Under a unified protocol, `TabPFN-3.5-fast` encodes products nonlinearly at `E0`, and `FD1` increases linear readability and establishes early coordinates sensitive to column permutation and context. The `CA` stages linearly read low-order terms and intermediate-accuracy final outputs. `L2` and later ICL blocks support stable linear readout of high-order interactions ($abd$ and three-dimensional residuals) and share readout directions across support-set fits at depth. Coupling between label context and early readout coordinates is associated with cross-context and cross-fit transfer failures, and scalar rescaling accounts for part of the effect. The early and middle-stage principal-subspace difference in `context_coeff` supports greater sharing between the context-modulated target and the final output in fit-specific directions under the 95%-energy definition. All effects are bounded to synthetic Gaussian DGPs, a single checkpoint, 20 seeds, and linear-readout statistics.

---

## 10. Reproducibility Information and Result File Index

All experiments ran under Python 3.13.3, PyTorch 2.9.1+cu126 (CUDA 12.6, NVIDIA GeForce RTX 4060), NumPy 2.5.1, and `tabpfn==10.3.0`. The checkpoint is `tabpfn-v3.5-fast-20260909.safetensors` (SHA256 `14e0b81285bca7a6d1ef121169f27f651f76dff49cad6c0b8779d5c836018550`), located through the environment variable `TABPFN_MODEL_PATH`. The inference configuration uses `n_estimators=1`, `random_state=42`, `FINGERPRINT_FEATURE=True` (except in the Experiment E ablation), and `FEATURE_SHIFT_METHOD="shuffle"`; the fixed-column-order control in Experiment E uses `None`. The preprocessing chain is `TorchAddFingerprintFeaturesStep`, `TorchShuffleFeaturesStep`, `TorchSoftClipOutliersStep`. Initialization, hook module names, tensor shapes and statistics, probe parameters, and DGP hashes are recorded in `experiments/extended/results/metadata.json`.

Code and results reside under `experiments/extended/`:

* `extended_lib.py`: shared data protocol, DGP targets, model construction, 17-stage hook capture, token-group parsing, linear and polynomial-kernel ridge probes, MLP probes, summary statistics, and JSON writing.
* `exp_a_probe_complexity.py`: Experiment A; writes `results/results_a_probe_complexity.json`, `results/results_a_preds_ab.npz`, and `results/metadata.json`.
* `exp_b_cascade_residual.py`: Experiment B; writes `results/results_b_cascade_residual.json`, containing `cascade_summary`, `cascade_runs`, `quad_summary`, `quad_runs`, and `config`.
* `exp_c_context_switch.py`: Experiment C; writes `results/results_c_context_switch.json`, containing `summary`, `runs`, and `config`.
* `exp_d_crossfit_alignment.py`: Experiment D; writes `results/results_d_crossfit_alignment.json` incrementally per task with `probe_metrics`, `alignment`, `context_coeff_subspaces`, and global `config`. `context_coeff_subspaces` records principal-subspace similarities at the 95% energy threshold, effective ranks, singular-value spectra, threshold sensitivity from 80% to 99%, and 200-resample intervals. The script accepts `EXT_D_TASKS` to rerun selected tasks and merge them into the existing JSON.
* `exp_e_permutation.py`: Experiment E and the two basic controls; writes `results/results_e_permutation.json`, containing `orders`, `selection`, `selected`, `main`, `fingerprint_2x2`, `duplicate_rows`, `support_order`, `query_batch`, and `config`.
* `make_figures_extended.py`: generates 19 figures, `figures/fig_ext_a_*.png` through `figures/fig_ext_e_*.png`, from the JSON files above.
* Run logs are `experiments/extended/logs_a.txt` through `logs_e.txt`. After the energy-rank criterion for the Experiment D subspace test was corrected, `context_coeff` was rerun separately with `EXT_D_TASKS=context_coeff`; its log is `experiments/extended/logs_d_context_rerun.txt`, and the other five tasks are unchanged from the main run.

The full runs of Experiments A, B, C, D, and E took approximately 1429 s, 2272 s, 1423 s, 938 s, and 856 s. The single-task rerun of `context_coeff` in Experiment D after the subspace criterion correction took about 71 s; all runs used one GPU. Each JSON file stores per-seed or per-fit raw metrics together with mean, standard deviation, median, 95% confidence interval, and sample count; every number in this report is read directly from these files. To reproduce, run `exp_a` through `exp_e` and then `make_figures_extended.py`; each experiment script accepts environment variables such as `EXT_N_SEEDS` to shorten runs for inspection.

---
