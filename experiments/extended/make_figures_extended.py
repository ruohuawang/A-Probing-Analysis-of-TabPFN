# -*- coding: utf-8 -*-
"""Generate all figures for extended report (Experiments A-E and controls)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
FIG = HERE.parent.parent / "figures"
FIG.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "legend.fontsize": 7.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "savefig.dpi": 190, "figure.facecolor": "white", "axes.facecolor": "white",
})
COL = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#17becf"]


def load(name):
    return json.loads((RES / name).read_text(encoding="utf-8"))


def clean(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, alpha=0.25, lw=0.6)


def err_from(summary_entry):
    mu = summary_entry["mean"]
    se = summary_entry.get("ci95")
    if se is None or not np.isfinite(se):
        se = summary_entry.get("std", 0.0)
    return mu, (se if np.isfinite(se) else 0.0)


def fig_a():
    d = load("results_a_probe_complexity.json")["summary"]
    stages = ["E0", "FD1", "FD2", "CA2", "L2", "L7"]
    probes = [("linear", "Linear ridge", "-o"), ("poly2", "Poly-2 kernel ridge", "-s"),
              ("mlp_1", "MLP (64)", "-^"), ("mlp_2", "MLP (64,32)", "-d")]
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.0), sharey=True)
    for ax, target in zip(axes, ["ab", "y"]):
        for i, (p, lab, fmt) in enumerate(probes):
            mu, se = zip(*[err_from(d["main"][s][p][target]["r2"]) for s in stages])
            ax.errorbar(range(len(stages)), mu, yerr=se, fmt=fmt, ms=4.5, lw=1.5,
                        color=COL[i], capsize=2.5, label=lab)
        raw_lin = d["raw_input_baselines"][target]["linear"]["mean"]
        raw_poly = d["raw_input_baselines"][target]["poly2"]["mean"]
        ax.axhline(raw_lin, color="#555555", ls=":", lw=1.1, label="raw input, linear")
        ax.axhline(raw_poly, color="#999999", ls="--", lw=1.1, label="raw input, poly-2")
        ax.set_xticks(range(len(stages)), stages)
        ax.set_ylim(-0.08, 1.04)
        ax.set_xlabel("Stage")
        ax.set_ylabel("Test $R^2$")
        ax.set_title(f"Target: {target}")
        clean(ax)
        ax.legend(loc="lower right", frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "fig_ext_a_probe_curves.png")
    plt.close(fig)

    # delta with two-level bootstrap
    boot = d["delta_two_level_bootstrap_ab"]
    fig, ax = plt.subplots(figsize=(7.0, 3.4))
    width = 0.26
    for j, (p, lab) in enumerate([("poly2", "Poly-2 $-$ Linear"), ("mlp_1", "MLP-1 $-$ Linear"),
                                  ("mlp_2", "MLP-2 $-$ Linear")]):
        xs = np.arange(len(stages)) + (j - 1) * width
        means = [boot[s][p]["mean_seed_delta"] for s in stages]
        los = [means[k] - boot[s][p]["two_level_ci95"][0] for k, s in enumerate(stages)]
        his = [boot[s][p]["two_level_ci95"][1] - means[k] for k, s in enumerate(stages)]
        ax.bar(xs, means, width, yerr=[los, his], capsize=2.5, color=COL[j], label=lab, alpha=0.85)
    ax.set_xticks(np.arange(len(stages)), stages)
    ax.set_ylabel(r"$\Delta R^2(ab)$ vs linear probe")
    ax.set_title("Nonlinear minus linear probe gain on $ab$ (two-level bootstrap 95% CI)")
    clean(ax)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "fig_ext_a_delta_bootstrap.png")
    plt.close(fig)

    # token objects
    tok = d["token"]
    objs = [k for k in tok.keys()]
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.4), sharey=True)
    labels_short = [k.replace("-col_abc", " col{a,b,c}").replace("-col_abfp", " col{a,b,fp}")
                    .replace("-FEAT_all", " FEAT all").replace("-CLS_all", " CLS all")
                    .replace("-full", " full") for k in objs]
    for ax, target in zip(axes, ["ab", "y"]):
        width = 0.2
        for j, (p, lab) in enumerate([("linear", "Linear"), ("poly2", "Poly-2"),
                                      ("mlp_1", "MLP-1"), ("mlp_2", "MLP-2")]):
            means = [tok[k].get(p, {}).get(target, {}).get("mean", np.nan) for k in objs]
            errs = [err_from(tok[k][p][target])[1] if target in tok[k].get(p, {}) else 0.0 for k in objs]
            means = [0.0 if not np.isfinite(v) else v for v in means]
            ax.bar(np.arange(len(objs)) + (j - 1.5) * width, means, width, yerr=errs,
                   capsize=1.8, color=COL[j], label=lab)
        ax.axhline(d["raw_input_baselines"][target]["linear"]["mean"], color="#555555", ls=":", lw=1)
        ax.set_xticks(np.arange(len(objs)), labels_short, rotation=35, ha="right")
        ax.set_ylim(-0.08, 1.05)
        ax.set_ylabel("Test $R^2$")
        ax.set_title(f"Token-level objects, target {target}")
        clean(ax)
        if target == "ab":
            ax.legend(frameon=False, ncol=2, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG / "fig_ext_a_token_raw.png")
    plt.close(fig)

    # generalization / capacity
    cap = d.get("capacity_sweep", {})
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.8))
    ax = axes[0]
    cfgs = ["w32", "w64", "w128", "w32_32", "w64_32", "w128_32"]
    for i, s in enumerate(["E0", "FD1", "FD2", "L2"]):
        if s not in cap:
            continue
        vals = [cap[s][c]["r2_test"]["mean"] for c in cfgs]
        ax.plot(range(len(cfgs)), vals, "-o", ms=4, color=COL[i], label=s)
    ax.set_xticks(range(len(cfgs)), cfgs, rotation=20)
    ax.set_ylabel("Test $R^2(ab)$, MLP probe")
    ax.set_title("MLP capacity sweep")
    clean(ax)
    ax.legend(frameon=False)
    ax = axes[1]
    if "E0" in cap and "wd_sweep" in cap["E0"]:
        wds = sorted(cap["E0"]["wd_sweep"].keys(), key=lambda x: float(x))
        for j, (key, lab) in enumerate([("r2_train", "train"), ("r2_val", "validation"), ("r2_test", "test")]):
            vals = [cap["E0"]["wd_sweep"][w][key]["mean"] for w in wds]
            ax.plot(range(len(wds)), vals, "-o", ms=4, color=COL[j], label=lab)
        ax.set_xticks(range(len(wds)), wds)
        ax.set_ylabel("$R^2(ab)$, E0 MLP (64)")
        ax.set_title("Weight decay sweep at E0")
        clean(ax)
        ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "fig_ext_a_generalization.png")
    plt.close(fig)

    # all-stage linear R2 for ab/y/a/b/c
    allst = L_STAGES
    fig, ax = plt.subplots(figsize=(10.5, 3.6))
    for i, t in enumerate(["ab", "y", "a", "b", "c"]):
        vals = [d["stage_linear_all"][s][t]["mean"] for s in allst]
        ax.plot(range(len(allst)), vals, "-o", ms=3.5, lw=1.4, color=COL[i], label=t)
    ax.set_xticks(range(len(allst)), allst, rotation=45)
    ax.set_ylabel("Test $R^2$, linear probe")
    ax.set_title("All 17 stages, linear probe (mean over seeds)")
    clean(ax)
    ax.legend(frameon=False, ncol=5)
    fig.tight_layout()
    fig.savefig(FIG / "fig_ext_a_allstages.png")
    plt.close(fig)


L_STAGES = ["E0", "FD1", "FD2", "FD3", "CA1", "CA2", "CA3", "L0",
            "L1", "L2", "L3", "L4", "L5", "L6", "L7", "L8", "LN"]


def fig_b():
    d = load("results_b_cascade_residual.json")
    cs = d["cascade_summary"]
    stages = ["E0", "FD1", "FD2", "CA1", "CA2", "L2", "L4", "L7"]
    targets = ["u", "v", "cd", "abd", "y"]
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.0), sharey=True)
    for ax, pname, title in [(axes[0], "linear", "Linear probe"), (axes[1], "mlp", "MLP (64) probe")]:
        for i, t in enumerate(targets):
            if pname == "linear":
                mu = [cs[s][t]["linear"]["mean"] for s in stages]
                se = [cs[s][t]["linear"].get("ci95", 0) or 0 for s in stages]
            else:
                mu = [cs[s][t]["mlp"]["mean"] for s in stages]
                se = [cs[s][t]["mlp"].get("ci95", 0) or 0 for s in stages]
            ax.errorbar(range(len(stages)), mu, yerr=se, fmt="-o", ms=4, lw=1.5,
                        capsize=2, color=COL[i], label=t)
        ax.set_xticks(range(len(stages)), stages)
        ax.set_ylim(-0.08, 1.04)
        ax.set_xlabel("Stage")
        ax.set_ylabel("Test $R^2(v_s | h_s)$")
        ax.set_title(f"Cascade task: {title}")
        clean(ax)
        ax.legend(frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(FIG / "fig_ext_b_cascade_stages.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.6, 3.8))
    width = 0.15
    for j, t in enumerate(targets):
        vals = [cs["nested"][s][t]["delta_vs_x2"]["mean"] for s in stages]
        ax.bar(np.arange(len(stages)) + (j - 2) * width, vals, width, color=COL[j], label=t)
    ax.axhline(0, color="#333333", lw=0.8)
    ax.set_xticks(np.arange(len(stages)), stages)
    ax.set_ylabel(r"$\Delta R^2$ of Ridge($[X^2, h_s]$) over Ridge($X^2$)")
    ax.set_title("Nested comparison: adding hidden state to explicit degree-2 input features")
    clean(ax)
    ax.legend(frameon=False, ncol=5)
    fig.tight_layout()
    fig.savefig(FIG / "fig_ext_b_nested.png")
    plt.close(fig)

    raw = cs["raw_baselines"]
    print("[fig_b] raw baselines abd:", {k: (round(v["mean"], 3) if isinstance(v, dict) and "mean" in v else v) for k, v in raw["abd"].items()})

    qs = d["quad_summary"]
    qstages = ["E0", "FD1", "FD2", "CA2", "L2", "L4", "L7"]
    qtargets = ["m", "q2", "f", "y"]
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.0), sharey=True)
    for ax, pname, title in [(axes[0], "linear", "Linear probe"), (axes[1], "mlp", "MLP (64) probe")]:
        for i, t in enumerate(qtargets):
            if pname == "linear":
                mu = [qs[s][t]["linear"]["r2"]["mean"] for s in qstages]
                se = [qs[s][t]["linear"]["r2"].get("ci95", 0) or 0 for s in qstages]
            else:
                mu = [qs[s][t]["mlp"]["r2"]["mean"] for s in qstages]
                se = [qs[s][t]["mlp"]["r2"].get("ci95", 0) or 0 for s in qstages]
            ax.errorbar(range(len(qstages)), mu, yerr=se, fmt="-o", ms=4, lw=1.5,
                        capsize=2, color=COL[i], label=t)
        ax.set_xticks(range(len(qstages)), qstages)
        ax.set_ylim(-0.08, 1.04)
        ax.set_xlabel("Stage")
        ax.set_ylabel("Test $R^2$")
        ax.set_title(f"hidden_quad: {title}")
        clean(ax)
        ax.legend(frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(FIG / "fig_ext_b_quad_stages.png")
    plt.close(fig)

    # binned errors for hidden_quad at L2 (and CA2)
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.6))
    stage_use = "L2"
    for ax, t in zip(axes, ["f", "y", "m"]):
        for j, pname in enumerate(["linear", "mlp"]):
            mae = [qs[stage_use][t][pname][f"bin{b}_mae"]["mean"] for b in range(4)]
            bias = [qs[stage_use][t][pname][f"bin{b}_bias"]["mean"] for b in range(4)]
            ax.plot(range(4), mae, "-o", color=COL[j], ms=4, label=f"{pname} MAE")
            ax.plot(range(4), bias, "--s", color=COL[j], ms=3.5, alpha=0.75, label=f"{pname} bias")
        ax.axhline(0, color="#333333", lw=0.7)
        ax.set_xticks(range(4), ["Q1", "Q2", "Q3", "Q4"])
        ax.set_xlabel("|ab| quartile")
        ax.set_ylabel("Error / bias")
        ax.set_title(f"hidden_quad {stage_use}, target {t}")
        clean(ax)
        ax.legend(frameon=False, fontsize=6.5)
    fig.tight_layout()
    fig.savefig(FIG / "fig_ext_b_quad_bins.png")
    plt.close(fig)


def fig_c():
    d = load("results_c_context_switch.json")
    s = d["summary"]
    stages = L_STAGES
    pairs = ["0-1", "0-2", "1-2"]
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 3.8))
    for i, pk in enumerate(pairs):
        mu = [s["activation"][st][pk]["rel_mean"]["mean"] for st in stages]
        se = [s["activation"][st][pk]["rel_mean"].get("ci95", 0) or 0 for st in stages]
        axes[0].errorbar(range(len(stages)), mu, yerr=se, fmt="-o", ms=4, capsize=2, color=COL[i], label=pk)
        mu = [s["activation"][st][pk]["cka"]["mean"] for st in stages]
        se = [s["activation"][st][pk]["cka"].get("ci95", 0) or 0 for st in stages]
        axes[1].errorbar(range(len(stages)), mu, yerr=se, fmt="-o", ms=4, capsize=2, color=COL[i], label=pk)
    for ax, ylab, title in [(axes[0], "Relative activation change", "Activation sensitivity to label context"),
                            (axes[1], "Linear CKA", "Linear CKA between contexts")]:
        ax.set_xticks(range(len(stages)), stages, rotation=45)
        ax.set_xlabel("Stage")
        ax.set_ylabel(ylab)
        ax.set_title(title)
        clean(ax)
        ax.legend(frameon=False, title="context pair")
    fig.tight_layout()
    fig.savefig(FIG / "fig_ext_c_sensitivity.png")
    plt.close(fig)

    pstages = ["E0", "FD1", "FD2", "CA2", "L2", "L4", "L7", "LN"]
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 3.8), sharey=True)
    for ax, key, title in [(axes[0], "ab_r2", r"Probe target $ab$"),
                           (axes[1], "y_source_r2", r"Probe target $y_s$")]:
        for i, (src, tgt) in enumerate([("0", "0"), ("0", "1"), ("0", "2"), ("1", "0"), ("2", "0")]):
            k = f"{src}->{tgt}"
            mu = [s["transfer"][st][k][key]["mean"] for st in pstages]
            ax.plot(range(len(pstages)), mu, "-o", ms=4, lw=1.4, color=COL[i % len(COL)], label=f"{src}->{tgt}")
        ax.set_xticks(range(len(pstages)), pstages)
        ax.set_yscale("symlog", linthresh=0.1)
        ax.set_ylim(-300, 1.05)
        ax.set_xlabel("Stage")
        ax.set_ylabel("Test $R^2$, transferred probe (symlog)")
        ax.set_title(title)
        clean(ax)
        ax.legend(frameon=False, ncol=2, title="source->target")
    fig.tight_layout()
    fig.savefig(FIG / "fig_ext_c_transfer.png")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 3.8))
    for i, pk in enumerate(pairs):
        for key, ls, alpha in [("cos_mean_wab_src", "-", 1.0), ("cos_mean_wy_src", "--", 0.8)]:
            vals = [s["transfer"][st]["meandiff"][pk][key]["mean"] for st in pstages]
            axes[0].plot(range(len(pstages)), vals, ls, marker="o", ms=3.5, lw=1.3, alpha=alpha,
                         color=COL[i], label=f"{pk} {key.split('_')[-2]}")
    axes[0].axhline(0, color="#333333", lw=0.8)
    axes[0].set_xticks(range(len(pstages)), pstages)
    axes[0].set_xlabel("Stage")
    axes[0].set_ylabel("Cosine(mean diff, probe weights)")
    axes[0].set_title("Mean activation difference vs probe weight directions")
    clean(axes[0])
    axes[0].legend(frameon=False, ncol=2, fontsize=6.5)
    # paired prediction difference stats
    keys = [f"{a}->{b}" for a, b in [(0, 1), (0, 2), (1, 2)]]
    x = np.arange(len(keys))
    width = 0.25
    axes[1].bar(x - width, [s["paired"][k]["corr"]["mean"] for k in keys], width, color=COL[0], label="corr")
    axes[1].bar(x, [s["paired"][k]["r2_ols_dt_on_dp"]["mean"] for k in keys], width, color=COL[1], label="$R^2$ of OLS")
    axes[1].bar(x + width, [s["paired"][k]["ols_slope_dt_on_dp"]["mean"] for k in keys], width, color=COL[2], label="slope")
    axes[1].axhline(1.0, color="#555555", ls=":", lw=1)
    axes[1].axhline(0.0, color="#333333", lw=0.7)
    axes[1].set_xticks(x, keys)
    axes[1].set_xlabel("Context pair (prediction change)")
    axes[1].set_ylabel("Paired difference statistics")
    axes[1].set_title("Paired prediction changes across contexts")
    clean(axes[1])
    axes[1].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "fig_ext_c_meandiff.png")
    plt.close(fig)


def fig_d():
    d = load("results_d_crossfit_alignment.json")
    tasks = d["tasks"]
    primary = {task: "y" for task in ["ab_plus_c", "hidden_abs", "hidden_quad",
                                      "context_coeff", "cascade", "noise"]}
    stages = ["FD1", "FD2", "CA2", "L2", "L7"]
    fig, axes = plt.subplots(2, 3, figsize=(12.0, 6.6), sharey=True)
    for ax, (task, t) in zip(axes.ravel(), primary.items()):
        m = tasks[task]["probe_metrics"]
        for j, (key, lab, fmt) in enumerate([("within_fit", "within-fit", "-o"),
                                             ("pooled_within", "pooled-within", "-s"),
                                             ("cross_fit", "cross-fit (4-fold)", "-^"),
                                             ("affine_scale_bias", "cross + affine (scale,bias)", "--d")]):
            mu = [m[st][t][key]["mean"] for st in stages]
            ax.plot(range(len(stages)), mu, fmt, ms=4, lw=1.4, color=COL[j], label=lab)
        ax.set_xticks(range(len(stages)), stages)
        ax.set_ylim(-0.12, 1.04)
        ax.set_xlabel("Stage")
        ax.set_ylabel("Held-out $R^2$")
        ax.set_title(f"{task}: {t}")
        clean(ax)
        if task == "ab_plus_c":
            ax.legend(frameon=False, fontsize=6.5, loc="lower right")
    fig.suptitle("Cross-fit generalization under independent context sets (mean over fits / folds; values < -0.12 clipped)", y=1.0)
    fig.tight_layout()
    fig.savefig(FIG / "fig_ext_d_crossfit.png")
    plt.close(fig)

    # alignment metrics
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.8))
    metrics = [("cka", "Linear CKA"), ("cca_mean_top32", "CCA mean (top-32 PCs)"),
               ("principal_angle_mean_cos", "Principal-angle mean cosine")]
    for ax, (key, title) in zip(axes[:2], metrics[:2]):
        for ti, task in enumerate(tasks.keys()):
            al = tasks[task]["alignment"]
            vals = [al[st][key]["mean"] for st in stages]
            ax.plot(range(len(stages)), vals, "-o", ms=3.5, lw=1.2, color=COL[ti % len(COL)], label=task)
        ax.set_xticks(range(len(stages)), stages)
        ax.set_ylim(0, 1.03)
        ax.set_xlabel("Stage")
        ax.set_ylabel(title)
        ax.set_title(title)
        clean(ax)
        if key == "cka":
            ax.legend(frameon=False, fontsize=6.5)
    ax = axes[2]
    for ti, task in enumerate(tasks.keys()):
        al = tasks[task]["alignment"]
        t = primary[task]
        vals = [al[st]["weight_cosine"][t]["mean"] for st in stages]
        ax.plot(range(len(stages)), vals, "-o", ms=3.5, lw=1.2, color=COL[ti % len(COL)], label=task)
    ax.set_xticks(range(len(stages)), stages)
    ax.set_ylim(-1.0, 1.02)
    ax.axhline(0, color="#333333", lw=0.7)
    ax.set_xlabel("Stage")
    ax.set_ylabel("Weight cosine across fits")
    ax.set_title(f"Probe weight cosine ({ 'primary target' })")
    clean(ax)
    fig.tight_layout()
    fig.savefig(FIG / "fig_ext_d_alignment.png")
    plt.close(fig)

    # context_coeff subspace
    sub = tasks["context_coeff"].get("context_coeff_subspaces")
    if sub:
        fig, ax = plt.subplots(figsize=(7.4, 3.6))
        x = np.arange(len(stages))
        width = 0.26
        for j, (key, lab) in enumerate([("sim_ab_y", "sim(S_ab, S_y)"), ("sim_alpha_y", "sim(S_alpha_ab, S_y)"),
                                        ("sim_ab_alpha", "sim(S_ab, S_alpha_ab)")]):
            vals = [sub[st][key] for st in stages]
            ax.bar(x + (j - 1) * width, vals, width, color=COL[j], label=lab)
        diffs = [sub[st]["diff_alpha_y_minus_ab_y"] for st in stages]
        lo = [sub[st]["bootstrap_ci95"][0] for st in stages]
        hi = [sub[st]["bootstrap_ci95"][1] for st in stages]
        ax.errorbar(x, diffs, yerr=[np.array(diffs) - np.array(lo), np.array(hi) - np.array(diffs)],
                    fmt="ko", ms=4, capsize=2.5, label="alpha_ab - ab (95% bootstrap CI)")
        ax.axhline(0, color="#333333", lw=0.8)
        ax.set_xticks(x, stages)
        ax.set_ylabel("Mean principal-angle cosine")
        ax.set_ylim(-0.08, 1.22)
        ax.set_title("context_coeff: fit-specific probe subspaces")
        clean(ax)
        ax.legend(frameon=False, fontsize=6.5, ncol=2, loc="upper center")
        fig.tight_layout()
        fig.savefig(FIG / "fig_ext_d_subspace.png")
        plt.close(fig)


def fig_e():
    d = load("results_e_permutation.json")
    # scatter per shift
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.2), sharey=True)
    cats = ["A", "B", "D", "C"]
    cat_col = {"A": COL[0], "B": COL[1], "D": COL[2], "C": COL[3]}
    for ax, shift in zip(axes, ["fixed", "shuffle"]):
        ms = d["main"][shift]["per_perm"]
        xs = [m["r2_ab_FD1"]["mean"] for m in ms]
        ys = [m["r2_y"]["mean"] for m in ms]
        cs = [m["category"] for m in ms]
        for cat in cats:
            if cat in cs:
                idx = [i for i, c in enumerate(cs) if c == cat]
                ax.scatter([xs[i] for i in idx], [ys[i] for i in idx], s=46, color=cat_col[cat],
                           alpha=0.85, edgecolor="white", linewidth=0.5, label=f"cat {cat}")
        for m in ms:
            if m["perm"] in ([0, 1, 2, 3, 4], [3, 1, 4, 0, 2]):
                ax.annotate(str(m["perm"]), (m["r2_ab_FD1"]["mean"], m["r2_y"]["mean"]),
                            fontsize=6, xytext=(3, 2), textcoords="offset points")
        if len(xs) > 1 and np.std(xs) > 1e-9:
            slope, intercept = np.polyfit(xs, ys, 1)
            corr = np.corrcoef(xs, ys)[0, 1]
            ax.set_title(f"{shift} shift: r={corr:.2f}, slope={slope:.2f}")
        else:
            ax.set_title(shift)
        ax.set_xlabel("FD1 linear-probe $R^2(ab)$ (mean over 20 seeds)")
        ax.set_ylabel("Final prediction $R^2(y)$ (mean over 20 seeds)")
        ax.set_xlim(-0.05, 1.02)
        clean(ax)
        ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "fig_ext_e_perm_scatter.png")
    plt.close(fig)

    # stage profile by category for both shifts
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.9), sharey=True)
    for ax, shift in zip(axes, ["fixed", "shuffle"]):
        cats = [c for c in ["A", "B", "D"] if c in d["main"][shift]["category_summary"]]
        for j, cat in enumerate(cats):
            cs = d["main"][shift]["category_summary"][cat]
            ys = [cs[f"r2_ab_{st}"]["mean"] for st in ["FD1", "FD2", "CA2", "L2"]]
            ax.plot(range(4), ys, "-o", ms=4, lw=1.5, color=COL[j], label=f"cat {cat}")
        outv = d["main"][shift]["category_summary"][cats[0]]["r2_y"]
        ax.set_xticks(range(4), ["FD1", "FD2", "CA2", "L2"])
        ax.set_ylim(-0.08, 1.04)
        ax.set_xlabel("Stage")
        ax.set_ylabel("Test $R^2(ab)$, linear probe")
        ax.set_title(f"{shift} shift: $ab$ readability by permutation category")
        clean(ax)
        ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "fig_ext_e_stage_category.png")
    plt.close(fig)

    # fingerprint 2x2
    fp = d["fingerprint_2x2"]["summary"]
    keys = ["fp_ON_identity", "fp_ON_random", "fp_OFF_identity", "fp_OFF_random"]
    labels = ["FP ON, identity", "FP ON, random", "FP OFF, identity", "FP OFF, random"]
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 3.8))
    for j, (k, lab) in enumerate(zip(keys, labels)):
        axes[0].errorbar(range(4), [fp[k][f"r2_ab_{st}"]["mean"] for st in ["FD1", "FD2", "CA2", "L2"]],
                         yerr=[(fp[k][f"r2_ab_{st}"].get("ci95") or 0) for st in ["FD1", "FD2", "CA2", "L2"]],
                         fmt="-o", ms=4, capsize=2, color=COL[j], label=lab)
        axes[1].plot(range(4), [fp[k][f"r2_ab_{st}"]["mean"] for st in ["FD1", "FD2", "CA2", "L2"]],
                     "-o", ms=4, color=COL[j], label=lab)
    axes[0].set_xticks(range(4), ["FD1", "FD2", "CA2", "L2"])
    axes[0].set_ylim(-0.08, 1.04)
    axes[0].set_xlabel("Stage"); axes[0].set_ylabel("Test $R^2(ab)$")
    axes[0].set_title("Fingerprint x permutation: $ab$ probe")
    clean(axes[0]); axes[0].legend(frameon=False, fontsize=6.5)
    # output R2 bars
    x = np.arange(4)
    axes[1].bar(x, [fp[k]["r2_y"]["mean"] for k in keys], color=[COL[j] for j in range(4)], alpha=0.85)
    axes[1].set_xticks(x, ["ON/id", "ON/rand", "OFF/id", "OFF/rand"])
    axes[1].set_ylim(0.9, 1.0)
    axes[1].set_ylabel("Final prediction $R^2(y)$")
    axes[1].set_title("Fingerprint x permutation: output accuracy")
    clean(axes[1])
    fig.tight_layout()
    fig.savefig(FIG / "fig_ext_e_fp2x2.png")
    plt.close(fig)

    # controls
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 6.6))
    so = d["support_order"]["summary"]
    ax = axes[0, 0]
    vals = [so[st]["rel_mean"]["mean"] for st in L_STAGES]
    ax.plot(range(len(L_STAGES)), vals, "-o", ms=3.5, color=COL[0])
    ax.set_xticks(range(len(L_STAGES)), L_STAGES, rotation=45)
    ax.set_yscale("log")
    ax.set_ylabel("Relative activation change (log)")
    ax.set_title(f"Support-row order permutation (10 perms x {d['config']['n_row_seeds']} seeds)")
    clean(ax)
    ax = axes[0, 1]
    du = d["duplicate_rows"]["summary"]
    dstages = ["E0", "FD1", "FD2", "CA2", "L2", "L7"]
    for j, k in enumerate(["fp_ON", "fp_OFF"]):
        ax.plot(range(len(dstages)), [du[k][f"{st}_rel_mean"]["mean"] for st in dstages],
                "-o", ms=4, color=COL[j], label=k)
    ax.set_xticks(range(len(dstages)), dstages)
    ax.set_yscale("log")
    ax.set_ylabel("Relative activation change (log)")
    ax.set_title("Duplicate 10% support rows: FP ON vs OFF")
    clean(ax); ax.legend(frameon=False)
    ax = axes[1, 0]
    de_keys = ["pred_delta_mean", "pred_delta_max"]
    for j, k in enumerate(de_keys):
        ax.bar([j, j + 2], [so[k]["mean"], du["fp_ON"][k]["mean"] if k in du["fp_ON"] else 0],
               color=COL[j], alpha=0.8)
    ax.set_xticks([0, 1, 2, 3], ["row order\nmean", "row order\nmax", "dup\nmean", "dup\nmax"])
    ax.set_ylabel(r"$|\Delta \hat y|$")
    ax.set_title("Prediction change: order vs duplicate controls")
    clean(ax)
    ax = axes[1, 1]
    qb = d["query_batch"]["summary"]
    bss = [str(b) for b in d["config"]["batch_sizes"]]
    bss = [b for b in bss if b in qb]
    vals = [max(qb[b].get(f"{st}_rel_max", 0.0) for st in L_STAGES) for b in bss]
    ax.plot(range(len(bss)), vals, "-o", ms=4, color=COL[0], label="max rel. activation change")
    ax.plot(range(len(bss)), [qb[b]["pred_delta_max"] for b in bss], "-s", ms=4, color=COL[1],
            label="max $|\\Delta \\hat y|$")
    ax.set_xticks(range(len(bss)), bss)
    ax.set_xlabel("Query batch size (x* first)")
    ax.set_ylabel("Max deviation from singleton")
    ax.set_title("Query batch composition control")
    ax.set_yscale("symlog", linthresh=1e-6)
    clean(ax); ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "fig_ext_e_controls.png")
    plt.close(fig)


def main():
    fig_a()
    fig_b()
    fig_c()
    fig_d()
    fig_e()
    print("all figures written to", FIG)


if __name__ == "__main__":
    main()
