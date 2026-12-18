# -*- coding: utf-8 -*-
"""Task-vector / contrastive activation-steering experiment for y = a*b + c.

Follows the protocol of Gupta et al. (2026), Appendix G:
  - model fitted on independent context labels (N=1600 query-free training rows)
  - steering pairs: multiplicative X=(a,b,c), additive X_add=(a,0,c)
  - direction delta = mean(h(X_mult)) - mean(h(X_add)) on a held-out train split
  - alpha selected on a held-out val split
  - final MSE improvement / recovery reported on a held-out test split
  - random / shuffled direction controls and train-val cosine / norm-collapse diagnostics

On TabPFN-3.5-fast the hook site is the residual stream entering the ICL stack
(stage L0); auxiliary sites L2, L5, LN are also swept.  Query rows are steered
(X' = X + alpha * delta), context rows are left unchanged.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "4")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy import stats
from sklearn.model_selection import train_test_split
from tabpfn import TabPFNRegressor

MODEL_PATH = Path(os.environ.get("TABPFN_MODEL_PATH", "tabpfn-v3.5-fast-20260909.safetensors")).expanduser().resolve()
OUT = Path(__file__).resolve().parent

SEED_MODEL = 42
N_MODEL_DATA = 2000
N_CTX_MODEL = 1600          # 80% of 2000, as in official steering_v3_experiment.py
N_STEER = 1024
N_TRAIN, N_VAL, N_TEST = 512, 256, 256
ALPHAS = np.array([0.0, 0.1, 0.2, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0])
SITES = ["L0", "L2", "L5", "LN"]
PRIMARY_SITE = "L0"
N_REPS = 3
REP_MODEL_SEEDS = [42, 43, 44]
REP_STEER_SEEDS = [43, 44, 45]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ----------------------------- data & model -----------------------------
def make_abc(seed: int, n: int):
    rng = np.random.default_rng(seed)
    a = rng.standard_normal(n).astype(np.float32)
    b = rng.standard_normal(n).astype(np.float32)
    c = rng.standard_normal(n).astype(np.float32)
    X = np.stack([a, b, c], axis=1)
    y = (a * b + c).astype(np.float32)
    return X, y


def fit_abc_model(seed: int):
    X, y = make_abc(seed, N_MODEL_DATA)
    X_tr, _, y_tr, _ = train_test_split(X, y, test_size=0.2, random_state=42)
    model = TabPFNRegressor(
        model_path=str(MODEL_PATH), device="cuda", random_state=SEED_MODEL,
        n_estimators=1, inference_config={"FINGERPRINT_FEATURE": True},
    )
    model.fit(X_tr, y_tr)
    return model, float(X_tr.shape[0])


def make_additive_batch(X_mult: np.ndarray) -> np.ndarray:
    X_add = X_mult.copy()
    X_add[:, 1] = 0.0
    return X_add


def targets_from_X(X: np.ndarray, X_add: np.ndarray):
    a = X[:, 0].astype(np.float64)
    b = X[:, 1].astype(np.float64)
    c = X[:, 2].astype(np.float64)
    y_target = a * b + c
    y_base = c
    return y_target, y_base


# ----------------------------- hooks -----------------------------
def _site_module(arch, site: str):
    if site == "L0":
        return None  # pre-hook on icl_blocks[0]
    if site.startswith("L") and site[1:].isdigit():
        k = int(site[1:])
        if k == 0:
            return None
        return arch.icl_blocks[k - 1]
    if site == "LN":
        return arch.output_norm
    raise KeyError(site)


def capture_site_activations(model, X: np.ndarray, n_ctx: float, sites=SITES):
    """Return {site: ndarray[n_query, 1024]} for a predict(X) call."""
    arch = model.model_
    n_ctx = int(n_ctx)
    raw = {s: [] for s in sites}
    handles = []

    if "L0" in sites:
        def pre_icl0(_mod, args, kwargs):
            t = args[0] if len(args) > 0 else next(iter(kwargs.values()))
            raw["L0"].append(t.detach().clone())
        handles.append(arch.icl_blocks[0].register_forward_pre_hook(pre_icl0, with_kwargs=True))

    for s in sites:
        if s == "L0":
            continue
        mod = _site_module(arch, s)

        def make_hook(name):
            def hook(_mod, _inp, out):
                t = out[0] if isinstance(out, tuple) else out
                raw[name].append(t.detach().clone())
            return hook

        handles.append(mod.register_forward_hook(make_hook(s)))

    try:
        with torch.no_grad():
            pred = model.predict(X)
    finally:
        for h in handles:
            h.remove()

    out = {}
    for s in sites:
        if len(raw[s]) != 1:
            raise RuntimeError(f"site {s}: expected 1 forward call, got {len(raw[s])}")
        t = raw[s][0]
        if t.shape[0] != 1 or t.shape[1] != n_ctx + len(X):
            raise RuntimeError(f"site {s}: unexpected shape {tuple(t.shape)}")
        out[s] = np.ascontiguousarray(t[0, n_ctx:].detach().float().cpu().numpy())
        out[s] = out[s].reshape(len(X), -1)
    return out, np.asarray(pred, dtype=np.float64)


def predict_with_steering(model, X: np.ndarray, n_ctx: int, site: str,
                          delta: np.ndarray | None, alpha: float):
    if delta is None or alpha == 0.0:
        with torch.no_grad():
            return np.asarray(model.predict(X), dtype=np.float64)
    arch = model.model_
    delta_t = torch.as_tensor(
        np.asarray(delta, dtype=np.float32), device=DEVICE
    ).reshape(1, 1, -1)
    if site == "L0":
        def pre_hook(_mod, args, kwargs):
            t = args[0] if len(args) > 0 else next(iter(kwargs.values()))
            t = t.clone()
            t[0, n_ctx:] = t[0, n_ctx:] + alpha * delta_t.to(t.device, t.dtype)
            args = list(args)
            if len(args) > 0:
                args[0] = t
            else:
                k = next(iter(kwargs))
                kwargs[k] = t
            return tuple(args), kwargs
        handle = arch.icl_blocks[0].register_forward_pre_hook(pre_hook, with_kwargs=True)
    else:
        mod = _site_module(arch, site)

        def post_hook(_mod, _inp, out):
            def add_to(t):
                t = t.clone()
                t[0, n_ctx:] = t[0, n_ctx:] + alpha * delta_t.to(t.device, t.dtype)
                return t
            if isinstance(out, tuple):
                out = list(out)
                out[0] = add_to(out[0])
                return tuple(out)
            return add_to(out)

        handle = mod.register_forward_hook(post_hook)
    try:
        with torch.no_grad():
            pred = model.predict(X)
    finally:
        handle.remove()
    return np.asarray(pred, dtype=np.float64)


# ----------------------------- metrics -----------------------------
def recovery_stats(steered_y, target_y, baseline_y):
    gaps = target_y - baseline_y
    shifts = steered_y - baseline_y
    with np.errstate(divide="ignore", invalid="ignore"):
        per = np.where(np.abs(gaps) > 1e-6, shifts / gaps, np.nan)
    per = per[np.isfinite(per)]
    if len(per) == 0:
        return float("nan"), float("nan")
    return float(per.mean()), float(per.std(ddof=1))


def mse_improvement(steered_y, target_y, baseline_y):
    base_mse = float(np.mean((baseline_y - target_y) ** 2))
    ste_mse = float(np.mean((steered_y - target_y) ** 2))
    return 100.0 * (base_mse - ste_mse) / base_mse, ste_mse, base_mse


def eval_alpha_curve(model, X_add, X_mult, y_target, y_base, n_ctx,
                     site, delta, alphas):
    curve = []
    for alpha in alphas:
        pred = predict_with_steering(model, X_add, n_ctx, site, delta, float(alpha))
        rec, rec_sd = recovery_stats(pred, y_target, y_base)
        imp, mse_ste, base_mse = mse_improvement(pred, y_target, y_base)
        curve.append({
            "alpha": float(alpha), "recovery": rec, "recovery_sd": rec_sd,
            "mse_improvement_pct": float(imp),
            "mse_steered": float(mse_ste),
            "mse_baseline": float(base_mse),
        })
    return curve


def select_best_alpha(val_curve):
    # Validation selection: lowest steered MSE / largest positive MSE improvement.
    idx = int(np.argmax([r["mse_improvement_pct"] for r in val_curve]))
    return val_curve[idx]["alpha"], idx


def run_replicate(rep: int):
    t0 = time.time()
    model_seed, steer_seed = REP_MODEL_SEEDS[rep], REP_STEER_SEEDS[rep]
    model, n_ctx = fit_abc_model(model_seed)
    n_ctx = int(n_ctx)

    X, _ = make_abc(steer_seed, N_STEER)
    X_tmp, X_test, _, _ = train_test_split(
        X, np.zeros(len(X)), test_size=N_TEST, random_state=42
    )
    X_train, X_val, _, _ = train_test_split(
        X_tmp, np.zeros(len(X_tmp)), test_size=N_VAL, random_state=42
    )
    X_test_add = make_additive_batch(X_test)
    X_val_add = make_additive_batch(X_val)
    X_train_add = make_additive_batch(X_train)
    yt_test, yb_test = targets_from_X(X_test, X_test_add)
    yt_val, yb_val = targets_from_X(X_val, X_val_add)
    yt_train, yb_train = targets_from_X(X_train, X_train_add)

    # sanity of model predictions on full / additive batches
    pred_full_test = predict_with_steering(model, X_test, n_ctx, "L0", None, 0.0)
    pred_add_test = predict_with_steering(model, X_test_add, n_ctx, "L0", None, 0.0)
    full_mse = float(np.mean((pred_full_test - yt_test) ** 2))
    add_mse = float(np.mean((pred_add_test - yt_test) ** 2))
    base_predict_mse = float(np.mean((pred_add_test - yb_test) ** 2))

    # capture activations on train/val pairs
    tr_mult, _ = capture_site_activations(model, X_train, n_ctx)
    tr_add, _ = capture_site_activations(model, X_train_add, n_ctx)
    va_mult, _ = capture_site_activations(model, X_val, n_ctx)
    va_add, _ = capture_site_activations(model, X_val_add, n_ctx)

    res = {
        "rep": rep, "model_data_seed": model_seed, "steer_data_seed": steer_seed,
        "n_ctx": n_ctx,
        "sanity": {
            "full_test_mse": full_mse, "full_test_r2": float(1 - full_mse / np.var(yt_test)),
            "add_batch_mse_to_mult_target": add_mse,
            "add_batch_pred_mse_to_control_target": base_predict_mse,
        },
        "geometry": {}, "steering": {},
    }

    for site in SITES:
        dm = tr_mult[site] - tr_add[site]
        delta_train = dm.mean(axis=0)
        delta_val = (va_mult[site] - va_add[site]).mean(axis=0)
        diff_norms = np.linalg.norm(dm, axis=1)
        cos_tv = float(
            np.dot(delta_train, delta_val)
            / (np.linalg.norm(delta_train) * np.linalg.norm(delta_val) + 1e-12)
        )
        dn = float(np.linalg.norm(delta_train))
        res["geometry"][site] = {
            "delta_norm": dn,
            "delta_val_norm": float(np.linalg.norm(delta_val)),
            "train_val_cosine": cos_tv,
            "per_sample_diff_norm_mean": float(diff_norms.mean()),
            "per_sample_diff_norm_median": float(np.median(diff_norms)),
            "per_sample_diff_norm_q10": float(np.percentile(diff_norms, 10)),
            "per_sample_diff_norm_q90": float(np.percentile(diff_norms, 90)),
            "norm_collapse_ratio_median_over_mean": float(
                np.median(diff_norms) / (dn + 1e-12)
            ),
            "mean_abs_activation_mult": float(np.mean(np.abs(tr_mult[site]))),
            "mean_abs_activation_add": float(np.mean(np.abs(tr_add[site]))),
        }

        # mean-diff direction
        val_curve = eval_alpha_curve(model, X_val_add, X_val, yt_val, yb_val,
                                     n_ctx, site, delta_train, ALPHAS)
        best_alpha, best_idx = select_best_alpha(val_curve)
        # test curve: full sweep for primary site, val-selected only for aux sites
        if site == PRIMARY_SITE:
            test_curve = eval_alpha_curve(model, X_test_add, X_test, yt_test, yb_test,
                                          n_ctx, site, delta_train, ALPHAS)
        else:
            pred_t = predict_with_steering(model, X_test_add, n_ctx, site,
                                           delta_train, best_alpha)
            rec, rec_sd = recovery_stats(pred_t, yt_test, yb_test)
            imp, mse_ste, base_mse = mse_improvement(pred_t, yt_test, yb_test)
            test_curve = [{
                "alpha": float(best_alpha), "recovery": rec, "recovery_sd": rec_sd,
                "mse_improvement_pct": float(imp), "mse_steered": float(mse_ste),
                "mse_baseline": float(base_mse),
            }]
        best_test = test_curve[best_idx] if site == PRIMARY_SITE else test_curve[0]
        res["steering"][site] = {
            "mean_diff": {
                "val_curve": val_curve,
                "val_best_alpha": float(best_alpha),
                "val_best_recovery": val_curve[best_idx]["recovery"],
                "val_best_mse_improvement_pct": val_curve[best_idx]["mse_improvement_pct"],
                "test_curve": test_curve,
                "test_at_val_best": best_test,
                "test_best_recovery_over_alphas": max(r["recovery"] for r in test_curve),
                "test_best_mse_improvement_pct_over_alphas": max(
                    r["mse_improvement_pct"] for r in test_curve
                ),
            },
        }

        # controls at primary site (and at LN as a second site)
        if site in (PRIMARY_SITE, "LN"):
            rng_r = np.random.default_rng(11000 + rep * 17 + (0 if site == "L0" else 1))
            rand_vec = rng_r.standard_normal(delta_train.shape)
            rand_vec *= dn / (np.linalg.norm(rand_vec) + 1e-12)
            rng_s = np.random.default_rng(12000 + rep * 17 + (0 if site == "L0" else 1))
            shuf_vec = rng_s.permutation(delta_train)
            for cname, cvec in [("random", rand_vec), ("shuffled", shuf_vec),
                                ("negative", -delta_train)]:
                vc = eval_alpha_curve(model, X_val_add, X_val, yt_val, yb_val,
                                      n_ctx, site, cvec, ALPHAS)
                ba, bi = select_best_alpha(vc)
                pred_t = predict_with_steering(model, X_test_add, n_ctx, site, cvec, ba)
                rec, rec_sd = recovery_stats(pred_t, yt_test, yb_test)
                imp, mse_ste, base_mse = mse_improvement(pred_t, yt_test, yb_test)
                res["steering"][site][cname] = {
                    "val_best_alpha": float(ba),
                    "test_recovery": rec, "test_recovery_sd": rec_sd,
                    "test_mse_improvement_pct": float(imp),
                    "test_mse_steered": float(mse_ste),
                }

    res["elapsed_seconds"] = time.time() - t0
    return res


def summarize(vals):
    v = np.asarray(vals, dtype=np.float64)
    n = len(v)
    sd = float(v.std(ddof=1)) if n > 1 else 0.0
    half = float(stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n)) if n > 1 else 0.0
    return {
        "n": n, "mean": float(v.mean()), "std": sd, "ci95_half": half,
        "median": float(np.median(v)), "min": float(v.min()), "max": float(v.max()),
    }


def build_summary(reps):
    S = {"geometry": {}, "steering": {}}
    for site in SITES:
        S["geometry"][site] = {
            k: summarize([r["geometry"][site][k] for r in reps])
            for k in ["delta_norm", "train_val_cosine",
                      "per_sample_diff_norm_mean", "per_sample_diff_norm_median",
                      "norm_collapse_ratio_median_over_mean"]
        }
        S["steering"][site] = {}
        md = [r["steering"][site]["mean_diff"] for r in reps]
        S["steering"][site]["mean_diff"] = {
            "val_best_alpha": [r["val_best_alpha"] for r in md],
            "val_best_recovery": summarize([x["val_best_recovery"] for x in md]),
            "val_best_mse_improvement_pct": summarize(
                [x["val_best_mse_improvement_pct"] for x in md]
            ),
            "test_recovery": summarize([x["test_at_val_best"]["recovery"] for x in md]),
            "test_recovery_sd_within": summarize(
                [x["test_at_val_best"]["recovery_sd"] for x in md]
            ),
            "test_mse_improvement_pct": summarize(
                [x["test_at_val_best"]["mse_improvement_pct"] for x in md]
            ),
            "test_best_recovery_over_alphas": summarize(
                [x["test_best_recovery_over_alphas"] for x in md]
            ),
            "test_best_mse_improvement_pct_over_alphas": summarize(
                [x["test_best_mse_improvement_pct_over_alphas"] for x in md]
            ),
        }
        if "random" in reps[0]["steering"][site]:
            for cname in ["random", "shuffled", "negative"]:
                cc = [r["steering"][site][cname] for r in reps]
                S["steering"][site][cname] = {
                    "val_best_alpha": [c["val_best_alpha"] for c in cc],
                    "test_recovery": summarize([c["test_recovery"] for c in cc]),
                    "test_mse_improvement_pct": summarize(
                        [c["test_mse_improvement_pct"] for c in cc]
                    ),
                }
    S["sanity"] = {
        "full_test_r2": summarize([r["sanity"]["full_test_r2"] for r in reps]),
        "add_batch_mse_to_mult_target": summarize(
            [r["sanity"]["add_batch_mse_to_mult_target"] for r in reps]
        ),
        "add_batch_pred_mse_to_control_target": summarize(
            [r["sanity"]["add_batch_pred_mse_to_control_target"] for r in reps]
        ),
    }
    return S


# ----------------------------- figure -----------------------------
INK, MUTED, GRID = "#172033", "#667085", "#E5EAF0"
BLUE, TEAL, AMBER, CORAL, PURPLE, GREEN = (
    "#3568C0", "#21867A", "#D58A27", "#CF5C5C", "#8064A2", "#3C8D4F"
)


def style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial"],
        "axes.unicode_minus": False,
        "font.size": 9.5,
        "axes.labelsize": 10,
        "axes.titlesize": 11,
        "legend.fontsize": 8.2,
    })


def clean_ax(a):
    a.spines[["top", "right"]].set_visible(False)
    a.grid(axis="y", color=GRID, lw=0.7)
    a.set_axisbelow(True)


def make_figure(reps, summary, path: Path):
    style()
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.6), constrained_layout=True)
    ax1, ax2, ax3, ax4 = axes.ravel()
    x = ALPHAS
    rep0 = reps[0]

    # (a) test recovery vs alpha at L0
    clean_ax(ax1)
    ax1.axhline(0, color="#9AA4B2", lw=0.8, ls=":")
    for curl, lab, col, mk, ls in [
        ("mean_diff", "mean-diff δ (test)", CORAL, "o", "-"),
        ("random", "random control", MUTED, "s", "--"),
        ("shuffled", "shuffled δ control", AMBER, "^", ":"),
        ("negative", "−δ control", TEAL, "v", "-."),
    ]:
        if curl == "mean_diff":
            curve = rep0["steering"]["L0"]["mean_diff"]["test_curve"]
            ys = [r["recovery"] for r in curve]
            es = [r["recovery_sd"] / np.sqrt(N_TEST) for r in curve]
        else:
            # controls only stored at val-selected alpha; plot marker point
            c = rep0["steering"]["L0"][curl]
            ax1.scatter([c["val_best_alpha"]], [c["test_recovery"]],
                        marker=mk, color=col, s=30, label=lab, zorder=4)
            continue
        ax1.errorbar(x, ys, yerr=es, marker=mk, ls=ls, color=col,
                     lw=1.6, ms=4, capsize=2.5, label=lab)
    ax1.set_xscale("symlog", linthresh=0.2)
    ax1.set_yscale("symlog", linthresh=1.0)
    ax1.set_xlabel("Steering strength α (symlog)")
    ax1.set_ylabel("Test recovery (symlog scale, fraction of gap)")
    ax1.set_title("(a) Layer-0 task-vector steering: recovery vs α")
    ax1.legend(frameon=False, loc="best")

    # (b) test MSE improvement vs alpha at L0
    clean_ax(ax2)
    ax2.axhline(0, color="#9AA4B2", lw=0.8, ls=":")
    curve = rep0["steering"]["L0"]["mean_diff"]["test_curve"]
    ax2.plot(x, [r["mse_improvement_pct"] for r in curve],
             marker="o", ms=4, lw=1.7, color=BLUE, label="mean-diff δ (test)")
    c = rep0["steering"]["L0"]["random"]
    ax2.scatter([c["val_best_alpha"]], [c["test_mse_improvement_pct"]],
                marker="s", color=MUTED, s=30, label="random control", zorder=4)
    c = rep0["steering"]["L0"]["shuffled"]
    ax2.scatter([c["val_best_alpha"]], [c["test_mse_improvement_pct"]],
                marker="^", color=AMBER, s=30, label="shuffled δ control", zorder=4)
    ax2.set_xscale("symlog", linthresh=0.2)
    ax2.set_yscale("symlog", linthresh=1.0)
    ax2.set_xlabel("Steering strength α (symlog)")
    ax2.set_ylabel("Test MSE improvement % (symlog scale)")
    ax2.set_title("(b) Layer-0 steering: MSE improvement vs α")
    ax2.legend(frameon=False, loc="best")

    # (c) geometry across sites
    clean_ax(ax3)
    xs = np.arange(len(SITES))
    w = 0.35
    cos = [summary["geometry"][s]["train_val_cosine"]["mean"] for s in SITES]
    err = [summary["geometry"][s]["train_val_cosine"]["ci95_half"] for s in SITES]
    ax3.bar(xs - w / 2, cos, w, yerr=err, capsize=2.5, color=BLUE, alpha=0.88,
            label="train–val cosine")
    ratios = [summary["geometry"][s]["norm_collapse_ratio_median_over_mean"]["mean"]
              for s in SITES]
    ax3b = ax3.twinx()
    ax3b.plot(xs + w / 2, ratios, marker="o", color=CORAL, lw=1.6,
              label="collapse ratio (median/‖δ‖)")
    ax3b.set_yscale("log")
    ax3b.set_ylabel("Per-sample ||d|| / ||δ|| (log)", color=CORAL)
    ax3b.tick_params(axis="y", colors=CORAL)
    ax3.set_xticks(xs, SITES)
    ax3.set_ylim(0, 1.05)
    ax3.set_ylabel("Train–val cosine similarity")
    ax3.set_title("(c) Direction geometry by steering site (3 reps)")
    h1, l1 = ax3.get_legend_handles_labels()
    h2, l2 = ax3b.get_legend_handles_labels()
    ax3.legend(h1 + h2, l1 + l2, frameon=False, loc="upper right", fontsize=7.6)

    # (d) stage sweep: test MSE improvement at val-selected alpha
    clean_ax(ax4)
    ax4.axhline(0, color="#9AA4B2", lw=0.8, ls=":")
    md = summary["steering"]
    y = [md[s]["mean_diff"]["test_mse_improvement_pct"]["mean"] for s in SITES]
    eh = [md[s]["mean_diff"]["test_mse_improvement_pct"]["ci95_half"] for s in SITES]
    ax4.bar(np.arange(len(SITES)), y, 0.55, yerr=eh, capsize=3,
            color=[CORAL if v < 0 else TEAL for v in y], alpha=0.88)
    for i, v in enumerate(y):
        ax4.text(i, v + (0.15 if v >= 0 else -0.15), f"{v:.2f}%",
                 ha="center", va="bottom" if v >= 0 else "top", fontsize=8.3, color=INK)
    ax4.set_xticks(np.arange(len(SITES)), SITES)
    ax4.set_ylabel("Test MSE improvement (%)")
    ax4.set_title("(d) Mean-diff steering by site (test, val-selected α)")
    fig.savefig(path, dpi=260, bbox_inches="tight")
    plt.close(fig)


def main():
    t0 = time.time()
    reps = []
    for rep in range(N_REPS):
        print(f"[rep {rep}] model_seed={REP_MODEL_SEEDS[rep]} "
              f"steer_seed={REP_STEER_SEEDS[rep]} ...", flush=True)
        r = run_replicate(rep)
        reps.append(r)
        print(f"  done in {r['elapsed_seconds']:.1f}s; "
              f"L0 cos={r['geometry']['L0']['train_val_cosine']:.3f}, "
              f"delta_norm={r['geometry']['L0']['delta_norm']:.3f}, "
              f"test_MSE_impr={r['steering']['L0']['mean_diff']['test_at_val_best']['mse_improvement_pct']:.3f}%, "
              f"recovery={r['steering']['L0']['mean_diff']['test_at_val_best']['recovery']:.4f}",
              flush=True)
    summary = build_summary(reps)
    out = {
        "config": {
            "model": str(MODEL_PATH),
            "data": "a,b,c iid N(0,1); y=a*b+c; additive control b=0 -> y=c",
            "protocol": "Gupta et al. 2026 Appendix G adapted to TabPFN-3.5-fast",
            "n_model_data": N_MODEL_DATA, "n_ctx": N_CTX_MODEL,
            "n_steer": N_STEER, "split": [N_TRAIN, N_VAL, N_TEST],
            "alphas": ALPHAS.tolist(), "sites": SITES,
            "n_reps": N_REPS,
            "model_data_seeds": REP_MODEL_SEEDS,
            "steer_data_seeds": REP_STEER_SEEDS,
            "hook_note": "L0 = input residual stream to icl_blocks[0] (1024-d per query row); "
                         "L2/L5 = outputs of icl_blocks[1]/[4]; LN = output_norm output. "
                         "Only query rows are steered; context rows unchanged.",
            "selection": "alpha chosen on val split by max MSE improvement; "
                         "test reported at val-selected alpha (full test alpha curve at L0).",
            "elapsed_seconds": time.time() - t0,
        },
        "summary": summary,
        "reps": reps,
    }
    json_path = OUT / "probe_ab_taskvector_results.json"
    json_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    fig_path = OUT / "fig_ab_taskvector.png"
    make_figure(reps, summary, fig_path)
    print("\n=== Task-vector summary (mean ± sd, 3 reps) ===")
    for site in SITES:
        g = summary["geometry"][site]
        m = summary["steering"][site]["mean_diff"]
        print(f"{site:>2s}: cos={g['train_val_cosine']['mean']:.3f}±{g['train_val_cosine']['std']:.3f} "
              f"||δ||={g['delta_norm']['mean']:.3f} "
              f"collapse={g['norm_collapse_ratio_median_over_mean']['mean']:.1f} "
              f"test_impr={m['test_mse_improvement_pct']['mean']:.3f}±{m['test_mse_improvement_pct']['std']:.3f}% "
              f"recovery={m['test_recovery']['mean']:.4f}±{m['test_recovery']['std']:.4f}")
    print(f"saved: {json_path}\nfigure: {fig_path}")


if __name__ == "__main__":
    main()
