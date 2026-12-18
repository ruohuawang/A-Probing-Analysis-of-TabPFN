# -*- coding: utf-8 -*-
"""跨拟合（cross-fit）线性探针实验。

问题：在主实验（probe_ab_v2.py）中，探针在同一个 fit 的查询行内部
train/test 切分；如果换一个支持集/查询集（新 fit，模型权重与
random_state 仍为 42），同一套线性探针能否直接迁移？

设计：
  - 20 个独立 fit（DGP seeds 100..119），每个 fit 使用相同的
    TabPFN-3.5-fast 权重与 random_state=42；
  - 每个 fit：N_CONTEXT=512, N_QUERY=2048（与主实验一致）；查询行按 75/25 切成
    probe-train(1536) / probe-test(512)；
  - 选 10 个关键阶段：FD1, FD2, FD3, CA1, CA2, CA3, L2, L4, L7, LN；
  - 指标协议与主实验一致：Ridge、train 中心化+RMS 缩放、闭式 LOOCV
    在 probe-train 上选 alpha；目标量 ab 与 z。

三种评估：
  1) within-fit：每个 fit 单独用自身 1536 行训练、自身 512 行测试，
     共 20 个 R²；
  2) pooled-within（对照）：4-fold grouped CV，每折用训练 fits 的
     1536 行池化（15*1536=23040）训练，测试同一批训练 fits 的 512 行，
     共 4 个折的 R²；用于控制“训练样本变多但分布不变”；
  3) cross-fit：同样的池化训练探针（15 个 fits），测试剩余 5 个
     未见 fits 的 512 行（5*512=2560），共 4 个折的 R²。
  同时报告 paired gap = cross-fit - pooled-within（按折配对），以及
  per-fit corr² 与 |bias|（判断跨拟合失败来自 fit 级偏移/尺度还是方向）。

运行：python probe_ab_crossfit.py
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
from tabpfn import TabPFNRegressor

from probe_ab_v2 import (
    ALPHAS,
    MODEL_PATH,
    N_CONTEXT,
    OUT,
    SEED_MODEL,
    summarize,
    capture_raw_activations,
    standardize_split,
    _r2_mse,
    _style,
    _clean_ax,
    BLUE, TEAL, AMBER, CORAL, PURPLE, GREEN, MUTED, INK,
)

N_FITS = 20
FIT_SEEDS = list(range(100, 100 + N_FITS))
N_QUERY_CF = 2048  # 与主实验 probe_ab_v2.py 保持一致，便于可比
TEST_FRAC = 0.25
STAGES_CF = ["FD1", "FD2", "FD3", "CA1", "CA2", "CA3", "L2", "L4", "L7", "LN"]
TARGETS_CF = ["ab", "z"]
N_FOLDS = 4
GROUP_SEED = 4242


def make_data_cf(seed: int):
    rng = np.random.default_rng(1000 + seed)
    n = N_CONTEXT + N_QUERY_CF
    a = rng.standard_normal(n).astype(np.float32)
    b = rng.standard_normal(n).astype(np.float32)
    c = rng.standard_normal(n).astype(np.float32)
    X = np.stack([a, b, c], axis=1)
    y = (a * b + c).astype(np.float32)
    ctx = slice(0, N_CONTEXT)
    qry = slice(N_CONTEXT, n)
    return {
        "X_ctx": X[ctx], "y_ctx": y[ctx], "X_qry": X[qry],
        "ab": (a[qry] * b[qry]).astype(np.float64),
        "z": y[qry].astype(np.float64),
    }


def make_split_cf(seed: int):
    rng = np.random.default_rng(5000 + seed)
    perm = rng.permutation(N_QUERY_CF)
    n_test = int(round(N_QUERY_CF * TEST_FRAC))
    return perm[n_test:], perm[:n_test]


def ridge_from_svd(U, S, Vt, Xte_c, ytr, yte, mu_y=None):
    """与 probe_ab_v2.ridge_eval_from_svd 同一协议；Xte_c 为已中心化缩放矩阵。"""
    ytr = np.asarray(ytr, dtype=np.float64)
    yte = np.asarray(yte, dtype=np.float64)
    if mu_y is None:
        mu_y = float(ytr.mean())
    yc = ytr - mu_y
    lam = S ** 2
    U2 = U ** 2
    Uy = U.T @ yc
    best_loo, best_alpha = np.inf, None
    for alpha in ALPHAS:
        shrink = lam / (lam + alpha)
        yhat = U @ (shrink * Uy)
        diag_h = U2 @ shrink
        resid = (yc - yhat) / np.maximum(1.0 - diag_h, 1e-8)
        loo = float(np.mean(resid ** 2))
        if loo < best_loo:
            best_loo, best_alpha = loo, float(alpha)
    shrink = lam / (lam + best_alpha)
    w = Vt.T @ ((S / (lam + best_alpha)) * Uy)
    pred = mu_y + Xte_c @ w
    r2, mse = _r2_mse(yte, pred)
    corr = float(np.corrcoef(pred, yte)[0, 1]) if pred.std() > 0 and yte.std() > 0 else float("nan")
    return {"r2": r2, "mse": mse, "alpha": best_alpha, "loo_mse": float(best_loo),
            "corr": corr}


def ridge_fit_predict_from_svd(U, S, Vt, Xte_c, ytr, yte, fit_list, te_idx_all,
                               keep_pred: bool = False):
    """同一 Ridge 拟合；额外记录 per-fit 的 corr/bias，用于判断跨拟合失败来自
    fit 级偏移/尺度还是方向本身。"""
    ytr = np.asarray(ytr, dtype=np.float64)
    yte = np.asarray(yte, dtype=np.float64)
    mu_y = float(ytr.mean())
    yc = ytr - mu_y
    lam = S ** 2
    U2 = U ** 2
    Uy = U.T @ yc
    best_loo, best_alpha = np.inf, None
    for alpha in ALPHAS:
        shrink = lam / (lam + alpha)
        yhat = U @ (shrink * Uy)
        diag_h = U2 @ shrink
        resid = (yc - yhat) / np.maximum(1.0 - diag_h, 1e-8)
        loo = float(np.mean(resid ** 2))
        if loo < best_loo:
            best_loo, best_alpha = loo, float(alpha)
    shrink = lam / (lam + best_alpha)
    w = Vt.T @ ((S / (lam + best_alpha)) * Uy)
    pred = mu_y + Xte_c @ w
    r2, mse = _r2_mse(yte, pred)
    corr = float(np.corrcoef(pred, yte)[0, 1]) if pred.std() > 0 and yte.std() > 0 else float("nan")
    per_fit = []
    pos = 0
    for f in fit_list:
        n = len(te_idx_all[f])
        pp = pred[pos:pos + n]
        yy = yte[pos:pos + n]
        pos += n
        c = float(np.corrcoef(pp, yy)[0, 1]) if pp.std() > 0 and yy.std() > 0 else float("nan")
        per_fit.append({
            "fit": int(f),
            "corr": c,
            "corr2": float(c ** 2) if np.isfinite(c) else float("nan"),
            "bias": float(np.mean(pp - yy)),
            "mse": float(np.mean((pp - yy) ** 2)),
        })
    out = {
        "r2": r2, "mse": mse, "alpha": best_alpha, "loo_mse": float(best_loo),
        "corr": corr,
        "corr2_mean": float(np.nanmean([d["corr2"] for d in per_fit])),
        "corr_mean": float(np.nanmean([d["corr"] for d in per_fit])),
        "abs_bias_mean": float(np.mean([abs(d["bias"]) for d in per_fit])),
        "per_fit": per_fit,
    }
    if keep_pred:
        out["pred"] = pred
    return out


def make_standardized(X_train_raw, X_test_raws):
    """在训练池上算均值与全局 RMS 缩放，再变换训练与多个测试矩阵。"""
    mu = X_train_raw.mean(axis=0, keepdims=True)
    Xtr = X_train_raw - mu
    scale = float(np.sqrt(np.mean(Xtr ** 2))) + 1e-12
    Xtr /= scale
    Xts = []
    for X in X_test_raws:
        Xc = X - mu
        Xc /= scale
        Xts.append(Xc)
    return Xtr, Xts


def run_crossfit():
    t0 = time.time()
    # ---------- 1) 收集 20 个 fit 的查询行激活 ----------
    acts_flat = []   # [fit][stage] -> (N_QUERY_CF, D) float32
    targets_all = []  # [fit] -> {"ab": [...], "z": [...]}
    pred_r2s = []
    tr_idx_all, te_idx_all = [], []
    for i, seed in enumerate(FIT_SEEDS):
        d = make_data_cf(seed)
        model = TabPFNRegressor(
            model_path=str(MODEL_PATH), device="cuda", random_state=SEED_MODEL,
            n_estimators=1, inference_config={"FINGERPRINT_FEATURE": True},
        )
        model.fit(d["X_ctx"], d["y_ctx"])
        tf = time.time()
        raw_acts, pred = capture_raw_activations(model, d["X_qry"])
        flat = {
            s: np.ascontiguousarray(raw_acts[s].reshape(N_QUERY_CF, -1).astype(np.float32))
            for s in STAGES_CF
        }
        acts_flat.append(flat)
        targets_all.append({"ab": d["ab"], "z": d["z"]})
        pred_r2 = float(1 - ((pred - d["z"]) ** 2).sum()
                         / ((d["z"] - d["z"].mean()) ** 2).sum())
        pred_r2s.append(pred_r2)
        tr, te = make_split_cf(seed)
        tr_idx_all.append(tr)
        te_idx_all.append(te)
        print(f"[fit {i:02d} seed={seed}] capture {time.time() - tf:.1f}s; "
              f"predict_r2={pred_r2:.4f}", flush=True)
    t_capture = time.time() - t0
    print(f"all {N_FITS} fits captured in {t_capture:.1f}s", flush=True)

    # ---------- 2) within-fit（每个 fit 独立 768/256） ----------
    within = {s: {tgt: [] for tgt in TARGETS_CF} for s in STAGES_CF}
    for i in range(N_FITS):
        tr, te = tr_idx_all[i], te_idx_all[i]
        for s in STAGES_CF:
            X = acts_flat[i][s]
            Xtr_c, Xte_c = standardize_split(X, tr, te)
            U, S, Vt = np.linalg.svd(Xtr_c, full_matrices=False)
            for tgt in TARGETS_CF:
                y = targets_all[i][tgt]
                res = ridge_from_svd(U, S, Vt, Xte_c, y[tr], y[te])
                res["fit"] = i
                res["seed"] = FIT_SEEDS[i]
                within[s][tgt].append(res)
        if (i + 1) % 5 == 0:
            print(f"[within-fit] {i + 1}/{N_FITS} done "
                  f"({time.time() - t0:.1f}s)", flush=True)

    # ---------- 3) 4-fold grouped CV：pooled-within vs cross-fit ----------
    rng_g = np.random.default_rng(GROUP_SEED)
    order = rng_g.permutation(N_FITS)
    folds = [order[k * (N_FITS // N_FOLDS):(k + 1) * (N_FITS // N_FOLDS)]
             for k in range(N_FOLDS)]
    pooled_within = {s: {tgt: [] for tgt in TARGETS_CF} for s in STAGES_CF}
    cross_fit = {s: {tgt: [] for tgt in TARGETS_CF} for s in STAGES_CF}
    fold_meta = []
    for k in range(N_FOLDS):
        test_fits = [int(v) for v in folds[k]]
        train_fits = [int(v) for v in order if int(v) not in test_fits]
        fold_meta.append({"fold": k, "train_fits": train_fits, "test_fits": test_fits})
        for s in STAGES_CF:
            Xtr_raw = np.concatenate(
                [acts_flat[f][s][tr_idx_all[f]] for f in train_fits], axis=0
            ).astype(np.float64)
            Xte_within_raw = np.concatenate(
                [acts_flat[f][s][te_idx_all[f]] for f in train_fits], axis=0
            ).astype(np.float64)
            Xte_cross_raw = np.concatenate(
                [acts_flat[f][s][te_idx_all[f]] for f in test_fits], axis=0
            ).astype(np.float64)
            Xtr_c, (Xte_w_c, Xte_x_c) = make_standardized(
                Xtr_raw, [Xte_within_raw, Xte_cross_raw]
            )
            U, S, Vt = np.linalg.svd(Xtr_c, full_matrices=False)
            for tgt in TARGETS_CF:
                ytr = np.concatenate([targets_all[f][tgt][tr_idx_all[f]] for f in train_fits])
                yte_w = np.concatenate([targets_all[f][tgt][te_idx_all[f]] for f in train_fits])
                yte_x = np.concatenate([targets_all[f][tgt][te_idx_all[f]] for f in test_fits])
                rw = ridge_fit_predict_from_svd(
                    U, S, Vt, Xte_w_c, ytr, yte_w, train_fits, te_idx_all
                )
                rx = ridge_fit_predict_from_svd(
                    U, S, Vt, Xte_x_c, ytr, yte_x, test_fits, te_idx_all
                )
                rw["fold"] = k
                rx["fold"] = k
                pooled_within[s][tgt].append(rw)
                cross_fit[s][tgt].append(rx)
            if s == STAGES_CF[-1]:
                print(f"[grouped fold {k}] done ({time.time() - t0:.1f}s)", flush=True)

    # ---------- 4) 汇总 ----------
    summary = {"within_fit": {}, "pooled_within": {}, "cross_fit": {},
               "gap_cross_minus_pooled": {},
               "within_fit_corr2": {},
               "pooled_within_corr2": {}, "cross_fit_corr2": {},
               "gap_corr2_cross_minus_pooled": {},
               "pooled_within_abs_bias": {}, "cross_fit_abs_bias": {}}
    for s in STAGES_CF:
        for k in ["within_fit", "pooled_within", "cross_fit", "gap_cross_minus_pooled",
                  "within_fit_corr2", "pooled_within_corr2", "cross_fit_corr2",
                  "gap_corr2_cross_minus_pooled", "pooled_within_abs_bias",
                  "cross_fit_abs_bias"]:
            summary[k][s] = {}
        for tgt in TARGETS_CF:
            w_vals = [r["r2"] for r in within[s][tgt]]
            pw_vals = [r["r2"] for r in pooled_within[s][tgt]]
            x_vals = [r["r2"] for r in cross_fit[s][tgt]]
            gaps = [x - p for x, p in zip(x_vals, pw_vals)]
            w_c2 = [r["corr"] ** 2 for r in within[s][tgt]]
            pw_c2 = [r["corr2_mean"] for r in pooled_within[s][tgt]]
            x_c2 = [r["corr2_mean"] for r in cross_fit[s][tgt]]
            summary["within_fit"][s][tgt] = summarize(w_vals)
            summary["pooled_within"][s][tgt] = summarize(pw_vals)
            summary["cross_fit"][s][tgt] = summarize(x_vals)
            summary["gap_cross_minus_pooled"][s][tgt] = summarize(gaps)
            summary["within_fit_corr2"][s][tgt] = summarize(w_c2)
            summary["pooled_within_corr2"][s][tgt] = summarize(pw_c2)
            summary["cross_fit_corr2"][s][tgt] = summarize(x_c2)
            summary["gap_corr2_cross_minus_pooled"][s][tgt] = summarize(
                [x - p for x, p in zip(x_c2, pw_c2)]
            )
            summary["pooled_within_abs_bias"][s][tgt] = summarize(
                [r["abs_bias_mean"] for r in pooled_within[s][tgt]]
            )
            summary["cross_fit_abs_bias"][s][tgt] = summarize(
                [r["abs_bias_mean"] for r in cross_fit[s][tgt]]
            )
            summary["within_fit"][s][tgt]["alpha_list"] = [r["alpha"] for r in within[s][tgt]]
            summary["cross_fit"][s][tgt]["alpha_list"] = [r["alpha"] for r in cross_fit[s][tgt]]

    results = {
        "config": {
            "model": str(MODEL_PATH),
            "model_version": "TabPFN-3.5-fast (20260909 safetensors)",
            "estimator": "TabPFNRegressor(n_estimators=1, random_state=42, device='cuda')",
            "n_fits": N_FITS,
            "fit_seeds": FIT_SEEDS,
            "n_context": N_CONTEXT,
            "n_query": N_QUERY_CF,
            "probe_test_frac": TEST_FRAC,
            "stages": STAGES_CF,
            "targets": TARGETS_CF,
            "grouped_cv": {
                "n_folds": N_FOLDS,
                "group_seed": GROUP_SEED,
                "folds": fold_meta,
                "note": "每折用 15 个训练 fits 的 probe-train 行池化(15*1536=23040 行)拟合 Ridge；"
                        "pooled-within 测试同一批 15 个训练 fits 的 probe-test 行(15*512=7680 行)；"
                        "cross-fit 测试 5 个未见 fits 的 probe-test 行(5*512=2560 行)。"
                        "另报告 per-fit corr²（每个 held-out fit 内预测与 y 的相关系数平方，"
                        "对 fit 级偏移/尺度不敏感）与 |bias| 诊断。",
            },
            "protocol": "Ridge, train 中心化 + 全局 RMS 缩放, alpha 由闭式 LOOCV 在拟合集上选择",
            "elapsed_seconds": time.time() - t0,
        },
        "predict_r2": summarize(pred_r2s),
        "summary": summary,
        "within_fit_runs": within,
        "pooled_within_runs": pooled_within,
        "cross_fit_runs": cross_fit,
    }
    out_json = OUT / "probe_ab_crossfit_results.json"
    out_json.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    make_figure(summary, OUT / "fig_ab_crossfit.png")
    print("\n=== Cross-fit summary (ab) ===")
    print(f"{'stage':>5s} {'within_R2':>10s} {'pooled_R2':>10s} {'cross_R2':>10s} "
          f"{'cross_corr2':>11s} {'pooled_corr2':>12s} {'cross_|bias|':>12s}")
    for s in STAGES_CF:
        w = summary["within_fit"][s]["ab"]
        pw = summary["pooled_within"][s]["ab"]
        xf = summary["cross_fit"][s]["ab"]
        xc = summary["cross_fit_corr2"][s]["ab"]
        pc = summary["pooled_within_corr2"][s]["ab"]
        xb = summary["cross_fit_abs_bias"][s]["ab"]
        print(f"{s:>5s} {w['mean']:10.3f} {pw['mean']:10.3f} {xf['mean']:10.3f} "
              f"{xc['mean']:11.3f} {pc['mean']:12.3f} {xb['mean']:12.3f}")
    print(f"\nsaved: {out_json}")
    print(f"figure: {OUT / 'fig_ab_crossfit.png'}")


def make_figure(summary, path: Path):
    _style()
    x = np.arange(len(STAGES_CF))
    fig, axes = plt.subplots(2, 2, figsize=(13.4, 8.6), constrained_layout=True)
    ax1, ax2, ax3, ax4 = axes.ravel()

    # (a) 同分布内可解码性：within-fit vs pooled-within
    _clean_ax(ax1)
    ax1.axhline(0, color="#9AA4B2", lw=0.9, ls=":")
    for key, color, marker, ls, label in [
        ("within_fit", MUTED, "o", ":", "within-fit (per fit 1536/512, 20 fits)"),
        ("pooled_within", BLUE, "o", "-", "pooled-within (4 folds, same 15 fits, new rows)"),
    ]:
        m = np.array([summary[key][s]["ab"]["mean"] for s in STAGES_CF])
        h = np.array([summary[key][s]["ab"]["ci95_half"] for s in STAGES_CF])
        ax1.errorbar(x, m, yerr=h, marker=marker, ls=ls, color=color,
                     lw=1.8, ms=5, capsize=3.2, label=label)
        ax1.fill_between(x, m - h, m + h, color=color, alpha=0.10, lw=0)
    ax1.set_xticks(x, STAGES_CF, rotation=35, ha="right")
    ax1.set_ylim(-0.08, 1.05)
    ax1.set_ylabel("Ridge test R² (mean ± 95% CI)")
    ax1.set_title("(a) In-distribution probes (target a·b)")
    ax1.legend(frameon=False, loc="lower right", fontsize=8.0)

    # (b) cross-fit 原始 R²（symlog 轴，显示极负值）
    _clean_ax(ax2)
    vals = np.array([summary["cross_fit"][s]["ab"]["mean"] for s in STAGES_CF])
    cols = [CORAL if v < 0.5 else BLUE for v in vals]
    ax2.bar(x, vals, 0.62, color=cols, alpha=0.88)
    ax2.axhline(0, color="#9AA4B2", lw=0.9, ls=":")
    ax2.set_yscale("symlog", linthresh=1.0)
    ax2.set_ylim(-150, 4)
    ax2.set_xticks(x, STAGES_CF, rotation=35, ha="right")
    ax2.set_ylabel("cross-fit test R² (symlog axis)")
    ax2.set_title("(b) Raw cross-fit R²: global probe not calibrated per fit")
    for xi, v in zip(x, vals):
        ax2.text(xi, v * (1.25 if v < 0 else 1.15) if abs(v) > 0.2 else v + (0.18 if v >= 0 else -0.18),
                 f"{v:.2f}", ha="center", va="bottom" if v >= 0 else "top",
                 fontsize=7.3, color=INK)

    # (c) 去掉 fit 级偏移/尺度后：per-fit corr²
    _clean_ax(ax3)
    ax3.axhline(0, color="#9AA4B2", lw=0.9, ls=":")
    for key, color, marker, ls, label in [
        ("within_fit_corr2", MUTED, "o", ":", "within-fit corr²"),
        ("pooled_within_corr2", BLUE, "o", "-", "pooled-within corr²"),
        ("cross_fit_corr2", CORAL, "s", "--", "cross-fit corr² (within each held-out fit)"),
    ]:
        m = np.array([summary[key][s]["ab"]["mean"] for s in STAGES_CF])
        h = np.array([summary[key][s]["ab"]["ci95_half"] for s in STAGES_CF])
        ax3.errorbar(x, m, yerr=h, marker=marker, ls=ls, color=color,
                     lw=1.8, ms=5, capsize=3.2, label=label)
        ax3.fill_between(x, m - h, m + h, color=color, alpha=0.10, lw=0)
    ax3.set_xticks(x, STAGES_CF, rotation=35, ha="right")
    ax3.set_ylim(-0.05, 1.05)
    ax3.set_ylabel("per-fit corr² (mean ± 95% CI)")
    ax3.set_title("(c) Cross-fit per-fit corr²: is direction preserved?")
    ax3.legend(frameon=False, loc="lower right", fontsize=8.0)

    # (d) |bias|：fit 级偏移大小
    _clean_ax(ax4)
    ax4.axhline(0, color="#9AA4B2", lw=0.9, ls=":")
    for key, color, marker, ls, label in [
        ("pooled_within_abs_bias", BLUE, "o", "-", "pooled-within |bias|"),
        ("cross_fit_abs_bias", CORAL, "s", "--", "cross-fit |bias|"),
    ]:
        m = np.array([summary[key][s]["ab"]["mean"] for s in STAGES_CF])
        h = np.array([summary[key][s]["ab"]["ci95_half"] for s in STAGES_CF])
        ax4.errorbar(x, m, yerr=h, marker=marker, ls=ls, color=color,
                     lw=1.8, ms=5, capsize=3.2, label=label)
        ax4.fill_between(x, m - h, m + h, color=color, alpha=0.10, lw=0)
    ax4.set_yscale("log")
    ax4.set_xticks(x, STAGES_CF, rotation=35, ha="right")
    ax4.set_ylabel("mean |fit-level average bias| (log axis)")
    ax4.set_title("(d) Cross-fit bias: large fit-level offset early, converges after L2")
    ax4.legend(frameon=False, loc="upper right", fontsize=8.0)
    fig.savefig(path, dpi=260, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    run_crossfit()
