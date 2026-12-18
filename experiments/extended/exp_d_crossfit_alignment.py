# -*- coding: utf-8 -*-
"""Experiment D: cross-fit representation alignment (6 tasks)."""
from __future__ import annotations

import gc
import json
import os
import time
from pathlib import Path

import numpy as np

import extended_lib as L

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
RES.mkdir(exist_ok=True)

N_FITS = int(os.environ.get("EXT_N_FITS", "20"))
SEED_START = 100
D_STAGES = ["FD1", "FD2", "CA2", "L2", "L7"]
N_FOLDS = 4
N_PC = 32
SUB_ROWS = 512
SUB_ENERGY = float(os.environ.get("EXT_D_SUB_ENERGY", "0.95"))
TASKS = {
    "ab_plus_c": {"d": 3, "targets": ["ab", "y"]},
    "hidden_abs": {"d": 3, "targets": ["ab", "f", "y"]},
    "hidden_quad": {"d": 3, "targets": ["ab", "f", "y"]},
    "context_coeff": {"d": 3, "targets": ["ab", "alpha_ab", "y"]},
    "cascade": {"d": 4, "targets": ["u", "v", "cd", "abd", "y"]},
    "noise": {"d": 5, "targets": ["ab", "y"]},
}


def make_task_data(task, d, fit_seed, Xq_shared):
    rng = np.random.default_rng(1000 + fit_seed)
    Xc = rng.standard_normal((512, d)).astype(np.float32).astype(np.float64)
    ctx_params = L.context_coeff_params(fit_seed) if task == "context_coeff" else None
    tc = L.formula_targets(task, Xc, ctx_params=ctx_params)
    tq = L.formula_targets(task, Xq_shared, ctx_params=ctx_params)
    return Xc, tc, tq, ctx_params


def eig_cov(G):
    w, V = np.linalg.eigh(G.astype(np.float64))
    return np.maximum(w, 0.0), V


def solve_with_eig(eig, b, yty, n):
    w_eig, V = eig
    b = np.asarray(b, dtype=np.float64)
    c = V.T @ b
    best_gcv, best_alpha = np.inf, None
    for alpha in L.ALPHAS:
        alpha = float(alpha)
        denom = w_eig + alpha
        resid2 = yty - 2.0 * np.sum(c * c / denom) + np.sum(c * c * w_eig / denom ** 2)
        resid2 = max(resid2, 0.0)
        trH = float(np.sum(w_eig / denom))
        gcv = resid2 / n / max((1.0 - trH / n) ** 2, 1e-12)
        if gcv < best_gcv:
            best_gcv, best_alpha = gcv, alpha
    w = V @ (c / (w_eig + best_alpha))
    return w, best_alpha, float(best_gcv)


def cca_similarity(Za, Zb):
    Ca = Za.T @ Za / len(Za)
    Cb = Zb.T @ Zb / len(Zb)
    ra = 1e-6 * max(np.trace(Ca) / Ca.shape[0], 1e-12)
    rb = 1e-6 * max(np.trace(Cb) / Cb.shape[0], 1e-12)
    wa, Va = np.linalg.eigh(Ca + ra * np.eye(Ca.shape[0]))
    wb, Vb = np.linalg.eigh(Cb + rb * np.eye(Cb.shape[0]))
    wa = np.maximum(wa, 1e-12)
    wb = np.maximum(wb, 1e-12)
    Za_w = Za @ (Va / np.sqrt(wa))
    Zb_w = Zb @ (Vb / np.sqrt(wb))
    s = np.linalg.svd(Za_w.T @ Zb_w / len(Za), compute_uv=False)
    s = np.clip(s, 0.0, 1.0)
    return float(np.mean(s)), float(s[0]), float(np.mean(s[:10]))


def process_task(task, cfg, task_idx, fold_assignment):
    t0 = time.time()
    d, targets = cfg["d"], cfg["targets"]
    rng_q = np.random.default_rng(9100 + task_idx)
    Xq = rng_q.standard_normal((2048, d)).astype(np.float32).astype(np.float64)
    tr, te = L.make_split(2048, 42, 0.25)
    model = L.new_model(fingerprint=True, shift="shuffle")

    fits = []
    for fi in range(N_FITS):
        fit_seed = SEED_START + fi
        s0 = time.time()
        Xc, tc, tq, ctx_params = make_task_data(task, d, fit_seed, Xq)
        model.fit(Xc, tc["y"].astype(np.float32))
        acts, pred = L.capture_stages(model, Xq, len(Xc), stages=D_STAGES)
        fit = {"seed": fit_seed, "ctx_params": ctx_params,
               "predict_r2": float(L.r2_mse(tq["y"][te], pred[te])[0]),
               "stages": {}}
        for st in D_STAGES:
            X = acts[st].reshape(len(Xq), -1)
            Xtr = X[tr].astype(np.float64)
            mu = Xtr.mean(axis=0, keepdims=True)
            Xtr_c = Xtr - mu
            scale = float(np.sqrt(np.mean(Xtr_c ** 2))) + 1e-12
            Xtr_std = Xtr_c / scale
            U, S, Vt = np.linalg.svd(Xtr_std, full_matrices=False)
            lam = S ** 2
            U2 = U ** 2
            Xte_std = (X[te].astype(np.float64) - mu) / scale
            st_entry = {"within_r2": {}, "w_std": {}, "b": {}, "sum_y": {}, "yty": {},
                        "ytr_n": int(len(tr)), "yte": {}, "alpha_within": {},
                        "G": (Xtr_std.T @ Xtr_std).astype(np.float32),
                        "Xte_std": Xte_std.astype(np.float32),
                        "mu": mu.ravel().astype(np.float32), "scale": scale}
            for t in targets:
                y_tr = tq[t][tr].astype(np.float64)
                y_te = tq[t][te].astype(np.float64)
                mu_y = float(y_tr.mean())
                yc = y_tr - mu_y
                Uy = U.T @ yc
                best_loo, best_alpha = np.inf, None
                for alpha in L.ALPHAS:
                    shrink = lam / (lam + alpha)
                    yhat = U @ (shrink * Uy)
                    diag_h = U2 @ shrink
                    resid = (yc - yhat) / np.maximum(1.0 - diag_h, 1e-8)
                    loo = float(np.mean(resid ** 2))
                    if loo < best_loo:
                        best_loo, best_alpha = loo, float(alpha)
                w_std = Vt.T @ ((S / (lam + best_alpha)) * Uy)
                pred_te = mu_y + Xte_std @ w_std
                st_entry["within_r2"][t] = float(L.r2_mse(y_te, pred_te)[0])
                st_entry["w_std"][t] = w_std.astype(np.float32)
                st_entry["alpha_within"][t] = best_alpha
                st_entry["b"][t] = (Xtr_std.T @ y_tr).astype(np.float64)
                st_entry["sum_y"][t] = float(y_tr.sum())
                st_entry["yty"][t] = float(np.sum(y_tr ** 2))
                st_entry["yte"][t] = y_te.astype(np.float32)
            # alignment primitives on the same first 512 query rows across fits
            Xsub = X[:SUB_ROWS].astype(np.float64)
            Xsc = Xsub - Xsub.mean(axis=0, keepdims=True)
            K = (Xsc @ Xsc.T).astype(np.float32)
            Us, Ss, _ = np.linalg.svd(Xsc, full_matrices=False)
            k = min(N_PC, len(Ss))
            Z = (Us[:, :k] * Ss[:k]).astype(np.float32)
            Q = Us[:, :k].astype(np.float32)
            st_entry["align"] = {"K": K, "Z": Z, "Q": Q}
            fit["stages"][st] = st_entry
        fits.append(fit)
        print(f"[{task}] fit {fi} done {time.time()-s0:.1f}s (task total {time.time()-t0:.0f}s)", flush=True)

    # ---------------- probe metrics: within / pooled / cross + affine ----------------
    n = len(tr)
    n_total = N_FITS * n
    metrics = {st: {} for st in D_STAGES}
    pairs = [(i, j) for i in range(N_FITS) for j in range(i + 1, N_FITS)]
    align_summary = {st: {} for st in D_STAGES}
    fold_slices = [np.where(fold_assignment == k)[0] for k in range(N_FOLDS)]

    for st in D_STAGES:
        G_total = None
        b_total = {t: None for t in targets}
        sum_y_tot = {t: 0.0 for t in targets}
        yty_tot = {t: 0.0 for t in targets}
        for fi, fit in enumerate(fits):
            e = fit["stages"][st]
            G_total = e["G"].astype(np.float64) if G_total is None else G_total + e["G"]
            for t in targets:
                b_total[t] = e["b"][t].copy() if b_total[t] is None else b_total[t] + e["b"][t]
                sum_y_tot[t] += e["sum_y"][t]
                yty_tot[t] += e["yty"][t]
        ybar = {t: sum_y_tot[t] / n_total for t in targets}
        yty_c = {t: yty_tot[t] - n_total * ybar[t] ** 2 for t in targets}
        eig_total = eig_cov(G_total)
        pooled_w = {}
        pooled_alpha = {}
        for t in targets:
            w_p, a_p, _ = solve_with_eig(eig_total, b_total[t], yty_c[t], n_total)
            pooled_w[t] = w_p
            pooled_alpha[t] = a_p

        fold_metrics = {t: {"pooled": [], "cross": [], "cross_alpha": [],
                            "affine_scale": [], "affine_scale_bias": [],
                            "cross_evalhalf": []} for t in targets}
        for fi, fit in enumerate(fits):
            e = fit["stages"][st]
            for t in targets:
                Xte = e["Xte_std"].astype(np.float64)
                yte = e["yte"][t].astype(np.float64)
                pred_p = ybar[t] + Xte @ pooled_w[t]
                fold_metrics[t]["pooled"].append(float(L.r2_mse(yte, pred_p)[0]))

        for k in range(N_FOLDS):
            held = fold_slices[k]
            G_tr = G_total - sum(fits[fi]["stages"][st]["G"].astype(np.float64) for fi in held)
            n_tr = (N_FITS - len(held)) * n
            eig_tr = eig_cov(G_tr)
            for t in targets:
                b_tr = b_total[t] - sum(fits[fi]["stages"][st]["b"][t] for fi in held)
                sum_y_tr = sum_y_tot[t] - sum(fits[fi]["stages"][st]["sum_y"][t] for fi in held)
                yty_tr = yty_tot[t] - sum(fits[fi]["stages"][st]["yty"][t] for fi in held)
                ybar_tr = sum_y_tr / n_tr
                yty_tr_c = yty_tr - n_tr * ybar_tr * ybar_tr
                w_sh, a_sh, _ = solve_with_eig(eig_tr, b_tr, yty_tr_c, n_tr)
                for fi in held:
                    e = fits[fi]["stages"][st]
                    Xte = e["Xte_std"].astype(np.float64)
                    yte = e["yte"][t].astype(np.float64)
                    pred = ybar_tr + Xte @ w_sh
                    fold_metrics[t]["cross"].append(float(L.r2_mse(yte, pred)[0]))
                    fold_metrics[t]["cross_alpha"].append(a_sh)
                    n_te = len(yte)
                    n_cal = n_te // 2
                    pc, yc_ = pred[:n_cal], yte[:n_cal]
                    pe, ye_ = pred[n_cal:], yte[n_cal:]
                    pcc = pc - pc.mean()
                    denom = float(np.dot(pcc, pcc)) + 1e-12
                    gamma = float(np.dot(pcc, yc_ - yc_.mean()) / denom)
                    eta_s = float(yc_.mean() - gamma * pc.mean())
                    pred_scale_bias = gamma * pe + eta_s
                    g2 = float(np.dot(pc, yc_) / (np.dot(pc, pc) + 1e-12))
                    pred_scale = g2 * pe
                    fold_metrics[t]["affine_scale"].append(float(L.r2_mse(ye_, pred_scale)[0]))
                    fold_metrics[t]["affine_scale_bias"].append(float(L.r2_mse(ye_, pred_scale_bias)[0]))
                    fold_metrics[t]["cross_evalhalf"].append(float(L.r2_mse(ye_, pe)[0]))

        metrics[st] = {}
        for t in targets:
            within_vals = [fits[fi]["stages"][st]["within_r2"][t] for fi in range(N_FITS)]
            pooled_mean = float(np.mean(fold_metrics[t]["pooled"]))
            cross_mean = float(np.mean(fold_metrics[t]["cross"]))
            within_mean = float(np.mean(within_vals))
            metrics[st][t] = {
                "within_fit": L.summarize(within_vals),
                "pooled_within": L.summarize(fold_metrics[t]["pooled"]),
                "pooled_alpha": float(pooled_alpha[t]),
                "cross_fit": L.summarize(fold_metrics[t]["cross"]),
                "cross_fit_alpha_median": float(np.median(fold_metrics[t]["cross_alpha"])),
                "affine_scale": L.summarize(fold_metrics[t]["affine_scale"]),
                "affine_scale_bias": L.summarize(fold_metrics[t]["affine_scale_bias"]),
                "cross_evalhalf": L.summarize(fold_metrics[t]["cross_evalhalf"]),
                "fit_specific_gap": float(within_mean - cross_mean),
                "shared_vs_fit_specific_ratio": float(cross_mean / within_mean) if abs(within_mean) > 1e-9 else float("nan"),
            }

        # ---------------- alignment metrics ----------------
        cka_vals, cca_mean_vals, cca_top1_vals, cca_top10_vals = [], [], [], []
        pa_mean_vals, pa_min_cos_vals = [], []
        w_cos = {t: [] for t in targets}
        for (i, j) in pairs:
            ei, ej = fits[i]["stages"][st]["align"], fits[j]["stages"][st]["align"]
            Ki, Kj = ei["K"].astype(np.float64), ej["K"].astype(np.float64)
            cka_vals.append(float(np.sum(Ki * Kj) / (np.sqrt(np.sum(Ki * Ki) * np.sum(Kj * Kj)) + 1e-30)))
            Za, Zb = ei["Z"].astype(np.float64), ej["Z"].astype(np.float64)
            cm, c1, c10 = cca_similarity(Za, Zb)
            cca_mean_vals.append(cm)
            cca_top1_vals.append(c1)
            cca_top10_vals.append(c10)
            Qa, Qb = ei["Q"].astype(np.float64), ej["Q"].astype(np.float64)
            sv = np.clip(np.linalg.svd(Qa.T @ Qb, compute_uv=False), 0.0, 1.0)
            pa_mean_vals.append(float(sv.mean()))
            pa_min_cos_vals.append(float(sv.min()))
            for t in targets:
                wi = fits[i]["stages"][st]["w_std"][t].astype(np.float64)
                wj = fits[j]["stages"][st]["w_std"][t].astype(np.float64)
                w_cos[t].append(float(np.dot(wi, wj) / (np.linalg.norm(wi) * np.linalg.norm(wj) + 1e-30)))
        align_summary[st] = {
            "cka": L.summarize(cka_vals),
            "cca_mean_top32": L.summarize(cca_mean_vals),
            "cca_top1": L.summarize(cca_top1_vals),
            "cca_top10_mean": L.summarize(cca_top10_vals),
            "principal_angle_mean_cos": L.summarize(pa_mean_vals),
            "principal_angle_min_cos": L.summarize(pa_min_cos_vals),
            "weight_cosine": {t: L.summarize(w_cos[t]) for t in targets},
            "weight_cosine_vs_pooled": {
                t: float(np.mean([np.dot(fits[fi]["stages"][st]["w_std"][t].astype(np.float64), pooled_w[t]) /
                                  (np.linalg.norm(fits[fi]["stages"][st]["w_std"][t].astype(np.float64)) * np.linalg.norm(pooled_w[t]) + 1e-30)
                                  for fi in range(N_FITS)])) for t in targets},
        }
        print(f"[{task}] stage {st} metrics done (elapsed {time.time()-t0:.0f}s)", flush=True)

    # ---------------- context_coeff subspace test ----------------
    sub_result = None
    if task == "context_coeff":
        rng_b = np.random.default_rng(777)
        sub_result = {}
        for st in D_STAGES:
            W = {t: np.stack([fits[fi]["stages"][st]["w_std"][t].astype(np.float64)
                              for fi in range(N_FITS)], axis=0) for t in targets}

            # Row space of the 20 fit-specific probe weight vectors.  The exact numerical
            # rank is min(20, D) for every target; meaningful comparison uses the leading
            # SVD subspace that captures at least SUB_ENERGY of the squared singular values.
            def basis(Wmat, thr=SUB_ENERGY):
                U, S, Vt = np.linalg.svd(Wmat, full_matrices=False)
                if S[0] <= 0:
                    return Vt[:0].T
                cum = np.cumsum(S ** 2) / np.sum(S ** 2)
                r = int(np.searchsorted(cum, thr) + 1)
                return Vt[:min(r, Vt.shape[0])].T

            def sim(Wa, Wb, thr=SUB_ENERGY):
                Ba, Bb = basis(Wa, thr), basis(Wb, thr)
                if Ba.shape[1] == 0 or Bb.shape[1] == 0:
                    return float("nan")
                sv = np.clip(np.linalg.svd(Ba.T @ Bb, compute_uv=False), 0, 1)
                return float(sv.mean())

            eff_rank = {t: int(basis(W[t]).shape[1]) for t in targets}
            spectra = {}
            for t in targets:
                S = np.linalg.svd(W[t], compute_uv=False)
                e = S ** 2 / np.sum(S ** 2)
                spectra[t] = {
                    "singular_values": [float(v) for v in S],
                    "energy_top1": float(e[0]),
                    "energy_top5": float(e[:5].sum()),
                    "energy_top10": float(e[:10].sum()),
                    "rank_by_energy": {str(th): int(basis(W[t], th).shape[1])
                                       for th in (0.80, 0.90, 0.95, 0.99)},
                }
            point = {"sim_ab_y": sim(W["ab"], W["y"]),
                     "sim_alpha_y": sim(W["alpha_ab"], W["y"]),
                     "sim_ab_alpha": sim(W["ab"], W["alpha_ab"]),
                     "eff_rank": eff_rank,
                     "energy_threshold": SUB_ENERGY,
                     "sim_by_threshold": {
                         str(th): {"sim_ab_y": sim(W["ab"], W["y"], th),
                                   "sim_alpha_y": sim(W["alpha_ab"], W["y"], th),
                                   "sim_ab_alpha": sim(W["ab"], W["alpha_ab"], th),
                                   "rank": {t: int(basis(W[t], th).shape[1]) for t in targets}}
                         for th in (0.80, 0.90, 0.95, 0.99)},
                     "spectra": spectra}
            diffs = []
            for _ in range(200):
                idx = rng_b.choice(N_FITS, size=min(15, N_FITS), replace=False)
                s1 = sim(W["alpha_ab"][idx], W["y"][idx])
                s2 = sim(W["ab"][idx], W["y"][idx])
                diffs.append(s1 - s2)
            diffs = np.asarray(diffs)
            point["diff_alpha_y_minus_ab_y"] = float(point["sim_alpha_y"] - point["sim_ab_y"])
            point["bootstrap_ci95"] = [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]
            point["bootstrap_p_gt0"] = float(np.mean(diffs > 0))
            sub_result[st] = point
            print(f"[context_coeff] subspace {st}: sim ab-y={point['sim_ab_y']:.4f} alpha-y={point['sim_alpha_y']:.4f} "
                  f"ab-alpha={point['sim_ab_alpha']:.4f} rank={eff_rank} thr={SUB_ENERGY} "
                  f"diff={point['diff_alpha_y_minus_ab_y']:.4f} CI={point['bootstrap_ci95']}", flush=True)

    del fits
    gc.collect()
    return {"probe_metrics": metrics, "alignment": align_summary,
            "context_coeff_subspaces": sub_result,
            "elapsed": time.time() - t0}


def main():
    t0 = time.time()
    out_path = RES / "results_d_crossfit_alignment.json"
    only = [t.strip() for t in os.environ.get("EXT_D_TASKS", "").split(",") if t.strip()]
    if only and out_path.exists():
        out = json.loads(out_path.read_text(encoding="utf-8"))
        print(f"[partial rerun] tasks={only}; existing tasks kept", flush=True)
    else:
        out = {"tasks": {}, "config": {
            "n_fits": N_FITS, "seed_start": SEED_START, "stages": D_STAGES, "n_folds": N_FOLDS,
            "group_seed": 4242, "query_split_seed": 42, "sub_rows": SUB_ROWS, "n_pc": N_PC,
            "subspace_energy_threshold": SUB_ENERGY,
            "protocol": "common query inputs per task across fits; independent context set per fit (seed 100..119); "
                        "linear probes on per-fit train-standardized activations; shared head uses pooled covariance; "
                        "affine calibration uses first half of held-out fit test rows and evaluates on second half",
        }}
        rng_fold = np.random.default_rng(4242)
        perm = rng_fold.permutation(N_FITS)
        fold_assignment = np.zeros(N_FITS, dtype=int)
        for k in range(N_FOLDS):
            fold_assignment[perm[k::N_FOLDS]] = k
        out["config"]["fold_assignment"] = fold_assignment.tolist()
    rng_fold = np.random.default_rng(4242)
    perm = rng_fold.permutation(N_FITS)
    fold_assignment = np.zeros(N_FITS, dtype=int)
    for k in range(N_FOLDS):
        fold_assignment[perm[k::N_FOLDS]] = k
    for idx, (task, cfg) in enumerate(TASKS.items()):
        if only and task not in only:
            continue
        print(f"=== task {task} ===", flush=True)
        res = process_task(task, cfg, idx, fold_assignment)
        out["tasks"][task] = res
        L.save_json(out_path, out)
    print("total", time.time() - t0, "s", flush=True)


if __name__ == "__main__":
    main()
