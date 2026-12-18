# -*- coding: utf-8 -*-
"""Experiment C: fixed query, switched label context (y = alpha*ab + c)."""
from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np

import extended_lib as L

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
RES.mkdir(exist_ok=True)

N_SEEDS = int(os.environ.get("EXT_N_SEEDS", "20"))
ALPHAS_CTX = [1.0, 2.0, -1.0]
CTX_NAMES = ["D1(ab+c)", "D2(2ab+c)", "D3(-ab+c)"]
PROBE_STAGES = ["E0", "FD1", "FD2", "CA2", "L2", "L4", "L7", "LN"]
PAIRS = [(0, 1), (0, 2), (1, 2)]


def cos(a, b, eps=1e-12):
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < eps or nb < eps:
        return float("nan")
    return float(np.dot(a, b) / (na * nb))


def linear_cka(X, Y):
    Xc = X.astype(np.float64) - X.mean(axis=0, keepdims=True)
    Yc = Y.astype(np.float64) - Y.mean(axis=0, keepdims=True)
    Kx = Xc @ Xc.T
    Ky = Yc @ Yc.T
    num = float(np.sum(Kx * Ky))
    den = float(np.sqrt(np.sum(Kx * Kx) * np.sum(Ky * Ky))) + 1e-30
    return num / den


def ridge_prepare(X, tr_idx):
    """SVD/standardization structure for train rows, shared across targets."""
    Xtr = X[tr_idx].astype(np.float64)
    mu = Xtr.mean(axis=0, keepdims=True)
    Xtr_c = Xtr - mu
    scale = float(np.sqrt(np.mean(Xtr_c ** 2))) + 1e-12
    U, S, Vt = np.linalg.svd(Xtr_c / scale, full_matrices=False)
    return {"mu": mu, "scale": scale, "U": U, "S": S, "Vt": Vt,
            "lam": S ** 2, "U2": U ** 2}


def ridge_fit_weights(X, y, tr_idx, prep=None):
    """Return linear probe parameters for ridge with LOOCV alpha on train rows."""
    if prep is None:
        prep = ridge_prepare(X, tr_idx)
    mu, scale, U, S, Vt = prep["mu"], prep["scale"], prep["U"], prep["S"], prep["Vt"]
    lam, U2 = prep["lam"], prep["U2"]
    ytr = np.asarray(y[tr_idx], dtype=np.float64)
    mu_y = float(ytr.mean())
    yc = ytr - mu_y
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
    w = Vt.T @ ((S / (lam + best_alpha)) * Uy)  # standardized space
    w_raw = w / scale
    return {"mu": mu.ravel(), "scale": scale, "w_std": w, "w_raw": w_raw,
            "mu_y": mu_y, "alpha": best_alpha}


def ridge_predict(fit, X, rows):
    Xr = X[rows].astype(np.float64)
    return fit["mu_y"] + ((Xr - fit["mu"]) / fit["scale"]) @ fit["w_std"]


def main():
    t0 = time.time()
    runs = []
    model = L.new_model(fingerprint=True, shift="shuffle")
    meta_orders = None

    for seed in range(N_SEEDS):
        s0 = time.time()
        Xc, Xq = L.make_raw(seed, 3, 512, 2048)
        tc_base = L.formula_targets("ab_plus_c", Xc)
        tq_base = L.formula_targets("ab_plus_c", Xq)
        ab_c, ab_q, c_q = tc_base["ab"], tq_base["ab"], tq_base["c"]
        y_ctx = {s: alpha * ab_c + tc_base["c"] for s, alpha in enumerate(ALPHAS_CTX)}
        y_qry = {s: alpha * ab_q + c_q for s, alpha in enumerate(ALPHAS_CTX)}
        tr, te = L.make_split(len(Xq), seed, 0.25)

        acts, preds, orders = {}, {}, {}
        for s in range(3):
            model.fit(Xc, y_ctx[s].astype(np.float32))
            order, method, has_fp = L.infer_order(model, 3)
            orders[s] = (tuple(order), method, has_fp)
            a_s, p_s = L.capture_stages(model, Xq, len(Xc))
            acts[s] = a_s
            preds[s] = p_s
        if meta_orders is None:
            meta_orders = {str(s): {"order": list(orders[s][0]), "method": orders[s][1], "has_fp": orders[s][2]}
                           for s in range(3)}
        if len(set(orders[s][0] for s in range(3))) != 1:
            raise RuntimeError("feature order differs across contexts")

        # ---- output prediction metrics ----
        out_pred = {}
        for s in range(3):
            r2, mse = L.r2_mse(y_qry[s][te], preds[s][te])
            out_pred[str(s)] = {"r2": r2, "mse": mse}
        paired = {}
        for (a, b) in PAIRS:
            dp = preds[b][te] - preds[a][te]
            dt = y_qry[b][te] - y_qry[a][te]
            if np.std(dp) < 1e-12:
                slope, intercept, corr, r2_ols = 0.0, float(np.mean(dt)), float("nan"), float("nan")
            else:
                slope = float(np.cov(dp, dt, ddof=0)[0, 1] / (np.var(dp) + 1e-30))
                intercept = float(dt.mean() - slope * dp.mean())
                corr = float(np.corrcoef(dp, dt)[0, 1])
                # OLS of dt on dp
                pred_ols = slope * dp + intercept
                r2_ols = float(L.r2_mse(dt, pred_ols)[0])
            paired[f"{a}->{b}"] = {"diff_pred_std": float(dp.std()), "diff_true_std": float(dt.std()),
                                   "ols_slope_dt_on_dp": slope, "ols_intercept": intercept,
                                   "corr": corr, "r2_ols_dt_on_dp": r2_ols,
                                   "mse_diff_pred_vs_true": float(np.mean((dp - dt) ** 2))}

        # ---- activation metrics all 17 stages ----
        act_metrics = {st: {} for st in L.STAGES}
        for st in L.STAGES:
            hs = {s: acts[s][st][te] for s in range(3)}
            h_flat = {s: hs[s].reshape(len(te), -1) for s in range(3)}
            for (a, b) in PAIRS:
                ha, hb = h_flat[a], h_flat[b]
                num = np.linalg.norm(hb - ha, axis=1)
                den = np.linalg.norm(ha, axis=1) + 1e-12
                rel = num / den
                act_metrics[st][f"{a}-{b}"] = {
                    "rel_mean": float(rel.mean()), "rel_median": float(np.median(rel)),
                    "rel_q25": float(np.percentile(rel, 25)), "rel_q75": float(np.percentile(rel, 75)),
                    "cond_mean": float(np.linalg.norm((hb - ha).mean(axis=0)) / (np.mean(num) + 1e-12)),
                    "cka": linear_cka(ha, hb),
                    "mean_abs_diff": float(np.abs(hb - ha).mean()),
                }

        # ---- probes: transfer + weight directions ----
        transfer = {st: {} for st in PROBE_STAGES}
        for st in PROBE_STAGES:
            st_t = {}
            fits = {}
            for s in range(3):
                Xs = acts[s][st].reshape(len(Xq), -1)
                prep = ridge_prepare(Xs, tr)
                fits[s] = {}
                # target ab
                fab = ridge_fit_weights(Xs, ab_q, tr, prep=prep)
                lab = ridge_predict(fab, Xs, te)
                fits[s]["ab"] = fab
                # target source output y_s
                fys = ridge_fit_weights(Xs, y_qry[s], tr, prep=prep)
                lys = ridge_predict(fys, Xs, te)
                fits[s]["y"] = fys
                for t in range(3):
                    Xt = acts[t][st].reshape(len(Xq), -1)
                    if t == s:
                        p_ab, p_ys = lab, lys
                    else:
                        p_ab = ridge_predict(fab, Xt, te)
                        p_ys = ridge_predict(fys, Xt, te)
                    st_t.setdefault(f"{s}->{t}", {})
                    st_t[f"{s}->{t}"]["ab_r2"] = float(L.r2_mse(ab_q[te], p_ab)[0])
                    st_t[f"{s}->{t}"]["ab_alpha"] = float(fab["alpha"])
                    st_t[f"{s}->{t}"]["y_source_r2"] = float(L.r2_mse(y_qry[s][te], p_ys)[0])
                    st_t[f"{s}->{t}"]["y_source_alpha"] = float(fys["alpha"])
            # mean difference direction vs probe weights
            for (a, b) in PAIRS:
                Xa = acts[a][st].reshape(len(Xq), -1)
                Xb = acts[b][st].reshape(len(Xq), -1)
                diff = Xb[te].astype(np.float64) - Xa[te].astype(np.float64)
                mean_vec = diff.mean(axis=0)
                w_ab_a, w_y_a = fits[a]["ab"]["w_raw"], fits[a]["y"]["w_raw"]
                w_ab_b, w_y_b = fits[b]["ab"]["w_raw"], fits[b]["y"]["w_raw"]
                st_t.setdefault(f"{a}-{b}", {})["meandiff"] = {
                    "ratio_to_mean_norm": float(np.linalg.norm(mean_vec) / (np.linalg.norm(diff, axis=1).mean() + 1e-12)),
                    "cos_mean_wab_src": cos(mean_vec, w_ab_a),
                    "cos_mean_wy_src": cos(mean_vec, w_y_a),
                    "cos_mean_wab_other": cos(mean_vec, w_ab_b),
                    "cos_mean_wy_other": cos(mean_vec, w_y_b),
                }
            # weight cosines
            wc = {}
            for key_a in ["ab", "y"]:
                for key_b in ["ab", "y"]:
                    for s1 in range(3):
                        for s2 in range(s1 + 1, 3):
                            wc[f"{key_a}_s{s1}_vs_{key_b}_s{s2}"] = cos(fits[s1][key_a]["w_raw"], fits[s2][key_b]["w_raw"])
            st_t["weight_cos"] = wc
            transfer[st] = st_t

        runs.append({
            "seed": seed, "out_pred": out_pred, "paired": paired,
            "activation": act_metrics, "transfer": transfer,
            "elapsed": time.time() - s0,
        })
        print(f"seed {seed} done {time.time()-s0:.1f}s (total {time.time()-t0:.0f}s)", flush=True)

    # ---------------- summaries ----------------
    summary = {"activation": {}, "transfer": {}, "paired": {}, "out_pred": {}}
    for s in range(3):
        summary["out_pred"][str(s)] = {
            "r2": L.summarize([r["out_pred"][str(s)]["r2"] for r in runs]),
            "mse": L.summarize([r["out_pred"][str(s)]["mse"] for r in runs]),
        }
    for pk in runs[0]["paired"]:
        summary["paired"][pk] = {k: L.summarize([r["paired"][pk][k] for r in runs]) for k in runs[0]["paired"][pk]}
    for st in L.STAGES:
        summary["activation"][st] = {}
        for pk in [f"{a}-{b}" for a, b in PAIRS]:
            summary["activation"][st][pk] = {
                k: L.summarize([r["activation"][st][pk][k] for r in runs])
                for k in runs[0]["activation"][st][pk]
            }
    for st in PROBE_STAGES:
        summary["transfer"][st] = {}
        keys_main = [f"{s}->{t}" for s in range(3) for t in range(3)]
        for k in keys_main:
            summary["transfer"][st][k] = {
                "ab_r2": L.summarize([r["transfer"][st][k]["ab_r2"] for r in runs]),
                "y_source_r2": L.summarize([r["transfer"][st][k]["y_source_r2"] for r in runs]),
                "ab_alpha_median": float(np.median([r["transfer"][st][k]["ab_alpha"] for r in runs])),
                "y_source_alpha_median": float(np.median([r["transfer"][st][k]["y_source_alpha"] for r in runs])),
            }
        summary["transfer"][st]["meandiff"] = {
            pk: {k: L.summarize([r["transfer"][st][pk]["meandiff"][k] for r in runs])
                 for k in runs[0]["transfer"][st][pk]["meandiff"]}
            for pk in [f"{a}-{b}" for a, b in PAIRS]
        }
        summary["transfer"][st]["weight_cos"] = {
            k: L.summarize([r["transfer"][st]["weight_cos"][k] for r in runs])
            for k in runs[0]["transfer"][st]["weight_cos"]
        }

    out = {"summary": summary, "runs": runs,
           "config": {"alphas": ALPHAS_CTX, "ctx_names": CTX_NAMES, "probe_stages": PROBE_STAGES,
                      "n_seeds": N_SEEDS, "analysis_rows": "test split 512 rows of the 2048 fixed queries",
                      "orders": meta_orders}}
    L.save_json(RES / "results_c_context_switch.json", out)
    print("total", time.time() - t0, "s", flush=True)


if __name__ == "__main__":
    main()
