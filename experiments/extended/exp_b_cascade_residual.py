# -*- coding: utf-8 -*-
"""Experiment B: cascade low-order term stripping + hidden_quad residual treatment."""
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
N_PROBE_SEEDS = int(os.environ.get("EXT_N_PROBE_SEEDS", "3"))
N_QUAD_PROBE_SEEDS = int(os.environ.get("EXT_N_QUAD_PROBE_SEEDS", "2"))

C_STAGES = ["E0", "FD1", "FD2", "CA1", "CA2", "L2", "L4", "L7"]
C_TARGETS = ["u", "v", "cd", "abd", "y", "residual"]
C_UNIQUE = ["u", "v", "cd", "abd", "y"]
Q_STAGES = ["E0", "FD1", "FD2", "CA2", "L2", "L4", "L7"]
Q_TARGETS = ["m", "q2", "f", "r", "y", "c"]


def raw_poly_features(X, degree):
    X = np.asarray(X, dtype=np.float64)
    cols = [X]
    d = X.shape[1]
    if degree >= 2:
        cols.append(X ** 2)
        for i in range(d):
            for j in range(i + 1, d):
                cols.append((X[:, i] * X[:, j])[:, None])
    if degree >= 3:
        for i in range(d):
            for j in range(i, d):
                for k in range(j, d):
                    cols.append((X[:, i] * X[:, j] * X[:, k])[:, None])
    return np.concatenate(cols, axis=1)


def metrics_full(yte, pred, abs_ab, bins):
    yte = np.asarray(yte, dtype=np.float64)
    pred = np.asarray(pred, dtype=np.float64)
    err = np.abs(yte - pred)
    out = {
        "r2": float(L.r2_mse(yte, pred)[0]),
        "spearman": L.spearman(yte, pred),
        "mae": float(err.mean()),
        "iqr_err": float(np.subtract(*np.percentile(err, [75, 25]))),
    }
    binned = {}
    for bi in range(4):
        m = bins == bi
        binned[str(bi)] = {
            "n": int(m.sum()),
            "mae": float(err[m].mean()) if m.any() else float("nan"),
            "bias": float((pred[m] - yte[m]).mean()) if m.any() else float("nan"),
        }
    out["bins"] = binned
    return out


def cascade_part():
    t0 = time.time()
    runs = []
    model = L.new_model(fingerprint=True, shift="shuffle")
    pred_store = {}
    for seed in range(N_SEEDS):
        s0 = time.time()
        Xc, Xq = L.make_raw(seed, 4, 512, 2048)
        tc = L.formula_targets("cascade", Xc)
        tq = L.formula_targets("cascade", Xq)
        # sanity checks
        sanity = {
            "max_abs_q_minus_r": float(np.max(np.abs(tq["abd"] - tq["r"]))),
            "max_abs_y_minus_vd": float(np.max(np.abs(tq["y"] - tq["v"] * Xq[:, 3]))),
        }
        tr, te = L.make_split(len(Xq), seed, 0.25)
        model.fit(Xc, tc["y"].astype(np.float32))
        acts, pred = L.capture_stages(model, Xq, len(Xc), stages=C_STAGES)
        acts_flat = {s: acts[s].reshape(len(Xq), -1) for s in C_STAGES}

        stage_lin, stage_mlp = {}, {}
        for s in C_STAGES:
            X = acts_flat[s]
            Xtr_c, Xte_c, _ = L.standardize_split(X, tr, te)
            U, S, Vt = np.linalg.svd(Xtr_c, full_matrices=False)
            ys_tr = {t: tq[t][tr] for t in C_UNIQUE}
            ys_te = {t: tq[t][te] for t in C_UNIQUE}
            lin = L.ridge_multi_from_svd(U, S, Vt, Xte_c, ys_tr, ys_te)
            lin["residual"] = dict(lin["abd"])
            stage_lin[s] = lin

            mlp = {}
            for t in C_UNIQUE:
                mlp[t] = [L.mlp_probe(X, tq[t], tr, te, hidden=(64,), seed=ps)
                          for ps in range(N_PROBE_SEEDS)]
            mlp["residual"] = mlp["abd"]
            stage_mlp[s] = mlp

        # raw baselines
        raw = {}
        F2 = raw_poly_features(Xq, 2)
        Xtr2, Xte2, _ = L.standardize_split(F2, tr, te)
        U2, S2, Vt2 = np.linalg.svd(Xtr2, full_matrices=False)
        ys_tr = {t: tq[t][tr] for t in C_UNIQUE}
        ys_te = {t: tq[t][te] for t in C_UNIQUE}
        raw2_multi = L.ridge_multi_from_svd(U2, S2, Vt2, Xte2, ys_tr, ys_te)
        for t in C_UNIQUE:
            raw[t] = {}
            # linear raw
            Xtr1, Xte1, _ = L.standardize_split(Xq, tr, te)
            raw[t]["linear"] = float(L.ridge_eval_from_svd(*np.linalg.svd(Xtr1, full_matrices=False),
                                                           Xte1, tq[t][tr], tq[t][te])["r2"])
            raw[t]["poly2"] = float(L.ridge_raw_poly(Xq, tq[t], tr, te, degree=2)["r2"])
            raw[t]["poly3"] = float(L.ridge_raw_poly(Xq, tq[t], tr, te, degree=3)["r2"])
            raw[t]["poly2_explicit_cached"] = float(raw2_multi[t]["r2"])

        # nested comparison Ridge(X_deg2) vs Ridge(X_deg2, h)
        nested = {}
        ys_tr5 = {t: tq[t][tr] for t in C_UNIQUE}
        ys_te5 = {t: tq[t][te] for t in C_UNIQUE}
        for s in C_STAGES:
            h = acts_flat[s]
            res = L.ridge_probe_blocks([F2, h], ys_tr5, ys_te5, tr, te)
            nested[s] = {
                t: {"r2_x2_h": float(res[t]["r2"]),
                    "delta_vs_x2": float(res[t]["r2"] - raw2_multi[t]["r2"])}
                for t in C_UNIQUE
            }

        # save key predictions for abd (two-level bootstrap later if desired)
        runs.append({
            "seed": seed, "sanity": sanity, "predict_r2": L.r2_mse(tq["y"][te], pred[te])[0],
            "linear": stage_lin, "mlp": stage_mlp, "raw": raw, "nested": nested,
            "elapsed": time.time() - s0,
        })
        print(f"[cascade] seed {seed} done {time.time()-s0:.1f}s (total {time.time()-t0:.0f}s)", flush=True)
    return runs


def quad_part():
    t0 = time.time()
    runs = []
    model = L.new_model(fingerprint=True, shift="shuffle")
    for seed in range(N_SEEDS):
        s0 = time.time()
        Xc, Xq = L.make_raw(seed, 3, 512, 2048)
        tc = L.formula_targets("hidden_quad", Xc)
        tq = L.formula_targets("hidden_quad", Xq)
        tr, te = L.make_split(len(Xq), seed, 0.25)
        model.fit(Xc, tc["y"].astype(np.float32))
        acts, pred = L.capture_stages(model, Xq, len(Xc), stages=Q_STAGES)
        acts_flat = {s: acts[s].reshape(len(Xq), -1) for s in Q_STAGES}

        abs_ab = np.abs(tq["ab"][te])
        edges = np.percentile(abs_ab, [25, 50, 75])
        bins = np.digitize(abs_ab, edges, right=False)

        lin_res, mlp_res = {}, {}
        for s in Q_STAGES:
            X = acts_flat[s]
            Xtr_c, Xte_c, _ = L.standardize_split(X, tr, te)
            U, S, Vt = np.linalg.svd(Xtr_c, full_matrices=False)
            lin_res[s] = {}
            mlp_res[s] = {}
            for t in Q_TARGETS:
                y = tq[t]
                r = L.ridge_eval_from_svd(U, S, Vt, Xte_c, y[tr], y[te], return_pred=True)
                met = metrics_full(y[te], r["pred"], abs_ab, bins)
                met["alpha"] = float(r["alpha"])
                lin_res[s][t] = met
                preds_mlp = []
                for ps in range(N_QUAD_PROBE_SEEDS):
                    rr = L.mlp_probe(X, y, tr, te, hidden=(64,), seed=ps, return_pred=True)
                    preds_mlp.append(rr["pred"])
                mpred = np.mean(preds_mlp, axis=0)
                metm = metrics_full(y[te], mpred, abs_ab, bins)
                metm["r2_each_seed"] = [float(L.r2_mse(y[te], p)[0]) for p in preds_mlp]
                mlp_res[s][t] = metm
        runs.append({
            "seed": seed, "predict_r2": L.r2_mse(tq["y"][te], pred[te])[0],
            "linear": lin_res, "mlp": mlp_res,
            "bin_edges_abs_ab": [float(v) for v in edges],
            "bins_n": [int((bins == bi).sum()) for bi in range(4)],
            "elapsed": time.time() - s0,
        })
        print(f"[quad] seed {seed} done {time.time()-s0:.1f}s (total {time.time()-t0:.0f}s)", flush=True)
    return runs


def summarize_cascade(runs):
    out = {}
    for s in C_STAGES:
        out[s] = {}
        for t in C_TARGETS:
            lin = [r["linear"][s][t]["r2"] for r in runs]
            mlp_means = [np.mean([x["r2"] for x in r["mlp"][s][t]]) for r in runs]
            mlp_seedvals = [x["r2"] for r in runs for x in r["mlp"][s][t]]
            out[s][t] = {
                "linear": L.summarize(lin),
                "mlp": L.summarize(mlp_means),
                "mlp_all_probe_seeds": L.summarize(mlp_seedvals),
                "linear_alpha_median": float(np.median([r["linear"][s][t]["alpha"] for r in runs])),
            }
    out["sanity"] = {
        "max_abs_q_minus_r_across_seeds": float(max(r["sanity"]["max_abs_q_minus_r"] for r in runs)),
        "max_abs_y_minus_vd_across_seeds": float(max(r["sanity"]["max_abs_y_minus_vd"] for r in runs)),
    }
    raw_sum = {}
    for t in C_UNIQUE:
        raw_sum[t] = {}
        for k in ["linear", "poly2", "poly3"]:
            raw_sum[t][k] = L.summarize([r["raw"][t][k] for r in runs])
        raw_sum[t]["poly2_explicit_cached"] = L.summarize([r["raw"][t]["poly2_explicit_cached"] for r in runs])
    out["raw_baselines"] = raw_sum
    nested_sum = {}
    for s in C_STAGES:
        nested_sum[s] = {}
        for t in C_UNIQUE:
            nested_sum[s][t] = {
                "r2_x2_h": L.summarize([r["nested"][s][t]["r2_x2_h"] for r in runs]),
                "delta_vs_x2": L.summarize([r["nested"][s][t]["delta_vs_x2"] for r in runs]),
            }
    out["nested"] = nested_sum
    return out


def summarize_quad(runs):
    out = {}
    for s in Q_STAGES:
        out[s] = {}
        for t in Q_TARGETS:
            out[s][t] = {}
            for pname in ["linear", "mlp"]:
                entry = {"r2": L.summarize([r[pname][s][t]["r2"] for r in runs]),
                         "spearman": L.summarize([r[pname][s][t]["spearman"] for r in runs]),
                         "mae": L.summarize([r[pname][s][t]["mae"] for r in runs]),
                         "iqr_err": L.summarize([r[pname][s][t]["iqr_err"] for r in runs])}
                for bi in range(4):
                    entry[f"bin{bi}_mae"] = L.summarize([r[pname][s][t]["bins"][str(bi)]["mae"] for r in runs])
                    entry[f"bin{bi}_bias"] = L.summarize([r[pname][s][t]["bins"][str(bi)]["bias"] for r in runs])
                out[s][t][pname] = entry
    out["bins_n_mean"] = [float(np.mean([r["bins_n"][bi] for r in runs])) for bi in range(4)]
    out["bin_edges_abs_ab_mean"] = [float(np.mean([r["bin_edges_abs_ab"][bi] for r in runs])) for bi in range(3)]
    return out


def main():
    t0 = time.time()
    cruns = cascade_part()
    qruns = quad_part()
    out = {
        "cascade_summary": summarize_cascade(cruns),
        "cascade_runs": cruns,
        "quad_summary": summarize_quad(qruns),
        "quad_runs": qruns,
        "config": {"n_seeds": N_SEEDS, "cascade_probe_seeds": N_PROBE_SEEDS,
                   "quad_probe_seeds": N_QUAD_PROBE_SEEDS,
                   "cascade_stages": C_STAGES, "cascade_targets": C_TARGETS,
                   "quad_stages": Q_STAGES, "quad_targets": Q_TARGETS},
    }
    L.save_json(RES / "results_b_cascade_residual.json", out)
    print("total", time.time() - t0, "s", flush=True)


if __name__ == "__main__":
    main()
