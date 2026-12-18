# -*- coding: utf-8 -*-
"""Experiment A: probe complexity and representation geometry (ab_plus_c)."""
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
N_SWEEP_SEEDS = int(os.environ.get("EXT_N_SWEEP_SEEDS", "3"))
ALL_STAGES = L.STAGES
MAIN_STAGES = ["E0", "FD1", "FD2", "CA2", "L2", "L7"]
TARGETS = ["a", "b", "c", "ab", "y_minus_c", "y"]
TARGETS_UNIQUE = ["a", "b", "c", "ab", "y"]
TOKEN_TARGETS = ["ab", "y"]
TOKEN_MLP_TARGETS = ["ab"]
HIDDEN_MAIN = {"mlp_1": (64,), "mlp_2": (64, 32)}
HIDDEN_SWEEP = {
    "w32": (32,), "w64": (64,), "w128": (128,),
    "w32_32": (32, 32), "w64_32": (64, 32), "w128_32": (128, 32),
}
WD_SWEEP = [0.0, 1e-2, 1e-1]


def make_data(seed):
    Xc, Xq = L.make_raw(seed, 3, 512, 2048)
    tc = L.formula_targets("ab_plus_c", Xc)
    tq = L.formula_targets("ab_plus_c", Xq)
    tc["y_minus_c"] = tc["y"] - tc["c"]
    tq["y_minus_c"] = tq["y"] - tq["c"]
    return Xc, tc["y"].astype(np.float32), Xq, tq


def token_objects(acts, C, order_named):
    """Identify token indices by actual grouped feature names from the model order."""
    grp = L.token_group_map(order_named)
    idx = {"+".join(sorted(grp[f"col{j}"])): j for j in range(C)}
    key_abc = "+".join(sorted(["a", "b", "c"]))
    key_abfp = "+".join(sorted(["a", "b", "fp"]))
    if key_abc not in idx or key_abfp not in idx:
        raise RuntimeError(f"token groups unexpected: {grp}")
    j_abc, j_abfp = idx[key_abc], idx[key_abfp]
    out = {}
    for st in ["E0", "FD1", "FD2"]:
        out[f"{st}-col_abc"] = acts[st][:, j_abc, :]
        out[f"{st}-col_abfp"] = acts[st][:, j_abfp, :]
    raw = acts["CA2"]
    out["CA2-FEAT_all"] = raw[:, 8:8 + C, :].reshape(len(raw), -1)
    out["CA2-CLS_all"] = raw[:, :8, :].reshape(len(raw), -1)
    return out, {"j_abc": j_abc, "j_abfp": j_abfp, "groups": grp}


def summarize_main(runs):
    summary = {}
    for s in MAIN_STAGES:
        summary[s] = {}
        for pname in ["linear", "poly2", "mlp_1", "mlp_2"]:
            summary[s][pname] = {}
            for t in TARGETS:
                if pname in ("linear", "poly2"):
                    vals = [r["main"][s][pname][t]["r2"] for r in runs]
                    summary[s][pname][t] = {
                        "r2": L.summarize(vals),
                        "alpha_median": float(np.median([r["main"][s][pname][t]["alpha"] for r in runs])),
                    }
                else:
                    vals = [np.mean([x["r2"] for x in r["main"][s][pname][t]]) for r in runs]
                    vals_tr = [np.mean([x["r2_train"] for x in r["main"][s][pname][t]]) for r in runs]
                    vals_va = [np.mean([x["r2_val"] for x in r["main"][s][pname][t]]) for r in runs]
                    summary[s][pname][t] = {"r2": L.summarize(vals),
                                            "r2_train": L.summarize(vals_tr),
                                            "r2_val": L.summarize(vals_va)}
    return summary


def main():
    t_start = time.time()
    runs = []
    meta_stages = None
    token_meta = None
    order_named = None
    pred_store = {st: {p: [] for p in ["linear", "poly2", "mlp_1", "mlp_2"]}
                  for st in MAIN_STAGES}
    y_store = []
    model = L.new_model(fingerprint=True, shift="shuffle")

    for seed in range(N_SEEDS):
        t0 = time.time()
        Xc, yc, Xq, tq = make_data(seed)
        tr, te = L.make_split(len(Xq), seed, 0.25)
        model.fit(Xc, yc)
        if seed == 0:
            order, method, has_fp = L.infer_order(model, 3)
            names = ["a", "b", "c"]
            order_named = [names[i] if i < 3 else "fp" for i in order]
            print("order", order, order_named, method, has_fp, flush=True)
        acts, pred = L.capture_stages(model, Xq, len(Xc))
        if seed == 0:
            meta_stages = {}
            for s in ALL_STAGES:
                a = acts[s]
                meta_stages[s] = {"shape": list(a.shape), "dtype": str(a.dtype),
                                  "mean": float(a.mean()), "std": float(a.std()),
                                  "min": float(a.min()), "max": float(a.max())}
        C = acts["FD1"].shape[1]
        if C != 4:
            raise RuntimeError(f"unexpected C={C}")
        acts_flat = {s: acts[s].reshape(len(Xq), -1) for s in ALL_STAGES}
        y_store.append(tq["ab"][te].copy())

        # ---- linear probe on all 17 stages ----
        all_linear = {}
        for s in ALL_STAGES:
            X = acts_flat[s]
            Xtr_c, Xte_c, _ = L.standardize_split(X, tr, te)
            U, S, Vt = np.linalg.svd(Xtr_c, full_matrices=False)
            ys_tr = {t: tq[t][tr] for t in ["ab", "y", "a", "b", "c"]}
            ys_te = {t: tq[t][te] for t in ["ab", "y", "a", "b", "c"]}
            all_linear[s] = L.ridge_multi_from_svd(U, S, Vt, Xte_c, ys_tr, ys_te)

        # ---- main stages: P0-P3 ----
        main_res = {}
        for s in MAIN_STAGES:
            X = acts_flat[s]
            Xtr_c, Xte_c, _ = L.standardize_split(X, tr, te)
            U, S, Vt = np.linalg.svd(Xtr_c, full_matrices=False)
            ys_tr = {t: tq[t][tr] for t in TARGETS_UNIQUE}
            ys_te = {t: tq[t][te] for t in TARGETS_UNIQUE}
            st_res = {"linear": L.ridge_multi_from_svd(U, S, Vt, Xte_c, ys_tr, ys_te,
                                                       return_pred=True)}
            pk = L.poly2_kernel_cache(X, tr, te, degree=2)
            st_res["poly2"] = L.poly2_kernel_multi_eval(pk, ys_tr, ys_te, return_pred=True)

            pred_store[s]["linear"].append(st_res["linear"]["ab"].pop("pred"))
            pred_store[s]["poly2"].append(st_res["poly2"]["ab"].pop("pred"))
            for t in TARGETS_UNIQUE:
                if t != "ab":
                    st_res["linear"][t].pop("pred", None)
                    st_res["poly2"][t].pop("pred", None)
            st_res["linear"]["y_minus_c"] = dict(st_res["linear"]["ab"])
            st_res["poly2"]["y_minus_c"] = dict(st_res["poly2"]["ab"])
            st_res["mlp_1"] = {}
            st_res["mlp_2"] = {}
            for t in TARGETS_UNIQUE:
                yfull = tq[t]
                for pname, hidden in HIDDEN_MAIN.items():
                    req_pred = (t == "ab")
                    rr_list = [L.mlp_probe(X, yfull, tr, te, hidden=hidden, seed=ps,
                                           return_pred=req_pred)
                               for ps in range(N_PROBE_SEEDS)]
                    if req_pred:
                        pred_store[s][pname].append(np.mean([r["pred"] for r in rr_list], axis=0))
                        for r in rr_list:
                            r.pop("pred", None)
                    st_res[pname][t] = rr_list
            for pname in ["mlp_1", "mlp_2"]:
                st_res[pname]["y_minus_c"] = st_res[pname]["ab"]
            main_res[s] = st_res
            print(f"  seed {seed} main stage {s} done t={time.time()-t0:.1f}s", flush=True)

        # ---- token level ----
        toks, tmeta = token_objects(acts, C, order_named)
        if seed == 0:
            token_meta = tmeta
        token_res = {}
        for oname, F in toks.items():
            Xtr_c, Xte_c, _ = L.standardize_split(F, tr, te)
            U, S, Vt = np.linalg.svd(Xtr_c, full_matrices=False)
            ys_tr = {t: tq[t][tr] for t in TOKEN_TARGETS}
            ys_te = {t: tq[t][te] for t in TOKEN_TARGETS}
            tr_res = {"linear": L.ridge_multi_from_svd(U, S, Vt, Xte_c, ys_tr, ys_te)}
            pk = L.poly2_kernel_cache(F, tr, te, degree=2)
            tr_res["poly2"] = L.poly2_kernel_multi_eval(pk, ys_tr, ys_te)
            for pname, hidden in HIDDEN_MAIN.items():
                tr_res[pname] = {}
                for t in TOKEN_MLP_TARGETS:
                    tr_res[pname][t] = [
                        L.mlp_probe(F, tq[t], tr, te, hidden=hidden, seed=ps)
                        for ps in range(N_PROBE_SEEDS)
                    ]
            token_res[oname] = tr_res

        # ---- raw baselines ----
        Zraw = Xq
        raw_res = {}
        for t in TARGETS:
            y = tq[t]
            raw_res[t] = {}
            Xtr_c, Xte_c, _ = L.standardize_split(Zraw, tr, te)
            U, S, Vt = np.linalg.svd(Xtr_c, full_matrices=False)
            raw_res[t]["linear"] = L.ridge_eval_from_svd(U, S, Vt, Xte_c, y[tr], y[te])
            raw_res[t]["poly2"] = L.poly2_kernel_probe(Zraw, y, tr, te, degree=2)
            raw_res[t]["poly2_explicit"] = L.ridge_raw_poly(Zraw, y, tr, te, degree=2)
            if t in ["ab", "y", "a", "b", "c"]:
                for pname, hidden in HIDDEN_MAIN.items():
                    raw_res[t][pname] = [
                        L.mlp_probe(Zraw, y, tr, te, hidden=hidden, seed=ps)
                        for ps in range(N_PROBE_SEEDS)
                    ]

        # ---- capacity / regularization sweep ----
        sweep_res = {}
        if seed < N_SWEEP_SEEDS:
            for s in ["E0", "FD1", "FD2", "L2"]:
                X = acts_flat[s]
                sweep_res[s] = {}
                for cname, hidden in HIDDEN_SWEEP.items():
                    sweep_res[s][cname] = [
                        L.mlp_probe(X, tq["ab"], tr, te, hidden=hidden, seed=ps,
                                    weight_decay=1e-2)
                        for ps in range(3)
                    ]
                sweep_res[s]["wd_sweep"] = {}
                for wd in WD_SWEEP:
                    sweep_res[s]["wd_sweep"][str(wd)] = [
                        L.mlp_probe(X, tq["ab"], tr, te, hidden=(64,), seed=ps,
                                    weight_decay=wd)
                        for ps in range(3)
                    ]

        runs.append({
            "seed": seed, "predict_r2": L.r2_mse(tq["y"][te], pred[te])[0],
            "order_named": order_named,
            "stage_linear_all": all_linear,
            "main": main_res,
            "token": token_res,
            "raw": raw_res,
            "capacity_sweep": sweep_res,
            "elapsed": time.time() - t0,
        })
        print(f"seed {seed} done in {time.time() - t0:.1f}s (total {time.time() - t_start:.0f}s)", flush=True)

    # ---------------- summaries ----------------
    summary = {"main": summarize_main(runs)}

    delta = {}
    for s in MAIN_STAGES:
        delta[s] = {}
        for pname in ["poly2", "mlp_1", "mlp_2"]:
            delta[s][pname] = {}
            for t in TARGETS:
                if pname == "poly2":
                    d = [r["main"][s]["poly2"][t]["r2"] - r["main"][s]["linear"][t]["r2"] for r in runs]
                else:
                    d = [np.mean([x["r2"] for x in r["main"][s][pname][t]]) - r["main"][s]["linear"][t]["r2"] for r in runs]
                delta[s][pname][t] = L.summarize(d)
    summary["delta_nonlinear_minus_linear"] = delta

    all_stage_summary = {}
    for s in ALL_STAGES:
        all_stage_summary[s] = {}
        for t in ["ab", "y", "a", "b", "c"]:
            vals = [r["stage_linear_all"][s][t]["r2"] for r in runs]
            all_stage_summary[s][t] = L.summarize(vals)
    summary["stage_linear_all"] = all_stage_summary

    token_summary = {}
    for oname in runs[0]["token"]:
        token_summary[oname] = {}
        for pname in ["linear", "poly2"]:
            token_summary[oname][pname] = {}
            for t in TOKEN_TARGETS:
                vals = [r["token"][oname][pname][t]["r2"] for r in runs]
                token_summary[oname][pname][t] = L.summarize(vals)
        for pname in ["mlp_1", "mlp_2"]:
            token_summary[oname][pname] = {}
            for t in TOKEN_MLP_TARGETS:
                vals = [np.mean([x["r2"] for x in r["token"][oname][pname][t]]) for r in runs]
                token_summary[oname][pname][t] = L.summarize(vals)
    token_summary["L2-full"] = {}
    for pname in ["linear", "poly2"]:
        token_summary["L2-full"][pname] = {
            t: summary["main"]["L2"][pname][t]["r2"] for t in TOKEN_TARGETS}
    for pname in ["mlp_1", "mlp_2"]:
        token_summary["L2-full"][pname] = {
            t: summary["main"]["L2"][pname][t]["r2"] for t in TOKEN_MLP_TARGETS}
    summary["token"] = token_summary

    raw_summary = {}
    for t in TARGETS:
        raw_summary[t] = {}
        for pname in ["linear", "poly2", "poly2_explicit", "mlp_1", "mlp_2"]:
            if pname not in runs[0]["raw"][t]:
                continue
            if pname in ("linear", "poly2", "poly2_explicit"):
                vals = [r["raw"][t][pname]["r2"] for r in runs]
            else:
                vals = [np.mean([x["r2"] for x in r["raw"][t][pname]]) for r in runs]
            raw_summary[t][pname] = L.summarize(vals)
    summary["raw_input_baselines"] = raw_summary

    cap_summary = {}
    if runs and runs[0]["capacity_sweep"]:
        for s in runs[0]["capacity_sweep"]:
            cap_summary[s] = {}
            for cname in runs[0]["capacity_sweep"][s]:
                if cname == "wd_sweep":
                    cap_summary[s]["wd_sweep"] = {}
                    for wd in runs[0]["capacity_sweep"][s]["wd_sweep"]:
                        vals_te, vals_tr, vals_va = [], [], []
                        for r in runs:
                            if s not in r["capacity_sweep"]:
                                continue
                            for x in r["capacity_sweep"][s]["wd_sweep"][wd]:
                                vals_te.append(x["r2"]); vals_tr.append(x["r2_train"]); vals_va.append(x["r2_val"])
                        cap_summary[s]["wd_sweep"][wd] = {"r2_test": L.summarize(vals_te),
                                                          "r2_train": L.summarize(vals_tr),
                                                          "r2_val": L.summarize(vals_va)}
                else:
                    vals_te, vals_tr, vals_va = [], [], []
                    for r in runs:
                        if s not in r["capacity_sweep"]:
                            continue
                        for x in r["capacity_sweep"][s][cname]:
                            vals_te.append(x["r2"]); vals_tr.append(x["r2_train"]); vals_va.append(x["r2_val"])
                    cap_summary[s][cname] = {"r2_test": L.summarize(vals_te),
                                             "r2_train": L.summarize(vals_tr),
                                             "r2_val": L.summarize(vals_va)}
        summary["capacity_sweep"] = cap_summary

    # two-level bootstrap for Delta R2 (nonlinear - linear) on target ab
    boot = {}
    rng = np.random.default_rng(20261218)
    yte_all = np.stack(y_store, axis=0)
    for s in MAIN_STAGES:
        boot[s] = {}
        for pname in ["poly2", "mlp_1", "mlp_2"]:
            preds = np.stack(pred_store[s][pname], axis=0)
            lin = np.stack(pred_store[s]["linear"], axis=0)
            seed_delta = []
            for i in range(len(runs)):
                r2a = L.r2_mse(yte_all[i], preds[i])[0]
                r2b = L.r2_mse(yte_all[i], lin[i])[0]
                seed_delta.append(r2a - r2b)
            seed_delta = np.asarray(seed_delta)
            n_boot = 400
            deltas = []
            for _ in range(n_boot):
                fit_idx = rng.integers(0, len(runs), len(runs))
                row_idx = rng.integers(0, yte_all.shape[1], yte_all.shape[1])
                y_b = yte_all[np.ix_(fit_idx, row_idx)]
                pa = preds[np.ix_(fit_idx, row_idx)]
                pb = lin[np.ix_(fit_idx, row_idx)]
                a = 1 - np.sum((y_b - pa) ** 2, axis=1) / np.maximum(np.sum((y_b - y_b.mean(axis=1, keepdims=True)) ** 2, axis=1), 1e-30)
                b = 1 - np.sum((y_b - pb) ** 2, axis=1) / np.maximum(np.sum((y_b - y_b.mean(axis=1, keepdims=True)) ** 2, axis=1), 1e-30)
                deltas.append(float(np.mean(a - b)))
            deltas = np.asarray(deltas)
            boot[s][pname] = {
                "mean_seed_delta": float(seed_delta.mean()),
                "std_seed_delta": float(seed_delta.std(ddof=1)) if len(seed_delta) > 1 else 0.0,
                "two_level_ci95": [float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))],
            }
    summary["delta_two_level_bootstrap_ab"] = boot

    # ---------------- metadata ----------------
    try:
        wsha = L.sha256_file(L.MODEL_PATH)
    except Exception as e:
        wsha = f"error: {e}"
    mem = model.executor_.ensemble_members[0]
    ecfg_attrs = {}
    for k in dir(mem.config):
        if k.startswith("_"):
            continue
        try:
            v = getattr(mem.config, k)
        except Exception:
            continue
        if callable(v):
            continue
        if isinstance(v, (int, float, str, bool, type(None), list, tuple)):
            ecfg_attrs[k] = v
    arch = model.model_
    module_names = {
        "E0": f"x_embed ({type(arch.x_embed).__name__})",
        "FD1": f"feature_distribution_embedder.layers[0] ({type(arch.feature_distribution_embedder.layers[0]).__name__})",
        "FD2": f"feature_distribution_embedder.layers[1] ({type(arch.feature_distribution_embedder.layers[1]).__name__})",
        "FD3": f"feature_distribution_embedder.layers[2] ({type(arch.feature_distribution_embedder.layers[2]).__name__})",
        "CA1": f"column_aggregator.blocks[0] ({type(arch.column_aggregator.blocks[0]).__name__})",
        "CA2": f"column_aggregator.blocks[1] ({type(arch.column_aggregator.blocks[1]).__name__})",
        "CA3": f"column_aggregator.out_ln ({type(arch.column_aggregator.out_ln).__name__})",
        "L0": f"icl_blocks[0] pre-hook ({type(arch.icl_blocks[0]).__name__})",
        "LN": f"output_norm ({type(arch.output_norm).__name__})",
    }
    for i, blk in enumerate(arch.icl_blocks):
        module_names[f"L{i + 1}"] = f"icl_blocks[{i}] ({type(blk).__name__})"
    metadata = {
        "model_path": str(L.MODEL_PATH),
        "model_sha256": wsha,
        "tabpfn_version": getattr(__import__("tabpfn"), "__version__", None),
        "model_init": {"n_estimators": 1, "random_state": L.SEED_MODEL, "device": "cuda",
                       "inference_config": {"FINGERPRINT_FEATURE": True, "FEATURE_SHIFT_METHOD": "shuffle"}},
        "ensemble_member0_config": ecfg_attrs,
        "preprocessor_steps": [type(st).__name__ for st, _ in (getattr(mem.gpu_preprocessor, "steps", []) or [])],
        "hook_module_names": module_names,
        "hook_shapes_stats_seed0_ab_plus_c": meta_stages,
        "internal_order_labels_d3": order_named,
        "token_groups_d3": token_meta,
        "probe_params": {
            "linear_ridge_alphas": L.ALPHAS.tolist(),
            "poly2_kernel": "K=(x^T x'/d + 1)^2 on train-RMS-standardized features; LOOCV alpha",
            "mlp": {"hidden_main": {"mlp_1": [64], "mlp_2": [64, 32]}, "probe_seeds": N_PROBE_SEEDS,
                    "optimizer": "AdamW", "lr": 3e-3, "weight_decay": 1e-2, "max_epochs": 180,
                    "internal_val_frac": 0.15, "activation": "GELU", "standardize": "train mean + train RMS"},
            "split": "make_split(n=2048, seed=dgp_seed, test_frac=0.25) -> 1536/512",
        },
        "dgp": {"task": "ab_plus_c: y=ab+c", "seeds": "0..N-1 (rng 1000+seed)", "n_ctx": 512, "n_query": 2048,
                "data_hash_seed0": L.dataset_hash(*L.make_raw(0, 3, 512, 2048))},
    }
    L.save_json(RES / "results_a_probe_complexity.json", {"summary": summary, "runs": runs})
    L.save_json(RES / "metadata.json", metadata)
    np.savez_compressed(RES / "results_a_preds_ab.npz",
                        **{f"{s}__{p}": np.asarray(pred_store[s][p], dtype=np.float32)
                           for s in MAIN_STAGES for p in ["linear", "poly2", "mlp_1", "mlp_2"]},
                        yte=np.asarray(y_store, dtype=np.float32))
    print("total", time.time() - t_start, "s", flush=True)


if __name__ == "__main__":
    main()
