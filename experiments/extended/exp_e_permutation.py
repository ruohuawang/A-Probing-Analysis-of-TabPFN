# -*- coding: utf-8 -*-
"""Experiment E: feature permutation, feature shift, fingerprint ablation and controls."""
from __future__ import annotations

import gc
import itertools
import os
import time
from pathlib import Path

import numpy as np
import torch

import extended_lib as L

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
RES.mkdir(exist_ok=True)

N_SEEDS = int(os.environ.get("EXT_E_N_SEEDS", "20"))
N_ROW_SEEDS = int(os.environ.get("EXT_E_ROW_SEEDS", "5"))
N_BATCH_SEEDS = int(os.environ.get("EXT_E_BATCH_SEEDS", "5"))
N_PERMS = 24
FEATURE_NAMES = ["a", "b", "c", "n1", "n2"]
MAIN_STAGES = ["FD1", "FD2", "CA2", "L2"]
ROW_STAGES = L.STAGES
DUP_STAGES = ["E0", "FD1", "FD2", "CA2", "L2", "L7"]
BATCH_SIZES = [1, 32, 256, 1024, 2048]
RANDOM_PERM = [3, 0, 4, 1, 2]  # original column order used in the 2x2 fingerprint control
REPO_CONTROL_PERM = [3, 1, 4, 0, 2]  # permutation_control recorded in experiments/noise/config.json


def get_internal_order(shift):
    model = L.new_model(fingerprint=True, shift=shift)
    rng = np.random.default_rng(0)
    X = rng.standard_normal((16, 5)).astype(np.float32)
    y = rng.standard_normal(16).astype(np.float32)
    model.fit(X, y)
    order, method, has_fp = L.infer_order(model, 5)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return {"order": list(order), "method": method, "has_fp": bool(has_fp)}


def classify_perm(perm, order_info):
    """Classify one external column permutation using the actual internal grouping.

    perm: list length 5; X_perm = X[:, perm] (new position -> original column).
    """
    order = order_info["order"]
    has_fp = order_info["has_fp"]
    new_names = [FEATURE_NAMES[i] for i in perm]
    if has_fp:
        new_names = new_names + ["fp"]
    if max(order) >= len(new_names):
        raise RuntimeError(f"internal order {order} exceeds columns {len(new_names)}")
    internal_labels = [new_names[k] for k in order]
    C = len(internal_labels)
    groups = []
    for j in range(C):
        groups.append([internal_labels[(j + 2 ** k) % C] for k in range(3)])
    pos = {name: perm.index(FEATURE_NAMES.index(name)) for name in FEATURE_NAMES}
    same_group = any({"a", "b"} <= set(g) for g in groups)
    n_groups_ab = sum({"a", "b"} <= set(g) for g in groups)
    with_noise = any({"a", "b"} <= set(g) and bool(set(g) & {"n1", "n2"}) for g in groups)
    adj_ab = abs(pos["a"] - pos["b"]) == 1
    adj_noise = abs(pos["n1"] - pos["n2"]) == 1
    if not same_group:
        category = "C"
    elif with_noise:
        category = "D"
    elif adj_ab:
        category = "A"
    else:
        category = "B"
    return {
        "internal_labels": internal_labels,
        "groups": groups,
        "same_group_any": bool(same_group),
        "n_groups_ab": int(n_groups_ab),
        "with_noise_in_ab_group": bool(with_noise),
        "adj_ab_raw": bool(adj_ab),
        "adj_noise_raw": bool(adj_noise),
        "category": category,
    }


def select_permutations(orders):
    all_perms = [list(p) for p in itertools.permutations(range(5))]
    info = []
    for p in all_perms:
        fixed = classify_perm(p, orders["fixed"])
        shuf = classify_perm(p, orders["shuffle"])
        info.append({"perm": p, "fixed": fixed, "shuffle": shuf})
    full_counts = {mode: {} for mode in orders}
    for mode in orders:
        for e in info:
            c = e[mode]["category"]
            full_counts[mode][c] = full_counts[mode].get(c, 0) + 1
    full_extra = {}
    for mode in orders:
        keys = ["same_group_any", "n_groups_ab", "with_noise_in_ab_group", "adj_ab_raw", "adj_noise_raw", "category"]
        full_extra[mode] = {k: {} for k in keys}
        for e in info:
            for k in keys:
                v = str(e[mode][k])
                full_extra[mode][k][v] = full_extra[mode][k].get(v, 0) + 1

    def atoms(e):
        out = set()
        for mode in orders:
            d = e[mode]
            for k in ["category", "n_groups_ab", "with_noise_in_ab_group", "adj_ab_raw", "adj_noise_raw"]:
                out.add((mode, k, str(d[k])))
        out.add(("cross", e["fixed"]["category"], e["shuffle"]["category"]))
        out.add(("cross", e["fixed"]["with_noise_in_ab_group"], e["shuffle"]["with_noise_in_ab_group"]))
        return out

    def sig(e):
        return tuple((mode, e[mode]["category"], e[mode]["with_noise_in_ab_group"],
                      e[mode]["n_groups_ab"], e[mode]["adj_ab_raw"], e[mode]["adj_noise_raw"])
                     for mode in orders)

    chosen_idx = []
    # ensure identity and repository control permutation are included
    for required in ([0, 1, 2, 3, 4], REPO_CONTROL_PERM):
        idx = next(i for i, e in enumerate(info) if e["perm"] == required)
        if idx not in chosen_idx:
            chosen_idx.append(idx)
    covered_atoms = set()
    covered_sigs = set()
    for i in chosen_idx:
        covered_atoms |= atoms(info[i])
        covered_sigs.add(sig(info[i]))
    while len(chosen_idx) < N_PERMS:
        best_i, best_score = None, None
        for i, e in enumerate(info):
            if i in chosen_idx:
                continue
            new_atoms = len(atoms(e) - covered_atoms)
            new_sig = 1 if sig(e) not in covered_sigs else 0
            score = (20 * new_sig + new_atoms, -i)
            if best_score is None or score > best_score:
                best_i, best_score = i, score
        chosen_idx.append(best_i)
        covered_atoms |= atoms(info[best_i])
        covered_sigs.add(sig(info[best_i]))
    selected = [info[i] for i in chosen_idx]
    # selected counts
    sel_counts = {mode: {} for mode in orders}
    for e in selected:
        for mode in orders:
            c = e[mode]["category"]
            sel_counts[mode][c] = sel_counts[mode].get(c, 0) + 1
    return selected, {"all_perms_info": info, "full_category_counts": full_counts,
                      "full_feature_counts": full_extra, "selected_category_counts": sel_counts,
                      "n_unique_signatures_selected": len(covered_sigs),
                      "n_unique_signatures_all": len({sig(e) for e in info})}


def summarize_rows(runs, key_path):
    vals = []
    for r in runs:
        cur = r
        for k in key_path:
            cur = cur[k]
        vals.append(float(cur))
    return L.summarize(vals)


def main_sweep(orders, selected):
    t0 = time.time()
    results = {}
    for shift in ["fixed", "shuffle"]:
        order_info = orders[shift]
        model = L.new_model(fingerprint=True, shift=None if shift == "fixed" else shift)
        runs = []
        for pi, entry in enumerate(selected):
            perm = entry["perm"]
            for seed in range(N_SEEDS):
                s0 = time.time()
                Xc, Xq = L.make_raw(seed, 5, 512, 2048)
                tc = L.formula_targets("noise", Xc)
                tq = L.formula_targets("noise", Xq)
                tr, te = L.make_split(len(Xq), seed, 0.25)
                Xc_p = Xc[:, perm]
                Xq_p = Xq[:, perm]
                model.fit(Xc_p, tc["y"].astype(np.float32))
                acts, pred = L.capture_stages(model, Xq_p, len(Xc), stages=MAIN_STAGES)
                stage_res = {}
                for st in MAIN_STAGES:
                    X = acts[st].reshape(len(Xq_p), -1)
                    r = L.ridge_probe_gpu(X, {"ab": tq["ab"][tr]}, {"ab": tq["ab"][te]}, tr, te)["ab"]
                    stage_res[st] = {"r2_ab": float(r["r2"]), "alpha_ab": float(r["alpha"])}
                out_r2, out_mse = L.r2_mse(tq["y"][te], pred[te])
                runs.append({
                    "perm": perm, "seed": seed, "stages": stage_res,
                    "output": {"r2_y": float(out_r2), "mse_y": float(out_mse)},
                    "elapsed": time.time() - s0,
                })
                if (seed + 1) % 5 == 0:
                    print(f"[E main {shift}] perm {pi + 1}/{len(selected)} seed {seed} done "
                          f"(task total {time.time() - t0:.0f}s)", flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()
        # summaries per permutation and per category
        perm_lookup = {tuple(e["perm"]): e for e in selected}
        per_perm = []
        for pi, entry in enumerate(selected):
            meta = entry[shift]
            sub = [r for r in runs if r["perm"] == entry["perm"]]
            s = {"perm": entry["perm"], "category": meta["category"],
                 "info": {k: meta[k] for k in
                          ["internal_labels", "groups", "same_group_any", "n_groups_ab",
                           "with_noise_in_ab_group", "adj_ab_raw", "adj_noise_raw"]}}
            for st in MAIN_STAGES:
                s[f"r2_ab_{st}"] = L.summarize([r["stages"][st]["r2_ab"] for r in sub])
            s["r2_y"] = L.summarize([r["output"]["r2_y"] for r in sub])
            per_perm.append(s)
        cat_summary = {}
        for cat in sorted(set(e[shift]["category"] for e in selected)):
            sub = [r for r in runs if perm_lookup[tuple(r["perm"])][shift]["category"] == cat]
            cat_summary[cat] = {}
            for st in MAIN_STAGES:
                cat_summary[cat][f"r2_ab_{st}"] = L.summarize([r["stages"][st]["r2_ab"] for r in sub])
            cat_summary[cat]["r2_y"] = L.summarize([r["output"]["r2_y"] for r in sub])
            cat_summary[cat]["n_runs"] = len(sub)
        # extra contrasts by structural flags
        contrasts = {}
        for flag in ["with_noise_in_ab_group", "adj_ab_raw", "adj_noise_raw"]:
            for val in [True, False]:
                sub = [r for r in runs if perm_lookup[tuple(r["perm"])][shift][flag] == val]
                key = f"{flag}_{val}"
                contrasts[key] = {"n_runs": len(sub)}
                for st in MAIN_STAGES:
                    contrasts[key][f"r2_ab_{st}"] = L.summarize([r["stages"][st]["r2_ab"] for r in sub])
                contrasts[key]["r2_y"] = L.summarize([r["output"]["r2_y"] for r in sub])
        for ng in [1, 2]:
            sub = [r for r in runs if perm_lookup[tuple(r["perm"])][shift]["n_groups_ab"] == ng]
            key = f"n_groups_ab_{ng}"
            contrasts[key] = {"n_runs": len(sub)}
            for st in MAIN_STAGES:
                contrasts[key][f"r2_ab_{st}"] = L.summarize([r["stages"][st]["r2_ab"] for r in sub])
            contrasts[key]["r2_y"] = L.summarize([r["output"]["r2_y"] for r in sub])
        results[shift] = {"order_info": order_info, "per_perm": per_perm,
                          "category_summary": cat_summary, "contrasts": contrasts,
                          "runs": runs}
        print(f"[E main] shift {shift} done ({time.time() - t0:.0f}s)", flush=True)
    return results


def fingerprint_2x2():
    t0 = time.time()
    runs = []
    for fp in [True, False]:
        for perm_name, perm in [("identity", [0, 1, 2, 3, 4]), ("random", RANDOM_PERM)]:
            model = L.new_model(fingerprint=fp, shift="shuffle")
            for seed in range(N_SEEDS):
                Xc, Xq = L.make_raw(seed, 5, 512, 2048)
                tc = L.formula_targets("noise", Xc)
                tq = L.formula_targets("noise", Xq)
                tr, te = L.make_split(len(Xq), seed, 0.25)
                Xc_p, Xq_p = Xc[:, perm], Xq[:, perm]
                model.fit(Xc_p, tc["y"].astype(np.float32))
                acts, pred = L.capture_stages(model, Xq_p, len(Xc), stages=MAIN_STAGES)
                stage_res = {}
                for st in MAIN_STAGES:
                    X = acts[st].reshape(len(Xq_p), -1)
                    r = L.ridge_probe_gpu(X, {"ab": tq["ab"][tr]}, {"ab": tq["ab"][te]}, tr, te)["ab"]
                    stage_res[st] = {"r2_ab": float(r["r2"]), "dim": int(X.shape[1])}
                out_r2, out_mse = L.r2_mse(tq["y"][te], pred[te])
                runs.append({"fp": fp, "perm_name": perm_name, "perm": perm, "seed": seed,
                             "stages": stage_res,
                             "output": {"r2_y": float(out_r2), "mse_y": float(out_mse)}})
            del model
            gc.collect()
            torch.cuda.empty_cache()
            print(f"[E fp 2x2] fp={fp} perm={perm_name} done ({time.time() - t0:.0f}s)", flush=True)
    summary = {}
    for fp in [True, False]:
        for perm_name in ["identity", "random"]:
            sub = [r for r in runs if r["fp"] == fp and r["perm_name"] == perm_name]
            key = f"fp_{'ON' if fp else 'OFF'}_{perm_name}"
            summary[key] = {}
            for st in MAIN_STAGES:
                summary[key][f"r2_ab_{st}"] = L.summarize([r["stages"][st]["r2_ab"] for r in sub])
                summary[key][f"dim_{st}"] = sub[0]["stages"][st]["dim"]
            summary[key]["r2_y"] = L.summarize([r["output"]["r2_y"] for r in sub])
    return {"summary": summary, "runs": runs, "elapsed": time.time() - t0}


def duplicate_rows():
    t0 = time.time()
    runs = []
    for fp in [True, False]:
        model = L.new_model(fingerprint=fp, shift="shuffle")
        for seed in range(N_SEEDS):
            Xc, Xq = L.make_raw(seed, 5, 512, 2048)
            tc = L.formula_targets("noise", Xc)
            tq = L.formula_targets("noise", Xq)
            rng = np.random.default_rng(8100 + seed)
            n_dup = int(round(0.1 * len(Xc)))
            dup_idx = rng.choice(len(Xc), size=n_dup, replace=False)
            Xc_dup = np.concatenate([Xc, Xc[dup_idx]], axis=0)
            yc_dup = np.concatenate([tc["y"], tc["y"][dup_idx]], axis=0)
            model.fit(Xc, tc["y"].astype(np.float32))
            acts0, pred0 = L.capture_stages(model, Xq, len(Xc), stages=DUP_STAGES)
            model.fit(Xc_dup, yc_dup.astype(np.float32))
            acts1, pred1 = L.capture_stages(model, Xq, len(Xc_dup), stages=DUP_STAGES)
            rel = {}
            for st in DUP_STAGES:
                h0 = acts0[st].reshape(len(Xq), -1).astype(np.float64)
                h1 = acts1[st].reshape(len(Xq), -1).astype(np.float64)
                num = np.linalg.norm(h1 - h0, axis=1)
                den = np.linalg.norm(h0, axis=1) + 1e-12
                rel[st] = {"rel_mean": float(np.mean(num / den)),
                           "rel_median": float(np.median(num / den)),
                           "cos_mean": float(np.mean(np.sum(h0 * h1, axis=1) /
                                                     (np.linalg.norm(h0, axis=1) * np.linalg.norm(h1, axis=1) + 1e-12)))}
            d_pred = np.abs(pred1 - pred0)
            out = {
                "fp": fp, "seed": seed, "n_dup": n_dup, "ctx_size": int(len(Xc_dup)),
                "rel": rel,
                "pred_delta_mean": float(d_pred.mean()),
                "pred_delta_max": float(d_pred.max()),
                "pred_rel_delta": float(d_pred.mean() / (np.std(pred0) + 1e-12)),
                "r2_y_original": float(L.r2_mse(tq["y"], pred0)[0]),
                "r2_y_dup": float(L.r2_mse(tq["y"], pred1)[0]),
            }
            runs.append(out)
        del model
        gc.collect()
        torch.cuda.empty_cache()
        print(f"[E duplicate] fp={fp} done ({time.time() - t0:.0f}s)", flush=True)
    summary = {}
    for fp in [True, False]:
        sub = [r for r in runs if r["fp"] == fp]
        key = "fp_ON" if fp else "fp_OFF"
        summary[key] = {"pred_delta_mean": L.summarize([r["pred_delta_mean"] for r in sub]),
                        "pred_delta_max": L.summarize([r["pred_delta_max"] for r in sub]),
                        "pred_rel_delta": L.summarize([r["pred_rel_delta"] for r in sub]),
                        "r2_y_original": L.summarize([r["r2_y_original"] for r in sub]),
                        "r2_y_dup": L.summarize([r["r2_y_dup"] for r in sub])}
        for st in DUP_STAGES:
            for m in ["rel_mean", "rel_median", "cos_mean"]:
                summary[key][f"{st}_{m}"] = L.summarize([r["rel"][st][m] for r in sub])
    return {"summary": summary, "runs": runs, "elapsed": time.time() - t0}


def support_order_control():
    t0 = time.time()
    runs = []
    model = L.new_model(fingerprint=True, shift="shuffle")
    for seed in range(N_ROW_SEEDS):
        Xc, Xq = L.make_raw(seed, 5, 512, 2048)
        tc = L.formula_targets("noise", Xc)
        tq = L.formula_targets("noise", Xq)
        model.fit(Xc, tc["y"].astype(np.float32))
        acts0, pred0 = L.capture_stages(model, Xq, len(Xc), stages=ROW_STAGES)
        for pi in range(10):
            rng = np.random.default_rng(8300 + 100 * seed + pi)
            rp = rng.permutation(len(Xc))
            model.fit(Xc[rp], tc["y"][rp].astype(np.float32))
            acts1, pred1 = L.capture_stages(model, Xq, len(Xc), stages=ROW_STAGES)
            rel = {}
            for st in ROW_STAGES:
                h0 = acts0[st].reshape(len(Xq), -1).astype(np.float64)
                h1 = acts1[st].reshape(len(Xq), -1).astype(np.float64)
                num = np.linalg.norm(h1 - h0, axis=1)
                den = np.linalg.norm(h0, axis=1) + 1e-12
                rel[st] = {"rel_mean": float(np.mean(num / den)),
                           "rel_median": float(np.median(num / den))}
            d = np.abs(pred1 - pred0)
            runs.append({"seed": seed, "perm_id": pi, "rel": rel,
                         "pred_delta_mean": float(d.mean()),
                         "pred_delta_max": float(d.max()),
                         "pred_rel_delta": float(d.mean() / (np.std(pred0) + 1e-12)),
                         "r2_y": float(L.r2_mse(tq["y"], pred0)[0])})
        print(f"[E roworder] seed {seed} done ({time.time() - t0:.0f}s)", flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    summary = {"pred_delta_mean": L.summarize([r["pred_delta_mean"] for r in runs]),
               "pred_delta_max": L.summarize([r["pred_delta_max"] for r in runs]),
               "pred_rel_delta": L.summarize([r["pred_rel_delta"] for r in runs]),
               "r2_y": L.summarize([r["r2_y"] for r in runs])}
    for st in ROW_STAGES:
        summary[st] = {m: L.summarize([r["rel"][st][m] for r in runs]) for m in ["rel_mean", "rel_median"]}
    return {"summary": summary, "runs": runs, "elapsed": time.time() - t0}


def query_batch_control():
    t0 = time.time()
    runs = []
    model = L.new_model(fingerprint=True, shift="shuffle")
    for seed in range(N_BATCH_SEEDS):
        Xc, Xq = L.make_raw(seed, 5, 512, 2048)
        tc = L.formula_targets("noise", Xc)
        model.fit(Xc, tc["y"].astype(np.float32))
        base_acts, base_pred = None, None
        per_batch = []
        for bs in BATCH_SIZES:
            acts, pred = L.capture_stages(model, Xq[:bs], len(Xc), stages=ROW_STAGES)
            row_acts = {st: acts[st][0] for st in ROW_STAGES}
            row_pred = float(pred[0])
            if bs == 1:
                base_acts, base_pred = row_acts, row_pred
                per_batch.append({"batch_size": bs, "pred": row_pred, "pred_delta": 0.0,
                                  "rel": {st: 0.0 for st in ROW_STAGES}})
            else:
                rel = {}
                for st in ROW_STAGES:
                    h0 = base_acts[st].reshape(-1).astype(np.float64)
                    h1 = row_acts[st].reshape(-1).astype(np.float64)
                    rel[st] = float(np.linalg.norm(h1 - h0) / (np.linalg.norm(h0) + 1e-12))
                per_batch.append({"batch_size": bs, "pred": row_pred,
                                  "pred_delta": abs(row_pred - base_pred), "rel": rel})
        runs.append({"seed": seed, "batches": per_batch})
        print(f"[E batch] seed {seed} done ({time.time() - t0:.0f}s)", flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    summary = {}
    for bs in BATCH_SIZES:
        vals_pred = [abs(b["pred_delta"]) for r in runs for b in r["batches"] if b["batch_size"] == bs]
        entry = {"pred_delta_max": float(np.max(vals_pred)) if vals_pred else 0.0,
                 "pred_delta_mean": float(np.mean(vals_pred)) if vals_pred else 0.0}
        for st in ROW_STAGES:
            vv = [b["rel"][st] for r in runs for b in r["batches"] if b["batch_size"] == bs]
            entry[f"{st}_rel_max"] = float(np.max(vv)) if vv else 0.0
            entry[f"{st}_rel_mean"] = float(np.mean(vv)) if vv else 0.0
        summary[str(bs)] = entry
    return {"summary": summary, "runs": runs, "elapsed": time.time() - t0}


def main():
    t0 = time.time()
    orders = {"fixed": get_internal_order(None), "shuffle": get_internal_order("shuffle")}
    print("orders", orders, flush=True)
    selected, selection_meta = select_permutations(orders)
    print("selected perms", [(e["perm"], e["fixed"]["category"], e["shuffle"]["category"]) for e in selected], flush=True)
    print("full counts", selection_meta["full_category_counts"], flush=True)
    print("selected counts", selection_meta["selected_category_counts"], flush=True)

    out = {
        "config": {
            "n_seeds": N_SEEDS, "n_perms": N_PERMS, "feature_names": FEATURE_NAMES,
            "main_stages": MAIN_STAGES, "row_stages": ROW_STAGES, "dup_stages": DUP_STAGES,
            "batch_sizes": BATCH_SIZES, "random_perm": RANDOM_PERM,
            "repo_control_perm": REPO_CONTROL_PERM, "n_row_seeds": N_ROW_SEEDS,
            "n_batch_seeds": N_BATCH_SEEDS,
            "protocol": "noise task y=ab+c+0*n1+0*n2, d=5, fingerprint ON unless ablated, "
                        "shift=shuffle unless specified; probes linear ridge with LOOCV alpha on train, "
                        "split make_split(2048, seed, 0.25)",
        },
        "orders": orders,
        "selection": selection_meta,
        "selected": [{"perm": e["perm"], "fixed": e["fixed"], "shuffle": e["shuffle"]}
                     for e in selected],
        "timer": {},
    }
    L.save_json(RES / "results_e_permutation.json", out)

    out["main"] = main_sweep(orders, selected)
    out["timer"]["main"] = time.time() - t0
    L.save_json(RES / "results_e_permutation.json", out)
    print("main done", time.time() - t0, flush=True)

    out["fingerprint_2x2"] = fingerprint_2x2()
    out["timer"]["fingerprint_2x2"] = time.time() - t0
    L.save_json(RES / "results_e_permutation.json", out)
    print("fp2x2 done", time.time() - t0, flush=True)

    out["duplicate_rows"] = duplicate_rows()
    out["timer"]["duplicate_rows"] = time.time() - t0
    L.save_json(RES / "results_e_permutation.json", out)
    print("duplicate done", time.time() - t0, flush=True)

    out["support_order"] = support_order_control()
    out["timer"]["support_order"] = time.time() - t0
    L.save_json(RES / "results_e_permutation.json", out)
    print("roworder done", time.time() - t0, flush=True)

    out["query_batch"] = query_batch_control()
    out["timer"]["query_batch"] = time.time() - t0
    L.save_json(RES / "results_e_permutation.json", out)
    print("total", time.time() - t0, "s", flush=True)


if __name__ == "__main__":
    main()
