# -*- coding: utf-8 -*-
"""Formula-agnostic probe + cross-fit + task-vector suite for TabPFN-3.5-fast.

Usage (inside a formula folder that contains config.json):
    python experiment_suite.py --probe
    python experiment_suite.py --crossfit
    python experiment_suite.py --taskvector
    python experiment_suite.py --mirror      # hidden_abs / hidden_quad mirror controls
    python experiment_suite.py --all

Outputs:
    results_probe.json, fig_stage_probe.png, fig_token_probe.png
    results_probe_permuted.json, fig_stage_probe_permuted.png,
        fig_token_probe_permuted.png          (only if permutation_control set)
    results_crossfit.json, fig_crossfit.png
    results_taskvector.json, fig_taskvector.png, fig_taskvector_net.png
    results_taskvector_{centered,mirror}.json, fig_taskvector_{centered,mirror}.png,
        fig_taskvector_{centered,mirror}_net.png, fig_taskvector_mirror_compare.png
        (hidden_abs / hidden_quad with --mirror or --all)
"""
from __future__ import annotations

import argparse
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
from tabpfn.utils import infer_random_state

HERE = Path(__file__).resolve().parent
MODEL_PATH = Path(os.environ.get("TABPFN_MODEL_PATH", "tabpfn-v3.5-fast-20260909.safetensors")).expanduser().resolve()
SEED_MODEL = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ALPHAS = np.logspace(-5, 4, 19)

STAGES = [
    "E0", "FD1", "FD2", "FD3", "CA1", "CA2", "CA3", "L0",
    "L1", "L2", "L3", "L4", "L5", "L6", "L7", "L8", "LN",
]
FD_STAGES = ["E0", "FD1", "FD2", "FD3"]
CA_TOKEN_STAGES = ["CA1", "CA2"]
KEY_STAGES_DEFAULT = ["FD1", "FD2", "FD3", "CA1", "CA2", "CA3", "L2", "L4", "L7", "LN"]

INK, MUTED, GRID = "#172033", "#667085", "#E5EAF0"
BLUE, TEAL, AMBER, CORAL, PURPLE, GREEN, PINK = (
    "#3568C0", "#21867A", "#D58A27", "#CF5C5C", "#8064A2", "#3C8D4F", "#B65A8A",
)
PALETTE = [BLUE, CORAL, TEAL, AMBER, PURPLE, GREEN, PINK, MUTED]


# ============================== config ==============================
def load_config():
    return json.loads((HERE / "config.json").read_text(encoding="utf-8"))


# ============================== DGP ==============================
def context_coeff_params(seed: int):
    rng = np.random.default_rng(7000 + seed)
    alpha = (1.0 if rng.random() < 0.5 else -1.0) * rng.uniform(0.5, 2.0)
    beta = (1.0 if rng.random() < 0.5 else -1.0) * rng.uniform(0.4, 1.6)
    return float(alpha), float(beta)


Q_ABS = float(np.sqrt(2.0 / np.pi))


def formula_outputs(cfg, Z: np.ndarray, ctx_params=None, variant=None):
    """Z: (n, d) canonical feature order. Returns targets (float64) and y (float32).

    variant (task-vector mirror controls only; hidden_abs / hidden_quad):
      None       original DGP
      "centered" user-proposed centered formula:
                 hidden_abs:  y = a(b - |b| + q) + c
                 hidden_quad: y = m(m+1) - a^2 + c
                 E[y|a,c] = c, but y(a,0,c) != c.
      "mirror"   zero-offset, zero-conditional-mean mirror:
                 hidden_abs:  y = a(b - |b| + q b^2) + c
                 hidden_quad: y = ab(b^2 - 1) + c
                 Both y(a,0,c) = c and E[y|a,c] = c.
    """
    fid = cfg["formula_id"]
    Z64 = np.asarray(Z, dtype=np.float64)
    if fid == "hidden_abs":
        a, b, c = Z64[:, 0], Z64[:, 1], Z64[:, 2]
        m = a * b
        if variant == "centered":
            f = a * (b - np.abs(b) + Q_ABS)
        elif variant == "mirror":
            f = a * (b - np.abs(b) + Q_ABS * b * b)
        else:
            f = np.sign(a) * np.abs(m)
        t = {"ab": m, "f": f, "y": (m - f + c) if variant is None else (f + c),
             "a": a, "b": b, "c": c}
        extra = {}
    elif fid == "hidden_quad":
        a, b, c = Z64[:, 0], Z64[:, 1], Z64[:, 2]
        m = a * b
        if variant == "centered":
            f = m * (m + 1.0) - a * a
        elif variant == "mirror":
            f = a * b * (b * b - 1.0)
        else:
            f = m * (m + 1.0)
        t = {"ab": m, "f": f, "y": f + c, "a": a, "b": b, "c": c}
        extra = {}
    elif fid == "context_coeff":
        a, b, c = Z64[:, 0], Z64[:, 1], Z64[:, 2]
        if ctx_params is None:
            raise ValueError("context_coeff needs ctx_params")
        alpha, beta = ctx_params
        m = a * b
        alpha_ab = alpha * m
        beta_c = beta * c
        t = {"ab": m, "alpha_ab": alpha_ab, "y": alpha_ab + beta_c,
             "c": c, "beta_c": beta_c, "a": a, "b": b}
        extra = {"alpha_ctx": float(alpha), "beta_ctx": float(beta)}
    elif fid == "cascade":
        a, b, c, d = Z64[:, 0], Z64[:, 1], Z64[:, 2], Z64[:, 3]
        u = a * b
        v = u + c
        y = v * d
        t = {"u": u, "v": v, "y": y, "a": a, "b": b, "c": c, "d": d}
        extra = {}
    elif fid == "noise":
        a, b, c, n1, n2 = Z64[:, 0], Z64[:, 1], Z64[:, 2], Z64[:, 3], Z64[:, 4]
        m = a * b
        t = {"ab": m, "y": m + c, "c": c, "n1": n1, "n2": n2, "a": a, "b": b}
        extra = {}
    else:
        raise ValueError(fid)
    return t, t["y"].astype(np.float32), extra


def make_fit_dataset(cfg, seed, n_ctx, n_qry, perm=None, ctx_params=None):
    rng = np.random.default_rng(1000 + seed)
    d = len(cfg["feature_names"])
    n = n_ctx + n_qry
    Z = rng.standard_normal((n, d)).astype(np.float32)
    if cfg["formula_id"] == "context_coeff" and ctx_params is None:
        ctx_params = context_coeff_params(seed)
    targets_all, y_all, extra = formula_outputs(cfg, Z, ctx_params=ctx_params)
    perm = list(range(d)) if perm is None else list(perm)
    X = Z[:, perm]
    meta = {"ctx_params": [float(v) for v in ctx_params]} if ctx_params is not None else {}
    meta.update(extra)
    return {
        "X_ctx": np.ascontiguousarray(X[:n_ctx]),
        "y_ctx": np.ascontiguousarray(y_all[:n_ctx]),
        "X_qry": np.ascontiguousarray(X[n_ctx:]),
        "targets": {k: np.asarray(v[n_ctx:], dtype=np.float64)
                    for k, v in targets_all.items()},
        "meta": meta,
    }


def make_split(n: int, seed: int, test_frac: float = 0.25):
    rng = np.random.default_rng(5000 + seed)
    perm = rng.permutation(n)
    n_test = int(round(n * test_frac))
    return perm[n_test:], perm[:n_test]


def new_model(fingerprint: bool = True):
    return TabPFNRegressor(
        model_path=str(MODEL_PATH), device="cuda", random_state=SEED_MODEL,
        n_estimators=1, inference_config={"FINGERPRINT_FEATURE": fingerprint},
    )


# ============================== probes ==============================
def standardize_split(X, tr_idx, te_idx):
    Xtr = X[tr_idx].astype(np.float64)
    Xte = X[te_idx].astype(np.float64)
    mu = Xtr.mean(axis=0, keepdims=True)
    Xtr_c = Xtr - mu
    Xte_c = Xte - mu
    scale = float(np.sqrt(np.mean(Xtr_c ** 2))) + 1e-12
    return Xtr_c / scale, Xte_c / scale, scale


def r2_mse(yte, pred):
    yte = np.asarray(yte, dtype=np.float64)
    pred = np.asarray(pred, dtype=np.float64)
    sse = float(np.sum((yte - pred) ** 2))
    sst = float(np.sum((yte - yte.mean()) ** 2))
    return float(1.0 - sse / max(sst, 1e-30)), float(sse / len(yte))


def ridge_eval_from_svd(U, S, Vt, Xte_c, ytr, yte, return_w_raw=False, scale=1.0):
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
    r2, mse = r2_mse(yte, pred)
    corr = float(np.corrcoef(pred, yte)[0, 1]) if pred.std() > 0 and yte.std() > 0 else float("nan")
    out = {"r2": r2, "mse": mse, "alpha": best_alpha, "loo_mse": float(best_loo),
           "corr": corr}
    if return_w_raw:
        out["w_raw"] = w / scale
    return out


def ridge_probe_one(X, y, tr_idx, te_idx):
    Xtr_c, Xte_c, scale = standardize_split(X, tr_idx, te_idx)
    U, S, Vt = np.linalg.svd(Xtr_c, full_matrices=False)
    return ridge_eval_from_svd(U, S, Vt, Xte_c, y[tr_idx], y[te_idx])


def ols_eval(Xtr_c, Xte_c, ytr, yte):
    ytr = np.asarray(ytr, dtype=np.float64)
    mu_y = float(ytr.mean())
    coef, *_ = np.linalg.lstsq(Xtr_c, ytr - mu_y, rcond=None)
    pred = mu_y + Xte_c @ coef
    r2, mse = r2_mse(yte, pred)
    return {"r2": r2, "mse": mse}


# ============================== model introspection ==============================
def infer_shuffle_order(model, raw_dim: int, fingerprint: bool):
    """Return (source_order_labels, perm, method). Source labels include 'fp' if on."""
    mem = model.executor_.ensemble_members[0]
    ecfg = mem.config
    has_fp = bool(ecfg.add_fingerprint_feature)
    if ecfg.polynomial_features not in ("no", None):
        raise RuntimeError("polynomial features not supported by token mapping helper")
    total = raw_dim + (1 if has_fp else 0)
    method, rs, sidx = None, None, 0
    for st, _mod in getattr(mem.gpu_preprocessor, "steps", []) or []:
        if type(st).__name__.endswith("ShuffleFeaturesStep"):
            method, rs, sidx = st.shuffle_method, st.random_state, int(st.shuffle_index)
    if method is None:
        for st in getattr(mem.cpu_preprocessor, "_raw_steps", []) or []:
            if type(st).__name__.endswith("ShuffleFeaturesStep"):
                method, rs, sidx = st.shuffle_method, st.random_state, int(st.shuffle_index)
    if method == "shuffle":
        _, rng = infer_random_state(rs)
        perm = rng.permutation(total).tolist()
    elif method == "rotate":
        perm = np.roll(np.arange(total), sidx).tolist()
    elif method is None:
        perm = list(range(total))
    else:
        raise ValueError(method)
    source_labels = [f"x{i}" for i in range(raw_dim)] + (["fp"] if has_fp else [])
    order_internal = [source_labels[i] for i in perm]
    return source_labels, perm, order_internal, method


def token_semantics(cfg, order_internal):
    """Map internal token index -> its 3 grouped source columns.

    TabPFN-3.5-fast groups feature columns via torch.roll shifts -(2**i) for
    i = 0..feature_group_size-1 (see _group_features / _group_feature_cols),
    so token j contains internal-order columns (j + 1, j + 2, j + 4) mod C.
    """
    C = len(order_internal)
    names = cfg["feature_names"]
    sem = {}
    for j in range(C):
        grp = [order_internal[(j + 2 ** k) % C] for k in range(3)]
        grp_named = []
        for g in grp:
            if g == "fp":
                grp_named.append("fp")
            else:
                idx = int(g[1:])
                grp_named.append(names[idx])
        raw_grp = [g for g in grp_named if g != "fp"]
        extra = ["fp"] if "fp" in grp_named else []
        # canonical ordering of raw names
        raw_grp = [nm for nm in names if nm in raw_grp]
        label = "+".join(raw_grp + extra)
        sem[f"col{j}"] = {
            "internal_group_index": [(j + k) % C for k in range(3)],
            "internal_group_source": grp_named,
            "raw_group": raw_grp,
            "has_fp": "fp" in grp_named,
            "label": label,
        }
    return sem


def token_labels(stage: str, C: int):
    if stage in FD_STAGES:
        return [f"col{i}" for i in range(C)]
    if stage in CA_TOKEN_STAGES:
        return [f"CLS{i}" for i in range(8)] + [f"col{i}" for i in range(C)]
    if stage == "CA3":
        return [f"CLS{i}" for i in range(8)]
    return []


def capture_raw_activations(model, X_qry, n_ctx):
    n_query = len(X_qry)
    raw = {s: [] for s in STAGES}
    handles = []

    def pre_icl0(_mod, args, kwargs):
        t = args[0] if len(args) > 0 else next(iter(kwargs.values()))
        raw["L0"].append(t.detach().clone())

    def make_hook(stage):
        def hook(_mod, _inp, out):
            t = out[0] if isinstance(out, tuple) else out
            raw[stage].append(t.detach().clone())
        return hook

    arch = model.model_
    handles.append(arch.icl_blocks[0].register_forward_pre_hook(pre_icl0, with_kwargs=True))
    handles.append(arch.x_embed.register_forward_hook(make_hook("E0")))
    for i, layer in enumerate(arch.feature_distribution_embedder.layers):
        handles.append(layer.register_forward_hook(make_hook(f"FD{i + 1}")))
    for i in range(2):
        handles.append(arch.column_aggregator.blocks[i].register_forward_hook(make_hook(f"CA{i + 1}")))
    handles.append(arch.column_aggregator.out_ln.register_forward_hook(make_hook("CA3")))
    for i, blk in enumerate(arch.icl_blocks):
        handles.append(blk.register_forward_hook(make_hook(f"L{i + 1}")))
    handles.append(arch.output_norm.register_forward_hook(make_hook("LN")))
    try:
        with torch.no_grad():
            pred = model.predict(X_qry)
    finally:
        for h in handles:
            h.remove()

    acts = {}
    for s in STAGES:
        calls = raw[s]
        if len(calls) != 1:
            raise RuntimeError(f"stage {s}: expected 1 forward call, got {len(calls)}")
        t = calls[0]
        if t.shape[0] != 1 or t.shape[1] != n_ctx + n_query:
            raise RuntimeError(f"stage {s}: unexpected shape {tuple(t.shape)}")
        acts[s] = np.ascontiguousarray(t[0, n_ctx:].detach().float().cpu().numpy())
    return acts, np.asarray(pred, dtype=np.float64)


# ============================== summaries / style ==============================
def summarize(vals):
    v = np.asarray(vals, dtype=np.float64)
    v = v[np.isfinite(v)]
    n = len(v)
    if n == 0:
        return {"n": 0, "mean": float("nan"), "std": float("nan"),
                "ci95_half": float("nan"), "min": float("nan"), "max": float("nan")}
    sd = float(v.std(ddof=1)) if n > 1 else 0.0
    half = float(stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n)) if n > 1 else 0.0
    return {"n": int(n), "mean": float(v.mean()), "std": sd, "ci95_half": half,
            "min": float(v.min()), "max": float(v.max())}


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


# ============================== main probe suite ==============================
def raw_input_baselines(cfg, seed, tr_idx, te_idx):
    rng = np.random.default_rng(1000 + seed)
    d = len(cfg["feature_names"])
    n = cfg["n_context"] + cfg["n_query"]
    Z = rng.standard_normal((n, d)).astype(np.float32)
    if cfg["formula_id"] == "context_coeff":
        ctx_params = context_coeff_params(seed)
    else:
        ctx_params = None
    targets_all, _, _ = formula_outputs(cfg, Z, ctx_params=ctx_params)
    Zq = Z[cfg["n_context"]:].astype(np.float64)
    feats = {"raw_linear": Zq}
    quad_cols = [Zq[:, i] for i in range(d)]
    for i in range(d):
        quad_cols.append(Zq[:, i] ** 2)
    for i in range(d):
        for j in range(i + 1, d):
            quad_cols.append(Zq[:, i] * Zq[:, j])
    feats["raw_quad_full"] = np.stack(quad_cols, axis=1)
    out = {}
    for tgt in cfg["targets"]:
        y = np.asarray(targets_all[tgt][cfg["n_context"]:], dtype=np.float64)
        out[tgt] = {}
        for fname, F in feats.items():
            Xtr_c, Xte_c, _ = standardize_split(F, tr_idx, te_idx)
            out[tgt][fname] = ols_eval(Xtr_c, Xte_c, y[tr_idx], y[te_idx])
    return out


def run_probe_suite(cfg, permute: bool = False):
    t_start = time.time()
    fid = cfg["formula_id"]
    n_seeds = int(cfg.get("n_seeds", 20))
    n_ctx, n_qry = int(cfg["n_context"]), int(cfg["n_query"])
    test_frac = float(cfg.get("probe_test_frac", 0.25))
    d = len(cfg["feature_names"])
    all_targets = list(cfg["targets"]) + ["shuffled"]
    token_targets = list(cfg["token_targets"])
    perm = cfg.get("permutation_control") if permute else None
    perm = list(range(d)) if perm is None else list(perm)

    runs = []
    semantics = None
    internal_order = None
    input_perm_used = list(perm)
    model = None
    shift_method = None

    for seed in range(n_seeds):
        t0 = time.time()
        ds = make_fit_dataset(cfg, seed, n_ctx, n_qry, perm=perm)
        targets = dict(ds["targets"])
        rng_sh = np.random.default_rng(9000 + seed)
        targets["shuffled"] = targets[cfg["primary"]][rng_sh.permutation(n_qry)]
        tr_idx, te_idx = make_split(n_qry, seed, test_frac)

        model = new_model(fingerprint=True)
        model.fit(ds["X_ctx"], ds["y_ctx"])
        if seed == 0:
            _, _, order_enc, shift_method = _internal_order_for(cfg, model, perm)
            semantics = token_semantics(cfg, order_enc)
            internal_order = order_enc
        raw_acts, pred = capture_raw_activations(model, ds["X_qry"], n_ctx)
        C = raw_acts["FD1"].shape[1]
        if C != d + 1:
            raise RuntimeError(f"unexpected C={C} for d={d} (fingerprint ON expected d+1)")

        y_final = targets["y"]
        pred_r2, pred_mse = r2_mse(y_final, pred)

        run = {
            "seed": seed, "predict_r2": pred_r2, "predict_mse": pred_mse,
            "meta": ds["meta"], "stage_ridge": {}, "token_linear": {},
            "aggregates": {}, "raw_baselines": {},
        }
        raw_flat = {s: raw_acts[s].reshape(n_qry, -1) for s in STAGES}

        for s in STAGES:
            X_all = raw_flat[s]
            Xtr_c, Xte_c, _ = standardize_split(X_all, tr_idx, te_idx)
            U, S, Vt = np.linalg.svd(Xtr_c, full_matrices=False)
            run["stage_ridge"][s] = {}
            for tgt in all_targets:
                run["stage_ridge"][s][tgt] = ridge_eval_from_svd(
                    U, S, Vt, Xte_c, targets[tgt][tr_idx], targets[tgt][te_idx]
                )

        # token-level linear probes
        for s in STAGES:
            labels = token_labels(s, C)
            if not labels:
                continue
            raw_s = raw_acts[s]
            if raw_s.shape[1] != len(labels):
                raise RuntimeError(f"{s}: shape {raw_s.shape} vs {len(labels)} labels")
            run["token_linear"][s] = {}
            for ti, tname in enumerate(labels):
                X_tok = raw_s[:, ti, :]
                Xtr_c, Xte_c, _ = standardize_split(X_tok, tr_idx, te_idx)
                U, S, Vt = np.linalg.svd(Xtr_c, full_matrices=False)
                run["token_linear"][s][tname] = {}
                for tgt in token_targets:
                    run["token_linear"][s][tname][tgt] = ridge_eval_from_svd(
                        U, S, Vt, Xte_c, targets[tgt][tr_idx], targets[tgt][te_idx]
                    )

        # CA token aggregates
        primary = cfg["primary"]
        for s in CA_TOKEN_STAGES:
            raw_s = raw_acts[s]
            cls_all = raw_s[:, :8, :].reshape(n_qry, -1)
            feat_all = raw_s[:, 8:8 + C, :].reshape(n_qry, -1)
            run["aggregates"][s] = {
                "CLS_all": ridge_probe_one(cls_all, targets[primary], tr_idx, te_idx),
                "FEAT_all": ridge_probe_one(feat_all, targets[primary], tr_idx, te_idx),
            }
        run["aggregates"]["CA3"] = {"CLS_all": run["stage_ridge"]["CA3"][primary]}

        # raw input baselines
        run["raw_baselines"] = raw_input_baselines(cfg, seed, tr_idx, te_idx)
        run["elapsed_seconds"] = time.time() - t0
        runs.append(run)
        print(f"[{fid}{' perm' if permute else ''} seed {seed:02d}] "
              f"predict_r2={pred_r2:.4f}, "
              + ", ".join(f"{k}={run['stage_ridge']['L7'][k]['r2']:.3f}"
                          for k in [cfg["primary"], "y"])
              + f" ({run['elapsed_seconds']:.1f}s)", flush=True)

    # summary
    summary = {"stage_ridge": {}, "token_linear": {}, "aggregates": {},
               "raw_baselines": {}, "predict_r2": summarize([r["predict_r2"] for r in runs]),
               "predict_mse": summarize([r["predict_mse"] for r in runs])}
    for s in STAGES:
        summary["stage_ridge"][s] = {}
        for tgt in all_targets:
            summary["stage_ridge"][s][tgt] = summarize(
                [r["stage_ridge"][s][tgt]["r2"] for r in runs]
            )
    for s in STAGES:
        if s not in runs[0]["token_linear"]:
            continue
        summary["token_linear"][s] = {}
        for tname in runs[0]["token_linear"][s]:
            summary["token_linear"][s][tname] = {}
            for tgt in token_targets:
                summary["token_linear"][s][tname][tgt] = summarize(
                    [r["token_linear"][s][tname][tgt]["r2"] for r in runs]
                )
    for s in CA_TOKEN_STAGES + ["CA3"]:
        summary["aggregates"][s] = {}
        for aname in runs[0]["aggregates"][s]:
            summary["aggregates"][s][aname] = summarize(
                [r["aggregates"][s][aname]["r2"] for r in runs]
            )
    for tgt in cfg["targets"]:
        summary["raw_baselines"][tgt] = {}
        for fname in ["raw_linear", "raw_quad_full"]:
            summary["raw_baselines"][tgt][fname] = summarize(
                [r["raw_baselines"][tgt][fname]["r2"] for r in runs]
            )

    suffix = "_permuted" if permute else ""
    results = {
        "config": {
            "formula_id": fid,
            "display_name": cfg["display_name"],
            "formula_latex": cfg["formula_latex"],
            "model": str(MODEL_PATH),
            "model_version": "TabPFN-3.5-fast (20260909 safetensors)",
            "estimator": "TabPFNRegressor(n_estimators=1, random_state=42, device='cuda')",
            "n_seeds": n_seeds, "n_context": n_ctx, "n_query": n_qry,
            "probe_test_frac": test_frac,
            "feature_names": cfg["feature_names"],
            "input_column_permutation": input_perm_used,
            "raw_dim": d,
            "C_with_fingerprint": d + 1,
            "internal_source_order": internal_order,
            "shift_method": shift_method,
            "token_semantics": semantics,
            "targets": all_targets, "token_targets": token_targets,
            "primary": cfg["primary"],
            "raw_baselines_note": "OLS on raw inputs: linear columns and full degree-2 "
                                  "polynomial (squares + pairwise products), same 75/25 split.",
            "elapsed_seconds": time.time() - t_start,
        },
        "summary": summary,
        "runs": runs,
    }
    json_path = HERE / f"results_probe{suffix}.json"
    json_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    make_stage_figure(cfg, results, HERE / f"fig_stage_probe{suffix}.png", permute)
    make_token_figure(cfg, results, HERE / f"fig_token_probe{suffix}.png", permute)
    print(f"\n[{fid}{' perm' if permute else ''}] predict R2="
          f"{summary['predict_r2']['mean']:.5f}±{summary['predict_r2']['std']:.5f}")
    for s in STAGES:
        print(f"  {s:>3s}: " + "  ".join(
            f"{t}={summary['stage_ridge'][s][t]['mean']:.3f}"
            for t in [cfg["primary"], "y"]))
    print(f"saved {json_path}")
    return results


def _internal_order_for(cfg, model, perm):
    """Internal source labels mapped back to canonical feature names."""
    d = len(cfg["feature_names"])
    src, perm_model, order_internal, method = infer_shuffle_order(model, d, True)
    # map model-input source label x{idx} -> canonical feature name via perm
    map_to_canon = {f"x{col}": cfg["feature_names"][perm[col]] for col in range(d)}
    map_to_canon["fp"] = "fp"
    order_canon = [map_to_canon[o] for o in order_internal]
    # Re-encode canonical order into x-index scheme expected by token_semantics:
    # build a synthetic order list where raw tokens are x{canonical idx}.
    inv = {nm: i for i, nm in enumerate(cfg["feature_names"])}
    order_enc = ["fp" if o == "fp" else f"x{inv[o]}" for o in order_canon]
    return order_internal, perm_model, order_enc, method


# ============================== probe figures ==============================
def make_stage_figure(cfg, results, path: Path, permute=False):
    style()
    S = results["summary"]
    groups = cfg.get("stage_plot_groups", [[cfg["primary"], "y", "shuffled"], ["a", "b", "c"]])
    fig, axes = plt.subplots(1, len(groups), figsize=(6.6 * len(groups), 4.5),
                             sharey=True, constrained_layout=True)
    if len(groups) == 1:
        axes = [axes]
    x = np.arange(len(STAGES))
    labels = cfg.get("target_labels", {})
    for ax, group in zip(axes, groups):
        clean_ax(ax)
        ax.axhline(0, color="#9AA4B2", lw=0.9, ls=":")
        ax.axvspan(-0.5, 6.5, color="#F4F7FB", zorder=0)
        ax.axvspan(6.5, 16.5, color="#FFF9EF", zorder=0)
        for i, tgt in enumerate(group):
            if tgt not in S["stage_ridge"]["E0"]:
                continue
            col = PALETTE[i % len(PALETTE)]
            m = np.array([S["stage_ridge"][s][tgt]["mean"] for s in STAGES])
            h = np.array([S["stage_ridge"][s][tgt]["ci95_half"] for s in STAGES])
            ax.plot(x, m, marker="o", ms=4, lw=1.8, color=col,
                    label=labels.get(tgt, tgt))
            ax.fill_between(x, m - h, m + h, color=col, alpha=0.12, lw=0)
        ax.set_xticks(x, STAGES, rotation=60, ha="right")
        ax.set_xlabel("Activation stage (forward order)")
        ax.set_ylim(-0.12, 1.06)
        ax.legend(frameon=False, loc="best")
        ax.text(2.8, 1.015, "Before column agg.", ha="center", va="bottom",
                color=MUTED, fontsize=8)
        ax.text(11.5, 1.015, "ICL (L0–L8 and LN)", ha="center", va="bottom",
                color=MUTED, fontsize=8)
    axes[0].set_ylabel("Ridge linear probe test R² (mean ± 95% CI)")
    tag = " — permuted input columns" if permute else ""
    axes[0].set_title(f"Stage-level linear probes: {cfg['display_name']}{tag}")
    fig.savefig(path, dpi=250, bbox_inches="tight")
    plt.close(fig)


def make_token_figure(cfg, results, path: Path, permute=False):
    style()
    S = results["summary"]
    tok_targets = list(cfg["token_targets"])
    sem = results["config"]["token_semantics"] or {}
    labels_map = cfg.get("target_labels", {})
    fig, axes = plt.subplots(len(tok_targets), 2, figsize=(13.4, 3.7 * len(tok_targets)),
                             constrained_layout=True)
    if len(tok_targets) == 1:
        axes = np.asarray([axes])
    for row, tgt in enumerate(tok_targets):
        # left: E0/FD per-column tokens
        ax = axes[row, 0]
        clean_ax(ax)
        ax.axhline(0, color="#9AA4B2", lw=0.8, ls=":")
        C = len(sem)
        xs = np.arange(C)
        for stage, col, mk in [("E0", MUTED, "o"), ("FD1", AMBER, "s"),
                               ("FD2", TEAL, "^"), ("FD3", BLUE, "D")]:
            if stage not in S["token_linear"]:
                continue
            m = [S["token_linear"][stage][f"col{j}"][tgt]["mean"] for j in range(C)]
            h = [S["token_linear"][stage][f"col{j}"][tgt]["ci95_half"] for j in range(C)]
            ax.errorbar(xs, m, yerr=h, marker=mk, ms=4, lw=1.6, capsize=2.2,
                        color=col, label=stage)
        xlabels = [f"col{j}\n{{{sem[f'col{j}']['label']}}}" for j in range(C)]
        ax.set_xticks(xs, xlabels, fontsize=7.8)
        ax.set_ylim(-0.1, 1.05)
        ax.set_ylabel(f"Ridge test R²: {labels_map.get(tgt, tgt)}")
        ax.set_title(f"E0/FD per-column tokens — {labels_map.get(tgt, tgt)}")
        ax.legend(frameon=False, loc="best", ncol=4)

        # right: CA1/CA2 per-token
        ax = axes[row, 1]
        clean_ax(ax)
        ax.axhline(0, color="#9AA4B2", lw=0.8, ls=":")
        ca_labels = [f"CLS{i}" for i in range(8)] + [f"col{j}" for j in range(C)]
        xs = np.arange(len(ca_labels))
        for stage, col, mk in [("CA1", CORAL, "o"), ("CA2", PURPLE, "s")]:
            if stage not in S["token_linear"]:
                continue
            m = [S["token_linear"][stage][t][tgt]["mean"] for t in ca_labels]
            h = [S["token_linear"][stage][t][tgt]["ci95_half"] for t in ca_labels]
            ax.errorbar(xs, m, yerr=h, marker=mk, ms=4, lw=1.6, capsize=2.2,
                        color=col, label=stage)
        short = ["C0", "C1", "C2", "C3", "C4", "C5", "C6", "C7"]
        xl = short + [f"F{j}\n{{{sem[f'col{j}']['label']}}}" for j in range(C)]
        ax.set_xticks(xs, xl, fontsize=8.0, rotation=22, ha="right")
        ax.axvline(7.5, color="#9AA4B2", lw=0.8, ls="--")
        ax.set_ylim(-0.1, 1.05)
        ax.set_title(f"CA1/CA2 per-token: CLS0–7 and feature tokens — "
                     f"{labels_map.get(tgt, tgt)}")
        ax.legend(frameon=False, loc="best")
    tag = " (permuted input columns)" if permute else ""
    fig.suptitle(f"Token-level linear probes: {cfg['display_name']}{tag}", fontsize=12)
    fig.savefig(path, dpi=250, bbox_inches="tight")
    plt.close(fig)


# ============================== cross-fit suite ==============================
def run_crossfit(cfg):
    t0 = time.time()
    cf = cfg["crossfit"]
    fid = cfg["formula_id"]
    n_fits = int(cf.get("n_fits", 20))
    seeds = list(range(int(cf.get("seed_start", 100)), int(cf.get("seed_start", 100)) + n_fits))
    n_ctx = int(cfg["n_context"])
    n_q = int(cf.get("n_query", cfg["n_query"]))
    test_frac = float(cf.get("test_frac", 0.25))
    key_stages = cf.get("key_stages", KEY_STAGES_DEFAULT)
    cf_targets = cf.get("targets", [cfg["primary"], "y"])
    n_folds = int(cf.get("n_folds", 4))
    group_seed = int(cf.get("group_seed", 4242))

    acts_flat, targets_all, metas, tr_all, te_all, pred_r2s = [], [], [], [], [], []
    for i, seed in enumerate(seeds):
        d = make_fit_dataset(cfg, seed, n_ctx, n_q)
        model = new_model(fingerprint=True)
        model.fit(d["X_ctx"], d["y_ctx"])
        raw, pred = capture_raw_activations(model, d["X_qry"], n_ctx)
        flat = {s: np.ascontiguousarray(raw[s].reshape(n_q, -1).astype(np.float32))
                for s in key_stages}
        acts_flat.append(flat)
        targets_all.append({k: d["targets"][k] for k in cf_targets})
        metas.append(d["meta"])
        r2, _ = r2_mse(d["targets"]["y"], pred)
        pred_r2s.append(r2)
        tr, te = make_split(n_q, seed, test_frac)
        tr_all.append(tr)
        te_all.append(te)
        print(f"[{fid} crossfit fit {i:02d} seed={seed}] r2={r2:.4f}", flush=True)
    t_capture = time.time() - t0

    # within-fit + probe weight vectors
    within = {s: {tgt: [] for tgt in cf_targets} for s in key_stages}
    weights = {s: {tgt: [] for tgt in cf_targets} for s in key_stages}
    for i in range(n_fits):
        tr, te = tr_all[i], te_all[i]
        for s in key_stages:
            X = acts_flat[i][s]
            Xtr_c, Xte_c, scale = standardize_split(X, tr, te)
            U, S, Vt = np.linalg.svd(Xtr_c, full_matrices=False)
            for tgt in cf_targets:
                y = targets_all[i][tgt]
                res = ridge_eval_from_svd(U, S, Vt, Xte_c, y[tr], y[te],
                                          return_w_raw=True, scale=scale)
                w_raw = res.pop("w_raw")
                res["fit"] = i
                res["seed"] = seeds[i]
                within[s][tgt].append(res)
                weights[s][tgt].append(w_raw)
        if (i + 1) % 5 == 0:
            print(f"[{fid} within-fit] {i + 1}/{n_fits} ({time.time() - t0:.1f}s)", flush=True)

    # weight cosine across fits
    weight_cos = {s: {} for s in key_stages}
    for s in key_stages:
        for tgt in cf_targets:
            W = np.stack([w / (np.linalg.norm(w) + 1e-12) for w in weights[s][tgt]], axis=0)
            Gram = W @ W.T
            iu = np.triu_indices(n_fits, k=1)
            off = Gram[iu]
            weight_cos[s][tgt] = {
                "cos_mean": float(np.mean(off)),
                "cos_std": float(np.std(off, ddof=1)),
                "cos_median": float(np.median(off)),
                "cos_min": float(np.min(off)),
                "cos_q10": float(np.percentile(off, 10)),
                "cos_abs_mean": float(np.mean(np.abs(off))),
            }

    # grouped CV
    rng_g = np.random.default_rng(group_seed)
    order = rng_g.permutation(n_fits)
    fold_size = n_fits // n_folds
    folds = [order[k * fold_size:(k + 1) * fold_size] for k in range(n_folds)]
    pooled_within = {s: {tgt: [] for tgt in cf_targets} for s in key_stages}
    cross_fit = {s: {tgt: [] for tgt in cf_targets} for s in key_stages}
    fold_meta = []
    for k in range(n_folds):
        test_fits = [int(v) for v in folds[k]]
        train_fits = [int(v) for v in order if int(v) not in test_fits]
        fold_meta.append({"fold": k, "train_fits": train_fits, "test_fits": test_fits})
        for s in key_stages:
            Xtr_raw = np.concatenate([acts_flat[f][s][tr_all[f]] for f in train_fits], axis=0).astype(np.float64)
            Xte_w_raw = np.concatenate([acts_flat[f][s][te_all[f]] for f in train_fits], axis=0).astype(np.float64)
            Xte_x_raw = np.concatenate([acts_flat[f][s][te_all[f]] for f in test_fits], axis=0).astype(np.float64)
            mu = Xtr_raw.mean(axis=0, keepdims=True)
            scale = float(np.sqrt(np.mean((Xtr_raw - mu) ** 2))) + 1e-12
            Xtr_c = (Xtr_raw - mu) / scale
            Xte_w_c = (Xte_w_raw - mu) / scale
            Xte_x_c = (Xte_x_raw - mu) / scale
            U, S, Vt = np.linalg.svd(Xtr_c, full_matrices=False)
            for tgt in cf_targets:
                ytr = np.concatenate([targets_all[f][tgt][tr_all[f]] for f in train_fits])
                yte_w = np.concatenate([targets_all[f][tgt][te_all[f]] for f in train_fits])
                yte_x = np.concatenate([targets_all[f][tgt][te_all[f]] for f in test_fits])
                rw = _ridge_cf_predict(U, S, Vt, Xte_w_c, ytr, yte_w, train_fits, te_all)
                rx = _ridge_cf_predict(U, S, Vt, Xte_x_c, ytr, yte_x, test_fits, te_all)
                rw["fold"] = k
                rx["fold"] = k
                pooled_within[s][tgt].append(rw)
                cross_fit[s][tgt].append(rx)
        print(f"[{fid} grouped fold {k}] done ({time.time() - t0:.1f}s)", flush=True)

    summary = {k: {s: {} for s in key_stages} for k in [
        "within_fit", "pooled_within", "cross_fit", "gap_cross_minus_pooled",
        "within_fit_corr2", "pooled_within_corr2", "cross_fit_corr2",
        "gap_corr2_cross_minus_pooled", "pooled_within_abs_bias", "cross_fit_abs_bias",
        "weight_cosine",
    ]}
    for s in key_stages:
        for tgt in cf_targets:
            w_vals = [r["r2"] for r in within[s][tgt]]
            pw_vals = [r["r2"] for r in pooled_within[s][tgt]]
            x_vals = [r["r2"] for r in cross_fit[s][tgt]]
            summary["within_fit"][s][tgt] = summarize(w_vals)
            summary["pooled_within"][s][tgt] = summarize(pw_vals)
            summary["cross_fit"][s][tgt] = summarize(x_vals)
            summary["gap_cross_minus_pooled"][s][tgt] = summarize(
                [x - p for x, p in zip(x_vals, pw_vals)])
            summary["within_fit_corr2"][s][tgt] = summarize(
                [r["corr"] ** 2 for r in within[s][tgt]])
            summary["pooled_within_corr2"][s][tgt] = summarize(
                [r["corr2_mean"] for r in pooled_within[s][tgt]])
            summary["cross_fit_corr2"][s][tgt] = summarize(
                [r["corr2_mean"] for r in cross_fit[s][tgt]])
            summary["gap_corr2_cross_minus_pooled"][s][tgt] = summarize(
                [x - p for x, p in zip(
                    [r["corr2_mean"] for r in cross_fit[s][tgt]],
                    [r["corr2_mean"] for r in pooled_within[s][tgt]])])
            summary["pooled_within_abs_bias"][s][tgt] = summarize(
                [r["abs_bias_mean"] for r in pooled_within[s][tgt]])
            summary["cross_fit_abs_bias"][s][tgt] = summarize(
                [r["abs_bias_mean"] for r in cross_fit[s][tgt]])
            summary["weight_cosine"][s][tgt] = weight_cos[s][tgt]

    results = {
        "config": {
            "formula_id": fid, "display_name": cfg["display_name"],
            "formula_latex": cfg["formula_latex"],
            "model": str(MODEL_PATH),
            "n_fits": n_fits, "fit_seeds": seeds,
            "n_context": n_ctx, "n_query": n_q,
            "probe_test_frac": test_frac,
            "stages": key_stages, "targets": cf_targets,
            "grouped_cv": {"n_folds": n_folds, "group_seed": group_seed,
                           "folds": fold_meta},
            "protocol": "Ridge, per-fit standardization (center + RMS), alpha by closed-form "
                        "LOOCV; within-fit 75/25 split; pooled-within vs cross-fit grouped CV; "
                        "probe weight cosine across fits from raw-space weights.",
            "fit_meta": metas,
            "capture_seconds": t_capture,
            "elapsed_seconds": time.time() - t0,
        },
        "predict_r2": summarize(pred_r2s),
        "summary": summary,
        "within_fit_runs": within,
        "pooled_within_runs": pooled_within,
        "cross_fit_runs": cross_fit,
    }
    jp = HERE / "results_crossfit.json"
    jp.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    make_crossfit_figure(cfg, results, HERE / "fig_crossfit.png")
    print(f"\n=== Cross-fit summary ({fid}) ===")
    for s in key_stages:
        print(f"{s:>4s} " + " | ".join(
            f"{tgt}: within={summary['within_fit'][s][tgt]['mean']:.3f} "
            f"pool={summary['pooled_within'][s][tgt]['mean']:.3f} "
            f"cross={summary['cross_fit'][s][tgt]['mean']:.3f} "
            f"corr2x={summary['cross_fit_corr2'][s][tgt]['mean']:.3f} "
            f"wcos={summary['weight_cosine'][s][tgt]['cos_mean']:.3f}"
            for tgt in cf_targets))
    print(f"saved {jp}")
    return results


def _ridge_cf_predict(U, S, Vt, Xte_c, ytr, yte, fit_list, te_all):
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
    r2, mse = r2_mse(yte, pred)
    corr = float(np.corrcoef(pred, yte)[0, 1]) if pred.std() > 0 and yte.std() > 0 else float("nan")
    per_fit = []
    pos = 0
    for f in fit_list:
        n = len(te_all[f])
        pp = pred[pos:pos + n]
        yy = yte[pos:pos + n]
        pos += n
        c = float(np.corrcoef(pp, yy)[0, 1]) if pp.std() > 0 and yy.std() > 0 else float("nan")
        per_fit.append({"fit": int(f), "corr": c,
                        "corr2": float(c ** 2) if np.isfinite(c) else float("nan"),
                        "bias": float(np.mean(pp - yy)),
                        "mse": float(np.mean((pp - yy) ** 2))})
    return {"r2": r2, "mse": mse, "alpha": best_alpha, "loo_mse": float(best_loo),
            "corr": corr,
            "corr2_mean": float(np.nanmean([d["corr2"] for d in per_fit])),
            "corr_mean": float(np.nanmean([d["corr"] for d in per_fit])),
            "abs_bias_mean": float(np.mean([abs(d["bias"]) for d in per_fit])),
            "per_fit": per_fit}


def make_crossfit_figure(cfg, results, path: Path):
    style()
    S = results["summary"]
    stages = results["config"]["stages"]
    tgts = results["config"]["targets"]
    labels = cfg.get("target_labels", {})
    x = np.arange(len(stages))
    fig, axes = plt.subplots(2, 2, figsize=(13.4, 8.6), constrained_layout=True)
    ax1, ax2, ax3, ax4 = axes.ravel()
    for ax in (ax1, ax2, ax3, ax4):
        clean_ax(ax)
        ax.axhline(0, color="#9AA4B2", lw=0.9, ls=":")
        ax.set_xticks(x, stages, rotation=35, ha="right")

    for i, tgt in enumerate(tgts):
        col = PALETTE[i % len(PALETTE)]
        # (a) cross-fit raw R2 (symlog)
        m = np.array([S["cross_fit"][s][tgt]["mean"] for s in stages])
        h = np.array([S["cross_fit"][s][tgt]["ci95_half"] for s in stages])
        ax1.errorbar(x, m, yerr=h, marker="s", ms=4.5, lw=1.7, capsize=2.2, color=col,
                     label=labels.get(tgt, tgt))
        # (b) cross-fit per-fit corr2
        m2 = np.array([S["cross_fit_corr2"][s][tgt]["mean"] for s in stages])
        h2 = np.array([S["cross_fit_corr2"][s][tgt]["ci95_half"] for s in stages])
        ax2.errorbar(x, m2, yerr=h2, marker="o", ms=4.5, lw=1.7, capsize=2.2, color=col,
                     label=labels.get(tgt, tgt))
        # (c) weight cosine across fits
        m3 = np.array([S["weight_cosine"][s][tgt]["cos_mean"] for s in stages])
        sd3 = np.array([S["weight_cosine"][s][tgt]["cos_std"] for s in stages]) / np.sqrt(max(1, results["config"]["n_fits"]))
        ax3.errorbar(x, m3, yerr=sd3, marker="^", ms=4.5, lw=1.7, capsize=2.2, color=col,
                     label=labels.get(tgt, tgt))
        # (d) within-fit R2
        m4 = np.array([S["within_fit"][s][tgt]["mean"] for s in stages])
        h4 = np.array([S["within_fit"][s][tgt]["ci95_half"] for s in stages])
        ax4.errorbar(x, m4, yerr=h4, marker="o", ms=4.5, lw=1.7, capsize=2.2, color=col,
                     label=labels.get(tgt, tgt))

    ax1.set_yscale("symlog", linthresh=1.0)
    ax1.set_ylabel("cross-fit test R² (symlog axis)")
    ax1.set_title("(a) Raw cross-fit R² (global probe, no per-fit recalibration)")
    ax1.legend(frameon=False, loc="best")
    ax2.set_ylim(-0.05, 1.05)
    ax2.set_ylabel("per-fit corr² (mean ± 95% CI)")
    ax2.set_title("(b) Cross-fit per-fit corr² (offset/scale invariant)")
    ax2.legend(frameon=False, loc="best")
    ax3.set_ylim(-0.05, 1.05)
    ax3.set_ylabel("pairwise probe-weight cosine (mean ± SE)")
    ax3.set_title("(c) Alignment of fitted readout directions across 20 fits")
    ax3.legend(frameon=False, loc="best")
    ax4.set_ylim(-0.05, 1.05)
    ax4.set_ylabel("within-fit test R² (mean ± 95% CI)")
    ax4.set_title("(d) Within-fit Ridge probes (reference)")
    ax4.legend(frameon=False, loc="best")
    fig.suptitle(f"Cross-fit probes: {cfg['display_name']}", fontsize=12)
    fig.savefig(path, dpi=250, bbox_inches="tight")
    plt.close(fig)


# ============================== task-vector suite ==============================
def recovery_stats(steered_y, target_y, baseline_y, gap_threshold=1e-6):
    gaps = target_y - baseline_y
    shifts = steered_y - baseline_y
    with np.errstate(divide="ignore", invalid="ignore"):
        per = np.where(np.abs(gaps) > gap_threshold, shifts / gaps, np.nan)
    per = per[np.isfinite(per)]
    if len(per) == 0:
        return float("nan"), float("nan"), 0
    return float(per.mean()), float(per.std(ddof=1)) if len(per) > 1 else 0.0, int(len(per))


def mse_imp(steered_y, target_y, baseline_y):
    base_mse = float(np.mean((baseline_y - target_y) ** 2))
    ste_mse = float(np.mean((steered_y - target_y) ** 2))
    return 100.0 * (base_mse - ste_mse) / base_mse, ste_mse, base_mse


def residual_corr(steered_y, target_y, mean_y):
    """Pearson correlation of residualized prediction and residualized target."""
    rp = np.asarray(steered_y, dtype=np.float64) - mean_y
    rt = np.asarray(target_y, dtype=np.float64) - mean_y
    if np.std(rp) < 1e-12 or np.std(rt) < 1e-12:
        return float("nan")
    return float(np.corrcoef(rp, rt)[0, 1])


def conditional_mean_output(cfg, X_vis, variant=None):
    """Analytic E[y | visible features (a,c), b=0].

    For centered/mirror variants the conditional mean is c. Original hidden_abs
    has c - sqrt(2/pi) a; original hidden_quad has c + a^2.
    """
    fid = cfg["formula_id"]
    X64 = np.asarray(X_vis, dtype=np.float64)
    a, c = X64[:, 0], X64[:, 2]
    if variant in ("centered", "mirror"):
        return c.astype(np.float64)
    if fid == "hidden_abs":
        return (c - Q_ABS * a).astype(np.float64)
    if fid == "hidden_quad":
        return (c + a * a).astype(np.float64)
    raise ValueError(f"conditional mean is only defined for hidden tasks, got {fid}")


def visible_orthogonalize_delta(dm, visible):
    """Remove from the mean-difference vector its projection onto directions in
    activation space that are linearly predictable from visible (a,c).

    Multi-output ridge fits d_i = h(X_i) - h(X_0,i) from standardized [a,c]:
        B = (Z^T Z + lambda I)^-1 Z^T D_centered
    Rows of B span the visible-feature regression directions in activation space.
    We project delta = mean(D) off that low-dimensional subspace. (A row-level
    residual average would vanish identically when the ridge includes an
    intercept, so orthogonalization is applied to delta against B's row space.)
    """
    D = np.asarray(dm, dtype=np.float64)
    delta = D.mean(axis=0)
    Z = np.asarray(visible, dtype=np.float64)
    Z = (Z - Z.mean(axis=0)) / (Z.std(axis=0) + 1e-12)
    Dc = D - delta
    G = Z.T @ Z
    rhs = Z.T @ Dc
    sst = float(np.sum(Dc * Dc)) + 1e-30
    best = None
    for lam in np.logspace(-4, 4, 17):
        Ainv = np.linalg.inv(G + lam * np.eye(G.shape[0]))
        B = Ainv @ rhs
        R = Dc - Z @ B
        h = np.einsum("ij,jk,ik->i", Z, Ainv, Z)
        loo_sse = float(np.sum((R / np.maximum(1.0 - h, 1e-9)[:, None]) ** 2))
        if best is None or loo_sse < best[0]:
            best = (loo_sse, float(lam), B)
    loo_sse, lam, B = best
    sv = np.linalg.svd(B, compute_uv=False)
    if len(sv) and sv[0] > 1e-12:
        _, s, vt = np.linalg.svd(B, full_matrices=False)
        rank = int(np.sum(s > sv[0] * 1e-6))
    else:
        vt = np.zeros((0, B.shape[1]))
        rank = 0
    V = vt[:rank].T
    proj = V @ (V.T @ delta) if rank > 0 else np.zeros_like(delta)
    dperp = delta - proj
    dn = float(np.linalg.norm(delta)) + 1e-12
    dpn = float(np.linalg.norm(dperp))
    return dperp, {
        "visible_ridge_lambda": lam,
        "visible_loo_r2": float(1.0 - loo_sse / sst),
        "visible_basis_rank": rank,
        "visible_removed_energy_fraction": float(np.sum(proj * proj) / (dn * dn)),
        "delta_perp_norm": dpn,
        "cos_delta_perp_delta": float(np.dot(dperp, delta) / (dpn * dn + 1e-12)),
    }


def condmean_gap_pct(target_y, mean_y, baseline_y):
    """MSE(y(X0), target) excess over MSE(E[y|visible], target), in percent."""
    cm = float(np.mean((mean_y - target_y) ** 2))
    bm = float(np.mean((baseline_y - target_y) ** 2))
    return 100.0 * (bm - cm) / (cm + 1e-30)


def _site_module(arch, site):
    if site == "L0":
        return None
    if site.startswith("L") and site[1:].isdigit():
        return arch.icl_blocks[int(site[1:]) - 1]
    if site == "LN":
        return arch.output_norm
    raise KeyError(site)


def tv_capture(model, X, n_ctx, sites):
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

        def mk(name):
            def hook(_mod, _inp, out):
                t = out[0] if isinstance(out, tuple) else out
                raw[name].append(t.detach().clone())
            return hook
        handles.append(mod.register_forward_hook(mk(s)))
    try:
        with torch.no_grad():
            pred = model.predict(X)
    finally:
        for h in handles:
            h.remove()
    out = {}
    for s in sites:
        if len(raw[s]) != 1:
            raise RuntimeError(f"site {s}: {len(raw[s])} forward calls")
        t = raw[s][0]
        if t.shape[0] != 1 or t.shape[1] != n_ctx + len(X):
            raise RuntimeError(f"site {s}: unexpected shape {tuple(t.shape)}")
        out[s] = np.ascontiguousarray(t[0, n_ctx:].detach().float().cpu().numpy()).reshape(len(X), -1)
    return out, np.asarray(pred, dtype=np.float64)


def tv_predict(model, X, n_ctx, site, delta, alpha):
    if delta is None or alpha == 0.0:
        with torch.no_grad():
            return np.asarray(model.predict(X), dtype=np.float64)
    arch = model.model_
    delta_t = torch.as_tensor(np.asarray(delta, dtype=np.float32), device=DEVICE).reshape(1, 1, -1)
    if site == "L0":
        def pre_hook(_mod, args, kwargs):
            t = args[0] if len(args) > 0 else next(iter(kwargs.values()))
            t = t.clone()
            t[0, n_ctx:] = t[0, n_ctx:] + alpha * delta_t.to(t.device, t.dtype)
            args = list(args)
            if len(args) > 0:
                args[0] = t
            else:
                kwargs[next(iter(kwargs))] = t
            return tuple(args), kwargs
        handle = arch.icl_blocks[0].register_forward_pre_hook(pre_hook, with_kwargs=True)
    else:
        mod = _site_module(arch, site)

        def post_hook(_mod, _inp, out):
            def add(t):
                t = t.clone()
                t[0, n_ctx:] = t[0, n_ctx:] + alpha * delta_t.to(t.device, t.dtype)
                return t
            if isinstance(out, tuple):
                out = list(out)
                out[0] = add(out[0])
                return tuple(out)
            return add(out)
        handle = mod.register_forward_hook(post_hook)
    try:
        with torch.no_grad():
            pred = model.predict(X)
    finally:
        handle.remove()
    return np.asarray(pred, dtype=np.float64)


def make_tv_dataset(cfg, seed, n, ctx_params=None, variant=None):
    rng = np.random.default_rng(seed)
    d = len(cfg["feature_names"])
    Z = rng.standard_normal((n, d)).astype(np.float32)
    if cfg["formula_id"] == "context_coeff" and ctx_params is None:
        ctx_params = context_coeff_params(seed)
    targets_all, y_full, _ = formula_outputs(cfg, Z, ctx_params=ctx_params, variant=variant)
    X = np.ascontiguousarray(Z)
    X_add = X.copy()
    X_add[:, 1] = 0.0  # b = 0 for every formula in this suite
    targets_add, _, _ = formula_outputs(cfg, X_add, ctx_params=ctx_params, variant=variant)
    return {
        "X": X, "y": y_full, "X_add": X_add,
        "target_y": targets_all["y"].astype(np.float64),
        "baseline_y": targets_add["y"].astype(np.float64),
        "ctx_params": ctx_params,
    }


def _tv_row(pred, y_target, y_base, y_mean, alpha):
    rec, rec_sd, n_valid = recovery_stats(pred, y_target, y_base, 1e-6)
    rec_r, rec_r_sd, n_r = recovery_stats(pred, y_target, y_base, 0.2)
    imp, mse_s, base_mse = mse_imp(pred, y_target, y_base)
    cm_mse = float(np.mean((y_mean - y_target) ** 2))
    net = 100.0 * (cm_mse - mse_s) / cm_mse
    return {
        "alpha": float(alpha), "recovery": rec, "recovery_sd": rec_sd,
        "recovery_n_valid": n_valid,
        "recovery_gap_gt_0.2": rec_r, "recovery_gap_gt_0.2_n": n_r,
        "mse_improvement_pct": float(imp),
        "mse_steered": float(mse_s), "mse_baseline": float(base_mse),
        "mse_conditional_mean": cm_mse,
        "mse_net_improvement_pct": float(net),
        "residual_corr": residual_corr(pred, y_target, y_mean),
    }


def tv_eval_curve(model, X_add, y_target, y_base, y_mean, n_ctx, site, delta, alphas):
    curve = []
    for alpha in alphas:
        pred = tv_predict(model, X_add, n_ctx, site, delta, float(alpha))
        curve.append(_tv_row(pred, y_target, y_base, y_mean, alpha))
    return curve


def _eval_tv_vector(model, X_val_add, X_test_add, yt_val, yb_val, ym_val,
                    yt_test, yb_test, ym_test, nctx, site, vec, alphas, primary):
    vc = tv_eval_curve(model, X_val_add, yt_val, yb_val, ym_val, nctx,
                       site, vec, alphas)
    old_alpha, old_idx = _tv_select(vc)
    net_alpha, net_idx = _tv_select_net(vc)
    if primary:
        tc = tv_eval_curve(model, X_test_add, yt_test, yb_test, ym_test, nctx,
                           site, vec, alphas)
        old_test = tc[old_idx]
        net_test = tc[net_idx]
    else:
        old_test = _tv_row(
            tv_predict(model, X_test_add, nctx, site, vec, old_alpha),
            yt_test, yb_test, ym_test, old_alpha)
        if abs(net_alpha - old_alpha) < 1e-15:
            net_test = old_test
        else:
            net_test = _tv_row(
                tv_predict(model, X_test_add, nctx, site, vec, net_alpha),
                yt_test, yb_test, ym_test, net_alpha)
        tc = [old_test]
    return {
        "val_curve": vc,
        "val_best_alpha": float(old_alpha),
        "val_best_recovery": vc[old_idx]["recovery"],
        "val_best_mse_improvement_pct": vc[old_idx]["mse_improvement_pct"],
        "val_best_net_alpha": float(net_alpha),
        "val_best_mse_net_improvement_pct": vc[net_idx]["mse_net_improvement_pct"],
        "val_best_residual_corr": vc[net_idx]["residual_corr"],
        "test_curve": tc,
        "test_at_val_best": old_test,
        "test_at_net_best": net_test,
        "test_best_recovery_over_alphas": max(r["recovery"] for r in tc),
        "test_best_mse_improvement_pct_over_alphas": max(
            r["mse_improvement_pct"] for r in tc),
        "test_best_mse_net_improvement_pct_over_alphas": max(
            r["mse_net_improvement_pct"] for r in tc),
    }


def _variant_info(cfg, variant):
    fid = cfg["formula_id"]
    if variant is None:
        return cfg["display_name"], cfg["formula_latex"]
    if variant == "centered":
        if fid == "hidden_abs":
            return ("Centered mirror: y = a(b - |b| + 0.798) + c",
                    r"y = a(b-|b|+q)+c,\quad q=\sqrt{2/\pi}")
        if fid == "hidden_quad":
            return ("Centered mirror: y = (ab)(ab+1) - a^2 + c",
                    r"y = (ab)(ab+1)-a^2+c")
    if variant == "mirror":
        if fid == "hidden_abs":
            return ("Zero-offset zero-mean mirror: y = a(b - |b| + 0.798 b^2) + c",
                    r"y = a(b-|b|+q b^2)+c,\quad q=\sqrt{2/\pi}")
        if fid == "hidden_quad":
            return ("Zero-offset zero-mean mirror: y = ab(b^2 - 1) + c",
                    r"y = ab(b^2-1)+c")
    raise ValueError(f"unknown variant {variant} for {fid}")


def run_taskvector(cfg, variant=None):
    t0 = time.time()
    tv = cfg["taskvector"]
    fid = cfg["formula_id"]
    if variant is not None and fid not in ("hidden_abs", "hidden_quad"):
        raise ValueError("mirror variants are only defined for hidden_abs / hidden_quad")
    n_reps = int(tv.get("n_reps", 3))
    model_seeds = tv.get("model_seeds", [42, 43, 44])
    steer_seeds = tv.get("steer_seeds", [43, 44, 45])
    n_model_data = int(tv.get("n_model_data", 2000))
    n_ctx = int(tv.get("n_ctx", 1600))
    n_steer = int(tv.get("n_steer", 1024))
    n_train, n_val, n_test = tv.get("split", [512, 256, 256])
    alphas = np.array(tv.get("alphas", [0, 0.1, 0.2, 0.5, 1, 1.5, 2, 3, 5, 10]), dtype=float)
    sites = tv.get("sites", ["L0", "L2", "L5", "LN"])
    primary_site = sites[0]

    reps = []
    for rep in range(n_reps):
        rep_t0 = time.time()
        ms, ss = model_seeds[rep], steer_seeds[rep]
        ctx_params = context_coeff_params(ms) if fid == "context_coeff" else None
        model_data = make_tv_dataset(cfg, ms, n_model_data, ctx_params=ctx_params,
                                     variant=variant)
        X_tr, _, y_tr, _ = train_test_split(
            model_data["X"], model_data["y"], test_size=0.2, random_state=42)
        model = TabPFNRegressor(
            model_path=str(MODEL_PATH), device="cuda", random_state=SEED_MODEL,
            n_estimators=1, inference_config={"FINGERPRINT_FEATURE": True},
        )
        model.fit(X_tr, y_tr)
        nctx = int(X_tr.shape[0])

        steer_data = make_tv_dataset(cfg, ss, n_steer, ctx_params=ctx_params,
                                     variant=variant)
        X = steer_data["X"]
        X_add = steer_data["X_add"]
        ty = steer_data["target_y"]
        by = steer_data["baseline_y"]
        ym = conditional_mean_output(cfg, X_add, variant=variant)
        idx = np.arange(n_steer)
        idx_tmp, idx_test = train_test_split(idx, test_size=n_test, random_state=42)
        idx_train, idx_val = train_test_split(idx_tmp, test_size=n_val, random_state=42)
        X_train, X_val, X_test = X[idx_train], X[idx_val], X[idx_test]
        X_train_add, X_val_add, X_test_add = X_add[idx_train], X_add[idx_val], X_add[idx_test]
        yt_train, yt_val, yt_test = ty[idx_train], ty[idx_val], ty[idx_test]
        yb_train, yb_val, yb_test = by[idx_train], by[idx_val], by[idx_test]
        ym_train, ym_val, ym_test = ym[idx_train], ym[idx_val], ym[idx_test]

        pred_full = tv_predict(model, X_test, nctx, primary_site, None, 0.0)
        pred_add = tv_predict(model, X_test_add, nctx, primary_site, None, 0.0)
        full_r2 = float(1 - np.mean((pred_full - yt_test) ** 2) / np.var(yt_test))
        add_mse = float(np.mean((pred_add - yt_test) ** 2))
        add_ctrl_mse = float(np.mean((pred_add - yb_test) ** 2))

        tr_mult, _ = tv_capture(model, X_train, nctx, sites)
        tr_add_act, _ = tv_capture(model, X_train_add, nctx, sites)
        va_mult, _ = tv_capture(model, X_val, nctx, sites)
        va_add_act, _ = tv_capture(model, X_val_add, nctx, sites)

        res = {
            "rep": rep, "model_data_seed": ms, "steer_data_seed": ss,
            "n_ctx": nctx, "ctx_params": ctx_params,
            "sanity": {"full_test_r2": full_r2,
                       "add_batch_mse_to_full_target": add_mse,
                       "add_batch_pred_mse_to_control_target": add_ctrl_mse,
                       "target_mse_gap": float(np.mean((yb_test - yt_test) ** 2)),
                       "conditional_mean_mse_to_target": float(
                           np.mean((ym_test - yt_test) ** 2)),
                       "baseline_condmean_gap_pct": condmean_gap_pct(
                           yt_test, ym_test, yb_test)},
            "geometry": {}, "steering": {},
        }
        for site in sites:
            dm = tr_mult[site] - tr_add_act[site]
            delta_train = dm.mean(axis=0)
            delta_val = (va_mult[site] - va_add_act[site]).mean(axis=0)
            delta_perp, orth_info = visible_orthogonalize_delta(
                dm, X_train_add[:, [0, 2]])
            diff_norms = np.linalg.norm(dm, axis=1)
            dn = float(np.linalg.norm(delta_train))
            cos_tv = float(np.dot(delta_train, delta_val) /
                           (dn * np.linalg.norm(delta_val) + 1e-12))
            res["geometry"][site] = {
                "delta_norm": dn,
                "delta_val_norm": float(np.linalg.norm(delta_val)),
                "train_val_cosine": cos_tv,
                "per_sample_diff_norm_mean": float(diff_norms.mean()),
                "per_sample_diff_norm_median": float(np.median(diff_norms)),
                "per_sample_diff_norm_q10": float(np.percentile(diff_norms, 10)),
                "per_sample_diff_norm_q90": float(np.percentile(diff_norms, 90)),
                "norm_collapse_ratio_median_over_mean": float(
                    np.median(diff_norms) / (dn + 1e-12)),
                "mean_abs_activation_mult": float(np.mean(np.abs(tr_mult[site]))),
                "mean_abs_activation_add": float(np.mean(np.abs(tr_add_act[site]))),
                **orth_info,
            }
            md_rec = _eval_tv_vector(
                model, X_val_add, X_test_add, yt_val, yb_val, ym_val,
                yt_test, yb_test, ym_test, nctx, site, delta_train, alphas,
                site == primary_site)
            orth_rec = _eval_tv_vector(
                model, X_val_add, X_test_add, yt_val, yb_val, ym_val,
                yt_test, yb_test, ym_test, nctx, site, delta_perp, alphas,
                site == primary_site)
            res["steering"][site] = {"mean_diff": md_rec,
                                     "orthogonalized": orth_rec}
            if site in (primary_site, sites[-1]):
                rng_r = np.random.default_rng(11000 + rep * 17 + (0 if site == primary_site else 1))
                rand_vec = rng_r.standard_normal(delta_train.shape)
                rand_vec *= dn / (np.linalg.norm(rand_vec) + 1e-12)
                rng_s = np.random.default_rng(12000 + rep * 17 + (0 if site == primary_site else 1))
                shuf_vec = rng_s.permutation(delta_train)
                for cname, cvec in [("random", rand_vec), ("shuffled", shuf_vec),
                                    ("negative", -delta_train)]:
                    rec = _eval_tv_vector(
                        model, X_val_add, X_test_add, yt_val, yb_val, ym_val,
                        yt_test, yb_test, ym_test, nctx, site, cvec, alphas, False)
                    old_t = rec["test_at_val_best"]
                    net_t = rec["test_at_net_best"]
                    res["steering"][site][cname] = {
                        "val_best_alpha": rec["val_best_alpha"],
                        "test_recovery": old_t["recovery"],
                        "test_recovery_sd": old_t["recovery_sd"],
                        "test_recovery_gap_gt_0.2": old_t["recovery_gap_gt_0.2"],
                        "test_mse_improvement_pct": old_t["mse_improvement_pct"],
                        "test_mse_steered": old_t["mse_steered"],
                        "val_best_net_alpha": rec["val_best_net_alpha"],
                        "test_mse_net_improvement_pct": net_t["mse_net_improvement_pct"],
                        "test_residual_corr": net_t["residual_corr"],
                    }
        res["elapsed_seconds"] = time.time() - rep_t0
        reps.append(res)
        md = res["steering"][primary_site]["mean_diff"]
        orth = res["steering"][primary_site]["orthogonalized"]
        print(f"[{fid}{'' if variant is None else ':' + variant} taskvector rep {rep}] "
              f"alpha={md['val_best_alpha']} "
              f"test_MSE_impr={md['test_at_val_best']['mse_improvement_pct']:.3f}% "
              f"net_alpha={md['val_best_net_alpha']} "
              f"test_MSE_net={md['test_at_net_best']['mse_net_improvement_pct']:.3f}% "
              f"orth_net={orth['test_at_net_best']['mse_net_improvement_pct']:.3f}% "
              f"res_corr={md['test_at_net_best']['residual_corr']:.4f} "
              f"({res['elapsed_seconds']:.1f}s)", flush=True)

    def sl(vals):
        if not vals:
            return {"n": 0, "mean": float("nan"), "std": float("nan"),
                    "ci95_half": float("nan"), "min": float("nan"), "max": float("nan")}
        return summarize(vals)

    S = {"geometry": {}, "steering": {}, "sanity": {}}

    def sum_vec(md):
        return {
            "val_best_alpha": [r["val_best_alpha"] for r in md],
            "val_best_recovery": sl([x["val_best_recovery"] for x in md]),
            "val_best_mse_improvement_pct": sl([x["val_best_mse_improvement_pct"] for x in md]),
            "val_best_net_alpha": [r["val_best_net_alpha"] for r in md],
            "val_best_mse_net_improvement_pct": sl(
                [x["val_best_mse_net_improvement_pct"] for x in md]),
            "val_best_residual_corr": sl([x["val_best_residual_corr"] for x in md]),
            "test_recovery": sl([x["test_at_val_best"]["recovery"] for x in md]),
            "test_recovery_gap_gt_0.2": sl(
                [x["test_at_val_best"]["recovery_gap_gt_0.2"] for x in md]),
            "test_mse_improvement_pct": sl(
                [x["test_at_val_best"]["mse_improvement_pct"] for x in md]),
            "test_mse_net_improvement_pct": sl(
                [x["test_at_net_best"]["mse_net_improvement_pct"] for x in md]),
            "test_mse_net_steered": sl(
                [x["test_at_net_best"]["mse_steered"] for x in md]),
            "test_residual_corr": sl(
                [x["test_at_net_best"]["residual_corr"] for x in md]),
            "test_recovery_at_net_best": sl(
                [x["test_at_net_best"]["recovery"] for x in md]),
            "test_best_recovery_over_alphas": sl(
                [x["test_best_recovery_over_alphas"] for x in md]),
            "test_best_mse_improvement_pct_over_alphas": sl(
                [x["test_best_mse_improvement_pct_over_alphas"] for x in md]),
            "test_best_mse_net_improvement_pct_over_alphas": sl(
                [x["test_best_mse_net_improvement_pct_over_alphas"] for x in md]),
        }

    for site in sites:
        S["geometry"][site] = {
            k: sl([r["geometry"][site][k] for r in reps])
            for k in ["delta_norm", "train_val_cosine", "per_sample_diff_norm_mean",
                      "per_sample_diff_norm_median",
                      "norm_collapse_ratio_median_over_mean",
                      "visible_ridge_lambda", "visible_loo_r2",
                      "visible_basis_rank", "visible_removed_energy_fraction",
                      "delta_perp_norm", "cos_delta_perp_delta"]
        }
        S["steering"][site] = {
            "mean_diff": sum_vec([r["steering"][site]["mean_diff"] for r in reps]),
            "orthogonalized": sum_vec(
                [r["steering"][site]["orthogonalized"] for r in reps]),
        }
        if "random" in reps[0]["steering"][site]:
            for cname in ["random", "shuffled", "negative"]:
                cc = [r["steering"][site][cname] for r in reps]
                S["steering"][site][cname] = {
                    "val_best_alpha": [c["val_best_alpha"] for c in cc],
                    "test_recovery": sl([c["test_recovery"] for c in cc]),
                    "test_mse_improvement_pct": sl(
                        [c["test_mse_improvement_pct"] for c in cc]),
                    "val_best_net_alpha": [c["val_best_net_alpha"] for c in cc],
                    "test_mse_net_improvement_pct": sl(
                        [c["test_mse_net_improvement_pct"] for c in cc]),
                    "test_residual_corr": sl(
                        [c["test_residual_corr"] for c in cc]),
                }
    for k in ["full_test_r2", "add_batch_mse_to_full_target",
              "add_batch_pred_mse_to_control_target", "target_mse_gap",
              "conditional_mean_mse_to_target", "baseline_condmean_gap_pct"]:
        S["sanity"][k] = sl([r["sanity"][k] for r in reps])

    disp_name, formula_latex = _variant_info(cfg, variant)
    results = {
        "config": {
            "formula_id": fid, "variant": variant or "original",
            "display_name": disp_name, "formula_latex": formula_latex,
            "model": str(MODEL_PATH),
            "contrast": "X_mult vs X_add (b=0); target_y = y(X_mult); "
                        "baseline_y = y(X_add); conditional_mean_y = E[y|a,c]",
            "conditional_mean": (
                "hidden_abs: c - sqrt(2/pi)*a" if (fid == "hidden_abs" and variant is None)
                else "hidden_quad: c + a^2" if (fid == "hidden_quad" and variant is None)
                else "centered/mirror variants: c"),
            "n_model_data": n_model_data, "n_ctx": n_ctx, "n_steer": n_steer,
            "split": [n_train, n_val, n_test],
            "alphas": alphas.tolist(), "sites": sites, "n_reps": n_reps,
            "model_data_seeds": model_seeds[:n_reps],
            "steer_data_seeds": steer_seeds[:n_reps],
            "hook_note": "L0 = input residual stream to icl_blocks[0]; "
                         "L2/L5 = outputs of icl_blocks[1]/[4]; LN = output_norm output. "
                         "Only query rows are steered; context rows unchanged.",
            "selection": "Two selections on val: (a) max old MSE improvement over "
                         "baseline_y=y(X0); (b) max MSE_net improvement over "
                         "conditional_mean_y=E[y|a,c]. Test reported at both; full "
                         "test curve at primary site.",
            "orthogonalization": "delta_perp removes from delta its projection onto "
                                 "activation directions predicted by ridge regression "
                                 "from visible (a,c) on train differences h(X)-h(X0); "
                                 "lambda chosen by leave-one-out CV.",
            "elapsed_seconds": time.time() - t0,
        },
        "summary": S, "reps": reps,
    }
    suffix = "" if variant is None else f"_{variant}"
    jp = HERE / f"results_taskvector{suffix}.json"
    jp.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    make_tv_figure(cfg, results, HERE / f"fig_taskvector{suffix}.png")
    make_tv_net_figure(cfg, results, HERE / f"fig_taskvector_net{suffix}.png")
    print(f"\n=== Task-vector summary ({fid}{suffix}) ===")
    for site in sites:
        g = S["geometry"][site]
        m = S["steering"][site]["mean_diff"]
        o = S["steering"][site]["orthogonalized"]
        print(f"{site:>2s}: cos={g['train_val_cosine']['mean']:.3f} "
              f"||d||={g['delta_norm']['mean']:.2f} "
              f"removed={g['visible_removed_energy_fraction']['mean']:.4f} "
              f"test_old={m['test_mse_improvement_pct']['mean']:.3f}% "
              f"test_net={m['test_mse_net_improvement_pct']['mean']:.3f}% "
              f"orth_net={o['test_mse_net_improvement_pct']['mean']:.3f}% "
              f"corr={m['test_residual_corr']['mean']:.4f}")
    print(f"saved {jp}")
    return results


def _tv_select(curve):
    idx = int(np.argmax([r["mse_improvement_pct"] for r in curve]))
    return curve[idx]["alpha"], idx


def _tv_select_net(curve):
    idx = int(np.argmax([r["mse_net_improvement_pct"] for r in curve]))
    return curve[idx]["alpha"], idx


def make_tv_figure(cfg, results, path: Path):
    style()
    alphas = np.array(results["config"]["alphas"])
    sites = results["config"]["sites"]
    S = results["summary"]
    reps = results["reps"]
    rep0 = reps[0]
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.6), constrained_layout=True)
    ax1, ax2, ax3, ax4 = axes.ravel()

    clean_ax(ax1)
    ax1.axhline(0, color="#9AA4B2", lw=0.8, ls=":")
    curve = rep0["steering"][sites[0]]["mean_diff"]["test_curve"]
    ys = [r["recovery"] for r in curve]
    es = [r["recovery_sd"] / np.sqrt(max(1, results["config"]["split"][2])) for r in curve]
    ax1.errorbar(alphas, ys, yerr=es, marker="o", ms=4, lw=1.6, capsize=2.5,
                 color=CORAL, label="mean-diff δ (test)")
    for curl, lab, col, mk in [("random", "random control", MUTED, "s"),
                               ("shuffled", "shuffled δ control", AMBER, "^"),
                               ("negative", "−δ control", TEAL, "v")]:
        c = rep0["steering"][sites[0]].get(curl)
        if c:
            ax1.scatter([c["val_best_alpha"]], [c["test_recovery"]],
                        marker=mk, color=col, s=30, label=lab, zorder=4)
    ax1.set_xscale("symlog", linthresh=0.2)
    ax1.set_yscale("symlog", linthresh=1.0)
    ax1.set_xlabel("Steering strength α (symlog)")
    ax1.set_ylabel("Test recovery (symlog scale, fraction of gap)")
    ax1.set_title(f"(a) Task-vector steering at {sites[0]}: recovery vs α")
    ax1.legend(frameon=False, loc="best")

    clean_ax(ax2)
    ax2.axhline(0, color="#9AA4B2", lw=0.8, ls=":")
    ax2.plot(alphas, [r["mse_improvement_pct"] for r in curve],
             marker="o", ms=4, lw=1.7, color=BLUE, label="mean-diff δ (test)")
    for curl, lab, col, mk in [("random", "random control", MUTED, "s"),
                               ("shuffled", "shuffled δ control", AMBER, "^")]:
        c = rep0["steering"][sites[0]].get(curl)
        if c:
            ax2.scatter([c["val_best_alpha"]], [c["test_mse_improvement_pct"]],
                        marker=mk, color=col, s=30, label=lab, zorder=4)
    ax2.set_xscale("symlog", linthresh=0.2)
    ax2.set_yscale("symlog", linthresh=1.0)
    ax2.set_xlabel("Steering strength α (symlog)")
    ax2.set_ylabel("Test MSE improvement % (symlog scale)")
    ax2.set_title(f"(b) Task-vector steering at {sites[0]}: MSE improvement vs α")
    ax2.legend(frameon=False, loc="best")

    clean_ax(ax3)
    xs = np.arange(len(sites))
    w = 0.35
    cos = [S["geometry"][s]["train_val_cosine"]["mean"] for s in sites]
    err = [S["geometry"][s]["train_val_cosine"]["ci95_half"] for s in sites]
    ax3.bar(xs - w / 2, cos, w, yerr=err, capsize=2.5, color=BLUE, alpha=0.88,
            label="train–val cosine")
    ratios = [S["geometry"][s]["norm_collapse_ratio_median_over_mean"]["mean"] for s in sites]
    ax3b = ax3.twinx()
    ax3b.plot(xs + w / 2, ratios, marker="o", color=CORAL, lw=1.6,
              label="collapse ratio (median/‖δ‖)")
    ax3b.set_yscale("log")
    ax3b.set_ylabel("Per-sample ||d|| / ||δ|| (log)", color=CORAL)
    ax3b.tick_params(axis="y", colors=CORAL)
    ax3.set_xticks(xs, sites)
    ax3.set_ylim(0, 1.05)
    ax3.set_ylabel("Train–val cosine similarity")
    ax3.set_title("(c) Direction geometry by steering site (3 reps)")
    h1, l1 = ax3.get_legend_handles_labels()
    h2, l2 = ax3b.get_legend_handles_labels()
    ax3.legend(h1 + h2, l1 + l2, frameon=False, loc="upper right", fontsize=7.6)

    clean_ax(ax4)
    ax4.axhline(0, color="#9AA4B2", lw=0.8, ls=":")
    md = S["steering"]
    y = [md[s]["mean_diff"]["test_mse_improvement_pct"]["mean"] for s in sites]
    eh = [md[s]["mean_diff"]["test_mse_improvement_pct"]["ci95_half"] for s in sites]
    ax4.bar(np.arange(len(sites)), y, 0.55, yerr=eh, capsize=3,
            color=[CORAL if v < 0 else TEAL for v in y], alpha=0.88)
    for i, v in enumerate(y):
        ax4.text(i, v, f"{v:.2f}%", ha="center",
                 va="bottom" if v >= 0 else "top", fontsize=8.3, color=INK)
    ax4.set_xticks(np.arange(len(sites)), sites)
    ax4.set_ylabel("Test MSE improvement (%)")
    ax4.set_title("(d) Mean-diff steering by site (test, val-selected α)")
    fig.suptitle(f"Task-vector / activation steering: {cfg['display_name']}", fontsize=12)
    fig.savefig(path, dpi=250, bbox_inches="tight")
    plt.close(fig)


def make_tv_net_figure(cfg, results, path: Path):
    """Conditional-mean-baseline view: net MSE gain, residual corr, orth delta."""
    style()
    alphas = np.array(results["config"]["alphas"])
    sites = results["config"]["sites"]
    primary = sites[0]
    reps = results["reps"]
    S = results["summary"]
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.6), constrained_layout=True)
    ax1, ax2, ax3, ax4 = axes.ravel()

    def curve_stats(vecname, key):
        arr = np.array([[row[key] for row in rep["steering"][primary][vecname]["test_curve"]]
                        for rep in reps], dtype=float)
        mean = arr.mean(axis=0)
        sem = arr.std(axis=0, ddof=1) / np.sqrt(arr.shape[0]) if arr.shape[0] > 1 else 0 * mean
        return mean, sem

    clean_ax(ax1)
    ax1.axhline(0, color="#9AA4B2", lw=0.8, ls=":")
    for vecname, lab, col, mk in [("mean_diff", "mean-diff δ", BLUE, "o"),
                                  ("orthogonalized", "orthogonalized δ⊥", CORAL, "s")]:
        m, sem = curve_stats(vecname, "mse_net_improvement_pct")
        ax1.errorbar(alphas, m, yerr=sem, marker=mk, ms=4, lw=1.6, capsize=2.5,
                     color=col, label=lab)
    ax1.set_xscale("symlog", linthresh=0.2)
    ax1.set_xlabel("Steering strength α (symlog)")
    ax1.set_ylabel("Test MSE_net vs conditional mean (%)")
    ax1.set_title(f"(a) Net MSE gain beyond E[y|a,c] at {primary}")
    ax1.legend(frameon=False, loc="best")

    clean_ax(ax2)
    ax2.axhline(0, color="#9AA4B2", lw=0.8, ls=":")
    for vecname, lab, col, mk in [("mean_diff", "mean-diff δ", BLUE, "o"),
                                  ("orthogonalized", "orthogonalized δ⊥", CORAL, "s")]:
        m, sem = curve_stats(vecname, "residual_corr")
        ax2.errorbar(alphas, m, yerr=sem, marker=mk, ms=4, lw=1.6, capsize=2.5,
                     color=col, label=lab)
    ax2.set_xscale("symlog", linthresh=0.2)
    ax2.set_xlabel("Steering strength α (symlog)")
    ax2.set_ylabel("Residual correlation (test)")
    ax2.set_title("(b) Corr(y_steer − ymean, y_target − ymean)")
    ax2.legend(frameon=False, loc="best")

    clean_ax(ax3)
    ax3.axhline(0, color="#9AA4B2", lw=0.8, ls=":")
    xs = np.arange(len(sites))
    w = 0.36
    for j, (vecname, lab, col) in enumerate(
            [("mean_diff", "mean-diff δ", BLUE),
             ("orthogonalized", "orthogonalized δ⊥", CORAL)]):
        y = [S["steering"][s][vecname]["test_mse_net_improvement_pct"]["mean"] for s in sites]
        eh = [S["steering"][s][vecname]["test_mse_net_improvement_pct"]["ci95_half"]
              for s in sites]
        ax3.bar(xs + (j - 0.5) * w, y, w, yerr=eh, capsize=2.5, color=col,
                alpha=0.88, label=lab)
    ax3.set_xticks(xs, sites)
    ax3.set_ylabel("Test MSE_net improvement (%)")
    ax3.set_title("(c) Net gain by site (val selected on MSE_net; 3 reps)")
    ax3.legend(frameon=False, loc="best")

    clean_ax(ax4)
    loo = [S["geometry"][s]["visible_loo_r2"]["mean"] * 100 for s in sites]
    rem = [S["geometry"][s]["visible_removed_energy_fraction"]["mean"] * 100 for s in sites]
    ax4.bar(xs - w / 2, loo, w, color=PURPLE, alpha=0.84,
            label="visible ridge LOOCV R² (%)")
    ax4.bar(xs + w / 2, rem, w, color=AMBER, alpha=0.90,
            label="removed energy ‖proj δ‖²/‖δ‖² (%)")
    ax4.set_xticks(xs, sites)
    ax4.set_ylabel("Percent")
    ax4.set_title("(d) Visible-(a,c) basis fitted on train differences")
    ax4.legend(frameon=False, loc="best", fontsize=7.8)

    fig.suptitle(f"Conditional-mean-controlled steering: {cfg['display_name']}",
                 fontsize=12)
    fig.savefig(path, dpi=250, bbox_inches="tight")
    plt.close(fig)


def make_tv_mirror_figure(cfg, out_dir: Path):
    style()
    order = [("original", "original", "results_taskvector.json"),
             ("centered", "centered", "results_taskvector_centered.json"),
             ("mirror", "zero-offset mirror", "results_taskvector_mirror.json")]
    loaded = []
    for key, lab, fn in order:
        p = out_dir / fn
        if p.exists():
            loaded.append((key, lab, json.loads(p.read_text(encoding="utf-8"))))
    if not loaded:
        return
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 7.6), constrained_layout=True)
    ax1, ax2, ax3, ax4 = axes.ravel()
    xs = np.arange(len(loaded))
    w = 0.36
    for ax, field, title, ylabel in [
        (ax1, ("steering", "test_mse_improvement_pct"),
         "(a) Old metric: MSE improvement vs y(X0) baseline", "Test MSE improvement (%)"),
        (ax2, ("steering", "test_mse_net_improvement_pct"),
         "(b) New metric: MSE_net vs E[y|a,c] baseline", "Test MSE_net improvement (%)"),
        (ax3, ("steering", "test_residual_corr"),
         "(c) Residual correlation at net-selected α", "Residual correlation"),
    ]:
        clean_ax(ax)
        ax.axhline(0, color="#9AA4B2", lw=0.8, ls=":")
        for j, (vecname, vlab, col) in enumerate(
                [("mean_diff", "mean-diff δ", BLUE),
                 ("orthogonalized", "orthogonalized δ⊥", CORAL)]):
            vals, errs = [], []
            for key, lab, res in loaded:
                primary = res["config"]["sites"][0]
                s = res["summary"]["steering"][primary][vecname][field[1]]
                vals.append(s["mean"])
                errs.append(s["ci95_half"])
            ax.bar(xs + (j - 0.5) * w, vals, w, yerr=errs, capsize=2.5,
                   color=col, alpha=0.88, label=vlab)
        ax.set_xticks(xs, [x[1] for x in loaded])
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(frameon=False, loc="best")
    clean_ax(ax4)
    ax4.axhline(0, color="#9AA4B2", lw=0.8, ls=":")
    gaps = [res["summary"]["sanity"]["baseline_condmean_gap_pct"]["mean"] for _, _, res in loaded]
    ax4.bar(xs, gaps, 0.55, color=[CORAL if v < 0 else TEAL for v in gaps], alpha=0.88)
    for i, v in enumerate(gaps):
        ax4.text(i, v, f"{v:.1f}%", ha="center",
                 va="bottom" if v >= 0 else "top", fontsize=8.3, color=INK)
    ax4.set_xticks(xs, [x[1] for x in loaded])
    ax4.set_ylabel("Excess of y(X0) baseline over E[y|a,c] (%)")
    ax4.set_title("(d) Baseline–conditional-mean gap (test)")
    fig.suptitle(f"Conditional-mean control and mirror DGPs ({cfg['formula_id']}, {loaded[0][2]['config']['sites'][0]})",
                 fontsize=12)
    fig.savefig(out_dir / "fig_taskvector_mirror_compare.png",
                dpi=250, bbox_inches="tight")
    plt.close(fig)


# ============================== CLI ==============================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--crossfit", action="store_true")
    ap.add_argument("--taskvector", action="store_true")
    ap.add_argument("--mirror", action="store_true",
                    help="run centered and zero-offset mirror task-vector controls")
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()
    cfg = load_config()
    print(f"=== {cfg['formula_id']} | {cfg['display_name']} ===", flush=True)
    if args.all or args.probe:
        run_probe_suite(cfg, permute=False)
        if cfg.get("permutation_control"):
            run_probe_suite(cfg, permute=True)
    if args.all or args.crossfit:
        run_crossfit(cfg)
    if args.all or args.taskvector:
        run_taskvector(cfg)
    if (args.all or args.mirror) and cfg["formula_id"] in ("hidden_abs", "hidden_quad"):
        run_taskvector(cfg, variant="centered")
        run_taskvector(cfg, variant="mirror")
        make_tv_mirror_figure(cfg, HERE)


if __name__ == "__main__":
    main()
