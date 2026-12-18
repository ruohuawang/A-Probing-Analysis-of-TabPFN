# -*- coding: utf-8 -*-
"""Shared utilities for extended experiments A-E (TabPFN-3.5-fast)."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "4")

import numpy as np
import torch
from scipy import stats
from tabpfn import TabPFNRegressor
from tabpfn.utils import infer_random_state

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
MODEL_PATH = Path(os.environ.get("TABPFN_MODEL_PATH", "tabpfn-v3.5-fast-20260909.safetensors")).expanduser().resolve()
SEED_MODEL = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ALPHAS = np.logspace(-5, 4, 19)

STAGES = ["E0", "FD1", "FD2", "FD3", "CA1", "CA2", "CA3", "L0",
          "L1", "L2", "L3", "L4", "L5", "L6", "L7", "L8", "LN"]
FD_STAGES = ["E0", "FD1", "FD2", "FD3"]
CA_TOKEN_STAGES = ["CA1", "CA2"]

FORMULA = {
    "ab_plus_c": dict(d=3, features=["a", "b", "c"], n_ctx=512, n_query=2048),
    "hidden_abs": dict(d=3, features=["a", "b", "c"], n_ctx=512, n_query=2048),
    "hidden_quad": dict(d=3, features=["a", "b", "c"], n_ctx=512, n_query=2048),
    "context_coeff": dict(d=3, features=["a", "b", "c"], n_ctx=512, n_query=2048),
    "cascade": dict(d=4, features=["a", "b", "c", "d"], n_ctx=512, n_query=2048),
    "noise": dict(d=5, features=["a", "b", "c", "n1", "n2"], n_ctx=512, n_query=2048),
}


def context_coeff_params(seed: int):
    rng = np.random.default_rng(7000 + seed)
    alpha = (1.0 if rng.random() < 0.5 else -1.0) * rng.uniform(0.5, 2.0)
    beta = (1.0 if rng.random() < 0.5 else -1.0) * rng.uniform(0.4, 1.6)
    return float(alpha), float(beta)


def formula_targets(task: str, Z: np.ndarray, ctx_params=None, alpha_override=None):
    Z = np.asarray(Z, dtype=np.float64)
    if task == "ab_plus_c":
        a, b, c = Z[:, 0], Z[:, 1], Z[:, 2]
        m = a * b
        t = {"a": a, "b": b, "c": c, "ab": m, "y": m + c}
    elif task == "hidden_abs":
        a, b, c = Z[:, 0], Z[:, 1], Z[:, 2]
        m = a * b
        f = np.sign(a) * np.abs(m)
        t = {"a": a, "b": b, "c": c, "ab": m, "f": f, "y": m - f + c}
    elif task == "hidden_quad":
        a, b, c = Z[:, 0], Z[:, 1], Z[:, 2]
        m = a * b
        q2 = (a * b) ** 2
        f = q2 + m
        t = {"a": a, "b": b, "c": c, "ab": m, "m": m, "q2": q2, "f": f,
             "r": f, "y": f + c}
    elif task == "context_coeff":
        a, b, c = Z[:, 0], Z[:, 1], Z[:, 2]
        if alpha_override is not None:
            alpha, beta = float(alpha_override), 1.3
        else:
            if ctx_params is None:
                raise ValueError("context_coeff needs ctx_params")
            alpha, beta = ctx_params
        m = a * b
        t = {"a": a, "b": b, "c": c, "ab": m, "alpha_ab": alpha * m,
             "beta_c": beta * c, "y": alpha * m + beta * c}
    elif task == "cascade":
        a, b, c, d = Z[:, 0], Z[:, 1], Z[:, 2], Z[:, 3]
        u = a * b
        v = u + c
        cd = c * d
        abd = a * b * d
        y = v * d
        t = {"a": a, "b": b, "c": c, "d": d, "u": u, "v": v, "cd": cd,
             "abd": abd, "q": abd, "r": y - cd, "y": y}
    elif task == "noise":
        a, b, c, n1, n2 = Z[:, 0], Z[:, 1], Z[:, 2], Z[:, 3], Z[:, 4]
        m = a * b
        t = {"a": a, "b": b, "c": c, "n1": n1, "n2": n2, "ab": m, "y": m + c}
    else:
        raise ValueError(task)
    return t


def make_raw(seed: int, d: int, n_ctx: int = 512, n_query: int = 2048):
    rng = np.random.default_rng(1000 + seed)
    Z = rng.standard_normal((n_ctx + n_query, d)).astype(np.float32).astype(np.float64)
    return Z[:n_ctx], Z[n_ctx:]


def make_split(n: int, seed: int = 0, test_frac: float = 0.25):
    rng = np.random.default_rng(5000 + seed)
    perm = rng.permutation(n)
    n_test = int(round(n * test_frac))
    return perm[n_test:], perm[:n_test]


def new_model(fingerprint: bool = True, shift: str | None = "shuffle"):
    cfg = {"FINGERPRINT_FEATURE": fingerprint, "FEATURE_SHIFT_METHOD": shift}
    device = os.environ.get("TABPFN_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
    return TabPFNRegressor(
        model_path=str(MODEL_PATH), device=device, random_state=SEED_MODEL,
        n_estimators=1, inference_config=cfg,
    )


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1_048_576), b""):
            h.update(chunk)
    return h.hexdigest()


def dataset_hash(*arrays) -> str:
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a, dtype=np.float32).tobytes())
    return h.hexdigest()[:16]


# ---------------- probes ----------------
def standardize_split(X, tr_idx, te_idx):
    Xtr = np.asarray(X[tr_idx], dtype=np.float64)
    Xte = np.asarray(X[te_idx], dtype=np.float64)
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


def ridge_eval_from_svd(U, S, Vt, Xte_c, ytr, yte, return_pred=False):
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
    out = {"r2": r2, "mse": mse, "alpha": best_alpha, "loo_mse": float(best_loo)}
    if return_pred:
        out["pred"] = pred
    return out


def ridge_probe(X, y, tr_idx, te_idx, return_pred=False):
    Xtr_c, Xte_c, scale = standardize_split(X, tr_idx, te_idx)
    U, S, Vt = np.linalg.svd(Xtr_c, full_matrices=False)
    return ridge_eval_from_svd(U, S, Vt, Xte_c, y[tr_idx], y[te_idx], return_pred=return_pred)


def poly2_kernel_probe(X, y, tr_idx, te_idx, degree: int = 2, return_pred=False):
    """Polynomial-kernel ridge with closed-form LOOCV. Standardized inputs."""
    Xtr_c, Xte_c, scale = standardize_split(X, tr_idx, te_idx)
    d = Xtr_c.shape[1]
    Ktr = (Xtr_c @ Xtr_c.T / d + 1.0) ** degree
    Kte = (Xte_c @ Xtr_c.T / d + 1.0) ** degree
    ytr = np.asarray(y[tr_idx], dtype=np.float64)
    yte = np.asarray(y[te_idx], dtype=np.float64)
    mu_y = float(ytr.mean())
    yc = ytr - mu_y
    w, Q = np.linalg.eigh(Ktr)
    w = np.maximum(w, 0.0)
    Qt_y = Q.T @ yc
    best_loo, best_alpha = np.inf, None
    for alpha in ALPHAS:
        shrink = w / (w + alpha)
        yhat = Q @ (shrink * Qt_y)
        diag_h = (Q ** 2) @ shrink
        resid = (yc - yhat) / np.maximum(1.0 - diag_h, 1e-8)
        loo = float(np.mean(resid ** 2))
        if loo < best_loo:
            best_loo, best_alpha = loo, float(alpha)
    coef = Q @ (Qt_y / (w + best_alpha))
    pred = mu_y + Kte @ coef
    r2, mse = r2_mse(yte, pred)
    out = {"r2": r2, "mse": mse, "alpha": best_alpha, "loo_mse": float(best_loo)}
    if return_pred:
        out["pred"] = pred
    return out


def ridge_multi_from_svd(U, S, Vt, Xte_c, ys_tr, ys_te, return_pred: bool = False):
    """Evaluate ridge with LOOCV alpha per target reusing one SVD of the design."""
    res = {}
    for name, ytr in ys_tr.items():
        r = ridge_eval_from_svd(U, S, Vt, Xte_c, ytr, ys_te[name], return_pred=return_pred)
        res[name] = r
    return res


def ridge_probe_gpu(X, ys_tr, ys_te, tr_idx, te_idx, return_pred: bool = False):
    """Fast ridge probe on GPU (float32) for large grids; same protocol as ridge_probe."""
    Xtr = np.asarray(X[tr_idx], dtype=np.float32)
    Xte = np.asarray(X[te_idx], dtype=np.float32)
    mu = Xtr.mean(axis=0, keepdims=True)
    Xtr = Xtr - mu
    Xte = Xte - mu
    scale = float(np.sqrt(np.mean(Xtr.astype(np.float64) ** 2))) + 1e-12
    Xtr_t = torch.from_numpy(np.ascontiguousarray(Xtr / scale)).to(DEVICE)
    Xte_t = torch.from_numpy(np.ascontiguousarray(Xte / scale)).to(DEVICE)
    U, S, Vt = torch.linalg.svd(Xtr_t, full_matrices=False)
    lam = S ** 2
    U2 = U ** 2
    res = {}
    for name, ytr in ys_tr.items():
        ytr = np.asarray(ytr, dtype=np.float64)
        yte = np.asarray(ys_te[name], dtype=np.float64)
        mu_y = float(ytr.mean())
        yc = torch.from_numpy((ytr - mu_y).astype(np.float32)).to(DEVICE)
        Uy = U.T @ yc
        best_loo, best_alpha = np.inf, None
        for alpha in ALPHAS:
            alpha = float(alpha)
            shrink = lam / (lam + alpha)
            yhat = U @ (shrink * Uy)
            diag_h = U2 @ shrink
            resid = (yc - yhat) / torch.clamp(1.0 - diag_h, min=1e-8)
            loo = float((resid ** 2).mean().item())
            if loo < best_loo:
                best_loo, best_alpha = loo, alpha
        w = Vt.T @ ((S / (lam + best_alpha)) * Uy)
        pred = (mu_y + Xte_t @ w).detach().cpu().numpy().astype(np.float64)
        r2, mse = r2_mse(yte, pred)
        out = {"r2": r2, "mse": mse, "alpha": best_alpha, "loo_mse": float(best_loo)}
        if return_pred:
            out["pred"] = pred
        res[name] = out
    return res


def ridge_probe_blocks(blocks, ys_tr, ys_te, tr_idx, te_idx, return_pred: bool = False):
    """Ridge on concatenation of blocks, each standardized on its own train RMS."""
    parts_tr, parts_te = [], []
    for B in blocks:
        B = np.asarray(B)
        Btr = B[tr_idx].astype(np.float64)
        Bte = B[te_idx].astype(np.float64)
        mu = Btr.mean(axis=0, keepdims=True)
        Btr = Btr - mu
        Bte = Bte - mu
        sc = float(np.sqrt(np.mean(Btr ** 2))) + 1e-12
        parts_tr.append(Btr / sc)
        parts_te.append(Bte / sc)
    Xtr = np.concatenate(parts_tr, axis=1)
    Xte = np.concatenate(parts_te, axis=1)
    U, S, Vt = np.linalg.svd(Xtr, full_matrices=False)
    return ridge_multi_from_svd(U, S, Vt, Xte, ys_tr, ys_te, return_pred=return_pred)


def poly2_kernel_cache(X, tr_idx, te_idx, degree: int = 2):
    Xtr_c, Xte_c, scale = standardize_split(X, tr_idx, te_idx)
    d = Xtr_c.shape[1]
    Ktr = (Xtr_c @ Xtr_c.T / d + 1.0) ** degree
    Kte = (Xte_c @ Xtr_c.T / d + 1.0) ** degree
    w, Q = np.linalg.eigh(Ktr)
    return {"w": w, "Q": Q, "Kte": Kte, "scale": scale}


def poly2_kernel_multi_eval(cache, ys_tr, ys_te, return_pred: bool = False):
    w = np.maximum(cache["w"], 0.0)
    Q = cache["Q"]
    Kte = cache["Kte"]
    Q2 = Q ** 2
    res = {}
    for name, ytr in ys_tr.items():
        ytr = np.asarray(ytr, dtype=np.float64)
        yte = np.asarray(ys_te[name], dtype=np.float64)
        mu_y = float(ytr.mean())
        yc = ytr - mu_y
        Qt_y = Q.T @ yc
        best_loo, best_alpha = np.inf, None
        for alpha in ALPHAS:
            shrink = w / (w + alpha)
            yhat = Q @ (shrink * Qt_y)
            diag_h = Q2 @ shrink
            resid = (yc - yhat) / np.maximum(1.0 - diag_h, 1e-8)
            loo = float(np.mean(resid ** 2))
            if loo < best_loo:
                best_loo, best_alpha = loo, float(alpha)
        coef = Q @ (Qt_y / (w + best_alpha))
        pred = mu_y + Kte @ coef
        r2, mse = r2_mse(yte, pred)
        res[name] = {"r2": r2, "mse": mse, "alpha": best_alpha, "loo_mse": float(best_loo)}
        if return_pred:
            res[name]["pred"] = pred
    return res


def mlp_probe(X, y, tr_idx, te_idx, hidden=(64,), seed: int = 0,
              return_pred: bool = False, max_epochs: int = 180, lr: float = 3e-3,
              weight_decay: float = 1e-2, val_seed_off: int = 0):
    """Small MLP probe; early stopping on internal 15% validation split."""
    from torch import nn
    Xtr_c, Xte_c, _ = standardize_split(X, tr_idx, te_idx)
    ytr = np.asarray(y[tr_idx], dtype=np.float64)
    yte = np.asarray(y[te_idx], dtype=np.float64)
    n = len(Xtr_c)
    rng = np.random.default_rng(7000 + seed + 100 * val_seed_off)
    perm = rng.permutation(n)
    n_val = max(32, int(round(n * 0.15)))
    vi, ti = perm[:n_val], perm[n_val:]
    mu_y, sd_y = float(ytr.mean()), float(ytr.std()) + 1e-12
    Xa = torch.from_numpy(Xtr_c[ti].astype(np.float32)).to(DEVICE)
    Xv = torch.from_numpy(Xtr_c[vi].astype(np.float32)).to(DEVICE)
    Xt = torch.from_numpy(Xte_c.astype(np.float32)).to(DEVICE)
    ya = torch.from_numpy(((ytr[ti] - mu_y) / sd_y).astype(np.float32)).to(DEVICE)
    yv = torch.from_numpy(((ytr[vi] - mu_y) / sd_y).astype(np.float32)).to(DEVICE)
    torch.manual_seed(1234 + seed)
    layers = []
    d = Xtr_c.shape[1]
    for h in hidden:
        layers.extend([nn.Linear(d, h), nn.GELU()])
        d = h
    layers.append(nn.Linear(d, 1))
    net = nn.Sequential(*layers).to(DEVICE)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
    best_val, best_state, bad = np.inf, None, 0
    for ep in range(max_epochs):
        net.train()
        opt.zero_grad()
        out = net(Xa).squeeze(1)
        loss = ((out - ya) ** 2).mean()
        loss.backward()
        opt.step()
        if ep % 4 == 0:
            net.eval()
            with torch.no_grad():
                vl = float(((net(Xv).squeeze(1) - yv) ** 2).mean().item())
            if np.isfinite(vl) and vl < best_val - 1e-6:
                best_val, bad = vl, 0
                best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
            else:
                bad += 1
                if bad >= 10:
                    break
    if best_state is not None:
        net.load_state_dict(best_state)
    net.eval()
    with torch.no_grad():
        pred_tr = net(Xa).squeeze(1).cpu().numpy().astype(np.float64) * sd_y + mu_y
        pred_va = net(Xv).squeeze(1).cpu().numpy().astype(np.float64) * sd_y + mu_y
        pred = net(Xt).squeeze(1).cpu().numpy().astype(np.float64) * sd_y + mu_y
    r2, mse = r2_mse(yte, pred)
    r2_train, _ = r2_mse(ytr[ti], pred_tr)
    r2_val, _ = r2_mse(ytr[vi], pred_va)
    out = {"r2": r2, "mse": mse, "r2_train": r2_train, "r2_val": r2_val,
           "val_mse_scaled": float(best_val), "epochs_used": int(ep + 1)}
    if return_pred:
        out["pred"] = pred
    return out


def ridge_raw_poly(Xraw, y, tr_idx, te_idx, degree: int = 2):
    """Explicit polynomial ridge on low-dimensional raw inputs via standardized features."""
    X = np.asarray(Xraw, dtype=np.float64)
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
    F = np.concatenate(cols, axis=1)
    return ridge_probe(F, y, tr_idx, te_idx)


# ---------------- hooks ----------------
def capture_stages(model, X_qry, n_ctx, stages=None):
    stages = STAGES if stages is None else list(stages)
    raw = {s: [] for s in stages}
    handles = []

    def pre_icl0(_mod, args, kwargs):
        if "L0" in raw:
            t = args[0] if len(args) > 0 else next(iter(kwargs.values()))
            raw["L0"].append(t.detach().clone())

    def make_hook(stage):
        def hook(_mod, _inp, out):
            t = out[0] if isinstance(out, tuple) else out
            raw[stage].append(t.detach().clone())
        return hook

    arch = model.model_
    if "L0" in raw:
        handles.append(arch.icl_blocks[0].register_forward_pre_hook(pre_icl0, with_kwargs=True))
    if "E0" in raw:
        handles.append(arch.x_embed.register_forward_hook(make_hook("E0")))
    for i, layer in enumerate(arch.feature_distribution_embedder.layers):
        s = f"FD{i + 1}"
        if s in raw:
            handles.append(layer.register_forward_hook(make_hook(s)))
    for i in range(2):
        s = f"CA{i + 1}"
        if s in raw:
            handles.append(arch.column_aggregator.blocks[i].register_forward_hook(make_hook(s)))
    if "CA3" in raw:
        handles.append(arch.column_aggregator.out_ln.register_forward_hook(make_hook("CA3")))
    for i, blk in enumerate(arch.icl_blocks):
        s = f"L{i + 1}"
        if s in raw:
            handles.append(blk.register_forward_hook(make_hook(s)))
    if "LN" in raw:
        handles.append(arch.output_norm.register_forward_hook(make_hook("LN")))
    try:
        with torch.no_grad():
            pred = model.predict(X_qry)
    finally:
        for h in handles:
            h.remove()
    acts = {}
    for s in stages:
        calls = raw[s]
        if len(calls) != 1:
            raise RuntimeError(f"stage {s}: expected 1 forward call, got {len(calls)}")
        t = calls[0]
        if t.shape[0] != 1 or t.shape[1] != n_ctx + len(X_qry):
            raise RuntimeError(f"stage {s}: unexpected shape {tuple(t.shape)}")
        acts[s] = np.ascontiguousarray(t[0, n_ctx:].detach().float().cpu().numpy())
    return acts, np.asarray(pred, dtype=np.float64)


def infer_order(model, raw_dim: int):
    mem = model.executor_.ensemble_members[0]
    ecfg = mem.config
    has_fp = bool(ecfg.add_fingerprint_feature)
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
        perm = rng.permutation(raw_dim + (1 if has_fp else 0)).tolist()
    elif method == "rotate":
        perm = np.roll(np.arange(raw_dim + (1 if has_fp else 0)), sidx).tolist()
    else:
        perm = list(range(raw_dim + (1 if has_fp else 0)))
    return perm, method, has_fp


def token_group_map(order_labels):
    C = len(order_labels)
    out = {}
    for j in range(C):
        out[f"col{j}"] = [order_labels[(j + 2 ** k) % C] for k in range(3)]
    return out


def summarize(vals):
    v = np.asarray(vals, dtype=np.float64)
    v = v[np.isfinite(v)]
    n = len(v)
    if n == 0:
        return {"mean": float("nan"), "std": float("nan"), "median": float("nan"), "ci95": float("nan"), "n": 0}
    ci = float(1.96 * v.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan")
    return {"mean": float(v.mean()), "std": float(v.std(ddof=1)) if n > 1 else 0.0,
            "median": float(np.median(v)), "ci95": ci, "n": int(n)}


def bootstrap_ci(vals, n_boot: int = 1000, seed: int = 0):
    v = np.asarray(vals, dtype=np.float64)
    v = v[np.isfinite(v)]
    if len(v) < 2:
        return {"lo": float("nan"), "hi": float("nan")}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(n_boot, len(v)))
    means = v[idx].mean(axis=1)
    return {"lo": float(np.percentile(means, 2.5)), "hi": float(np.percentile(means, 97.5))}


def spearman(yte, pred):
    if np.std(yte) == 0 or np.std(pred) == 0:
        return float("nan")
    return float(stats.spearmanr(yte, pred).correlation)


def mae_iqr(yte, pred):
    err = np.abs(np.asarray(yte) - np.asarray(pred))
    return float(err.mean()), float(np.subtract(*np.percentile(err, [75, 25])))


def save_json(path: Path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved", path, flush=True)


def setup_plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def style_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, alpha=0.25, linewidth=0.7)
