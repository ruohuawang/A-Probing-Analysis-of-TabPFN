# -*- coding: utf-8 -*-
"""改进版探针实验（v2）：Token-level Probing + 对照实验。

相对基线 probe_ab_activation.py（5 seeds、展平所有 token）的改进：
  1. Token-level probing：FD/E0 逐列 token、CA1/CA2 逐 CLS/逐 feature token、
     CA3 逐 CLS token，并保留拼接探针；同时加一个 2-hidden-layer MLP 探针。
  2. Probe 复杂度对照：Ridge、OLS、弱正则 Ridge、1/2/3 隐藏层 MLP。
  3. 维度控制：原始维度、PCA-128/256、随机投影-256（3 个投影种子）+ Ridge。
  4. 扩展到 20 个 DGP seed；输出均值、标准差、95% CI 与相邻阶段配对差异。
  5. 原始输入基线：[a,b,c] 线性 / 二次项（不含 ab）/ 全二次项（含 ab，平凡）。
  6. Fingerprint 特征消融：FINGERPRINT_FEATURE=True vs False（同一批 DGP seed）。
  7. 保留全部基线脚本与结果，不覆盖。

协议：a,b,c iid N(0,1)，z=a*b+c；N_CONTEXT=512，N_QUERY=2048，
n_estimators=1，模型 random_state=42；probe-train/test 按 seed 75/25 切分。

运行：python probe_ab_v2.py [--seeds 20] [--tag ""] [--no-mlp]
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

# 本机默认 BLAS 线程数会使 1536x1024 SVD 从 ~0.36s 退化到 ~3.9s，
# 在导入 numpy 之前限制线程（脚本内也可直接被 import 调用）。
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "4")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy import stats
from tabpfn import TabPFNRegressor

MODEL_PATH = Path(os.environ.get("TABPFN_MODEL_PATH", "tabpfn-v3.5-fast-20260909.safetensors")).expanduser().resolve()
OUT = Path(__file__).resolve().parent

SEED_MODEL = 42
N_CONTEXT = 512
N_QUERY = 2048
PROBE_TEST_FRAC = 0.25
ALPHAS = np.logspace(-5, 4, 19)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

STAGES = [
    "E0",
    "FD1", "FD2", "FD3",
    "CA1", "CA2",
    "CA3",
    "L0",
    "L1", "L2", "L3", "L4", "L5", "L6", "L7", "L8",
    "LN",
]
FD_STAGES = ["E0", "FD1", "FD2", "FD3"]
CA_TOKEN_STAGES = ["CA1", "CA2"]
TARGETS = ["ab", "z", "a", "b", "c", "ab_shuffled"]
MLP_HIDDENS = {
    "mlp_1h": [128],
    "mlp_2h": [128, 128],
    "mlp_3h": [128, 128, 128],
}
PROJ_SEEDS = 3
PCA_RANKS = [128, 256]
RP_DIMS = [256]


def make_data(seed: int):
    rng = np.random.default_rng(1000 + seed)
    n = N_CONTEXT + N_QUERY
    a = rng.standard_normal(n).astype(np.float32)
    b = rng.standard_normal(n).astype(np.float32)
    c = rng.standard_normal(n).astype(np.float32)
    X = np.stack([a, b, c], axis=1)
    y = (a * b + c).astype(np.float32)
    ctx = slice(0, N_CONTEXT)
    qry = slice(N_CONTEXT, n)
    return {
        "X_ctx": X[ctx], "y_ctx": y[ctx],
        "X_qry": X[qry],
        "a": a[qry].astype(np.float64),
        "b": b[qry].astype(np.float64),
        "c": c[qry].astype(np.float64),
        "ab": (a[qry] * b[qry]).astype(np.float64),
        "z": y[qry].astype(np.float64),
    }


def make_split(seed: int):
    n = N_QUERY
    rng = np.random.default_rng(5000 + seed)
    perm = rng.permutation(n)
    n_test = int(round(n * PROBE_TEST_FRAC))
    te_idx, tr_idx = perm[:n_test], perm[n_test:]
    return tr_idx, te_idx


def make_targets(d, seed: int):
    rng_sh = np.random.default_rng(9000 + seed)
    ab_shuffled = d["ab"][rng_sh.permutation(len(d["ab"]))]
    return {
        "ab": d["ab"], "z": d["z"], "a": d["a"], "b": d["b"], "c": d["c"],
        "ab_shuffled": ab_shuffled,
    }


def token_labels(stage: str, C: int):
    if stage in FD_STAGES:
        return [f"col{i}" for i in range(C)]
    if stage in CA_TOKEN_STAGES:
        return [f"CLS{i}" for i in range(8)] + [f"col{i}" for i in range(C)]
    if stage == "CA3":
        return [f"CLS{i}" for i in range(8)]
    return []


def capture_raw_activations(model, X_qry):
    """抓取一次 predict 中各阶段查询行的原始 token 形状激活。

    E0/FD1-3: (n_query, C, 128)
    CA1/CA2 : (n_query, 8+C, 128)
    CA3     : (n_query, 8, 128)
    L0..LN  : (n_query, 1024)
    """
    arch = model.model_
    n_query = len(X_qry)
    raw: dict[str, list] = {s: [] for s in STAGES}
    handles = []

    def pre_icl0(_mod, args, kwargs):
        t = args[0] if len(args) > 0 else next(iter(kwargs.values()))
        raw["L0"].append(t)

    def make_hook(stage: str, pick_first: bool = True):
        def hook(_mod, _inp, out):
            t = out[0] if (pick_first and isinstance(out, tuple)) else out
            raw[stage].append(t)
        return hook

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
        if t.shape[0] != 1 or t.shape[1] != N_CONTEXT + n_query:
            raise RuntimeError(
                f"stage {s}: unexpected shape {tuple(t.shape)} "
                f"(expected batch=1, rows={N_CONTEXT + n_query})"
            )
        q = t[0, N_CONTEXT:].detach().float().cpu().numpy()
        acts[s] = np.ascontiguousarray(q)
    return acts, np.asarray(pred, dtype=np.float64)


def standardize_split(X: np.ndarray, tr_idx: np.ndarray, te_idx: np.ndarray):
    Xtr = X[tr_idx].astype(np.float64)
    Xte = X[te_idx].astype(np.float64)
    mu = Xtr.mean(axis=0, keepdims=True)
    Xtr_c = Xtr - mu
    Xte_c = Xte - mu
    scale = float(np.sqrt(np.mean(Xtr_c ** 2))) + 1e-12
    Xtr_c = Xtr_c / scale
    Xte_c = Xte_c / scale
    return Xtr_c, Xte_c


def _r2_mse(yte: np.ndarray, pred: np.ndarray):
    yte = np.asarray(yte, dtype=np.float64)
    pred = np.asarray(pred, dtype=np.float64)
    sse = float(np.sum((yte - pred) ** 2))
    sst = float(np.sum((yte - yte.mean()) ** 2))
    return float(1.0 - sse / sst), float(sse / len(yte))


def ridge_eval_from_svd(U, S, Vt, Xte_c, ytr, yte, alphas=ALPHAS):
    ytr = np.asarray(ytr, dtype=np.float64)
    yte = np.asarray(yte, dtype=np.float64)
    mu_y = float(ytr.mean())
    yc = ytr - mu_y
    lam = S ** 2
    U2 = U ** 2
    Uy = U.T @ yc
    best_loo, best_alpha = np.inf, None
    for alpha in alphas:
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
    return {"r2": r2, "mse": mse, "alpha": best_alpha, "loo_mse": float(best_loo)}


def ridge_probe_arrays(X, y, tr_idx, te_idx):
    Xtr_c, Xte_c = standardize_split(X, tr_idx, te_idx)
    U, S, Vt = np.linalg.svd(Xtr_c, full_matrices=False)
    return ridge_eval_from_svd(U, S, Vt, Xte_c, y[tr_idx], y[te_idx])


def ridge_fixed_alpha_from_svd(U, S, Vt, Xte_c, ytr, yte, alpha: float):
    mu_y = float(np.mean(ytr))
    yc = np.asarray(ytr, dtype=np.float64) - mu_y
    lam = S ** 2
    w = Vt.T @ ((S / (lam + alpha)) * (U.T @ yc))
    pred = mu_y + Xte_c @ w
    r2, mse = _r2_mse(yte, pred)
    return {"r2": r2, "mse": mse, "alpha": float(alpha)}


def ols_eval(Xtr_c, Xte_c, ytr, yte):
    ytr = np.asarray(ytr, dtype=np.float64)
    mu_y = float(ytr.mean())
    coef, *_ = np.linalg.lstsq(Xtr_c, ytr - mu_y, rcond=None)
    pred = mu_y + Xte_c @ coef
    r2, mse = _r2_mse(yte, pred)
    return {"r2": r2, "mse": mse}


def ols_eval_from_svd(U, S, Vt, Xte_c, ytr, yte):
    """无/弱正则线性回归，直接复用已算好的 SVD，避免再做一次 lstsq。"""
    ytr = np.asarray(ytr, dtype=np.float64)
    mu_y = float(ytr.mean())
    yc = ytr - mu_y
    tol = float(max(U.shape) * np.finfo(np.float64).eps * (S[0] if len(S) else 1.0))
    keep = S > tol
    coef = Vt[keep].T @ ((U[:, keep].T @ yc) / S[keep])
    pred = mu_y + Xte_c @ coef
    r2, mse = _r2_mse(yte, pred)
    return {"r2": r2, "mse": mse}


def mlp_probe_eval(Xtr_c, Xte_c, ytr, yte, hidden, seed: int):
    """小 MLP 探针：probe-train 内部 15% 做早停验证，probe-test 完全不参与。"""
    ytr = np.asarray(ytr, dtype=np.float64)
    yte = np.asarray(yte, dtype=np.float64)
    n = len(Xtr_c)
    rng = np.random.default_rng(7000 + seed)
    perm = rng.permutation(n)
    n_val = max(32, int(round(n * 0.15)))
    vi, ti = perm[:n_val], perm[n_val:]

    mu_y, sd_y = float(ytr.mean()), float(ytr.std()) + 1e-12
    Xtr32 = Xtr_c.astype(np.float32)
    Xte32 = Xte_c.astype(np.float32)
    Xa = torch.from_numpy(Xtr32[ti]).to(DEVICE)
    Xv = torch.from_numpy(Xtr32[vi]).to(DEVICE)
    Xt = torch.from_numpy(Xte32).to(DEVICE)
    ya = torch.from_numpy(((ytr[ti] - mu_y) / sd_y).astype(np.float32)).to(DEVICE)
    yv = torch.from_numpy(((ytr[vi] - mu_y) / sd_y).astype(np.float32)).to(DEVICE)

    torch.manual_seed(1234)
    layers = []
    d = Xa.shape[1]
    for h in hidden:
        layers.extend([torch.nn.Linear(d, h), torch.nn.GELU()])
        d = h
    layers.append(torch.nn.Linear(d, 1))
    net = torch.nn.Sequential(*layers).to(DEVICE)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-2)

    best_val, best_state, bad, epochs_run = np.inf, None, 0, 0
    for ep in range(240):
        epochs_run = ep + 1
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
        pred = net(Xt).squeeze(1).cpu().numpy().astype(np.float64) * sd_y + mu_y
    r2, mse = _r2_mse(yte, pred)
    return {"r2": r2, "mse": mse, "epochs": epochs_run,
            "val_mse_scaled": float(best_val)}


def run_seed(seed: int, use_mlp: bool = True):
    d = make_data(seed)
    tr_idx, te_idx = make_split(seed)
    targets = make_targets(d, seed)
    ab = d["ab"]

    model = TabPFNRegressor(
        model_path=str(MODEL_PATH), device="cuda", random_state=SEED_MODEL,
        n_estimators=1, inference_config={"FINGERPRINT_FEATURE": True},
    )
    model.fit(d["X_ctx"], d["y_ctx"])
    t0 = time.time()
    acts, pred = capture_raw_activations(model, d["X_qry"])
    predict_seconds = time.time() - t0
    z = d["z"]
    predict_r2 = float(1 - ((pred - z) ** 2).sum() / ((z - z.mean()) ** 2).sum())
    predict_mse = float(np.mean((pred - z) ** 2))

    run = {
        "seed": seed, "predict_r2": predict_r2, "predict_mse": predict_mse,
        "predict_seconds": predict_seconds,
        "stage_ridge": {}, "complexity": {}, "dimension": {},
        "token_linear": {}, "token_mlp_2h": {}, "aggregates": {},
        "timings": {},
    }
    tm = {"fit_capture": 0.0, "stage_ridge": 0.0, "complexity": 0.0,
          "dimension": 0.0, "token": 0.0, "fp_off": 0.0}

    C = acts["FD1"].shape[1]
    for s in STAGES:
        _ts = time.time()
        raw_s = acts[s]
        X_all = raw_s.reshape(N_QUERY, -1)
        Xtr_c, Xte_c = standardize_split(X_all, tr_idx, te_idx)
        U, S, Vt = np.linalg.svd(Xtr_c, full_matrices=False)

        # 1) 逐阶段 Ridge（6 个目标量，复用同一次 SVD）
        run["stage_ridge"][s] = {}
        for tgt in TARGETS:
            run["stage_ridge"][s][tgt] = ridge_eval_from_svd(
                U, S, Vt, Xte_c, targets[tgt][tr_idx], targets[tgt][te_idx]
            )
        tm["stage_ridge"] += time.time() - _ts

        # 2) 复杂度对照（目标 ab）
        _ts = time.time()
        ytr_ab, yte_ab = ab[tr_idx], ab[te_idx]
        comp = {
            "ols": ols_eval_from_svd(U, S, Vt, Xte_c, ytr_ab, yte_ab),
            "ridge_weak": ridge_fixed_alpha_from_svd(
                U, S, Vt, Xte_c, ytr_ab, yte_ab, alpha=1e-2
            ),
        }
        if use_mlp:
            for name, hidden in MLP_HIDDENS.items():
                comp[name] = mlp_probe_eval(Xtr_c, Xte_c, ytr_ab, yte_ab, hidden, seed)
        run["complexity"][s] = comp
        tm["complexity"] += time.time() - _ts

        # 3) 维度控制（目标 ab）：PCA 复用 SVD；随机投影每种子 D 做 3 次
        _ts = time.time()
        dim_res = {}
        for k in PCA_RANKS:
            kk = min(k, len(S))
            dim_res[f"pca_{k}"] = ridge_eval_from_svd(
                U[:, :kk], S[:kk], Vt[:kk], Xte_c, ytr_ab, yte_ab
            )
        for D in RP_DIMS:
            reps = []
            for rep in range(PROJ_SEEDS):
                rngp = np.random.default_rng(13000 + seed * 100 + rep)
                R = rngp.standard_normal((X_all.shape[1], D)) / np.sqrt(D)
                P_tr = Xtr_c @ R
                P_te = Xte_c @ R
                Up, Sp, Vtp = np.linalg.svd(P_tr, full_matrices=False)
                reps.append(ridge_eval_from_svd(
                    Up, Sp, Vtp, P_te, ytr_ab, yte_ab
                )["r2"])
            dim_res[f"rp_{D}"] = {
                "r2": float(np.mean(reps)),
                "r2_reps": [float(v) for v in reps],
            }
        run["dimension"][s] = dim_res
        tm["dimension"] += time.time() - _ts

        # 4) Token-level（有 token 轴的阶段）
        _ts = time.time()
        labels = token_labels(s, C)
        if labels:
            assert raw_s.shape[1] == len(labels), (s, raw_s.shape, labels)
            run["token_linear"][s] = {}
            if use_mlp:
                run["token_mlp_2h"][s] = {}
            for ti, tname in enumerate(labels):
                X_tok = raw_s[:, ti, :]
                res_tok = ridge_probe_arrays(X_tok, ab, tr_idx, te_idx)
                run["token_linear"][s][tname] = res_tok
                if use_mlp:
                    Xtr_t, Xte_t = standardize_split(X_tok, tr_idx, te_idx)
                    run["token_mlp_2h"][s][tname] = mlp_probe_eval(
                        Xtr_t, Xte_t, ytr_ab, yte_ab, [128, 128], seed
                    )

        # 5) 子集拼接探针：CA1/CA2 的 CLS 拼接、Feature 拼接（ALL 已在 stage_ridge）
        if s in CA_TOKEN_STAGES:
            raw_cls = raw_s[:, :8, :].reshape(N_QUERY, -1)
            raw_feat = raw_s[:, 8:8 + C, :].reshape(N_QUERY, -1)
            run["aggregates"][s] = {
                "CLS_all": ridge_probe_arrays(raw_cls, ab, tr_idx, te_idx),
                "FEAT_all": ridge_probe_arrays(raw_feat, ab, tr_idx, te_idx),
            }
        elif s == "CA3":
            run["aggregates"][s] = {"CLS_all": run["stage_ridge"][s]["ab"]}
        tm["token"] += time.time() - _ts

    # 6) Fingerprint 关闭对照（C=3）：逐阶段 Ridge(ab,z) + token 线性
    _ts = time.time()
    model_off = TabPFNRegressor(
        model_path=str(MODEL_PATH), device="cuda", random_state=SEED_MODEL,
        n_estimators=1, inference_config={"FINGERPRINT_FEATURE": False},
    )
    model_off.fit(d["X_ctx"], d["y_ctx"])
    acts_off, pred_off = capture_raw_activations(model_off, d["X_qry"])
    predict_r2_off = float(1 - ((pred_off - z) ** 2).sum() / ((z - z.mean()) ** 2).sum())
    predict_mse_off = float(np.mean((pred_off - z) ** 2))
    fp_off = {
        "predict_r2": predict_r2_off,
        "predict_mse": predict_mse_off,
        "stage_ridge": {},
        "token_linear": {},
    }
    C_off = acts_off["FD1"].shape[1]
    for s in STAGES:
        raw_s = acts_off[s]
        X_all = raw_s.reshape(N_QUERY, -1)
        Xtr_c, Xte_c = standardize_split(X_all, tr_idx, te_idx)
        U, S, Vt = np.linalg.svd(Xtr_c, full_matrices=False)
        fp_off["stage_ridge"][s] = {
            "ab": ridge_eval_from_svd(U, S, Vt, Xte_c, ab[tr_idx], ab[te_idx]),
            "z": ridge_eval_from_svd(U, S, Vt, Xte_c, z[tr_idx], z[te_idx]),
        }
        labels = token_labels(s, C_off)
        if labels:
            assert raw_s.shape[1] == len(labels), (s, raw_s.shape, labels)
            fp_off["token_linear"][s] = {}
            for ti, tname in enumerate(labels):
                fp_off["token_linear"][s][tname] = ridge_probe_arrays(
                    raw_s[:, ti, :], ab, tr_idx, te_idx
                )
    run["fp_off"] = fp_off
    tm["fp_off"] += time.time() - _ts
    run["timings"] = {k: round(v, 3) for k, v in tm.items()}
    return run


def raw_input_baselines(seed: int):
    d = make_data(seed)
    tr_idx, te_idx = make_split(seed)
    a, b, c, y = d["a"], d["b"], d["c"], d["ab"]
    sets = {
        "raw_linear": np.stack([a, b, c], axis=1),
        "raw_quad_no_ab": np.stack([a, b, c, a * a, b * b, c * c, a * c, b * c], axis=1),
        "raw_quad_with_ab": np.stack(
            [a, b, c, a * a, b * b, c * c, a * b, a * c, b * c], axis=1
        ),
    }
    out = {}
    for name, F in sets.items():
        Xtr_c, Xte_c = standardize_split(F, tr_idx, te_idx)
        out[name] = ols_eval(Xtr_c, Xte_c, y[tr_idx], y[te_idx])
    return out


def summarize(arr) -> dict:
    a = np.asarray(arr, dtype=np.float64)
    n = len(a)
    mean = float(a.mean())
    sd = float(a.std(ddof=1)) if n > 1 else 0.0
    half = float(stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n)) if n > 1 else 0.0
    return {
        "n": n, "mean": mean, "std": sd, "ci95_half": half,
        "ci95": [mean - half, mean + half],
        "median": float(np.median(a)),
        "q25": float(np.percentile(a, 25)), "q75": float(np.percentile(a, 75)),
        "min": float(a.min()), "max": float(a.max()),
    }


def build_summaries(runs, raw_runs):
    S = {}
    S["predict"] = {
        "r2": summarize([r["predict_r2"] for r in runs]),
        "mse": summarize([r["predict_mse"] for r in runs]),
        "predict_seconds_mean": float(np.mean([r["predict_seconds"] for r in runs])),
        "fp_off_r2": summarize([r["fp_off"]["predict_r2"] for r in runs]),
        "fp_off_mse": summarize([r["fp_off"]["predict_mse"] for r in runs]),
    }
    S["stage_ridge"] = {}
    for s in STAGES:
        S["stage_ridge"][s] = {}
        for tgt in TARGETS:
            S["stage_ridge"][s][tgt] = summarize(
                [r["stage_ridge"][s][tgt]["r2"] for r in runs]
            )
            S["stage_ridge"][s][tgt]["mse_mean"] = float(np.mean(
                [r["stage_ridge"][s][tgt]["mse"] for r in runs]
            ))
            S["stage_ridge"][s][tgt]["alpha_list"] = [
                r["stage_ridge"][s][tgt]["alpha"] for r in runs
            ]
    mlp_runs = [r for r in runs if "mlp_1h" in r["complexity"][STAGES[0]]]
    S["complexity"] = {}
    methods = ["ols", "ridge_weak", *MLP_HIDDENS.keys()]
    # 有 MLP 时，复杂度面板的所有方法都只用同一批 MLP seeds，保证配对可比。
    comp_runs = mlp_runs if mlp_runs else runs
    for s in STAGES:
        S["complexity"][s] = {}
        S["complexity"][s]["ridge"] = summarize(
            [r["stage_ridge"][s]["ab"]["r2"] for r in comp_runs]
        )
        for m in methods:
            if m in comp_runs[0]["complexity"][s]:
                S["complexity"][s][m] = summarize(
                    [r["complexity"][s][m]["r2"] for r in comp_runs]
                )
    S["dimension"] = {}
    for s in STAGES:
        S["dimension"][s] = {}
        S["dimension"][s]["original"] = S["stage_ridge"][s]["ab"]
        for k in PCA_RANKS:
            S["dimension"][s][f"pca_{k}"] = summarize(
                [r["dimension"][s][f"pca_{k}"]["r2"] for r in runs]
            )
        for k in RP_DIMS:
            S["dimension"][s][f"rp_{k}"] = summarize(
                [r["dimension"][s][f"rp_{k}"]["r2"] for r in runs]
            )
            rep_stds = []
            for r in runs:
                reps = r["dimension"][s][f"rp_{k}"]["r2_reps"]
                rep_stds.append(float(np.std(reps)))
            S["dimension"][s][f"rp_{k}"]["rep_std_mean"] = float(np.mean(rep_stds))
    S["token_linear"] = {}
    for s in STAGES:
        labels = token_labels(s, 4)
        if labels:
            S["token_linear"][s] = {
                t: summarize([r["token_linear"][s][t]["r2"] for r in runs])
                for t in labels
            }
    S["token_mlp_2h"] = {}
    if mlp_runs:
        for s in STAGES:
            labels = token_labels(s, 4)
            if labels:
                S["token_mlp_2h"][s] = {
                    t: summarize([r["token_mlp_2h"][s][t]["r2"] for r in mlp_runs])
                    for t in labels
                }
    S["aggregates"] = {}
    for s in ["CA1", "CA2", "CA3"]:
        S["aggregates"][s] = {}
        if s in ["CA1", "CA2"]:
            for key in ["CLS_all", "FEAT_all"]:
                S["aggregates"][s][key] = summarize(
                    [r["aggregates"][s][key]["r2"] for r in runs]
                )
            S["aggregates"][s]["ALL"] = S["stage_ridge"][s]["ab"]
        else:
            S["aggregates"][s]["CLS_all"] = S["stage_ridge"][s]["ab"]
    S["fp_off_stage"] = {}
    for s in STAGES:
        S["fp_off_stage"][s] = {
            tgt: summarize(
                [r["fp_off"]["stage_ridge"][s][tgt]["r2"] for r in runs]
            )
            for tgt in ["ab", "z"]
        }
    S["fp_off_token_linear"] = {}
    for s in STAGES:
        labels = token_labels(s, 3)
        if labels:
            S["fp_off_token_linear"][s] = {
                t: summarize([r["fp_off"]["token_linear"][s][t]["r2"] for r in runs])
                for t in labels
            }
    # 配对相邻阶段差异（ab, Ridge）
    S["paired_diffs"] = {}
    for i in range(len(STAGES) - 1):
        a_stage, b_stage = STAGES[i], STAGES[i + 1]
        xa = np.array([r["stage_ridge"][a_stage]["ab"]["r2"] for r in runs])
        xb = np.array([r["stage_ridge"][b_stage]["ab"]["r2"] for r in runs])
        diff = xb - xa
        tt = stats.ttest_rel(xb, xa)
        S["paired_diffs"][f"{a_stage}->{b_stage}"] = {
            "diff_mean": float(diff.mean()),
            "diff_std": float(diff.std(ddof=1)),
            "diff_ci95": summarize(diff)["ci95"],
            "t_stat": float(tt.statistic),
            "p_value": float(tt.pvalue),
            "frac_positive": float(np.mean(diff > 0)),
        }
    S["raw_baselines"] = {}
    for name in ["raw_linear", "raw_quad_no_ab", "raw_quad_with_ab"]:
        S["raw_baselines"][name] = summarize(
            [r[name]["r2"] for r in raw_runs]
        )
    return S


# ----------------------------- Figures -----------------------------
INK, MUTED, GRID = "#172033", "#667085", "#E5EAF0"
BLUE, TEAL, AMBER, CORAL, PURPLE, GREEN = (
    "#3568C0", "#21867A", "#D58A27", "#CF5C5C", "#8064A2", "#3C8D4F"
)


def _style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial"],
        "axes.unicode_minus": False,
        "font.size": 9.5,
        "axes.labelsize": 10,
        "axes.titlesize": 11,
        "legend.fontsize": 8.3,
        "figure.dpi": 120,
    })


def _clean_ax(a, grid_axis="y"):
    a.spines[["top", "right"]].set_visible(False)
    if grid_axis:
        a.grid(axis=grid_axis, color=GRID, lw=0.7)
        a.set_axisbelow(True)


def _plot_stage_curves(ax, summary_dict, target, color, label, marker="o", ls="-"):
    x = np.arange(len(STAGES))
    m = np.array([summary_dict[s][target]["mean"] for s in STAGES])
    h = np.array([summary_dict[s][target]["ci95_half"] for s in STAGES])
    ax.plot(x, m, marker=marker, ls=ls, color=color, lw=1.8, ms=4, label=label)
    ax.fill_between(x, m - h, m + h, color=color, alpha=0.13, lw=0)
    ax.set_xticks(x, STAGES, rotation=55, ha="right")


def make_figures(runs, summary, out_dir: Path, tag: str = ""):
    _style()
    x = np.arange(len(STAGES))

    # ---- 图 1：阶段级主结果 + fingerprint 消融 ----
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(13.0, 4.6), constrained_layout=True)
    for a in (ax, bx):
        _clean_ax(a)
        a.axhline(0, color="#9AA4B2", lw=1, ls=":")
        a.set_ylim(-0.12, 1.05)
        a.set_ylabel("Linear probe test R² (mean ± 95% CI)")
        a.axvspan(-0.5, 6.5, color="#F4F7FB", zorder=0)
        a.axvspan(6.5, 16.5, color="#FFF9EF", zorder=0)
    _plot_stage_curves(ax, summary["stage_ridge"], "ab", BLUE, "a·b (Ridge)")
    _plot_stage_curves(ax, summary["stage_ridge"], "z", CORAL, "z (Ridge)")
    _plot_stage_curves(ax, summary["stage_ridge"], "ab_shuffled", MUTED, "shuffled a·b (control)")
    ax.set_xlabel("Activation stage (forward order)")
    ax.set_title(f"(a) Stage-level linear probes ({summary['stage_ridge']['E0']['ab']['n']} seeds)")
    ax.legend(frameon=False, loc="upper left")
    ax.text(2.8, 1.015, "Before column agg.", ha="center", va="bottom", color=MUTED, fontsize=8)
    ax.text(11.5, 1.015, "ICL (L0–L8 and LN)", ha="center", va="bottom", color=MUTED, fontsize=8)

    _plot_stage_curves(bx, summary["stage_ridge"], "ab", BLUE, "fingerprint ON (C=4)")
    _plot_stage_curves(bx, summary["fp_off_stage"], "ab", GREEN, "fingerprint OFF (C=3)", marker="s", ls="--")
    bx.set_xlabel("Activation stage (forward order)")
    bx.set_title("(b) Fingerprint feature ablation (a·b)")
    bx.legend(frameon=False, loc="upper left")
    bx.text(2.6, 0.06, "FD1: 1/20 seed extreme extrapolation R²=−3.64;\nmean pulled to 0.23 (median 0.44)",
            fontsize=7.6, color=MUTED, ha="left", va="bottom")
    fig.savefig(out_dir / f"fig_ab_v2_stages{tag}.png", dpi=260, bbox_inches="tight")
    plt.close(fig)

    # ---- 图 2：Token-level ----
    fig, axes = plt.subplots(2, 2, figsize=(12.8, 8.6), constrained_layout=True)
    ax1, ax2, ax3, ax4 = axes.ravel()

    # (a) E0/FD 单 token 线性
    _clean_ax(ax1)
    fd_colors = {"E0": MUTED, "FD1": AMBER, "FD2": TEAL, "FD3": BLUE}
    tok_labels_4 = ["col0\n{a,c,fp}", "col1\n{a,b,c}", "col2\n{a,b,fp}", "col3\n{b,c,fp}"]
    for s in FD_STAGES:
        m = [summary["token_linear"][s][f"col{i}"]["mean"] for i in range(4)]
        h = [summary["token_linear"][s][f"col{i}"]["ci95_half"] for i in range(4)]
        ax1.errorbar(np.arange(4), m, yerr=h, marker="o", ms=4.5, lw=1.7,
                     color=fd_colors[s], label=s, capsize=2.5)
    ax1.set_xticks(np.arange(4), tok_labels_4)
    ax1.set_ylim(-0.08, 1.05)
    ax1.set_ylabel("Linear probe test R²")
    ax1.set_title("(a) E0/FD: linear probe per column token (a·b)")
    ax1.legend(frameon=False, ncol=4, loc="upper left")

    # (b) E0/FD 单 token MLP(2h)
    _clean_ax(ax2)
    if "token_mlp_2h" in summary and summary["token_mlp_2h"]:
        for s in FD_STAGES:
            m = [summary["token_mlp_2h"][s][f"col{i}"]["mean"] for i in range(4)]
            h = [summary["token_mlp_2h"][s][f"col{i}"]["ci95_half"] for i in range(4)]
            ax2.errorbar(np.arange(4), m, yerr=h, marker="o", ms=4.5, lw=1.7,
                         color=fd_colors[s], label=s, capsize=2.5)
    ax2.set_xticks(np.arange(4), tok_labels_4)
    ax2.set_ylim(-0.08, 1.05)
    ax2.set_ylabel("MLP(2-hidden, 128) probe test R²")
    ax2.set_title("(b) E0/FD: nonlinear probe per column token (a·b)")
    ax2.legend(frameon=False, ncol=4, loc="upper left")

    # (c) CA token 线性
    _clean_ax(ax3)
    ca_colors = {"CA1": AMBER, "CA2": TEAL, "CA3": BLUE}
    pos = np.arange(12)
    labels_ca = [f"CLS{i}" for i in range(8)] + ["col0", "col1", "col2", "col3"]
    for s in ["CA1", "CA2"]:
        m = [summary["token_linear"][s][t]["mean"] for t in labels_ca]
        h = [summary["token_linear"][s][t]["ci95_half"] for t in labels_ca]
        ax3.errorbar(pos, m, yerr=h, marker="o", ms=4, lw=1.6,
                     color=ca_colors[s], label=s, capsize=2.2)
    m3 = [summary["token_linear"]["CA3"][f"CLS{i}"]["mean"] for i in range(8)]
    h3 = [summary["token_linear"]["CA3"][f"CLS{i}"]["ci95_half"] for i in range(8)]
    ax3.errorbar(pos[:8], m3, yerr=h3, marker="s", ms=4, lw=1.6,
                 color=ca_colors["CA3"], label="CA3 (CLS only)", capsize=2.2)
    ax3.set_xticks(pos, labels_ca, rotation=35, ha="right")
    ax3.set_ylim(0, 1.05)
    ax3.set_ylabel("Linear probe test R²")
    ax3.set_title("(c) CA: linear probe per token (a·b)")
    ax3.legend(frameon=False, loc="lower right")

    # (d) CA 子集拼接对比
    _clean_ax(ax4)
    bar_x = np.array([0, 1, 2])
    width = 0.25
    sets = ["CLS_all", "FEAT_all", "ALL"]
    set_labels = ["8 CLS concat", "Feature tokens concat", "All tokens concat"]
    set_colors = [BLUE, AMBER, TEAL]
    ca_stages_all = ["CA1", "CA2", "CA3"]
    for j, (key, lab, col) in enumerate(zip(sets, set_labels, set_colors)):
        vals, errs = [], []
        for s in ca_stages_all:
            agg = summary["aggregates"][s]
            if key in agg and (s != "CA3" or key in ("CLS_all", "ALL")):
                vals.append(agg[key]["mean"])
                errs.append(agg[key]["ci95_half"])
            else:
                vals.append(np.nan)
                errs.append(0)
        ax4.bar(bar_x + (j - 1) * width, vals, width, yerr=errs, capsize=2.5,
                color=col, alpha=0.88, label=lab, error_kw={"lw": 1.0})
    ax4.set_xticks(bar_x, ca_stages_all)
    ax4.set_ylim(0, 1.05)
    ax4.set_ylabel("Ridge probe test R²")
    ax4.set_title("(d) CA: token subsets vs all tokens (a·b)")
    ax4.legend(frameon=False, loc="lower right")
    fig.savefig(out_dir / f"fig_ab_v2_token{tag}.png", dpi=260, bbox_inches="tight")
    plt.close(fig)

    # ---- 图 3：控制实验 ----
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 8.8), constrained_layout=True)
    ax1, ax2, ax3, ax4 = axes.ravel()

    # (a) Probe 复杂度
    _clean_ax(ax1)
    comp_styles = [
        ("ridge", "Ridge (LOOCV α)", BLUE, "o", "-"),
        ("ols", "OLS", CORAL, "s", "--"),
        ("ridge_weak", "Weak Ridge (α=1e-2)", AMBER, "^", ":"),
        ("mlp_1h", "MLP 1-hidden", TEAL, "o", "-"),
        ("mlp_2h", "MLP 2-hidden", PURPLE, "s", "-"),
        ("mlp_3h", "MLP 3-hidden", GREEN, "^", "-"),
    ]
    for key, label, col, mk, ls in comp_styles:
        if key not in summary["complexity"][STAGES[0]]:
            continue
        m = np.array([summary["complexity"][s][key]["mean"] for s in STAGES])
        h = np.array([summary["complexity"][s][key]["ci95_half"] for s in STAGES])
        if key == "ols":
            # CA1/CA2 的 OLS 在 p≈n 的 1536 维激活上发散（R²≈-53 / -211），
            # 画进 ±1 坐标系会拉出竖直假线；略去这些点并在图中注明。
            bad = m < -1.0
            m = np.where(bad, np.nan, m)
            h = np.where(bad, np.nan, h)
        ax1.plot(x, m, marker=mk, ls=ls, ms=3.3, lw=1.3, color=col, label=label)
        ax1.fill_between(x, np.array(m) - np.array(h), np.array(m) + np.array(h),
                         color=col, alpha=0.08, lw=0)
        if key == "ols":
            ax1.text(5.3, 0.04, "OLS diverges at CA1/CA2\n(R²≈−53 / −211, omitted)",
                     fontsize=7.3, color=CORAL, ha="left", va="bottom")
    ax1.set_xticks(x, STAGES, rotation=55, ha="right")
    ax1.set_ylim(-0.1, 1.05)
    ax1.axhline(0, color="#9AA4B2", lw=0.8, ls=":")
    ax1.set_ylabel("Probe test R² (a·b)")
    ax1.set_title("(a) Probe complexity comparison")
    ax1.legend(frameon=False, ncol=2, loc="upper left", fontsize=7.5)

    # (b) 维度控制
    _clean_ax(ax2)
    dim_styles = [
        ("original", "Original-dim Ridge", BLUE, "-", "o"),
        ("pca_256", "PCA-256", TEAL, "-", "s"),
        ("rp_256", "Random projection-256 (avg of 3)", PURPLE, "--", "s"),
        ("pca_128", "PCA-128", AMBER, "-", "^"),
    ]
    for key, label, col, ls, mk in dim_styles:
        if key not in summary["dimension"][STAGES[0]]:
            continue
        m = [summary["dimension"][s][key]["mean"] for s in STAGES]
        h = [summary["dimension"][s][key]["ci95_half"] for s in STAGES]
        ax2.plot(x, m, ls=ls, marker=mk, ms=3.3, lw=1.4, color=col, label=label)
        ax2.fill_between(x, np.array(m) - np.array(h), np.array(m) + np.array(h),
                         color=col, alpha=0.07, lw=0)
    ax2.set_xticks(x, STAGES, rotation=55, ha="right")
    ax2.set_ylim(-0.1, 1.05)
    ax2.axhline(0, color="#9AA4B2", lw=0.8, ls=":")
    ax2.set_ylabel("Probe test R² (a·b)")
    ax2.set_title("(b) Dimension control: original vs PCA 128/256 and random projection 256")
    ax2.legend(frameon=False, loc="upper left", fontsize=7.5)

    # (c) Fingerprint 消融
    _clean_ax(ax3)
    _plot_stage_curves(ax3, summary["stage_ridge"], "ab", BLUE, "fingerprint ON (C=4)")
    _plot_stage_curves(ax3, summary["fp_off_stage"], "ab", GREEN,
                       "fingerprint OFF (C=3)", marker="s", ls="--")
    ax3.set_ylim(-0.05, 1.05)
    ax3.axhline(0, color="#9AA4B2", lw=0.8, ls=":")
    ax3.set_xlabel("Activation stage (forward order)")
    ax3.set_ylabel("Ridge test R² (a·b)")
    ax3.set_title("(c) Fingerprint feature ablation (a·b)")
    ax3.legend(frameon=False, loc="upper left")

    # (d) 原始输入基线
    _clean_ax(ax4)
    order = ["raw_linear", "raw_quad_no_ab", "raw_quad_with_ab"]
    labels = ["[a,b,c]\nlinear", "[a,b,c,a²,b²,c²,\nac,bc] (no ab)", "All quadratic\n(with ab, trivial)"]
    vals = [summary["raw_baselines"][k]["mean"] for k in order]
    errs = [summary["raw_baselines"][k]["ci95_half"] for k in order]
    bars = ax4.bar(np.arange(3), vals, 0.55, yerr=errs, capsize=3,
                   color=[MUTED, AMBER, BLUE], alpha=0.88,
                   error_kw={"lw": 1.0})
    ax4.set_xticks(np.arange(3), labels)
    ax4.set_ylim(-0.08, 1.08)
    ax4.axhline(0, color="#9AA4B2", lw=0.8, ls=":")
    ax4.set_ylabel("OLS test R² (target a·b)")
    ax4.set_title("(d) Raw-input baselines (OLS, target a·b)")
    for b, v in zip(bars, vals):
        ax4.text(b.get_x() + b.get_width() / 2, v + 0.03, f"{v:.3f}",
                 ha="center", va="bottom", fontsize=8.5, color=INK)
    fig.savefig(out_dir / f"fig_ab_v2_controls{tag}.png", dpi=260, bbox_inches="tight")
    plt.close(fig)


def print_table(summary):
    print("\n=== Stage Ridge R²(ab, z) mean ± std (95% CI half) ===")
    for s in STAGES:
        a = summary["stage_ridge"][s]["ab"]
        z = summary["stage_ridge"][s]["z"]
        print(f"{s:>4s}  ab={a['mean']:.3f}±{a['std']:.3f} (±{a['ci95_half']:.3f} CI)   "
              f"z={z['mean']:.3f}±{z['std']:.3f}   控制_ab={summary['stage_ridge'][s]['ab_shuffled']['mean']:.3f}")
    print("\n=== Token-level linear R²(ab) ===")
    for s, d in summary["token_linear"].items():
        parts = "  ".join(f"{k}={v['mean']:.3f}±{v['ci95_half']:.3f}" for k, v in d.items())
        print(f"{s:>4s}: {parts}")
    print("\n=== Fingerprint OFF stage R²(ab) ===")
    print("  ".join(f"{s}={summary['fp_off_stage'][s]['ab']['mean']:.3f}" for s in STAGES))
    print("\n=== Raw baselines ===")
    for k, v in summary["raw_baselines"].items():
        print(f"{k}: {v['mean']:.4f} ± {v['std']:.4f} (CI ±{v['ci95_half']:.4f})")
    print("\n=== Predict R² ===")
    print(f"fp ON : {summary['predict']['r2']['mean']:.5f} ± {summary['predict']['r2']['std']:.5f}")
    print(f"fp OFF: {summary['predict']['fp_off_r2']['mean']:.5f} ± {summary['predict']['fp_off_r2']['std']:.5f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--mlp-seeds", type=int, default=10,
                    help="前多少个 DGP seed 上跑 MLP 探针对照（默认 10）")
    ap.add_argument("--tag", type=str, default="")
    ap.add_argument("--no-mlp", action="store_true")
    args = ap.parse_args()
    t0 = time.time()

    runs = []
    for seed in range(args.seeds):
        ts = time.time()
        use_mlp = (not args.no_mlp) and (seed < args.mlp_seeds)
        print(f"[seed {seed}] running improved probes (mlp={use_mlp}) ...", flush=True)
        r = run_seed(seed, use_mlp=use_mlp)
        print(f"  done in {time.time() - ts:.1f}s; predict_r2={r['predict_r2']:.4f}; "
              f"ab E0={r['stage_ridge']['E0']['ab']['r2']:.3f}, "
              f"FD1={r['stage_ridge']['FD1']['ab']['r2']:.3f}, "
              f"CA2={r['stage_ridge']['CA2']['ab']['r2']:.3f}, "
              f"L7={r['stage_ridge']['L7']['ab']['r2']:.3f}, "
              f"LN={r['stage_ridge']['LN']['ab']['r2']:.3f}", flush=True)
        runs.append(r)

    raw_runs = [raw_input_baselines(seed) for seed in range(args.seeds)]
    summary = build_summaries(runs, raw_runs)

    summary_out = {
        "config": {
            "model": str(MODEL_PATH),
            "model_version": "TabPFN-3.5-fast (20260909 safetensors)",
            "estimator": "TabPFNRegressor(n_estimators=1, random_state=42, device='cuda')",
            "n_context": N_CONTEXT, "n_query": N_QUERY,
            "probe_test_frac": PROBE_TEST_FRAC,
            "n_seeds": args.seeds,
            "n_mlp_seeds": 0 if args.no_mlp else min(args.seeds, args.mlp_seeds),
            "data": "a,b,c iid N(0,1); z=a*b+c",
            "probe": "ridge linear probe, per-stage SVD, alpha by closed-form LOOCV on probe-train",
            "mlp_probe": "1/2/3 hidden layers, widths 128, GELU, AdamW(lr=3e-3, wd=1e-2), "
                         "internal 15% validation split for early stopping; test untouched",
            "dimension_control": "PCA to 128/256 dims and Gaussian random projection to 256 dims "
                                 f"({PROJ_SEEDS} projection seeds), Ridge with LOOCV alpha",
            "fingerprint_ablation": "FINGERPRINT_FEATURE True (C=4) vs False (C=3)",
            "stages": STAGES,
            "feature_token_semantics_note": (
                "默认 FEATURE_SHIFT_METHOD='shuffle'（random_state=42）会置换模型内部列顺序；"
                "下列 token 语义由 hook 实测（与 raw a,b,c 的相关系数）得到。"
            ),
            "feature_token_semantics_fp_on": {
                "internal_x_BRiC_order": ["fp", "c", "a", "b"],
                "col0": "{a,c,fp} (missing b)",
                "col1": "{a,b,c} (missing fp)",
                "col2": "{a,b,fp} (missing c)",
                "col3": "{b,c,fp} (missing a)",
            },
            "feature_token_semantics_fp_off_C3": {
                "internal_x_BRiC_order": ["c", "a", "b"],
                "col0": "{a,b} (missing c)",
                "col1": "{b,c} (missing a)",
                "col2": "{a,c} (missing b)",
            },
            "token_shapes_fp_on": {
                "E0/FD1-3": [4, 128], "CA1/CA2": [12, 128], "CA3": [8, 128],
                "L0..LN": [1024],
            },
            "elapsed_seconds": time.time() - t0,
        },
        "summary": summary,
        "runs": runs,
        "raw_runs": raw_runs,
    }
    out_json = OUT / f"probe_ab_v2{args.tag}_results.json"
    out_json.write_text(json.dumps(summary_out, ensure_ascii=False, indent=2), encoding="utf-8")
    make_figures(runs, summary, OUT, tag=args.tag)
    print_table(summary)
    print(f"\nsaved: {out_json}")
    print(f"figures: fig_ab_v2_stages{args.tag}.png, fig_ab_v2_token{args.tag}.png, "
          f"fig_ab_v2_controls{args.tag}.png")


if __name__ == "__main__":
    main()
