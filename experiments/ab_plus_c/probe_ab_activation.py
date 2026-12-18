# -*- coding: utf-8 -*-
"""在 TabPFN-3.5-fast 上做逐层线性探针：从激活中恢复中间积 a·b。

实验对应 Gupta (2026) "TabPFN Through The Looking Glass" 的中间量
（intermediary）探针，但模型换成本机 tabpfn==10.3.0 加载的
tabpfn-v3.5-fast-20260909.safetensors（8 个 ICL block，n_estimators=1）。

数据：a,b,c iid N(0,1)，z = a*b + c。
对每个随机种子：
  1. 用 512 条上下文样本拟合 TabPFNRegressor；
  2. 对同一批 2048 条查询样本做一次 predict，同时用 forward hook 抓取
     各阶段的逐行激活（训练行 + 查询行拼在一个前向里）；
  3. 只取查询行激活，随机切成 probe-train(1536) / probe-test(512)；
  4. 对每个阶段、每个目标量（a*b、z、a、b、c、打乱的 a*b）拟合脊回归
     线性探针（alpha 由 probe-train 上的闭式 LOOCV 选择），报告 probe-test
     的 R² 与 MSE；
  5. 跨 5 个种子汇总均值/标准差，并画出 R² 随阶段变化图。

运行：python probe_ab_activation.py
"""
from __future__ import annotations

import os
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from tabpfn import TabPFNRegressor

MODEL_PATH = Path(os.environ.get("TABPFN_MODEL_PATH", "tabpfn-v3.5-fast-20260909.safetensors")).expanduser().resolve()
OUT = Path(__file__).resolve().parent

SEED_MODEL = 42
N_CONTEXT = 512
N_QUERY = 2048
PROBE_TEST_FRAC = 0.25
N_SEEDS = 5

# 按模型前向顺序排列；名字里 E/FD/CA/L/LN 分别对应
# 单元嵌入 / 特征分布嵌入 / 列聚合器 / ICL block / 输出归一化。
STAGES = [
    "E0",              # x_embed 输出：(R, 4, 128)
    "FD1", "FD2", "FD3",  # feature_distribution_embedder 3 层输出：(R, 4, 128)
    "CA1", "CA2",      # column_aggregator blocks[0..1] 输出：(R, 12, 128)
    "CA3",             # column_aggregator 最后 cross-attn + out_ln：(R, 8, 128)
    "L0",              # icl_blocks[0] 输入（列聚合展平 + 训练行 y 嵌入）：(R, 1024)
    "L1", "L2", "L3", "L4", "L5", "L6", "L7", "L8",  # 8 个 ICL block 输出
    "LN",              # output_norm 输出
]
TARGETS = ["ab", "z", "a", "b", "c", "ab_shuffled"]
ALPHAS = np.logspace(-5, 4, 19)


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


def _take_query(t: torch.Tensor, n_ctx: int, expected_rows: int) -> np.ndarray:
    """把 hook 抓到的 (1, R, ...) 张量取查询行并展平为 (n_query, D)。"""
    assert t.shape[0] == 1, f"unexpected batch dim for single estimator: {tuple(t.shape)}"
    assert t.shape[1] == n_ctx + expected_rows, (
        f"hook saw {t.shape[1]} rows, expected {n_ctx + expected_rows} "
        "(possible chunked forward)"
    )
    q = t[0, n_ctx:].detach().float().cpu()
    return q.reshape(q.shape[0], -1).numpy()


def capture_activations(model: TabPFNRegressor, X_qry: np.ndarray):
    """对一次 predict 抓取所有阶段的查询行激活，返回 {stage: [n_query, D]}。"""
    arch = model.model_
    n_query = len(X_qry)
    raw: dict[str, list[torch.Tensor]] = {s: [] for s in STAGES}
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
    for i in range(2):  # blocks[2] 走 forward_cross，不通过 __call__，用 out_ln 捕获 CA3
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
        acts[s] = _take_query(calls[0], N_CONTEXT, n_query)
    return acts, np.asarray(pred, dtype=np.float64)


def ridge_probe_all_targets(X: np.ndarray, targets: dict[str, np.ndarray], seed: int):
    """对一个阶段、一个种子的激活做脊回归探针；返回 {target: metrics}."""
    n = len(X)
    rng = np.random.default_rng(5000 + seed)
    perm = rng.permutation(n)
    n_test = int(round(n * PROBE_TEST_FRAC))
    te_idx, tr_idx = perm[:n_test], perm[n_test:]

    Xtr = X[tr_idx].astype(np.float64)
    Xte = X[te_idx].astype(np.float64)
    mu = Xtr.mean(axis=0, keepdims=True)
    Xtr_c = Xtr - mu
    Xte_c = Xte - mu
    scale = float(np.sqrt((Xtr_c ** 2).mean())) + 1e-12
    Xtr_c /= scale
    Xte_c /= scale

    # 一次 SVD 复用于该阶段所有目标量
    U, S, Vt = np.linalg.svd(Xtr_c, full_matrices=False)
    lam = S ** 2
    U2 = U ** 2

    out = {}
    for name, y in targets.items():
        ytr, yte = y[tr_idx], y[te_idx]
        mu_y = float(ytr.mean())
        yc = ytr - mu_y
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
        yhat_te = mu_y + Xte_c @ w
        sse = float(np.sum((yte - yhat_te) ** 2))
        sst = float(np.sum((yte - yte.mean()) ** 2))
        r2 = 1.0 - sse / sst
        mse = sse / len(yte)
        out[name] = {
            "r2": float(r2),
            "mse": float(mse),
            "alpha": best_alpha,
            "loo_mse": float(best_loo),
        }
    return out


def run_seed(seed: int):
    d = make_data(seed)
    model = TabPFNRegressor(
        model_path=str(MODEL_PATH), device="cuda", random_state=SEED_MODEL,
        n_estimators=1,
    )
    model.fit(d["X_ctx"], d["y_ctx"])
    t0 = time.time()
    acts, pred = capture_activations(model, d["X_qry"])
    elapsed = time.time() - t0

    # 预测冒烟指标
    z = d["z"]
    pred_r2 = float(1 - ((pred - z) ** 2).sum() / ((z - z.mean()) ** 2).sum())
    pred_mse = float(np.mean((pred - z) ** 2))

    # 打乱目标对照：把 ab 的查询行标签随机置换（用每个阶段相同置换）
    rng_sh = np.random.default_rng(9000 + seed)
    ab_shuffled = d["ab"][rng_sh.permutation(len(d["ab"]))]
    targets = {
        "ab": d["ab"], "z": d["z"], "a": d["a"], "b": d["b"], "c": d["c"],
        "ab_shuffled": ab_shuffled,
    }

    res = {"seed": seed, "predict_r2": pred_r2, "predict_mse": pred_mse,
           "predict_seconds": elapsed, "probe": {}}
    for s in STAGES:
        res["probe"][s] = ridge_probe_all_targets(acts[s], targets, seed)
    return res


def make_figure(summary: dict, path: Path):
    stages = STAGES
    x = np.arange(len(stages))
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial"],
        "axes.unicode_minus": False,
        "font.size": 9.5,
        "axes.labelsize": 10,
        "axes.titlesize": 11,
        "legend.fontsize": 8.5,
    })
    INK, MUTED, GRID = "#172033", "#667085", "#E5EAF0"
    BLUE, TEAL, AMBER, CORAL, PURPLE = "#3568C0", "#21867A", "#D58A27", "#CF5C5C", "#8064A2"

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12.4, 4.5),
                                 sharey=True, constrained_layout=True)
    for a in (ax, bx):
        a.spines[["top", "right"]].set_visible(False)
        a.grid(axis="y", color=GRID, lw=0.7)
        a.set_axisbelow(True)
        a.axhline(0, color="#9AA4B2", lw=1, ls=":")
        a.set_xticks(x, stages, rotation=60, ha="right")
        a.set_xlabel("Activation stage (forward order)")
        a.axvspan(-0.5, 6.5, color="#F4F7FB", zorder=0)   # 列聚合前
        a.axvspan(6.5, 16.5, color="#FFF9EF", zorder=0)    # L0–L8 与 LN
    ax.set_ylabel("Linear probe test R²")
    ax.set_ylim(-0.12, 1.05)

    # 左：中间积与最终答案
    for tgt, color, label in [
        ("ab", BLUE, "a·b (intermediate product)"),
        ("z", CORAL, "z = a·b + c (answer)"),
        ("ab_shuffled", MUTED, "shuffled a·b (control)"),
    ]:
        m = np.array([summary["stages"][s][tgt]["r2_mean"] for s in stages])
        sd = np.array([summary["stages"][s][tgt]["r2_std"] for s in stages])
        ax.plot(x, m, "o-", color=color, lw=1.8, ms=4, label=label)
        ax.fill_between(x, m - sd, m + sd, color=color, alpha=0.12, lw=0)
    ax.set_title("Intermediate product and final answer")
    ax.legend(frameon=False, loc="upper left")

    # 右：原始输入特征
    for tgt, color, label in [
        ("a", BLUE, "input a"),
        ("b", TEAL, "input b"),
        ("c", AMBER, "input c"),
    ]:
        m = np.array([summary["stages"][s][tgt]["r2_mean"] for s in stages])
        sd = np.array([summary["stages"][s][tgt]["r2_std"] for s in stages])
        bx.plot(x, m, "s-", color=color, lw=1.8, ms=4, label=label)
        bx.fill_between(x, m - sd, m + sd, color=color, alpha=0.12, lw=0)
    bx.set_title("Raw input features (control)")
    bx.legend(frameon=False, loc="lower right")

    # 区域标注
    for a in (ax, bx):
        a.text(2.8, 1.015, "Before column agg.", ha="center", va="bottom", color=MUTED, fontsize=8)
        a.text(11.5, 1.015, "ICL (L0–L8 and LN)", ha="center", va="bottom", color=MUTED, fontsize=8)
    fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def main():
    t0 = time.time()
    runs = []
    for seed in range(N_SEEDS):
        print(f"[seed {seed}] fitting and probing ...", flush=True)
        r = run_seed(seed)
        print(f"  predict R2={r['predict_r2']:.4f}, "
              f"ab R2 by stage: " + ", ".join(
                  f"{s}={r['probe'][s]['ab']['r2']:.3f}" for s in STAGES), flush=True)
        runs.append(r)

    # 汇总
    summary = {
        "config": {
            "model": str(MODEL_PATH),
            "model_version": "TabPFN-3.5-fast (20260909 safetensors)",
            "estimator": "TabPFNRegressor(n_estimators=1, random_state=42, device='cuda')",
            "n_context": N_CONTEXT, "n_query": N_QUERY,
            "probe_test_frac": PROBE_TEST_FRAC,
            "n_seeds": N_SEEDS,
            "data": "a,b,c iid N(0,1); z=a*b+c",
            "probe": "ridge linear probe, per-stage SVD, alpha by closed-form LOOCV on probe-train",
            "stages": STAGES,
            "stage_shapes": {
                "E0": [4 * 128], "FD1": [4 * 128], "FD2": [4 * 128], "FD3": [4 * 128],
                "CA1": [12 * 128], "CA2": [12 * 128], "CA3": [8 * 128],
                "L0": [1024], **{f"L{i}": [1024] for i in range(1, 9)}, "LN": [1024],
            },
            "architecture": {
                "feature_columns_after_preprocess": 4,
                "feature_column_note": "3 raw features + 1 hash fingerprint feature",
                "feature_group_size": 3,
                "embed_dim": 128,
                "feat_agg_num_cls_tokens": 8,
                "feat_agg_num_blocks": 3,
                "dist_embed_num_blocks": 3,
                "icl_emsize": 128 * 8,
                "icl_num_heads": 16,
                "nlayers_fast": 8,
                "regression_buckets": 5000,
            },
        },
        "predict_r2_mean": float(np.mean([r["predict_r2"] for r in runs])),
        "predict_r2_std": float(np.std([r["predict_r2"] for r in runs])),
        "predict_mse_mean": float(np.mean([r["predict_mse"] for r in runs])),
        "elapsed_seconds": time.time() - t0,
        "stages": {},
        "runs": runs,
    }
    for s in STAGES:
        summary["stages"][s] = {}
        for tgt in TARGETS:
            r2s = np.array([r["probe"][s][tgt]["r2"] for r in runs])
            mses = np.array([r["probe"][s][tgt]["mse"] for r in runs])
            summary["stages"][s][tgt] = {
                "r2_mean": float(r2s.mean()), "r2_std": float(r2s.std()),
                "r2_min": float(r2s.min()), "r2_max": float(r2s.max()),
                "mse_mean": float(mses.mean()),
            }

    (OUT / "probe_ab_results.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    make_figure(summary, OUT / "fig_probe_ab_layers.png")

    # 控制台汇总表
    print("\n=== R² mean ± std across seeds ===")
    header = "stage  " + "  ".join(f"{t:>12s}" for t in TARGETS)
    print(header)
    for s in STAGES:
        row = f"{s:>5s}  " + "  ".join(
            f"{summary['stages'][s][t]['r2_mean']:5.3f}±{summary['stages'][s][t]['r2_std']:.3f}"
            for t in TARGETS
        )
        print(row)
    print(f"\npredict R² (z): {summary['predict_r2_mean']:.5f} ± {summary['predict_r2_std']:.5f}")
    print("saved:", OUT / "probe_ab_results.json", OUT / "fig_probe_ab_layers.png")


if __name__ == "__main__":
    main()
