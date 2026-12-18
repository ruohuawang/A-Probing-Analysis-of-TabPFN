# -*- coding: utf-8 -*-
"""公式复原：Where Computation Lives Inside TabPFN 的 y=ab+c 与 b=0 对照

本脚本只做“公式/数据生成”这一步，不包含论文中的层 0 残差流激活提取与
contrastive activation steering（δ = mean(X_mult) - mean(X_add)，X' = X + αδ）。

同时实现两个版本以便和论文/官方代码核对：
  A. paper_text     —— 论文 §2.2 / Appendix G 文字：a,b,c ~ N(0,1)，N=1024，
                        显式 512/256/256 连续切片（seed=42）。
  B. official_code  —— 官方仓库 src/datasets/synthetic.py + steering_v3_experiment.py：
                        a,b ~ N(0,1)，c = |N(0,1)|（强制 c>0）；N=1024，seed=43；
                        train_test_split(test_size=0.5) 两次得到 512/256/256；
                        加法对照 = 复制乘法样本后令 b=0。
运行：python repro_formula.py
"""
from __future__ import annotations

import os
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from tabpfn import TabPFNRegressor

MODEL_PATH = Path(os.environ.get("TABPFN_MODEL_PATH", "tabpfn-v3.5-fast-20260909.safetensors")).expanduser().resolve()
OUT = Path(__file__).resolve().parent
SEED = 42


def make_additive(X_mult: np.ndarray) -> np.ndarray:
    """官方代码 make_additive_batch：复制乘法数据，把 b 列（索引 1）置 0。"""
    X_add = X_mult.copy()
    X_add[:, 1] = 0.0
    return X_add


def make_paper_text_data(n: int = 1024, seed: int = SEED):
    """论文文字版：a,b,c 独立 ~ N(0,1)；y_mult = a*b+c；y_add = c。"""
    rng = np.random.default_rng(seed)
    a, b, c = rng.normal(size=n), rng.normal(size=n), rng.normal(size=n)
    X_mult = np.stack([a, b, c], axis=1)
    y_mult = a * b + c
    X_add = make_additive(X_mult)
    y_add = c.copy()
    splits = {"train": slice(0, 512), "val": slice(512, 768), "test": slice(768, 1024)}
    return X_mult, y_mult, X_add, y_add, splits


def make_official_code_data(n: int = 1024, seed: int = SEED + 1):
    """官方代码版：c = |N(0,1)|；种子 SEED+1；sklearn 两次 50/50 划分。"""
    rng = np.random.default_rng(seed)
    a, b = rng.standard_normal(n), rng.standard_normal(n)
    c = np.abs(rng.standard_normal(n))  # src/datasets/synthetic.py: Force c > 0
    X_mult = np.stack([a, b, c], axis=1).astype(np.float32)
    y_mult = (a * b + c).astype(np.float32)
    X_add = make_additive(X_mult)
    y_add = X_mult[:, 2].copy()  # c
    X_train, X_tmp, y_train, y_tmp = train_test_split(
        X_mult, y_mult, test_size=0.5, random_state=SEED
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_tmp, y_tmp, test_size=0.5, random_state=SEED
    )
    splits = {
        "train": (X_train, y_train),
        "val": (X_val, y_val),
        "test": (X_test, y_test),
    }
    return X_mult, y_mult, X_add, y_add, splits


def checks(X_mult, y_mult, X_add, y_add, a, b, c):
    return {
        "same_a": bool(np.array_equal(X_add[:, 0], X_mult[:, 0])),
        "b_is_zero_in_add": bool(np.all(X_add[:, 1] == 0.0)),
        "same_c": bool(np.array_equal(X_add[:, 2], X_mult[:, 2])),
        "y_add_equals_c": bool(np.allclose(y_add, c)),
        "y_mult_formula_recomputed": bool(np.allclose(y_mult, a * b + c)),
        "shape_mult": list(X_mult.shape),
        "shape_add": list(X_add.shape),
    }


def fit_eval(X_tr, y_tr, X_ev, y_ev):
    model = TabPFNRegressor(
        model_path=str(MODEL_PATH), device="cuda", random_state=SEED
    )
    model.fit(X_tr, y_tr)
    pred = model.predict(X_ev)
    return {
        "mse": float(mean_squared_error(y_ev, pred)),
        "r2": float(r2_score(y_ev, pred)),
    }


def main():
    res = {
        "config": {
            "model": str(MODEL_PATH),
            "model_exists": MODEL_PATH.exists(),
            "seed_base": SEED,
            "model_n_estimators": "auto (TabPFN-3.5-fast 默认 4)",
        },
        "variants": {},
    }

    # ---------- A. 论文文字版 ----------
    Xm, ym, Xa, ya, sl = make_paper_text_data()
    a, b, c = Xm[:, 0], Xm[:, 1], Xm[:, 2]
    va = {
        "formula_checks": checks(Xm, ym, Xa, ya, a, b, c),
        "n_split": {k: len(ym[v]) for k, v in sl.items()},
        "empirical_moments": {
            "mult": {
                "mean_y": float(ym.mean()),
                "var_y": float(ym.var()),
                "cov_y_c": float(np.cov(ym, c)[0, 1]),
                "theory_var_y": 2.0,
                "theory_cov_y_c": 1.0,
            },
            "add": {
                "mean_y": float(ya.mean()),
                "var_y": float(ya.var()),
                "theory_var_y": 1.0,
            },
        },
        "smoke_test_tabpfn35_fast": {},
    }
    for name, X, y in (("mult", Xm, ym), ("add", Xa, ya)):
        va["smoke_test_tabpfn35_fast"][name] = {
            sp: fit_eval(X[sl["train"]], y[sl["train"]], X[sl[sp]], y[sl[sp]])
            for sp in ("val", "test")
        }
    res["variants"]["paper_text"] = va

    # ---------- B. 官方代码版 ----------
    Xm2, ym2, Xa2, ya2, sp2 = make_official_code_data()
    a2, b2, c2 = Xm2[:, 0].astype(float), Xm2[:, 1].astype(float), Xm2[:, 2].astype(float)
    vb = {
        "formula_checks": checks(Xm2, ym2, Xa2, ya2, a2, b2, c2),
        "n_split": {k: len(v[1]) for k, v in sp2.items()},
        "empirical_moments": {
            "mult": {
                "mean_y": float(ym2.mean()),
                "var_y": float(ym2.var()),
                "cov_y_c": float(np.cov(ym2, c2)[0, 1]),
                "theory_var_y": float(2 - 2 / np.pi),
                "theory_cov_y_c": float(1 - 2 / np.pi),
                "theory_corr_y_c": float(np.sqrt((1 - 2 / np.pi) / (2 - 2 / np.pi))),
            },
            "add": {
                "mean_y": float(ya2.mean()),
                "var_y": float(ya2.var()),
                "theory_var_y": float(1 - 2 / np.pi),
            },
        },
        "smoke_test_tabpfn35_fast": {},
    }
    sp2_add = {}
    for k, (Xk, _) in sp2.items():
        Xk_add = make_additive(Xk)
        sp2_add[k] = (Xk_add, Xk[:, 2].copy())
    for name, sp in (("mult", sp2), ("add", sp2_add)):
        vb["smoke_test_tabpfn35_fast"][name] = {
            s: fit_eval(sp["train"][0], sp["train"][1], sp[s][0], sp[s][1])
            for s in ("val", "test")
        }
    res["variants"]["official_code"] = vb

    (OUT / "formula_check.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
