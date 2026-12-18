# -*- coding: utf-8 -*-
"""Draw the TabPFN-3.5 (Fast) architecture schematic.

Sources:
  - tabpfn/architectures/tabpfn_v3_5.py (tabpfn 10.3.0)
  - Prior Labs Team, "TabPFN-3.5: Technical Report" (2026), Sec. 3.1-3.2
  - checkpoint config of tabpfn-v3.5-fast-20260909.safetensors

Outputs (next to this script):
  fig_tabpfn_v3_5_architecture.png
  fig_tabpfn_v3_5_architecture.svg
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle

HERE = os.path.dirname(os.path.abspath(__file__))

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["svg.fonttype"] = "none"

# ---------------------------------------------------------------- geometry --
W, H = 180.0, 86.0
FIG = plt.figure(figsize=(26.0, 26.0 * H / W), dpi=150)
AX = FIG.add_axes([0, 0, 1, 1])
AX.set_xlim(0, W)
AX.set_ylim(0, H)
AX.axis("off")
PT = 0.0962          # data units per typographic point

# ----------------------------------------------------------------- palette --
INK = "#0f172a"
MUTED = "#475569"

PRE = dict(main="#475569", light="#f8fafc", mid="#cbd5e1", dark="#1e293b")
PRE2 = dict(main="#64748b", light="#f1f5f9", mid="#e2e8f0", dark="#334155")
EMB = dict(main="#1d4ed8", light="#eff6ff", mid="#bfdbfe", dark="#1e3a8a")
FD = dict(main="#c2410c", light="#fff7ed", mid="#fed7aa", dark="#7c2d12")
CA = dict(main="#047857", light="#ecfdf5", mid="#a7f3d0", dark="#064e3b")
ICL = dict(main="#6d28d9", light="#f5f3ff", mid="#ddd6fe", dark="#4c1d95")
HEAD = dict(main="#be123c", light="#fff1f2", mid="#fecdd3", dark="#881337")

TEAL = dict(main="#0d9488", light="#f0fdfa", mid="#99f6e4", dark="#134e4a")

# ----------------------------------------------------------------- helpers --


def lh(size):
    return size * PT * 1.46


def T(t, size=9.4, b=False, c=INK, ind=0.0, it=False, center=False):
    return {"kind": "text", "t": t, "size": size, "b": b, "c": c,
            "ind": ind, "it": it, "center": center}


def G(h):
    return {"kind": "gap", "h": h}


def R(col="#94a3b8", lw=0.8, alpha=0.55):
    return {"kind": "rule", "c": col, "lw": lw, "alpha": alpha}


def C(fn, h, ind=0.0):
    return {"kind": "custom", "fn": fn, "h": h, "ind": ind}


def wrap(t, size, width, bold=False):
    maxc = max(8, int(width / ((0.565 if bold else 0.535) * size * PT)))
    if len(t) <= maxc:
        return [t]
    words, lines, cur = t.split(" "), [], ""
    for wd in words:
        trial = wd if not cur else cur + " " + wd
        if len(trial) <= maxc:
            cur = trial
        else:
            if cur:
                lines.append(cur)
            cur = wd
    if cur:
        lines.append(cur)
    return lines


def _layout(items, w, padx, pady):
    inner = w - 2 * padx
    h, laid = pady, []
    for it in items:
        if it["kind"] == "gap":
            h += it["h"]; laid.append(it)
        elif it["kind"] == "rule":
            h += 0.7; laid.append(it)
        elif it["kind"] == "custom":
            h += it["h"]; laid.append(it)
        else:
            width = (inner - 2 * it["ind"]) if it["center"] else (inner - it["ind"])
            lines = it.get("lines") or wrap(it["t"], it["size"], width, it["b"])
            for ln in lines:
                h += lh(it["size"])
                laid.append({**it, "t": ln})
    h += pady
    return h, laid


def draw_box(x, ytop, w, items, ec, fc="white", lw=1.15, padx=0.85, pady=0.7,
             radius=1.2, min_h=0.0, ls="-", z=2, alpha=1.0):
    h, laid = _layout(items, w, padx, pady)
    hh = max(h, min_h)
    ybot = ytop - hh
    AX.add_patch(FancyBboxPatch(
        (x, ybot), w, hh,
        boxstyle=f"round,pad=0,rounding_size={radius}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls,
        zorder=z, alpha=alpha))
    cy = ytop - pady - (hh - h) / 2.0
    inner = w - 2 * padx
    for it in laid:
        if it["kind"] == "gap":
            cy -= it["h"]
        elif it["kind"] == "rule":
            y = cy - 0.35
            AX.plot([x + padx, x + w - padx], [y, y], color=it["c"],
                    lw=it["lw"], alpha=it["alpha"], zorder=z + 2)
            cy -= 0.7
        elif it["kind"] == "custom":
            it["fn"](x + padx + it["ind"], cy, inner - 2 * it["ind"], it["h"], ec)
            cy -= it["h"]
        else:
            if it["center"]:
                tx, ha = x + w / 2.0, "center"
            else:
                tx, ha = x + padx + it["ind"], "left"
            AX.text(tx, cy - 0.06, it["t"], fontsize=it["size"],
                    fontweight="bold" if it["b"] else "normal",
                    style="italic" if it["it"] else "normal",
                    color=it["c"], ha=ha, va="top", zorder=z + 4)
            cy -= lh(it["size"])
    return ybot


def box_height(items, w, padx=0.85, pady=0.7):
    return _layout(items, w, padx, pady)[0]


def arrow(x1, y1, x2, y2, color="#334155", lw=1.7, ms=13):
    AX.add_patch(FancyArrowPatch(
        (x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=ms,
        linewidth=lw, color=color, zorder=5, shrinkA=0, shrinkB=0))


def rrect(x, ybot, w, h, fc, ec, lw=1.0, rad=0.7, ls="-", z=3):
    AX.add_patch(FancyBboxPatch(
        (x, ybot), w, h, boxstyle=f"round,pad=0,rounding_size={rad}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=z))


# ------------------------------------------------------------ custom pieces --

def draw_table(x, ytop, w, h, ec):
    gap = 0.45
    rh = (h - gap) / 2.0
    split = 0.43 * w
    rows = [
        ("train rows  (n_train)", "x₁ … x_C   |   y", "#dbeafe", "#60a5fa", "#1e3a8a"),
        ("query rows  (n_query)", "x₁ … x_C   |   –", "white", "#94a3b8", "#475569"),
    ]
    for i, (left, right, fc, ed, tc) in enumerate(rows):
        yt = ytop - i * (rh + gap)
        rrect(x, yt - rh, split, rh, fc, ed, lw=1.0, rad=0.7)
        rrect(x + split, yt - rh, w - split, rh, fc, ed, lw=1.0, rad=0.7)
        AX.text(x + split / 2, yt - rh / 2, left, fontsize=8.3, ha="center",
                va="center", color=tc, fontweight="bold", zorder=6)
        AX.text(x + split + (w - split) / 2, yt - rh / 2, right, fontsize=8.3,
                ha="center", va="center", color=tc, fontweight="bold", zorder=6)


def draw_chips(entries, size=8.3, text_dy=0.0):
    def fn(x, ytop, w, h, ec):
        n = len(entries)
        gap = 0.55
        cw = (w - gap * (n - 1)) / n
        for i, (lab, fc, ed) in enumerate(entries):
            cx = x + i * (cw + gap)
            rrect(cx, ytop - h, cw, h, fc, ed, lw=1.0, rad=0.75)
            AX.text(cx + cw / 2, ytop - h / 2 + text_dy, lab, fontsize=size,
                    ha="center", va="center", color=INK, fontweight="bold",
                    zorder=6)
    return fn


def draw_channel_strip(x, ytop, w, h, ec):
    n, gap = 9, 0.32
    sq = 2.05
    tot = n * sq + (n - 1) * gap
    x0 = x + (w - tot) / 2.0
    cols = (["#bfdbfe", "#2563eb", "x′"] * 3 +
            ["#e2e8f0", "#64748b", "n"] * 3 +
            ["#99f6e4", "#0d9488", "u"] * 3)
    for i in range(n):
        fc, ed, lab = cols[3 * i:3 * i + 3]
        rrect(x0 + i * (sq + gap), ytop - 0.15 - sq, sq, sq, fc, ed, lw=0.9, rad=0.45)
        AX.text(x0 + i * (sq + gap) + sq / 2, ytop - 0.15 - sq / 2, lab,
                fontsize=8.0, ha="center", va="center", color="#0f172a",
                fontweight="bold", zorder=6)
    # group labels
    def mid(i0, i1):
        return x0 + ((i0 + i1 + 1) / 2.0) * sq + ((i0 + i1) / 2.0) * gap
    for (a, b, lab) in [(0, 2, "scaled values  (3)"), (3, 5, "NaN / Inf  (3)"),
                        (6, 8, "ECDF ranks  (3)")]:
        AX.text(mid(a, b), ytop - 0.3 - sq - 0.85, lab, fontsize=7.6,
                ha="center", va="center", color=MUTED, zorder=6)


def draw_cls_strip(x, ytop, w, h, ec):
    n_cls, n_feat, sq, gap = 8, 4, 1.62, 0.24
    tot = n_cls * sq + (n_cls - 1) * gap + 1.0 + n_feat * sq + (n_feat - 1) * gap
    x0 = x + (w - tot) / 2.0
    for i in range(n_cls):
        cx = x0 + i * (sq + gap)
        rrect(cx, ytop - 0.1 - sq, sq, sq, "#a7f3d0", "#047857", lw=0.9, rad=0.4)
        AX.text(cx + sq / 2, ytop - 0.1 - sq / 2, "C", fontsize=7.6, ha="center",
                va="center", color="#064e3b", fontweight="bold", zorder=6)
    xd = x0 + n_cls * sq + (n_cls - 1) * gap
    AX.text(xd + 0.5, ytop - 0.1 - sq / 2, "+", fontsize=11, ha="center",
            va="center", color="#334155", fontweight="bold", zorder=6)
    for i in range(n_feat):
        cx = xd + 1.0 + i * (sq + gap)
        rrect(cx, ytop - 0.1 - sq, sq, sq, "#ecfdf5", "#047857", lw=0.9, rad=0.4)
        AX.text(cx + sq / 2, ytop - 0.1 - sq / 2, "f", fontsize=7.6, ha="center",
                va="center", color="#064e3b", zorder=6)
    yl = ytop - 0.1 - sq - 0.8
    AX.text(x0 + (n_cls * sq + (n_cls - 1) * gap) / 2, yl,
            "8 learned CLS tokens", fontsize=7.7, ha="center", va="center",
            color=MUTED, zorder=6)
    AX.text(xd + 1.0 + (n_feat * sq + (n_feat - 1) * gap) / 2, yl,
            "C feature tokens  (…)", fontsize=7.7, ha="center", va="center",
            color=MUTED, zorder=6)


def plus_badge(cx, cy, r=1.05, ec="#334155"):
    AX.add_patch(Circle((cx, cy), r, facecolor="white", edgecolor=ec, lw=1.2, zorder=7))
    AX.text(cx, cy - 0.02, "+", fontsize=13, ha="center", va="center",
            color="#1e293b", fontweight="bold", zorder=8)


# ------------------------------------------------------------------ panels --
PX = [1.8 + i * 30.0 for i in range(6)]
PW = 26.4
P_TOP, P_BOT = 75.5, 11.0
CTOP = 70.0
PILL_BOT, PILL_H = 13.7, 4.9


def panel(i, title, pal):
    x0 = PX[i]
    AX.add_patch(FancyBboxPatch(
        (x0, P_BOT), PW, P_TOP - P_BOT,
        boxstyle="round,pad=0,rounding_size=1.7",
        facecolor=pal["light"], edgecolor=pal["main"], linewidth=1.6, zorder=1))
    AX.text(x0 + PW / 2, P_TOP - 2.35, title, fontsize=11.2, fontweight="bold",
            color=pal["dark"], ha="center", va="center", zorder=6)
    AX.plot([x0 + 1.0, x0 + PW - 1.0], [P_TOP - 4.25, P_TOP - 4.25],
            color=pal["main"], lw=1.0, alpha=0.45, zorder=2)


def pill(i, text, pal, size=8.9):
    x0 = PX[i]
    rrect(x0 + 1.0, PILL_BOT, PW - 2.0, PILL_H, pal["main"], pal["main"],
          lw=1.0, rad=1.2, z=4)
    AX.text(x0 + PW / 2, PILL_BOT + PILL_H / 2 - 0.02, text, fontsize=size,
            fontweight="bold", color="white", ha="center", va="center", zorder=6)


def caption(i, text, pal, size=8.7, it=True, b=False, y=CTOP + 0.1):
    x0 = PX[i]
    lines = wrap(text, size, PW - 2.3, b)
    cy = y
    for ln in lines:
        AX.text(x0 + 1.15, cy, ln, fontsize=size, color=pal["dark"],
                style="italic" if it else "normal",
                fontweight="bold" if b else "normal", ha="left", va="top", zorder=6)
        cy -= lh(size)
    return cy


# ======================================================================
# Panel 1 : input, preprocessing, feature grouping
# ======================================================================
panel(0, "1 · Input, preprocessing, grouping", PRE)
x0, lx, iw = PX[0], PX[0] + 1.0, PW - 2.0
y = CTOP

items = [
    T("Input table", 10.0, b=True, c=PRE["dark"]),
    T("X: (R, C)   ·   batch / estimators axis omitted", 9.0),
    T("R = n_train train rows + n_query query rows", 9.0),
    T("y: targets for the first n_train rows only", 9.0),
    G(0.15),
    C(draw_table, 4.1),
    G(0.1),
    T("Repo runs: TabPFN preprocessing adds a fingerprint column "
      "(FINGERPRINT_FEATURE = True) and shifts columns "
      "(FEATURE_SHIFT_METHOD = 'shuffle') before this network.", 7.7, it=True, c=MUTED),
]
y = draw_box(lx, y, iw, items, PRE["mid"], lw=1.2)
arrow(lx + iw / 2, y - 0.1, lx + iw / 2, y - 1.45, PRE["main"], ms=12)
y -= 1.55

items = [
    T("Per-cell preprocessing", 10.0, b=True, c=PRE["dark"]),
    T("• NaN / Inf indicator recorded before imputation", 9.0),
    T("• impute non-finite cells with the train mean", 9.0),
    T("• standardise: train mean / std, clip ±100", 9.0),
    T("• in-context ECDF: midrank against the training rows of the same column → u ∈ [0, 1]  (8192 buckets)", 9.0),
    G(0.45),
    C(draw_chips([
        ("scaled value  x′", "#dbeafe", "#2563eb"),
        ("NaN / Inf  ind.", "#e2e8f0", "#64748b"),
        ("ECDF rank  u", "#ccfbf1", "#0d9488"),
    ], size=8.1), 2.9),
]
y = draw_box(lx, y, iw, items, PRE["mid"], lw=1.2)
arrow(lx + iw / 2, y - 0.1, lx + iw / 2, y - 1.45, PRE["main"], ms=12)
y -= 1.55

items = [
    T("Feature grouping  (G = 3)", 10.0, b=True, c=PRE["dark"]),
    T("circular column shift:  torch.roll(·, shifts = [−1, −2, −4])", 9.0),
    T("→ every cell gathers 3 columns", 9.0),
    T("token c sees columns (c + 1, c + 2, c + 4) mod C", 9.0),
    T("all three signals are grouped alike", 9.0),
    G(0.2),
    C(draw_channel_strip, 4.3),
    T("3G = 9 channels per cell:  [ scaled values | NaN / Inf indicators | ECDF ranks ]", 8.4, c=MUTED),
    T("grouped cells:  (R, C, 9)", 9.6, b=True, c=PRE["main"]),
]
y = draw_box(lx, y, iw, items, PRE["mid"], lw=1.2)

pill(0, "grouped cells:  (R, C, 9)   →   to E0", PRE)

# ======================================================================
# Panel 2 : group embedding -> E0
# ======================================================================
panel(1, "2 · Group embedding  →  E0", EMB)
x0, lx, iw = PX[1], PX[1] + 1.0, PW - 2.0
y = caption(1, "FourierPlusMetadataFeatureGroupEmbedder  (x_embed):  (R, C, 9) → (R, C, 128)", EMB, size=9.0, b=True, it=False)
y -= 0.55

bw = (iw - 2.4) / 2.0
bx = [lx, lx + bw + 2.4]
top_branch = y
left_items = [
    T("Fourier branch", 9.3, b=True, c=EMB["dark"]),
    T("input: 3 scaled values", 8.3),
    T("each × learned freqs", 8.3),
    T("(G × F, F = 32)", 8.3, c=MUTED),
    T("→ [sin, cos] per value", 8.3),
    T("→ 2F = 64 per position", 8.3),
    T("sum over G positions", 8.3),
    T("→ 64 features", 8.3),
    T("Linear 64 → 128", 8.5, b=True),
    T("(in_linear, no bias)", 8.0, c=MUTED),
]
right_items = [
    T("Metadata branch", 9.3, b=True, c=EMB["dark"]),
    T("input: all 9 channels", 8.3),
    T("• 3 scaled values (G)", 8.3),
    T("• 3 NaN/Inf flags (G)", 8.3),
    T("• 3 ECDF ranks →", 8.3),
    T("  [sin, cos](k·u), k≤4", 8.3),
    T("  = 2K = 8 per cell", 8.3),
    T("total (2 + 2K)·G = 30", 8.3),
    T("Linear 30 → 128", 8.5, b=True),
    T("(metadata_linear)", 8.0, c=MUTED),
]
hl = box_height(left_items, bw, padx=0.6, pady=0.65)
hr = box_height(right_items, bw, padx=0.6, pady=0.65)
hb = max(hl, hr)
draw_box(bx[0], top_branch, bw, left_items, EMB["mid"], lw=1.2, min_h=hb, padx=0.6, pady=0.65)
draw_box(bx[1], top_branch, bw, right_items, EMB["mid"], lw=1.2, min_h=hb, padx=0.6, pady=0.65)
plus_badge(lx + iw / 2, top_branch - hb / 2)
y = top_branch - hb

arrow(lx + iw / 2, y - 0.05, lx + iw / 2, y - 1.35, EMB["main"], ms=11)
y -= 1.45

items = [
    T("⊕  sum of both branches  →  LayerNorm(128)  →  E0", 9.8, b=True, center=True),
    T("E0:  (R, C, 128)     hook: x_embed", 9.0, center=True),
]
y = draw_box(lx, y, iw, items, EMB["main"], fc="#dbeafe", lw=1.4)
arrow(lx + iw / 2, y - 0.05, lx + iw / 2, y - 1.35, EMB["main"], ms=11)
y -= 1.45

items = [
    T("Target-aware column embedding", 9.8, b=True, c=EMB["dark"]),
    T("train rows only:  y → col_y_encoder → col_y_layernorm (LayerNorm 128)", 8.9),
    T("regression: Linear 1 → 128", 8.9),
    T("classification: learned class embedding 160 × 128", 8.9),
    T("the (n_train, 128) result is added to all C columns of every train row", 8.9),
    T("query rows receive no target embedding", 8.9),
    G(0.2),
    T("Multitask: only the label encoders and the output head are task-specific; "
      "the cell encoder, distribution embedder, aggregator and ICL transformer are shared.", 8.2, it=True, c=MUTED),
]
y = draw_box(lx, y, iw, items, EMB["mid"], lw=1.2)

pill(1, "E0:  (R, C, 128)   ·   hook x_embed", EMB)

# ======================================================================
# Panel 3 : feature distribution embedder FD1-FD3
# ======================================================================
panel(2, "3 · Distribution embedder  (FD1–FD3)", FD)
x0, lx, iw = PX[2], PX[2] + 1.0, PW - 2.0
y = caption(2, "FeatureDistributionEmbedder = 3 × InducedSelfAttentionBlock, applied per column: columns are folded "
               "into the batch, so the R rows form the sequence (width 128, 8 heads, head dim 16).", FD, size=8.8)
y -= 0.6

# outer wrapper box: compute children first, then draw the wrapper behind them
title_items = [T("Inside one FD block  (repeated ×3)", 9.8, b=True, c=FD["dark"])]
th = box_height(title_items, iw, padx=0.85, pady=0.7)
ix, iw_in = lx + 1.0, iw - 2.0
iy = y - th - 0.1

sub1 = [
    T("1 · Inducing cross-attention  (train rows → inducing points)", 9.2, b=True, c=FD["dark"]),
    T("Q: 128 learned inducing vectors  (inducing_vectors, 128 × 128)", 8.7),
    T("K / V: the n_train training rows only", 8.7),
    T("8 heads  ·  SoftmaxScalingMLP on Q (scales q by log n_train and a small q-MLP)", 8.7),
    T("output: 128 inducing hidden states  (128 × 128 per column)", 8.7, b=True),
]
iy = draw_box(ix, iy, iw_in, sub1, FD["main"], lw=1.1, fc="white", z=5, padx=0.8, pady=0.65)
arrow(ix + iw_in / 2, iy - 0.05, ix + iw_in / 2, iy - 1.25, FD["main"], ms=11)
iy -= 1.35

sub2 = [
    T("2 · Row readout  (inducing states → all rows)", 9.2, b=True, c=FD["dark"]),
    T("Q: all R row embeddings of this column  (train + query)", 8.7),
    T("K / V: the 128 inducing states from step 1", 8.7),
    T("8 heads  →  updated embedding for every row:  (R, 128)", 8.7, b=True),
]
iy = draw_box(ix, iy, iw_in, sub2, FD["main"], lw=1.1, fc="white", z=5, padx=0.8, pady=0.65)
iy -= 0.35
note = [
    T("Each cross-attention block:  pre-RMSNorm → attention with QK-RMSNorm (RMSNorm on q, k) → residual "
      "→ pre-RMSNorm → MLP 128 → 256 (GELU) → 128 → residual", 8.2, c=MUTED),
]
iy = draw_box(ix, iy, iw_in, note, FD["mid"], lw=1.0, fc="#fff7ed", z=5, padx=0.75, pady=0.55)
y_outer_bottom = iy - 0.8
AX.add_patch(FancyBboxPatch((lx, y_outer_bottom), iw, y - y_outer_bottom,
                            boxstyle="round,pad=0,rounding_size=1.2",
                            facecolor="#fffbf5", edgecolor=FD["mid"], linewidth=1.25, zorder=2))
AX.text(lx + 0.85, y - 0.7 - 0.06, "Inside one FD block  (repeated ×3)", fontsize=9.8,
        fontweight="bold", color=FD["dark"], ha="left", va="top", zorder=6)

y = y_outer_bottom
arrow(lx + iw / 2, y - 0.05, lx + iw / 2, y - 1.3, FD["main"], ms=11)
y -= 1.4

# FD1 -> FD2 -> FD3 chips
def draw_fd_chain(x, ytop, w, h, ec):
    labels = [("FD1", "layers[0]"), ("FD2", "layers[1]"), ("FD3", "layers[2]")]
    n, gap = 3, 1.7
    cw = (w - gap * (n - 1)) / n
    for i, (a, b) in enumerate(labels):
        cx = x + i * (cw + gap)
        rrect(cx, ytop - h, cw, h, "white", FD["main"], lw=1.2, rad=0.85, z=4)
        AX.text(cx + cw / 2, ytop - h * 0.34, a, fontsize=9.8, ha="center", va="center",
                color=FD["dark"], fontweight="bold", zorder=6)
        AX.text(cx + cw / 2, ytop - h * 0.72, b, fontsize=7.8, ha="center", va="center",
                color=MUTED, zorder=6)
        if i < n - 1:
            arrow(cx + cw + 0.15, ytop - h / 2, cx + cw + gap - 0.15, ytop - h / 2, FD["main"], ms=10, lw=1.4)
items = [C(draw_fd_chain, 4.3)]
y = draw_box(lx, y, iw, items, FD["mid"], lw=0.0, fc="none", padx=0.0, pady=0.0)

items = [
    T("Stage hooks:  FD1 = layers[0],  FD2 = layers[1],  FD3 = layers[2];  each has shape (R, C, 128).", 8.3, c=MUTED, it=True),
    T("Inducing states can be cached and reused for cached or chunked inference.", 8.3, c=MUTED, it=True),
]
y = draw_box(lx, y - 0.9, iw, items, FD["mid"], lw=1.0, fc="white", ls=(0, (4, 3)))

pill(2, "FD3:  (R, C, 128)   ·   hooks layers[0..2]", FD)

# ======================================================================
# Panel 4 : column aggregator CA1-CA3
# ======================================================================
panel(3, "4 · Column aggregator  (CA1–CA3)", CA)
x0, lx, iw = PX[3], PX[3] + 1.0, PW - 2.0
_cap = ["Per row: 8 learnable CLS tokens (8 × 128) are prepended",
        "to the C feature tokens → sequence of 8 + C tokens,",
        "width 128, 8 heads (head dim 16), RoPE base 100000."]
y = CTOP + 0.1
for _ln in _cap:
    AX.text(lx + 0.15, y, _ln, fontsize=8.8, color=CA["dark"], style="italic", ha="left", va="top", zorder=6)
    y -= lh(8.8)
y -= 0.5
items = [C(draw_cls_strip, 4.2)]
y = draw_box(lx, y, iw, items, CA["mid"], lw=0.0, fc="none", padx=0.0, pady=0.0)
arrow(lx + iw / 2, y - 0.05, lx + iw / 2, y - 1.2, CA["main"], ms=11)
y -= 1.3

items = [
    T("Block 0  ·  CA1 — full self-attention", 9.8, b=True, c=CA["dark"]),
    T("Q, K, V = all 8 + C tokens  ·  QK-RMSNorm  ·  RoPE  ·  8 heads", 8.8),
    T("residual + MLP 128 → 256 (GELU) → 128", 8.8),
    T("out:  (R, 8 + C, 128)", 8.8, b=True),
]
y = draw_box(lx, y, iw, items, CA["mid"], lw=1.2)
arrow(lx + iw / 2, y - 0.05, lx + iw / 2, y - 1.2, CA["main"], ms=11)
y -= 1.3

items = [
    T("Block 1  ·  CA2 — full self-attention", 9.8, b=True, c=CA["dark"]),
    T("same block again over all 8 + C tokens:  self-attention, QK-RMSNorm, RoPE, 8 heads", 8.8),
    T("residual + MLP 128 → 256 (GELU) → 128", 8.8),
    T("out:  (R, 8 + C, 128)", 8.8, b=True),
]
y = draw_box(lx, y, iw, items, CA["mid"], lw=1.2)
arrow(lx + iw / 2, y - 0.05, lx + iw / 2, y - 1.2, CA["main"], ms=11)
y -= 1.3

items = [
    T("Block 2  ·  CA3 — CLS readout by cross-attention", 9.8, b=True, c=CA["dark"]),
    T("Q = the 8 CLS tokens only  ·  K, V = all 8 + C tokens", 8.8),
    T("QK-RMSNorm  ·  RoPE  ·  8 heads  ·  residual + MLP 128 → 256 (GELU) → 128", 8.8),
    T("out_ln: RMSNorm on the CLS outputs → (R, 8, 128); feature tokens are dropped", 8.8, b=True),
]
y = draw_box(lx, y, iw, items, CA["main"], fc="#d1fae5", lw=1.4)

items = [
    T("The CLS tokens are learned parameters (8 × 128, trunc_normal std 0.02). Only the 8 CLS "
      "outputs leave this stage; they are the per-row summary that the ICL transformer reads.", 8.3, it=True, c=MUTED),
    T("Stage hooks:  CA1 = blocks[0],  CA2 = blocks[1],  CA3 = out_ln.", 8.3, it=True, c=MUTED),
]
nh = box_height(items, iw)
ytry = y - 1.5
if ytry - nh > PILL_BOT + PILL_H + 0.6:
    draw_box(lx, ytry, iw, items, CA["mid"], lw=1.0, fc="white", ls=(0, (4, 3)))

pill(3, "CA3:  (R, 8, 128)   ·   hooks blocks[0..1], out_ln", CA, size=8.6)

# ======================================================================
# Panel 5 : ICL transformer L0-L8, LN
# ======================================================================
panel(4, "5 · ICL transformer  (L0–L8, LN)", ICL)
x0, lx, iw = PX[4], PX[4] + 1.0, PW - 2.0
y = CTOP

items = [
    T("Flatten the 8 CLS tokens", 9.8, b=True, c=ICL["dark"]),
    T("(R, 8, 128) → (R, 1024),   d = 8 × 128 = 1024", 8.9),
]
y = draw_box(lx, y, iw, items, ICL["mid"], lw=1.2)
arrow(lx + iw / 2, y - 0.05, lx + iw / 2, y - 1.2, ICL["main"], ms=11)
y -= 1.3

items = [
    T("ICL target embedding  (train rows only)", 9.8, b=True, c=ICL["dark"]),
    T("y → icl_y_encoder → icl_y_layernorm", 8.9),
    T("regression: Linear 1 → 1024", 8.9),
    T("classification: class embedding 160 × 1024", 8.9),
    T("added to train rows only  →  L0:  (R, 1024)", 8.9, b=True),
]
y = draw_box(lx, y, iw, items, ICL["mid"], lw=1.2)
arrow(lx + iw / 2, y - 0.05, lx + iw / 2, y - 1.2, ICL["main"], ms=11)
y -= 1.3

items = [
    T("ICLTransformerBlock  × 8  →  L1 … L8", 9.8, b=True, c=ICL["dark"]),
    T("pre-RMSNorm self-attention", 8.9, b=True),
    T("Q: every row   ·   K / V: training rows only  (test rows never act as keys)", 8.9),
    T("train queries: 16 heads × 64 dim", 8.9),
    T("query rows: 1 shared K/V head × 64 dim (MQA-style, small cache)", 8.9),
    T("QK-RMSNorm + SoftmaxScalingMLP on Q  ·  residual", 8.9),
    T("pre-RMSNorm MLP 1024 → 2048 (GELU) → 1024  ·  residual", 8.9),
    T("L_k = output of the k-th block,  k = 1 … 8;  L0 is the input to block 0", 8.9, b=True),
]
y = draw_box(lx, y, iw, items, ICL["main"], fc="#ede9fe", lw=1.4)
arrow(lx + iw / 2, y - 0.05, lx + iw / 2, y - 1.2, ICL["main"], ms=11)
y -= 1.3

items = [
    T("LN = output_norm:  RMSNorm(1024)", 9.6, b=True),
]
y = draw_box(lx, y, iw, items, ICL["main"], fc="#ddd6fe", lw=1.3)

items = [
    T("Report stages: L0 = input to block 0, L1–L8 = outputs of the eight ICL blocks, LN = output_norm. "
      "Cached inference stores per-layer train-row K/V, the FD inducing states, decoder keys and scaler / ECDF context.",
      8.2, it=True, c=MUTED),
]
nh = box_height(items, iw)
if y - 1.4 - nh > PILL_BOT + PILL_H + 0.5:
    draw_box(lx, y - 1.4, iw, items, ICL["mid"], lw=1.0, fc="white", ls=(0, (4, 3)))

pill(4, "LN:  (R, 1024)   ·   hooks icl_blocks, output_norm", ICL, size=8.7)

# ======================================================================
# Panel 6 : task-specific heads
# ======================================================================
panel(5, "6 · Task-specific heads", HEAD)
x0, lx, iw = PX[5], PX[5] + 1.0, PW - 2.0
y = CTOP

items = [
    T("Shared PreHeadMLP", 9.8, b=True, c=HEAD["dark"]),
    T("applied to the LN embeddings:   x + MLP(RMSNorm(x))", 8.9),
    T("Linear 1024 → 2048 (GELU) → 1024  (zero-initialised output projection)", 8.9),
]
y = draw_box(lx, y, iw, items, HEAD["mid"], lw=1.2)
arrow(lx + iw / 2, y - 0.05, lx + iw / 2, y - 1.2, HEAD["main"], ms=11)
y -= 1.3

items = [
    T("Regression head", 9.8, b=True, c=HEAD["dark"]),
    T("Linear 1024 → 5000 logits over fixed bin borders (regression_borders)", 8.9),
    T("→ bar distribution → expected value  ŷ ∈ ℝ  (scalar)", 8.9, b=True),
]
y = draw_box(lx, y, iw, items, HEAD["main"], fc="#ffe4e6", lw=1.4)
arrow(lx + iw / 2, y - 0.05, lx + iw / 2, y - 1.2, HEAD["main"], ms=11)
y -= 1.3

items = [
    T("Classification head:  ManyClassDecoder", 9.8, b=True, c=HEAD["dark"]),
    T("Q = test-row tokens after the same PreHeadMLP", 8.9),
    T("K = train-row tokens after the same PreHeadMLP", 8.9),
    T("V = one-hot training labels", 8.9),
    T("6 heads × 64 dims; attention over train labels averaged over heads", 8.9),
    T("log-clamped logits over the ≤ 160 present classes; absent classes = 0", 8.9, b=True),
]
y = draw_box(lx, y, iw, items, HEAD["main"], fc="#ffe4e6", lw=1.4)
arrow(lx + iw / 2, y - 0.05, lx + iw / 2, y - 1.2, HEAD["main"], ms=11)
y -= 1.3

items = [
    T("Output: prediction for each query row  (train rows are context only)", 9.4, b=True),
]
y = draw_box(lx, y, iw, items, HEAD["main"], fc="#fecdd3", lw=1.3)

items = [
    T("One checkpoint covers both tasks because the label encoders (col_y_encoder, icl_y_encoder) "
      "and this head are the only task-specific modules.", 8.3, it=True, c=MUTED),
    T("Fast checkpoint: 8 ICL blocks (vs 24 in the code default), 8 heads in FD and CA, "
      "16 heads in ICL; 84M parameters.", 8.3, it=True, c=MUTED),
]
nh = box_height(items, iw)
pinned_top = PILL_BOT + PILL_H + 1.5 + nh
if y - 1.5 > pinned_top:
    draw_box(lx, pinned_top, iw, items, HEAD["mid"], lw=1.0, fc="white", ls=(0, (4, 3)))

pill(5, "ŷ:  prediction for each query row", HEAD)

# ======================================================================
# inter-panel arrows at pill level
# ======================================================================
for i in range(5):
    xa = PX[i] + PW + 0.25
    xb = PX[i + 1] - 0.25
    arrow(xa, PILL_BOT + PILL_H / 2, xb, PILL_BOT + PILL_H / 2, "#334155", lw=2.4, ms=17)

# ======================================================================
# title & footer
# ======================================================================
AX.text(W / 2, 83.2, "TabPFN-3.5 (Fast): Model Architecture", fontsize=20.5,
        fontweight="bold", color=INK, ha="center", va="center")
AX.text(W / 2, 79.9,
        "Code-grounded schematic of tabpfn_v3_5.py (tabpfn 10.3.0) and the TabPFN-3.5 Technical Report (Sec. 3.1–3.2) · "
        "checkpoint: tabpfn-v3.5-fast-20260909.safetensors · arrows follow the forward pass; batch / n_estimators axis omitted",
        fontsize=9.8, color=MUTED, ha="center", va="center")

foot = [
    T("Stage hooks used in this repo:  E0 = x_embed  ·  FD1–FD3 = feature_distribution_embedder.layers[0..2]  ·  "
      "CA1, CA2 = column_aggregator.blocks[0], blocks[1]  ·  CA3 = column_aggregator.out_ln  ·  "
      "L0 = input to icl_blocks[0]  ·  L1–L8 = outputs of the 8 ICL blocks  ·  LN = output_norm", 8.4, b=True, c=INK),
    T("Checkpoint configuration (TabPFN-3.5-Fast):  E = 128 · G = 3 · FD: 3 blocks, 8 heads, 128 inducing points · "
      "CA: 3 blocks, 8 heads, 8 CLS tokens, RoPE base 100000 · ICL: 8 blocks, 16 heads, 64-dim heads, MLP hidden 2048 · "
      "FF factor 2 · decoder: 6 heads × 64 · 5000 regression bins · ≤ 160 classes · 84M parameters (Technical Report).", 8.4, c=INK),
    T("Shape notation:  R = rows (n_train train + n_query query),  C = columns; the batch / n_estimators axis is omitted.  "
      "Targets y are added to the train rows only (at E0 and at L0); every query row reads the train rows.  "
      "Not shown: inference-time chunking, KV caching and the TabPFN preprocessing wrapper outside this network.  "
      "Panel colours: slate = preprocessing, blue = cell embedding, orange = distribution embedder, green = aggregator, violet = ICL transformer, rose = task heads.", 8.4, c=INK),
]
draw_box(1.8, 9.6, 176.4, foot, "#94a3b8", fc="#f8fafc", lw=1.1, padx=1.4, pady=0.85, radius=1.2)

FIG.savefig(os.path.join(HERE, "fig_tabpfn_v3_5_architecture.png"), dpi=150,
            facecolor="white")
FIG.savefig(os.path.join(HERE, "fig_tabpfn_v3_5_architecture.svg"), facecolor="white")
print("saved")
