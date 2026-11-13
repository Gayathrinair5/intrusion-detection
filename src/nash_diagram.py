"""
nash_diagram.py
Generates a simple, clear diagram showing how Game-Theoretic Nash Ensemble
works in the TabDDPM-NIDS research pipeline.
Output: figures/figure4_nash_ensemble_diagram.png
"""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

FIG = r"C:\Users\lenovo\Downloads\PhD_Malware _Research\figures"
os.makedirs(FIG, exist_ok=True)
OUT = os.path.join(FIG, "figure4_nash_ensemble_diagram.png")

fig, ax = plt.subplots(figsize=(16, 11))
ax.set_xlim(0, 16); ax.set_ylim(0, 11)
ax.axis("off"); ax.set_facecolor("white"); fig.patch.set_facecolor("white")

# ── Colour palette ─────────────────────────────────────────────────────────
C = {
    "input":   ("#D6EAF8", "#2E86C1"),
    "clf1":    ("#D5F5E3", "#1E8449"),
    "clf2":    ("#FEF9E7", "#B7950B"),
    "clf3":    ("#F4ECF7", "#7D3C98"),
    "matrix":  ("#FDEDEC", "#C0392B"),
    "lp":      ("#FDFEFE", "#566573"),
    "nash":    ("#EAFAF1", "#1E8449"),
    "output":  ("#EBF5FB", "#1A5276"),
    "arrow":   "#2C3E50",
    "text":    "#1A1A1A",
}

def rbox(ax, x, y, w, h, fc, ec, title, lines=None, ts=11, ls=9):
    r = FancyBboxPatch((x, y), w, h,
                        boxstyle="round,pad=0.12",
                        facecolor=fc, edgecolor=ec, lw=2.0, zorder=3)
    ax.add_patch(r)
    ty = y + h - 0.22
    ax.text(x + w/2, ty, title, ha="center", va="top",
            fontsize=ts, fontweight="bold", color=ec, zorder=4)
    if lines:
        gap = (h - 0.45) / (len(lines) + 0.3)
        for i, l in enumerate(lines):
            ax.text(x + w/2, ty - 0.38 - i*gap, l,
                    ha="center", va="top", fontsize=ls,
                    color="#2C3E50", zorder=4)

def arr(ax, x1, y1, x2, y2, label="", color="#2C3E50", lw=2.0):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", color=color,
                                lw=lw, mutation_scale=18), zorder=5)
    if label:
        mx, my = (x1+x2)/2+0.08, (y1+y2)/2
        ax.text(mx, my, label, fontsize=8.5, color="#555", fontstyle="italic", zorder=6)

# ══════════════════════════════════════════════════════════════════════════
# TITLE
# ══════════════════════════════════════════════════════════════════════════
ax.text(8, 10.65, "Game-Theoretic Nash Equilibrium Ensemble Optimizer",
        ha="center", va="top", fontsize=14, fontweight="bold", color="#1A1A1A")
ax.text(8, 10.28,
        "How the Nash Minimax LP solver assigns optimal classifier weights in TabDDPM-NIDS",
        ha="center", va="top", fontsize=10, color="#555", fontstyle="italic")

# ══════════════════════════════════════════════════════════════════════════
# STEP 1 — Augmented Training Data (top left)
# ══════════════════════════════════════════════════════════════════════════
rbox(ax, 0.3, 8.2, 3.5, 1.5, *C["input"],
     "① Augmented Training Set",
     ["185,832 samples", "(175,341 original + 10,491 synthetic)"],
     ts=10, ls=9)

# ══════════════════════════════════════════════════════════════════════════
# STEP 2 — Three Classifiers (middle top)
# ══════════════════════════════════════════════════════════════════════════
# DT
rbox(ax, 0.3, 5.9, 3.0, 1.9, *C["clf1"],
     "M1 · Decision Tree",
     ["random_state=42",
      "Per-class F1 scores:",
      "Analysis: 0.0338",
      "Backdoor: 0.0315",
      "Worms:    0.5106"],
     ts=10, ls=8.5)

# ET
rbox(ax, 4.3, 5.9, 3.0, 1.9, *C["clf2"],
     "M2 · Extra Trees",
     ["n_estimators=100",
      "Per-class F1 scores:",
      "Analysis: 0.0028",
      "Backdoor: 0.0265",
      "Worms:    0.2545"],
     ts=10, ls=8.5)

# RF
rbox(ax, 8.3, 5.9, 3.0, 1.9, *C["clf3"],
     "M3 · Random Forest",
     ["n_estimators=100",
      "Per-class F1 scores:",
      "Analysis: 0.0061",
      "Backdoor: 0.0291",
      "Worms:    0.2333"],
     ts=10, ls=8.5)

# Arrows: data → classifiers
arr(ax, 2.05, 8.2, 1.80, 7.80, color=C["input"][1])
arr(ax, 2.05, 8.2, 5.80, 7.80, color=C["input"][1])
arr(ax, 2.05, 8.2, 9.80, 7.80, color=C["input"][1])

ax.text(2.05, 8.1, "Train all 3\nclassifiers",
        ha="center", fontsize=8.5, color=C["input"][1], fontstyle="italic")

# ══════════════════════════════════════════════════════════════════════════
# STEP 3 — Payoff Matrix (centre)
# ══════════════════════════════════════════════════════════════════════════
rbox(ax, 3.5, 3.4, 5.5, 2.3, *C["matrix"],
     "② Payoff Matrix  A ∈ ℝ³ˣ¹⁰",
     ["Rows = 3 classifiers  |  Columns = 10 attack classes",
      "A[m, k] = F1-score of classifier m on class k",
      "         Analysis  Backdoor  DoS   ...  Worms",
      "  DT  [  0.0338    0.0315   0.2205 ...  0.5106 ]",
      "  ET  [  0.0028    0.0265   0.2037 ...  0.2545 ]",
      "  RF  [  0.0061    0.0291   0.1965 ...  0.2333 ]"],
     ts=10.5, ls=8.5)

arr(ax, 1.80, 5.90, 4.50, 5.70, color=C["clf1"][1])
arr(ax, 5.80, 5.90, 6.25, 5.70, color=C["clf2"][1])
arr(ax, 9.80, 5.90, 7.50, 5.70, color=C["clf3"][1])

ax.text(6.25, 5.5, "F1 scores fill the\npayoff matrix",
        ha="center", fontsize=8.5, color=C["matrix"][1], fontstyle="italic")

# ══════════════════════════════════════════════════════════════════════════
# STEP 4 — Game Theory Formulation (right side)
# ══════════════════════════════════════════════════════════════════════════
rbox(ax, 11.8, 5.9, 3.9, 2.2, *C["lp"],
     "③ 2-Player Zero-Sum Game",
     ["DEFENDER (ensemble) vs",
      "EVASIVE ATTACKER (class selector)",
      "",
      "Defender wants to maximise",
      "worst-case detection payoff",
      "across ALL attack classes"],
     ts=10, ls=9)

# Game theory label
ax.text(13.75, 7.5, "Von Neumann\nMinimax\nTheorem",
        ha="center", va="center", fontsize=9, color="#8E44AD",
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", fc="#F4ECF7",
                  ec="#7D3C98", lw=1.2))

# ══════════════════════════════════════════════════════════════════════════
# STEP 5 — HiGHS LP Solver (centre-bottom)
# ══════════════════════════════════════════════════════════════════════════
rbox(ax, 3.5, 1.3, 5.5, 1.9, *C["lp"],
     "④ Linear Programme  (HiGHS Solver)",
     ["Minimise  −v",
      "Subject to:  −Aᵀp + v·1 ≤ 0",
      "             Σ pₘ = 1   ,   pₘ ≥ 0   ,   v ≥ 0"],
     ts=10.5, ls=9)

arr(ax, 6.25, 3.4, 6.25, 3.2, color=C["matrix"][1])
arr(ax, 13.75, 5.9, 7.5, 3.0, color="#566573")

ax.text(11.5, 4.2, "Game formulated\nas LP", ha="center",
        fontsize=8.5, color="#566573", fontstyle="italic")

# ══════════════════════════════════════════════════════════════════════════
# STEP 6 — Nash Weights Result
# ══════════════════════════════════════════════════════════════════════════
rbox(ax, 0.3, 1.3, 2.9, 1.9, *C["nash"],
     "⑤ Nash Weights p*",
     ["DT  =  1.00  (100%)",
      "ET  =  0.00  ( 0%)",
      "RF  =  0.00  ( 0%)",
      "Game value v* = optimal"],
     ts=10, ls=9)

arr(ax, 3.5, 2.25, 3.2, 2.25, color=C["nash"][1])

ax.text(3.4, 0.9,
        "DT gets full weight because it\nminimises worst-case class error\n"
        "(minimax optimal on augmented data)",
        ha="center", fontsize=8.5, color=C["nash"][1], fontstyle="italic")

# ══════════════════════════════════════════════════════════════════════════
# STEP 7 — Final Ensemble Prediction
# ══════════════════════════════════════════════════════════════════════════
rbox(ax, 9.9, 1.3, 5.8, 1.9, *C["output"],
     "⑥ Final Nash Ensemble Prediction",
     ["P̂(Y|x) = Σ pₘ* · Pₘ(Y|x̃)",
      "        = 1.0 × P_DT(Y|x̃)  +  0 × P_ET  +  0 × P_RF",
      "ŷ = argmax P̂(Y=k|x)  over all 10 classes"],
     ts=10, ls=9)

arr(ax, 9.0, 1.3, 9.9, 2.0, color=C["output"][1])

# ══════════════════════════════════════════════════════════════════════════
# RESULTS BOX (far right)
# ══════════════════════════════════════════════════════════════════════════
rbox(ax, 11.5, 0.05, 4.2, 1.1, "#EAFAF1", "#1E8449",
     "⑦ Results on 82,332 Test Samples",
     ["Analysis F1 +200.7%  |  Backdoor F1 +77.7%  |  Worms F1 +52.8%"],
     ts=9.5, ls=8.5)

arr(ax, 13.6, 1.3, 13.6, 1.15, color="#1E8449")

# ══════════════════════════════════════════════════════════════════════════
# Step number labels along left margin
# ══════════════════════════════════════════════════════════════════════════
steps = [
    (0.05, 9.00, "STEP 1\nInput"),
    (0.05, 6.80, "STEP 2\nTrain"),
    (0.05, 4.40, "STEP 3\nPayoff"),
    (0.05, 2.15, "STEP 4\nLP"),
    (0.05, 0.60, "STEP 5\nResult"),
]
for sx, sy, st in steps:
    ax.text(sx, sy, st, ha="left", va="center", fontsize=8,
            color="#888", fontstyle="italic")

# ══════════════════════════════════════════════════════════════════════════
# Caption
# ══════════════════════════════════════════════════════════════════════════
fig.text(0.5, -0.04,
    "Figure 4. Game-Theoretic Nash Equilibrium Ensemble Optimizer in TabDDPM-NIDS.\n"
    "Three base classifiers (DT, ET, RF) are trained on the augmented dataset (①–②). "
    "Their per-class F1 scores populate a 3×10 payoff matrix (③) modelling a 2-player "
    "zero-sum game between the ensemble (Defender) and an adversarial class selector "
    "(Evasive Attacker). The von Neumann Minimax LP (④) is solved via the HiGHS solver "
    "to yield Nash equilibrium weights p* (⑤), mathematically guaranteeing maximal "
    "worst-case detection payoff. The weighted ensemble prediction (⑥) achieves "
    "Analysis F1 +200.7%, Backdoor F1 +77.7%, and Worms F1 +52.8% over the baseline (⑦).",
    ha="center", fontsize=10, fontstyle="italic",
    bbox=dict(boxstyle="round,pad=0.5", fc="#F8F9FA", ec="#CCCCCC", lw=1))

plt.tight_layout(rect=[0, 0.08, 1, 1])
fig.savefig(OUT, dpi=300, bbox_inches="tight", facecolor="white")
plt.close()

sz = os.path.getsize(OUT)
print(f"[SUCCESS] Nash diagram saved:")
print(f"  {OUT}")
print(f"  Size: {sz:,} bytes  ({sz/1024:.1f} KB)  |  300 DPI")

