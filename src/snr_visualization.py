"""
snr_visualization.py
Generates SNR Noise Filter visualization for the manuscript.
Shows BEFORE and AFTER filtering effect on features.
No PyTorch required — only numpy, sklearn, matplotlib.

Output: figures/figure3_snr_noise_filter.png  (300 DPI)
"""

import os, sys, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch
import matplotlib.colors as mcolors
from sklearn.feature_selection import mutual_info_classif, f_classif

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE = r"C:\Users\lenovo\Downloads\PhD_Malware _Research"
PROC = os.path.join(BASE, "data", "processed")
FIG  = os.path.join(BASE, "figures")
os.makedirs(FIG, exist_ok=True)

# ── Style ─────────────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.3, "grid.linestyle": "--",
    "figure.facecolor": "white", "axes.facecolor": "#FAFAFA",
})

# ── Load data ─────────────────────────────────────────────────────────────────
print("[+] Loading processed training data...", flush=True)
data = np.load(os.path.join(PROC, "train_data.npz"))
X, y = data["X"].astype(np.float32), data["y"].astype(np.int64)
print(f"    Shape: {X.shape[0]:,} x {X.shape[1]} features", flush=True)

with open(os.path.join(PROC, "metadata.json")) as f:
    meta = json.load(f)
class_map = meta["class_mapping"]
class_names = [class_map[str(i)] for i in range(len(class_map))]
n_features = X.shape[1]

# ── Compute SNR weights (same logic as noise_filter.py) ───────────────────────
print("[+] Computing SNR feature weights...", flush=True)
np.random.seed(42)
sub_idx = np.random.choice(len(X), size=min(len(X), 20000), replace=False)
Xs, ys  = X[sub_idx], y[sub_idx]

mi      = mutual_info_classif(Xs, ys, random_state=42)
f_scores, _ = f_classif(Xs, ys)
f_scores    = np.nan_to_num(f_scores, nan=0.0)

mi_norm = (mi - mi.min()) / (mi.max() - mi.min() + 1e-8)
f_norm  = (f_scores - f_scores.min()) / (f_scores.max() - f_scores.min() + 1e-8)

snr     = 0.6 * mi_norm + 0.4 * f_norm
weights = 1.0 / (1.0 + np.exp(-10.0 * (snr - 0.2)))
weights = np.clip(weights, 0.01, 1.0)

# Categorise features
high_sig  = np.sum(weights >= 0.8)
med_sig   = np.sum((weights >= 0.2) & (weights < 0.8))
low_sig   = np.sum(weights < 0.2)
mean_w    = np.mean(weights)

print(f"    High-signal (w >= 0.80): {high_sig} features")
print(f"    Medium-signal (0.20-0.80): {med_sig} features")
print(f"    Attenuated (w < 0.20):   {low_sig} features")
print(f"    Mean weight: {mean_w:.4f}", flush=True)

# Apply filter
X_filtered = X * weights

# ── Figure layout: 2 rows x 2 cols + 1 wide bar at bottom ────────────────────
fig = plt.figure(figsize=(16, 15))
gs  = gridspec.GridSpec(3, 2, figure=fig, hspace=0.42, wspace=0.32,
                         height_ratios=[1.4, 1.2, 1.0])

ax_bar  = fig.add_subplot(gs[0, :])      # Top: full-width SNR weight bar
ax_mi   = fig.add_subplot(gs[1, 0])      # Mutual Information
ax_anova= fig.add_subplot(gs[1, 1])      # ANOVA F-score
ax_bef  = fig.add_subplot(gs[2, 0])      # Feature variance BEFORE
ax_aft  = fig.add_subplot(gs[2, 1])      # Feature variance AFTER

feat_idx = np.arange(n_features)

# ── Colour by weight category ──────────────────────────────────────────────────
bar_colors = []
for w in weights:
    if w >= 0.8:   bar_colors.append("#27AE60")   # green  = high signal
    elif w >= 0.2: bar_colors.append("#F39C12")   # orange = medium
    else:          bar_colors.append("#E74C3C")   # red    = attenuated

# ════════════════════════════════════════════════════════════════════════════
# PLOT 1 — Full SNR weight bar chart
# ════════════════════════════════════════════════════════════════════════════
bars = ax_bar.bar(feat_idx, weights, color=bar_colors,
                  edgecolor="none", linewidth=0, zorder=3)

ax_bar.axhline(0.80, color="#27AE60", lw=1.6, ls="--", alpha=0.8,
               label=f"High-signal threshold (w=0.80) — {high_sig} features")
ax_bar.axhline(0.20, color="#E74C3C", lw=1.6, ls="--", alpha=0.8,
               label=f"Attenuation threshold (w=0.20) — {low_sig} features attenuated")
ax_bar.axhline(mean_w, color="#8E44AD", lw=1.4, ls=":",
               label=f"Mean weight = {mean_w:.4f}")

# Shade attenuated zone
ax_bar.axhspan(0, 0.20, alpha=0.07, color="#E74C3C")
ax_bar.text(n_features*0.98, 0.10, "Attenuation\nzone",
            ha="right", fontsize=9, color="#C0392B", fontstyle="italic")

ax_bar.set_xlabel("Feature Index", fontsize=12, fontweight="bold")
ax_bar.set_ylabel("SNR Attention Weight  wⱼ", fontsize=12, fontweight="bold")
ax_bar.set_title(
    "Panel A — SNR Feature Attention Weights\n"
    "SNRⱼ = 0.6 × MI(Xⱼ, Y)  +  0.4 × ANOVA-F(Xⱼ, Y)  →  wⱼ = σ(10·(SNRⱼ − 0.2))",
    fontsize=11, fontweight="bold")
ax_bar.set_xlim(-1, n_features)
ax_bar.set_ylim(0, 1.08)
ax_bar.legend(fontsize=9.5, loc="upper left")

# Colour legend patches
from matplotlib.patches import Patch
ax_bar.legend(handles=[
    Patch(fc="#27AE60", label=f"High-signal (w ≥ 0.80) : {high_sig} features"),
    Patch(fc="#F39C12", label=f"Medium-signal (0.20–0.80) : {med_sig} features"),
    Patch(fc="#E74C3C", label=f"Attenuated (w < 0.20) : {low_sig} features"),
    plt.Line2D([0],[0], color="#8E44AD", ls=":", lw=1.5,
               label=f"Mean weight = {mean_w:.4f}"),
], fontsize=9.5, loc="upper right")

# ════════════════════════════════════════════════════════════════════════════
# PLOT 2 — Mutual Information scores
# ════════════════════════════════════════════════════════════════════════════
mi_colors = plt.cm.Blues(mi_norm)
ax_mi.bar(feat_idx, mi_norm, color=mi_colors, edgecolor="none", zorder=3)
ax_mi.set_title("Panel B — Normalised Mutual Information\nMI(Xⱼ, Y) → higher = more class-discriminative",
                fontsize=10, fontweight="bold")
ax_mi.set_xlabel("Feature Index", fontsize=10)
ax_mi.set_ylabel("Normalised MI Score", fontsize=10)
ax_mi.set_xlim(-1, n_features)

# ════════════════════════════════════════════════════════════════════════════
# PLOT 3 — ANOVA F-scores
# ════════════════════════════════════════════════════════════════════════════
f_colors = plt.cm.Oranges(f_norm)
ax_anova.bar(feat_idx, f_norm, color=f_colors, edgecolor="none", zorder=3)
ax_anova.set_title("Panel C — Normalised ANOVA F-Statistic\nF̃(Xⱼ, Y) → between-class vs within-class variance",
                   fontsize=10, fontweight="bold")
ax_anova.set_xlabel("Feature Index", fontsize=10)
ax_anova.set_ylabel("Normalised F-Score", fontsize=10)
ax_anova.set_xlim(-1, n_features)

# ════════════════════════════════════════════════════════════════════════════
# PLOT 4 — Feature std deviation BEFORE vs AFTER (top 20 features by SNR)
# ════════════════════════════════════════════════════════════════════════════
# Show top 20 features by SNR weight for clarity
top20 = np.argsort(weights)[::-1][:20]
std_before = X[:, top20].std(axis=0)
std_after  = X_filtered[:, top20].std(axis=0)

x20 = np.arange(20)
w20 = 0.35
ax_bef.bar(x20 - w20/2, std_before, w20,
           color="#AED6F1", edgecolor="#2E86C1", lw=0.8,
           label="Before SNR Filter", zorder=4)
ax_bef.bar(x20 + w20/2, std_after, w20,
           color="#A9DFBF", edgecolor="#1E8449", lw=0.8,
           label="After SNR Filter", zorder=4)
ax_bef.set_title("Panel D — Feature Std Dev: Before vs After\n(Top 20 High-Signal Features — minimal change ✅)",
                 fontsize=10, fontweight="bold")
ax_bef.set_xlabel("Feature Rank (top 20 by SNR weight)", fontsize=10)
ax_bef.set_ylabel("Standard Deviation", fontsize=10)
ax_bef.set_xticks(x20)
ax_bef.set_xticklabels([f"F{i}" for i in top20], rotation=45, ha="right", fontsize=8)
ax_bef.legend(fontsize=9)

# ── Bottom 5 (attenuated) features ───────────────────────────────────────────
bot5 = np.argsort(weights)[:5]
std_before5 = X[:, bot5].std(axis=0)
std_after5  = X_filtered[:, bot5].std(axis=0)

x5 = np.arange(5)
ax_aft.bar(x5 - w20/2, std_before5, w20,
           color="#F1948A", edgecolor="#C0392B", lw=0.8,
           label="Before SNR Filter", zorder=4)
ax_aft.bar(x5 + w20/2, std_after5, w20,
           color="#FAD7A0", edgecolor="#E67E22", lw=0.8,
           label="After SNR Filter (attenuated)", zorder=4)

# Reduction annotation
for i, (b, a) in enumerate(zip(std_before5, std_after5)):
    pct = (1 - a/max(b, 1e-8)) * 100
    ax_aft.text(x5[i], max(b, a) + 0.005, f"−{pct:.0f}%",
                ha="center", fontsize=9, color="#C0392B", fontweight="bold")

ax_aft.set_title("Panel E — Feature Std Dev: Before vs After\n(Bottom 5 Low-Signal Features — attenuated ↓)",
                 fontsize=10, fontweight="bold")
ax_aft.set_xlabel("Feature Rank (bottom 5 — attenuated by SNR filter)", fontsize=10)
ax_aft.set_ylabel("Standard Deviation", fontsize=10)
ax_aft.set_xticks(x5)
ax_aft.set_xticklabels([f"F{i}\nw={weights[i]:.3f}" for i in bot5], fontsize=8.5)
ax_aft.legend(fontsize=9)

# ── Main figure caption ───────────────────────────────────────────────────────
fig.text(0.5, -0.04,
    "Figure 3. SNR Noise-Aware Feature Saliency Filter visualisation on UNSW-NB15 (175,341 training samples).\n"
    f"(A) Per-feature SNR attention weights: {high_sig} high-signal features (w ≥ 0.80, green), "
    f"{med_sig} medium-signal (orange), {low_sig} attenuated (w < 0.20, red). Mean weight = {mean_w:.4f}.\n"
    "(B) Normalised Mutual Information and (C) ANOVA F-statistic — inputs to the composite SNR metric.\n"
    "(D) Top-20 high-signal features show minimal standard deviation change after filtering (signal preserved).\n"
    "(E) Bottom-5 low-signal features are attenuated — their variance is significantly reduced, "
    "preventing the diffusion model from learning noise correlations.",
    ha="center", fontsize=10, fontstyle="italic",
    bbox=dict(boxstyle="round,pad=0.5", fc="#F8F9FA", ec="#CCCCCC", lw=1))

plt.suptitle("TabDDPM-NIDS: Noise-Aware Feature Saliency Layer (SNR Filter)\nBefore and After Feature Attenuation on UNSW-NB15",
             fontsize=13, fontweight="bold", y=1.02)

OUT = os.path.join(FIG, "figure3_snr_noise_filter.png")
fig.savefig(OUT, dpi=300, bbox_inches="tight", facecolor="white")
plt.close()

sz = os.path.getsize(OUT)
print(f"\n[SUCCESS] SNR figure saved:")
print(f"  {OUT}")
print(f"  Size: {sz:,} bytes  ({sz/1024:.1f} KB)  |  300 DPI")
print(f"\nSummary of SNR Filter Results:")
print(f"  High-signal features (w >= 0.80) : {high_sig}")
print(f"  Medium-signal (0.20-0.80)        : {med_sig}")
print(f"  Attenuated (w < 0.20)            : {low_sig}")
print(f"  Mean weight                      : {mean_w:.4f}")

