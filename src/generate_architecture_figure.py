"""
generate_architecture_figure.py
Generates a high-resolution (300 DPI) system architecture figure for
the TabDDPM-NIDS manuscript — suitable for Scientific Reports submission.
Output: figures/figure1_system_architecture.png
"""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.lines import Line2D

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "figures")
os.makedirs(OUT_DIR, exist_ok=True)
OUT_PATH = os.path.join(OUT_DIR, "figure1_system_architecture.png")

# ── Colour palette ─────────────────────────────────────────────────────────
C = {
    "data":    "#D6EAF8",  "data_b":    "#2E86C1",
    "pre":     "#D5F5E3",  "pre_b":     "#1E8449",
    "snr":     "#FEF9E7",  "snr_b":     "#B7950B",
    "diff":    "#F4ECF7",  "diff_b":    "#7D3C98",
    "ddim":    "#EBE2F5",  "ddim_b":    "#6C3483",
    "aug":     "#EAECEE",  "aug_b":     "#566573",
    "game":    "#FDEDEC",  "game_b":    "#C0392B",
    "eval":    "#E8F8F5",  "eval_b":    "#117A65",
    "arrow":   "#2C3E50",
    "white":   "#FFFFFF",
}

fig, ax = plt.subplots(figsize=(14, 20))
ax.set_xlim(0, 14)
ax.set_ylim(0, 20)
ax.axis("off")
ax.set_facecolor("#FAFAFA")
fig.patch.set_facecolor("#FAFAFA")

# ── Helper functions ────────────────────────────────────────────────────────

def box(ax, x, y, w, h, fc, ec, title, lines=None, title_size=11, line_size=8.5):
    """Draw a rounded box with title + optional detail lines."""
    rect = FancyBboxPatch((x, y), w, h,
                          boxstyle="round,pad=0.08",
                          facecolor=fc, edgecolor=ec, linewidth=1.8, zorder=3)
    ax.add_patch(rect)
    # title
    ty = y + h - 0.30
    ax.text(x + w/2, ty, title, ha="center", va="top",
            fontsize=title_size, fontweight="bold", color=ec, zorder=4,
            wrap=True)
    if lines:
        gap = (h - 0.45) / (len(lines) + 0.5)
        for i, line in enumerate(lines):
            ax.text(x + w/2, ty - 0.38 - i*gap, line,
                    ha="center", va="top", fontsize=line_size,
                    color="#2C3E50", zorder=4,
                    fontstyle="italic" if line.startswith("→") else "normal")

def arrow(ax, x1, y1, x2, y2, label=""):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", color=C["arrow"],
                                lw=1.6, mutation_scale=16),
                zorder=5)
    if label:
        mx, my = (x1+x2)/2, (y1+y2)/2
        ax.text(mx+0.1, my, label, fontsize=7.5, color="#555555", zorder=6)

def side_arrow(ax, x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", color=C["arrow"],
                                lw=1.4, mutation_scale=13,
                                connectionstyle="arc3,rad=0.0"),
                zorder=5)

# ── Title ───────────────────────────────────────────────────────────────────
ax.text(7, 19.65, "TabDDPM-NIDS: End-to-End System Architecture",
        ha="center", va="top", fontsize=14, fontweight="bold", color="#1A1A1A")
ax.text(7, 19.30, "Figure 1  |  Manuscript: TabDDPM-NIDS (UNSW-NB15 · Scientific Reports)",
        ha="center", va="top", fontsize=9, color="#555555", style="italic")

# ── STAGE BOXES (top → bottom, left-aligned) ────────────────────────────────
BW = 12.4   # box width
BX = 0.8    # box x-start

# ① Input
box(ax, BX, 17.8, BW, 1.30, C["data"], C["data_b"],
    "①  RAW INPUT  —  UNSW-NB15 Dataset",
    ["Train: 175,341 records  ·  Test: 82,332 records  ·  49 raw features  ·  10 traffic classes",
     "Temporal pre-defined split (Jan 1–16 train  /  Jan 17–22 test)  —  zero random shuffling"],
    title_size=11)

arrow(ax, 7, 17.80, 7, 17.42)

# ② Preprocessing
box(ax, BX, 16.1, BW, 1.25, C["pre"], C["pre_b"],
    "②  PREPROCESSING  PIPELINE",
    ["LabelEncoder → proto, service, state  (categorical → integer)",
     "MinMaxScaler → fit on train only → applied to test  (no leakage)",
     "Missing values → column median imputation  ·  class label mapping 0–9"],
    title_size=11)

arrow(ax, 7, 16.10, 7, 15.72)

# ③ SNR Filter
box(ax, BX, 14.35, BW, 1.30, C["snr"], C["snr_b"],
    "③  NOISE-AWARE FEATURE SALIENCY LAYER  (SNR Filter)",
    ["SNRⱼ = 0.6 · MI(Xⱼ, Y)  +  0.4 · ANOVA-F(Xⱼ, Y)   (normalised to [0, 1])",
     "Soft attention: wⱼ = σ(10·(SNRⱼ − 0.2))   ·   X̃ = X ⊙ w",
     "5 features attenuated (w < 0.20)   ·   11 high-signal (w ≥ 0.80)   ·   mean w = 0.5803"],
    title_size=11)

arrow(ax, 7, 14.35, 7, 13.97)

# ④ TabDDPM — split into two sub-boxes side by side
# Left: forward diffusion
box(ax, BX, 12.10, 5.9, 1.80, C["diff"], C["diff_b"],
    "④a  FORWARD DIFFUSION",
    ["q(xₜ|x₀) = 𝒩(√ᾱₜ x₀, (1−ᾱₜ)I)",
     "T = 200 timesteps",
     "Linear β schedule: 1×10⁻⁴ → 0.02"],
    title_size=10, line_size=8.5)

# Right: denoising network
box(ax, BX+6.1, 12.10, 6.1, 1.80, C["diff"], C["diff_b"],
    "④b  DENOISING NETWORK  ε_θ(xₜ, t, c)",
    ["Sinusoidal t-emb ∈ ℝ⁶⁴  +  Class-emb ∈ ℝ⁶⁴  →  h_cond ∈ ℝ¹²⁸",
     "2 × ResBlock (hidden=192, SiLU, LayerNorm, Dropout=0.05)",
     "AdamW lr=1.5×10⁻³  ·  batch=512  ·  8 epochs  ·  loss=0.04510"],
    title_size=10, line_size=8.5)

# Arrows into sub-boxes and connecting them
arrow(ax, 7, 14.35, 3.75, 13.90)
arrow(ax, 7, 14.35, 10.85, 13.90)
# Connecting arrow between 4a and 4b
ax.annotate("", xy=(6.9, 13.0), xytext=(6.7, 13.0),
            arrowprops=dict(arrowstyle="-|>", color=C["diff_b"], lw=1.4, mutation_scale=13),
            zorder=5)

arrow(ax, 7, 12.10, 7, 11.72)

# ⑤ DDIM
box(ax, BX, 10.30, BW, 1.30, C["ddim"], C["ddim_b"],
    "⑤  DDIM ACCELERATED REVERSE SAMPLING  (12× speedup)",
    ["S = 25 non-Markovian steps  ·  η = 0  (fully deterministic)",
     "x̂₀ = clip((xₜ − √(1−ᾱₜ)·ε_θ) / √ᾱₜ,  0, 1)",
     "Generated: 10,491 synthetic minority samples  in  4.96 seconds  (>2,100 records/sec)"],
    title_size=11)

arrow(ax, 7, 10.30, 7, 9.92)

# ⑥ Augmentation + Classifiers
box(ax, BX, 8.45, BW, 1.40, C["aug"], C["aug_b"],
    "⑥  AUGMENTED TRAINING  →  MULTI-CLASSIFIER ENSEMBLE",
    ["175,341 original  +  10,491 synthetic  =  185,832 total training samples",
     "Three base classifiers trained on augmented + SNR-filtered data:",
     "Decision Tree (random_state=42)   ·   ExtraTrees (n=100)   ·   RandomForest (n=100)"],
    title_size=11)

arrow(ax, 7, 8.45, 7, 8.07)

# ⑦ Nash Optimizer
box(ax, BX, 6.35, BW, 1.65, C["game"], C["game_b"],
    "⑦  GAME-THEORETIC NASH EQUILIBRIUM ENSEMBLE OPTIMIZER",
    ["Payoff matrix A ∈ ℝ³ˣ¹⁰  where  Aₘₖ = F1-score of classifier m on class k",
     "2-player zero-sum game:  Defender (ensemble)  vs  Evasive Attacker (class selector)",
     "Minimax LP:  min −v   s.t.   −Aᵀp + v·1 ≤ 0,   Σpₘ = 1,   pₘ ≥ 0",
     "HiGHS LP Solver  →  Nash weights:  DT=1.0  ·  ET=0.0  ·  RF=0.0  ·  Game value v*"],
    title_size=11, line_size=8.5)

arrow(ax, 7, 6.35, 7, 5.97)

# ⑧ Evaluation
box(ax, BX, 4.35, BW, 1.60, C["eval"], C["eval_b"],
    "⑧  EVALUATION  —  82,332 Independent Test Samples  (Temporal Isolation)",
    ["Classification:  per-class F1 · Precision · Recall · Macro-F1 · Overall Accuracy",
     "Generation Quality:  PRD ↓ · RMSE ↓ · MAE ↓   (TabDDPM vs CE-GAN)",
     "Key results:  Analysis F1 +200.7%  ·  Backdoor +77.7%  ·  Worms +52.8%",
     "Shellcode Recall 65.3%  ·  Normal Precision 94.5%  ·  Macro-F1 47.28%"],
    title_size=11, line_size=8.5)

# ── Legend ──────────────────────────────────────────────────────────────────
legend_items = [
    mpatches.Patch(fc=C["data"],  ec=C["data_b"],  label="Data Input"),
    mpatches.Patch(fc=C["pre"],   ec=C["pre_b"],   label="Preprocessing"),
    mpatches.Patch(fc=C["snr"],   ec=C["snr_b"],   label="SNR Noise Filter"),
    mpatches.Patch(fc=C["diff"],  ec=C["diff_b"],  label="Diffusion Model"),
    mpatches.Patch(fc=C["ddim"],  ec=C["ddim_b"],  label="DDIM Sampling"),
    mpatches.Patch(fc=C["aug"],   ec=C["aug_b"],   label="Augmentation & Classifiers"),
    mpatches.Patch(fc=C["game"],  ec=C["game_b"],  label="Nash Ensemble (Game Theory)"),
    mpatches.Patch(fc=C["eval"],  ec=C["eval_b"],  label="Evaluation"),
]
ax.legend(handles=legend_items, loc="lower center", bbox_to_anchor=(0.5, 0.0),
          ncol=4, fontsize=8.5, framealpha=0.9, edgecolor="#AAAAAA",
          title="Stage Colour Code", title_fontsize=9)

# ── Caption ─────────────────────────────────────────────────────────────────
ax.text(7, 3.95,
    "Figure 1. End-to-end architecture of the proposed TabDDPM-NIDS framework on UNSW-NB15.\n"
    "Eight modular stages transform raw network traffic records into a game-theoretically optimised\n"
    "intrusion detection ensemble, with the temporal test partition kept isolated throughout.",
    ha="center", va="top", fontsize=8.5, color="#333333", style="italic",
    bbox=dict(boxstyle="round,pad=0.4", fc="#F8F9FA", ec="#CCCCCC", lw=1))

plt.tight_layout(pad=0.5)
plt.savefig(OUT_PATH, dpi=300, bbox_inches="tight", facecolor="#FAFAFA")
plt.close()
print(f"[SUCCESS] Figure saved to:\n  {OUT_PATH}")

import os
size = os.path.getsize(OUT_PATH)
print(f"[INFO] File size: {size:,} bytes  ({size/1024:.1f} KB)")
print("[INFO] Resolution: 300 DPI — suitable for Scientific Reports submission")

