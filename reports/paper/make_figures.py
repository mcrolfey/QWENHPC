"""Figures for the JHM manuscript (static PNG, 300 dpi)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

BLUE, ORANGE, GRAY = "#2a78d6", "#eb6834", "#b9b8b0"
INK, INK2, GRID = "#1f1f1e", "#5f5e58", "#e4e3de"
plt.rcParams.update({"font.family": "Arial", "font.size": 9, "text.color": INK,
                     "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})

# ---------- Fig 1: workflow ----------
fig, ax = plt.subplots(figsize=(7.2, 3.3))
ax.set_xlim(0, 100); ax.set_ylim(0, 46); ax.axis("off")

def box(x, y, w, h, text, fc="#ffffff", ec=INK2, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2",
                                fc=fc, ec=ec, lw=0.9))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=6.9,
            fontweight="bold" if bold else "normal", linespacing=1.25)

def arrow(x0, y0, x1, y1):
    ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=0.9))

rows = [(29, "Microscope\n(phone microscope)", "512 × 512 px tiles\n(~61 per image)",
         "Tile P(asbestos)\n→ top-3 mean rule"),
        (6, "Macro\n(smartphone photos)", "Whole image\n(≤1,024 visual tokens)",
         "Image P(asbestos)\n→ threshold")]
for y, a, b, c in rows:
    box(0.5, y, 17, 11, a, fc="#e7f1fb", bold=True)
    box(21, y, 18, 11, b)
    box(63, y, 18, 11, c)
    box(85, y, 14, 11, "Asbestos?\nType?", fc="#f0efec", bold=True)
    arrow(18.3, y + 5.5, 20.3, y + 5.5)
    arrow(39.8, y + 5.5, 41.8, y + 5.5)
    arrow(59.8, y + 5.5, 62.3, y + 5.5)
    arrow(81.8, y + 5.5, 84.3, y + 5.5)
box(42.5, 6, 16.5, 34, "Qwen2.5-VL-7B\n+ QLoRA adapter\n(one per image type)\n\nPrompt:\n\"Does this … show\nasbestos? Yes/No\"\n\nP = p(Yes) /\n(p(Yes) + p(No))",
    fc="#ffffff", ec=BLUE, bold=False)
ax.text(50.5, 43.5, "Fine-tuned vision–language model", ha="center", fontsize=8, color=BLUE, fontweight="bold")
fig.savefig("fig1_workflow.png", dpi=300, bbox_inches="tight", facecolor="white")
plt.close(fig)

# ---------- Fig 2: tile aggregation rules ----------
rules = [("Mean of top 3 tiles (selected)", 0.909), ("Mean of top 5 tiles", 0.904),
         ("Any tile (max), tuned threshold", 0.891), ("95th percentile", 0.906),
         ("Fraction of tiles ≥ 0.9", 0.905), ("Mean of top 10 tiles", 0.892),
         ("90th percentile", 0.898), ("Fraction of tiles ≥ 0.7", 0.879),
         ("Fraction of tiles ≥ 0.5", 0.846), ("Mean of all tiles", 0.851),
         ("75th percentile", 0.858), ("Median tile", 0.768),
         ("Any tile ≥ 0.50 (default)", 0.614)]
fig, ax = plt.subplots(figsize=(6.3, 3.6))
y = np.arange(len(rules))[::-1]
cols = [BLUE if i == 0 else (ORANGE if "default" in r else GRAY) for i, (r, _) in enumerate(rules)]
ax.barh(y, [v for _, v in rules], height=0.62, color=cols, edgecolor="white", linewidth=1)
for yi, (r, v) in zip(y, rules):
    ax.text(v + 0.006, yi, f"{v:.3f}", va="center", fontsize=7.5, color=INK)
ax.set_yticks(y); ax.set_yticklabels([r for r, _ in rules], fontsize=8)
ax.set_xlim(0.5, 1.0)
ax.set_xlabel("Test balanced accuracy (1,781 microscope images)")
ax.xaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
ax.tick_params(axis="y", length=0)
fig.savefig("fig2_tile_rules.png", dpi=300, bbox_inches="tight", facecolor="white")
plt.close(fig)

# ---------- Fig 3: confusion matrices, expanded macro set ----------
names = ["Chrysotile", "Chrysotile +\norganic fibre", "Chrysotile +\norganic fibre +\ncement sheet", "Cement sheet\n(non-asbestos)"]
cm_a = np.array([[189, 2, 3, 22], [3, 4, 0, 0], [7, 1, 2, 1], [4, 0, 0, 211]])
cm_b = np.array([[207, 2, 5, 2], [0, 6, 1, 0], [5, 0, 6, 0], [2, 0, 0, 213]])
cmap = LinearSegmentedColormap.from_list("seq", ["#f7fafe", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.7), constrained_layout=True)
for ax, cm, title in [(axes[0], cm_a, "(a) Without synthetic data"), (axes[1], cm_b, "(b) With synthetic data")]:
    rown = cm / cm.sum(1, keepdims=True)
    ax.imshow(rown, cmap=cmap, vmin=0, vmax=1)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{cm[i, j]}", ha="center", va="center", fontsize=8.5,
                    color="white" if rown[i, j] > 0.55 else INK)
    ax.set_xticks(range(4)); ax.set_yticks(range(4))
    ax.set_xticklabels(names, fontsize=6.6); ax.set_yticklabels(names, fontsize=6.6)
    ax.set_xlabel("Predicted class"); ax.set_title(title, fontsize=9, loc="left")
    for s in ax.spines.values(): s.set_visible(False)
    ax.tick_params(length=0)
    ax.set_xticks(np.arange(-.5, 4, 1), minor=True); ax.set_yticks(np.arange(-.5, 4, 1), minor=True)
    ax.grid(which="minor", color="white", lw=2); ax.tick_params(which="minor", length=0)
axes[0].set_ylabel("True class")
fig.savefig("fig4_confusion_macro.png", dpi=300, bbox_inches="tight", facecolor="white")
plt.close(fig)

# ---------- Fig 4: detection summary ----------
models = [("Microscope model\n(1,781 test images)", 0.907, None, BLUE),
          ("Macro, 995 photos\n(145 test)", 0.952, (0.917, 0.986), ORANGE),
          ("Macro, 995 photos + synthetic\n(145 test)", 1.000, None, ORANGE),
          ("Macro, 2,968 photos\n(449 test)", 0.940, (0.917, 0.961), ORANGE),
          ("Macro, 2,968 photos + synthetic\n(449 test)", 0.991, (0.981, 0.998), ORANGE)]
fig, ax = plt.subplots(figsize=(6.0, 2.9))
yy = np.arange(len(models))[::-1]
for yi, (lab, v, ci, c) in zip(yy, models):
    if ci: ax.plot(ci, [yi, yi], color=c, lw=2, solid_capstyle="round")
    ax.plot(v, yi, "o", ms=8, color=c, mec="white", mew=1.5, zorder=3)
    ax.text(v, yi + 0.3, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5)
ax.set_yticks(yy); ax.set_yticklabels([m[0] for m in models], fontsize=7.8)
ax.set_xlim(0.85, 1.01); ax.set_ylim(-0.6, len(models) - 0.2)
ax.set_xlabel("Test accuracy, asbestos vs non-asbestos (95% CI where available)")
ax.xaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True); ax.tick_params(axis="y", length=0)
fig.savefig("fig3_detection_summary.png", dpi=300, bbox_inches="tight", facecolor="white")
plt.close(fig)
print("ok")
