"""Fig. 5: one ResNet50V2 model at its source threshold. Uses confusion counts and binned external scores."""
from figstyle import *
import pandas as pd, numpy as np
m = pd.read_csv(f"{DATA}/S1_all_160_original_recomputed_metrics.csv"); b = pd.read_csv(f"{DATA}/S15_threshold_example_bins.csv")
q = lambda e: m[(m.experiment == e) & (m.architecture == "ResNet50V2") & (m.source_fold == 2) & (m.overlap_pct == 0)].iloc[0]
H = 74; fig = plt.figure(figsize=(W * MM, H * MM))
def cm(ax, r, col, title):
    M = np.array([[r.tp, r.fn], [r.fp, r.tn]], int); ok = np.array([[1, 0], [0, 1]])
    for i in range(2):
        for j in range(2):
            z = M[i, j]; good = ok[i, j]
            ax.add_patch(plt.Rectangle((j, i), .96, .94, fc=(col if good else "#D7DCE1") if z else "white", ec=HAIR, lw=.7))
            ax.text(j + .48, i + .5, z, ha="center", va="center", fontsize=13, fontweight="bold", color="white" if z and good else (INK if z else MID))
    ax.set(xlim=(-.02, 2), ylim=(2, -.02), xticks=[.48, 1.48], yticks=[.47, 1.47]); ax.set_xticklabels(["called PD", "called HC"]); ax.set_yticklabels(["PD", "HC"]); ax.xaxis.tick_top(); ax.tick_params(length=0)
    for s in ax.spines.values(): s.set_visible(False)
for k, (e, col, t, u) in enumerate((("A", SRC, "Source fold", "NEUROCON, 9 participants"), ("C", EXT, "External cohort", "Tao Wu, 40 participants"))):
    r = q(e); x = 9 + k * 42; letter(fig, x - 7, 5, "ab"[k], t); fig.text((x - 2) / W, 1 - 9.3 / H, u, fontsize=7.8, color=MID)
    cm(axes(fig, x, 17, 32, 30), r, col, t)
    for i, (n, v) in enumerate((("AUC", r.roc_auc), ("Sensitivity", r.sensitivity), ("Specificity", r.specificity))):
        y = 54.5 + i * 5; fig.text(x / W, 1 - y / H, n, fontsize=8); fig.text((x + 31) / W, 1 - y / H, f"{v:.4f}" if n == "AUC" else f"{v:.2f}", fontsize=8, ha="right", fontweight="bold")
letter(fig, 91, 5, "c", "External scores against the source threshold")
ax = axes(fig, 101, 13, 71, 47); w = .02
for lbl, sg, fc, n in ((1, 1, "#4A5560", "PD"), (0, -1, "white", "HC")):
    g = b[(b.reference_pd == lbl) & (b.bin_left >= .629)]
    ax.bar((g.bin_left + g.bin_right) / 2, sg * g["count"], .0186, color=fc, ec="#4A5560", lw=1)
    ax.text(.758, sg * 4.2, f"{n}\n(20)", fontsize=8.5, fontweight="bold", va="center", ha="left")
ax.axhline(0, color=INK, lw=.8); ax.axvline(.615, color=EXT, lw=2)
ax.text(.619, 8.3, "source threshold 0.615", color=EXT, fontsize=8, fontweight="bold", ha="left"); 
ax.text(.591, -6.3, "called HC", fontsize=8, color=MID, ha="center"); ax.text(.637, -6.3, "called PD", fontsize=8, color=MID, ha="center")
ax.set(xlim=(.568, .775), ylim=(-9, 9.3), xticks=[.6, .65, .7, .75], yticks=[-8, -4, 0, 4, 8], xlabel="mean PD score per participant", ylabel="participants per bin"); ax.set_yticklabels([8, 4, 0, 4, 8])
save(fig, "Fig5")
