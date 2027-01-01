"""Fig. 2, dimension I: overlap contrasts at source and after transfer, and the effect of evaluation size."""
from figstyle import *
import pandas as pd, numpy as np
c = pd.read_csv(f"{DATA}/S2_fold_aware_95ci_all_24_contrasts.csv").set_index(["experiment", "architecture"])
d = pd.read_csv(f"{RES}/matched_size/subset_draws.csv.gz"); d = d[d.strategy == "balanced_minimum_reuse"]
s = pd.read_csv(f"{RES}/matched_size/summary.csv").iloc[0]
H = 120
fig = plt.figure(figsize=(W * MM, H * MM))
letter(fig, 2, 5, "a", "Overlap contrast Δ, same fitted models at source and on external patients")
for k, (src, ext, t, sub) in enumerate((("A", "C", "Trained on NEUROCON", "external test in Tao Wu"), ("B", "D", "Trained on Tao Wu", "external test in NEUROCON"))):
    ax = axes(fig, 27 + k * 75, 19, 70, 45)
    fig.text((27 + k * 75) / W, 1 - 11.5 / H, t, fontsize=8.5, fontweight="bold"); fig.text((27 + k * 75) / W, 1 - 15.6 / H, sub, fontsize=7.8, color=MID)
    ax.axvline(0, color=MID, lw=.8, zorder=0)
    for i, a in enumerate(ARCH):
        if i % 2 == 0: ax.axhspan(i - .5, i + .5, color=PALE, lw=0, zorder=-1)
        for e, col, dy, mk in ((src, SRC, -.17, "o"), (ext, EXT, .17, "D")):
            r = c.loc[(e, a)]
            ax.plot([r.ci95_low * 100, r.ci95_high * 100], [i + dy] * 2, color=col, lw=1.5, solid_capstyle="butt")
            ax.plot(r.paired_delta * 100, i + dy, mk, color=col, ms=5.5 if mk == "o" else 4.8, mec="white", mew=.6)
    ax.set(ylim=(3.5, -.5), xlim=(-13, 25), xticks=range(-10, 26, 5), yticks=range(4), xlabel="AUC(100%) − AUC(0%), percentage points")
    ax.set_yticklabels(ARCH if k == 0 else []); ax.spines["left"].set_visible(False)
for x, col, mk, t in ((122, SRC, "o", "source folds"), (150, EXT, "D", "external")):
    fig.text((x + 4) / W, 1 - 5 / H, t, fontsize=8, color=col, fontweight="bold")
    fig.add_artist(plt.Line2D([(x - 2) / W, (x + 2.8) / W], [1 - 4 / H] * 2, color=col, lw=1.5)); fig.add_artist(plt.Line2D([(x + .4) / W], [1 - 4 / H], marker=mk, color=col, ms=5, mec="white", mew=.6))
letter(fig, 2, 79, "b", "Typical size of the contrast (median |Δ| across the eight comparisons)")
ax = axes(fig, 27, 85, 145, 23)
v = d.matched_external_median_pp; n, b = np.histogram(v, np.arange(0, 7.01, .25)); ax.bar(b[:-1], n / n.max(), .23, align="edge", color="#E3B49E", lw=0)
ax.plot([s.matched_external_q025_pp, s.matched_external_q975_pp], [-.09] * 2, color=EXT, lw=2.2, solid_capstyle="butt", clip_on=False)
for x, col in ((s.full_external_median_pp, EXT), (s.source_median_pp, SRC)): ax.plot([x] * 2, [0, 1.3], color=col, lw=2)
ax.text(.62, 1.27, "external, full cohort  0.53", color=EXT, fontsize=8, fontweight="bold", va="center")
ax.text(3.7, 1.27, "source folds  3.61", color=SRC, fontsize=8, fontweight="bold", va="center")
ax.text(7, .72, "external, matched to source fold size  2.50", ha="right", color=EXT, fontsize=8, fontweight="bold", va="center"); ax.text(7, .47, "central 95% of subsets, 1.11 to 4.56", ha="right", color=MID, fontsize=7.8, va="center")
ax.plot(s.matched_external_median_pp, -.09, "D", color=EXT, ms=5.5, mec="white", mew=.6, clip_on=False, zorder=5)
ax.set(xlim=(0, 7), ylim=(-.18, 1.4), yticks=[], xticks=range(8), xlabel="median |Δ|, percentage points"); ax.spines["left"].set_visible(False)
save(fig, "Fig2")
