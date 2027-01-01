"""Fig. 4, dimension III: external AUC of all 80 fitted models by label use before and after transfer."""
from figstyle import *
import pandas as pd, numpy as np
from matplotlib.lines import Line2D
t = pd.read_csv(f"{DATA}/S9_transitions.csv"); lab = lambda s: np.where(s.astype(bool), "one", "both")
t["tr"] = lab(t.single_class_prediction_source) + "-" + lab(t.single_class_prediction_external)
R = [("both-both", "both → both"), ("both-one", "both → one"), ("one-one", "one → one"), ("one-both", "one → both")]
H = 96; fig = plt.figure(figsize=(W * MM, H * MM))
for k, (e, n) in enumerate((("C", "NEUROCON to Tao Wu"), ("D", "Tao Wu to NEUROCON"))):
    ax = axes(fig, 30 + k * 73, 12, 66, 63); letter(fig, 30 + k * 73, 6, "ab"[k], n)
    ax.axhspan(.5, 1.5, color="#FBEDE6", lw=0, zorder=-2); ax.axvline(.5, color=MID, lw=.8, ls=(0, (3, 2)), zorder=0)
    for i, (q, _) in enumerate(R):
        g = t[(t.experiment_external == e) & (t.tr == q)].sort_values("roc_auc_external")
        for o, y0 in ((0, -.2), (100, .2)):
            last = []; 
            for x in g[g.overlap_pct == o].roc_auc_external:
                lv = 0
                while any(abs(x - u) < .017 and lv == v for u, v in last): lv += 1
                last.append((x, lv)); y = i + y0 + [0, -.11, .11, -.2, .2][lv]
                ax.plot(x, y, "o", ms=5, mfc="white" if o == 0 else OVL, mec=INK if o == 0 else OVL, mew=1)
        ax.text(.865, i, f"{len(g)}", ha="right", va="center", fontsize=9, fontweight="bold")
    ax.set(ylim=(3.5, -.5), xlim=(.3, .87), yticks=range(4), xticks=[.3, .4, .5, .6, .7, .8], xlabel="external AUC"); ax.spines["left"].set_visible(False)
    ax.set_yticklabels([r[1] for r in R] if k == 0 else []); ax.text(.865, -.62, "models", ha="right", fontsize=7.5, color=MID)
    if k == 0:
        ax.annotate("Fig. 5", (.7475, .8), xytext=(.772, .62), fontsize=7.8, color=INK, va="center")
        ax.get_yticklabels()[1].set_fontweight("bold"); ax.get_yticklabels()[1].set_color(EXT)
fig.text(28.5 / W, 1 - 11 / H, "labels assigned,\nsource → external", fontsize=7.5, color=MID, ha="right", va="center", linespacing=1.25)
fig.legend(handles=[Line2D([], [], marker="o", ls="", ms=5, mfc="white", mec=INK, label="0% overlap"), Line2D([], [], marker="o", ls="", ms=5, color=OVL, label="100% overlap"),
    Line2D([], [], color=MID, lw=.8, ls=(0, (3, 2)), label="AUC 0.5")], loc="lower center", bbox_to_anchor=(.56, .0), ncol=3, frameon=False, fontsize=8, handletextpad=.4)
save(fig, "Fig4")
