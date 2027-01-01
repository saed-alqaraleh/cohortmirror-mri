"""Fig. 3, dimension II: source-to-external architecture order, and the pairs behind the source ranking."""
from figstyle import *
import pandas as pd, numpy as np
c = pd.read_csv(f"{DATA}/S2_fold_aware_95ci_all_24_contrasts.csv").set_index(["experiment", "architecture"])
p = pd.read_csv(f"{DATA}/S11_case_control_pairs.csv").set_index(["experiment", "architecture", "overlap_pct", "pairs"])
H = 124; GOLD = "#C08A10"
COL = dict(zip(ARCH, (INK, GOLD, "#8A949E", "#8A949E"))); MK = dict(zip(ARCH, "osD^"))
fig = plt.figure(figsize=(W * MM, H * MM))
letter(fig, 2, 5, "a", "Mean fold AUC of the four candidates before and after transfer")
XS = (13, 53, 97, 137)
for k, (s, e, o) in enumerate((("A", "C", 0), ("A", "C", 100), ("B", "D", 0), ("B", "D", 100))):
    ax = axes(fig, XS[k], 21, 27, 48); f = f"mean_fold_auc_{o}"
    if k % 2 == 0: fig.text(XS[k] / W, 1 - 11.5 / H, "NEUROCON to Tao Wu" if s == "A" else "Tao Wu to NEUROCON", fontsize=8.5, fontweight="bold")
    fig.text(XS[k] / W, 1 - 16.5 / H, f"{o}% overlap", fontsize=8, color=INK if o == 0 else OVL, fontweight="bold")
    S = {a: c.loc[(s, a), f] for a in ARCH}; E = {a: c.loc[(e, a), f] for a in ARCH}; lead = max(S, key=S.get); best = max(E, key=E.get)
    for a in ARCH[::-1]:
        L = a == lead
        ax.plot([0, 1], [S[a], E[a]], color=COL[a], lw=2.2 if L else 1.1, zorder=3 if L else 2)
        ax.plot([0, 1], [S[a], E[a]], MK[a], color=COL[a], ms=6 if L else 4.6, mec="white", mew=.6, zorder=4, clip_on=False, lw=0)
    g = 100 * (E[best] - E[lead])
    if best != lead:
        ax.plot([1.14] * 2, [E[lead], E[best]], color=INK, lw=.9, clip_on=False)
        for y in (E[lead], E[best]): ax.plot([1.09, 1.19], [y] * 2, color=INK, lw=.9, clip_on=False)
        ax.text(1.24, (E[lead] + E[best]) / 2, f"{g:.2f}", fontsize=7.8, fontweight="bold", va="center")
    else: ax.text(1.12, E[lead] + .003, "same\nleader", fontsize=7.5, va="center", color=MID)
    ax.set(xlim=(-.08, 1.05), ylim=(.42, .9), xticks=[0, 1], yticks=np.arange(.5, .91, .1)); ax.set_xticklabels(["source", "external"]); ax.tick_params(axis="x", length=0)
    if k: ax.set_yticklabels([])
    ax.yaxis.grid(True, color=PALE, lw=.8); ax.set_axisbelow(True); ax.spines["left"].set_visible(False)
    if k == 0: ax.set_ylabel("AUC", labelpad=2)
kx = 32
for a in ARCH:
    ax0 = fig.add_axes([0, 0, 1, 1]); ax0.set_xlim(0, W); ax0.set_ylim(H, 0); ax0.axis("off")
    ax0.plot([kx, kx + 6], [77, 77], color=COL[a], lw=1.4); ax0.plot(kx + 3, 77, MK[a], color=COL[a], ms=5, mec="white", mew=.6); ax0.text(kx + 7.5, 78, a, fontsize=7.8); kx += 25 if a != "ResNet50V2" else 29
letter(fig, 2, 88, "b", "Which case–control pairs decide the Tao Wu source ranking")
L = [("within", "same-model pairs", "mean fold AUC"), ("between", "cross-model pairs", ""), ("pooled", "all pairs", "pooled AUC")]
for k, o in enumerate((0, 100)):
    ax = axes(fig, 47 + k * 65, 97, 55, 18)
    fig.text((47 + k * 65) / W, 1 - 95 / H, f"{o}% overlap", fontsize=8, fontweight="bold", color=INK if o == 0 else OVL)
    for i, (q, t, u) in enumerate(L):
        m = p.loc[("B", "VGG19", o, q), "credits"] - p.loc[("B", "ResNet50V2", o, q), "credits"]; tot = p.loc[("B", "VGG19", o, q), "total"]
        ax.barh(i, m, .62, color=INK if m > 0 else GOLD, lw=0)
        ax.text(m + (1 if m > 0 else -1), i, f"{m:+.0f} of {tot}".replace("-", "−"), va="center", ha="left" if m > 0 else "right", fontsize=7.8)
    ax.axvline(0, color=MID, lw=.8); ax.set(ylim=(2.5, -.5), xlim=(-18, 62), yticks=range(3), xticks=[0, 20, 40]); ax.spines["left"].set_visible(False)
    ax.set_yticklabels([f"{t} ({u})" if u else t for _, t, u in L] if k == 0 else [])
fig.text((47 + 60) / W, 1 - 122.6 / H, "pairs ranked correctly by VGG19 minus ResNet50V2", fontsize=8, ha="center")
save(fig, "Fig3")
