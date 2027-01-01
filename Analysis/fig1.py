"""Fig. 1: experimental logic of CohortMirror. Schematic; cohort symbols show true participant counts."""
from figstyle import *
import numpy as np
from matplotlib.patches import Rectangle, FancyArrowPatch, Circle, PathPatch, Polygon
from matplotlib.path import Path
H = 178
fig = plt.figure(figsize=(W * MM, H * MM)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off")
T = lambda x, y, s, sz=8, c=INK, ha="left", va="baseline", b=False, **k: ax.text(x, y, s, fontsize=sz, color=c, ha=ha, va=va, fontweight="bold" if b else "normal", **k)
def rect(x, y, w, h, fc="none", ec="none", lw=.6, **k): ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec=ec, lw=lw, **k))
def line(x, y, c=INK, lw=.8, **k): ax.plot(x, y, color=c, lw=lw, solid_capstyle="butt", **k)
def arrow(p, q, c, lw=1.1, rad=0, ms=8, **k):
    ax.add_patch(FancyArrowPatch(p, q, connectionstyle=f"arc3,rad={rad}", arrowstyle="-|>", mutation_scale=ms, color=c, lw=lw, shrinkA=0, shrinkB=0, **k))
def head(y, l, t, s): T(2, y, l, 10, b=True); T(7.5, y, t, 9, b=True); T(W - 2, y, s, 7.5, MID, ha="right")

# ---------------------------------------------------------------- a  the intervention
head(5, "a", "Intervene on the training set only", "one source fold, repeated for 5 folds and 4 architectures")
rng = np.random.default_rng(4)
def strip(x, y, n, donors, w=1.55, h=6.2):
    for i in range(n): rect(x + i * w, y, w - .4, h, fc=OVL if i in donors else "#A9B4BF")
x0, n = 44, 40; w = 1.55
don = {3, 8, 14, 18, 25, 29, 33, 38}
T(2, 16.3, "0% overlap", 8.5, b=True); T(2, 20, "subject-disjoint", 7.5, MID)
strip(x0, 13, n, set())
T(2, 28.8, "100% overlap", 8.5, b=True, c=OVL); T(2, 32.5, "every test participant seen", 7.5, MID)
strip(x0, 25.5, n, don)
xe = x0 + n * w - .4
line([x0, x0, xe, xe], [22, 22.9, 22.9, 22], MID, .6)
rect(x0 + 12, 21.4, 38.4, 3, fc="white", zorder=3); T((x0 + xe) / 2, 23.8, "equal slice count per diagnosis", 7.5, MID, ha="center", zorder=4)
# test participants : donor part + fixed test part
tx = 124; T(tx, 11.3, "Source test participant", 8, b=True)
for i in range(22): rect(tx + i * 1.55, 13, 1.15, 6.2, fc=OVL if i < 5 else "white", ec=OVL if i < 5 else SRC, lw=.6)
T(tx, 22.6, "donors", 7.5, OVL); T(tx + 5 * 1.55, 22.6, "    fixed test images", 7.5, SRC)
line([tx + 3.6, tx + 3.6], [23.8, 28.6], OVL, 1.1); arrow((tx + 3.6, 28.6), (xe + 1.5, 28.6), OVL)
T(tx + 6, 28, "separate slices replace", 7.5, OVL); T(tx + 6, 31.2, "training slices in the", 7.5, OVL); T(tx + 6, 34.4, "100% condition only", 7.5, OVL)
line([2, W - 2], [39, 39], HAIR, .6)

# ---------------------------------------------------------------- b  the mirror
head(45, "b", "Evaluate every fitted model in both cohorts", "80 models, 160 evaluations, both directions")
cx = W / 2; top, bot = 50, 109
line([cx, cx], [top, bot], MID, .8, ls=(0, (4, 2.5)))
def cohort(xc, name, meta, pd_n, hc_n, cols=9):
    T(xc, 55.5, name, 10.5, b=True, ha="center"); T(xc, 59.5, meta, 7.5, MID, ha="center")
    k = 0; s = 3.05; X = xc - (cols - 1) * s / 2; Y = 64
    for i in range(pd_n + hc_n):
        r, c = divmod(i, cols); pdx = i < pd_n
        ax.add_patch(Circle((X + c * s, Y + r * s), 1.08, fc="#4A5560" if pdx else "white", ec="#4A5560", lw=.7))
    return Y
cohort(27, "NEUROCON", "1.5 T, 27 PD and 16 HC", 27, 16); cohort(W - 27, "Tao Wu", "3 T, 20 PD and 20 HC", 20, 20)
# checkpoints
def model(xc, y):
    for dx, f, l in ((-3.6, "white", "0%"), (3.6, OVL, "100%")):
        ax.add_patch(Polygon([(xc + dx, y - 3), (xc + dx + 3, y), (xc + dx, y + 3), (xc + dx - 3, y)], fc=f, ec=OVL if f != "white" else INK, lw=1))
    T(xc - 3.6, y + 6.6, "0%", 7.5, ha="center"); T(xc + 3.6, y + 6.6, "100%", 7.5, OVL, ha="center")
my = 97
model(27, my); model(W - 27, my)
T(27, my + 10.6, "20 pairs, trained on NEUROCON", 7.5, MID, ha="center"); T(W - 27, my + 10.6, "20 pairs, trained on Tao Wu", 7.5, MID, ha="center")
# source evaluations stay on their own side; external evaluations cross at the mirror
for xc, l, side in ((27, "A", 1), (W - 27, "B", -1)):
    arrow((xc, my - 4.2), (xc, 81), SRC, 1.7, ms=10)
    T(xc - side * 2.5, 87.2, l, 9.5, SRC, ha="right" if side > 0 else "left", b=True)
    T(xc - side * 2.5, 91, "source test fold", 7.5, SRC, ha="right" if side > 0 else "left")
for x1, x2 in ((27, W - 27), (W - 27, 27)):
    d = 1 if x2 > x1 else -1
    arrow((x1 + d * 10, my - 1.5), (x2 - d * 17, 73), EXT, 1.7, ms=12)
T(W - 57.5, 74.4, "C", 9.5, EXT, ha="right", b=True); T(57.5, 74.4, "D", 9.5, EXT, b=True)
T(W - 44, 65.6, "whole", 7.5, EXT, ha="right"); T(W - 44, 68.8, "cohort", 7.5, EXT, ha="right")
T(44, 65.6, "whole", 7.5, EXT); T(44, 68.8, "cohort", 7.5, EXT)
rect(cx - 25, 51.5, 50, 15, fc="white", zorder=3)
T(cx, 54.8, "Held unchanged", 8, ha="center", b=True, zorder=4)
T(cx, 59.2, "network weights", 8, ha="center", zorder=4); T(cx, 63, "source threshold τ", 8, ha="center", zorder=4)
rect(cx - 20, 97, 40, 8, fc="white", zorder=3)
T(cx, 100.2, "no retraining, recalibration", 7.5, MID, ha="center", zorder=4); T(cx, 103.6, "or threshold update", 7.5, MID, ha="center", zorder=4)
# key
ky = 113.2
ax.add_patch(Circle((cx - 33, ky - .9), 1.08, fc="#4A5560", ec="#4A5560", lw=.7)); 
T(cx - 31, ky, "PD participant", 7.5, MID)
ax.add_patch(Circle((cx - 7, ky - .9), 1.08, fc="white", ec="#4A5560", lw=.7)); T(cx - 5, ky, "healthy control", 7.5, MID)
ax.add_patch(Polygon([(cx + 18, ky - 2.4), (cx + 19.6, ky - .8), (cx + 18, ky + .8), (cx + 16.4, ky - .8)], fc="white", ec=INK, lw=.8)); T(cx + 21, ky, "fitted model", 7.5, MID)
line([2, W - 2], [118, 118], HAIR, .6)

# ---------------------------------------------------------------- c  three conclusions
head(124, "c", "Assess the transfer of three benchmark conclusions", "schematic, same models in all three")
cw = 54; gap = 4; Xs = [2, 2 + cw + gap, 2 + 2 * (cw + gap)]
ttl = [("I  Discrimination", "Does the overlap effect carry over?"), ("II  Model selection", "Does the source leader still lead?"), ("III  Operating point", "Does the threshold still separate?")]
foot = ["Contrast  Δ = AUC(100%) − AUC(0%)", "Shortfall = best − source leader", "Outcome: both labels, or only one"]
for X, (a, b), f in zip(Xs, ttl, foot):
    T(X, 131, a, 8.5, b=True); T(X, 134.9, b, 7.8, MID)
    for k, (nme, c) in enumerate((("source", SRC), ("external", EXT))):
        xx = X + k * (cw / 2 + 1); rect(xx, 138, cw / 2 - 1, 27.5, fc=PALE); T(xx + (cw / 2 - 1) / 2, 168.7, nme, 7.8, c, ha="center", b=True)
    T(X + cw / 2, 174.4, f, 7.8, ha="center")
# I : paired slopes; the external panel leaves the answer open
X = Xs[0]
for k, c in enumerate((SRC, EXT)):
    xx = X + k * (cw / 2 + 1); y1 = (157, 151.5)[k]
    for y2 in ((145,) if k == 0 else (143.5, 151.5, 159.5)):
        line([xx + 6.5, xx + 18], [y1, y2], c, 1.8 if k == 0 else 1.2, **({} if k == 0 else {"ls": (0, (2.5, 1.6))}))
        ax.plot(xx + 18, y2, "o", ms=5.5 if k == 0 else 4.5, color=c)
    ax.plot(xx + 6.5, y1, "o", ms=5.5, mfc="white", mec=c, mew=1.3)
    lo, hi = (y1, 145) if k == 0 else (159.5, 143.5)
    if k == 0:
        line([xx + 21.3] * 2, [lo, hi], c, .8)
        for yy in (lo, hi): line([xx + 20.5, xx + 22.1], [yy, yy], c, .8)
    T(xx + 22.6 if k == 0 else xx + 20.6, (lo + hi) / 2 + 1, "Δ" if k == 0 else "Δ ?", 8, c)
    T(xx + 6.5, 163.9, "0%", 7.2, MID, ha="center"); T(xx + 18, 163.9, "100%", 7.2, MID, ha="center")
# II : ranks crossing
X = Xs[1]; ys = [142.5, 148.8, 155.1, 161.4]
xl, xr = X + 13, X + cw - 13
for a, b in ((1, 0), (2, 3), (3, 1)): line([xl, xr], [ys[a], ys[b]], "#A9B4BF", 1.1); ax.plot([xl, xr], [ys[a], ys[b]], "o", ms=5, color="#A9B4BF")
line([xl, xr], [ys[0], ys[2]], INK, 2); ax.plot(xl, ys[0], "o", ms=6.5, color=SRC); ax.plot(xr, ys[2], "o", ms=6.5, color=EXT)
T(xl - 2.5, ys[0] + 1, "leader", 7.5, SRC, ha="right"); T(xl - 2.5, ys[3] + 1, "4th", 7.5, MID, ha="right")
line([xr + 4] * 2, [ys[0], ys[2]], EXT, .9)
for yy in (ys[0], ys[2]): line([xr + 3, xr + 5], [yy, yy], EXT, .9)
T(xr + 7, (ys[0] + ys[2]) / 2, "shortfall", 7.2, EXT, ha="center", va="center", rotation=90)
# III : fixed threshold, shifted scores
X = Xs[2]; g = lambda t, m, s: np.exp(-(t - m) ** 2 / 2 / s ** 2)
for k, (m0, m1) in enumerate(((8, 16.5), (16.2, 20.3))):
    xx = X + k * (cw / 2 + 1); t = np.linspace(.6, cw / 2 - 1.6, 200); tau = 12.2; c = (SRC, EXT)[k]; s = 2.5 if k == 0 else 1.9
    for m, fill in ((m0, False), (m1, True)):
        y = 160 - 14 * g(t, m, s)
        ax.fill_between(xx + t, 160, y, color="#8E979F" if fill else "white", alpha=1 if fill else 1, lw=0); line(xx + t, y, "#4A5560", .8)
    line([xx + .6, xx + cw / 2 - 1.6], [160, 160], MID, .6); line([xx + tau] * 2, [140.2, 161.2], c, 1.3)
    T(xx + tau, 164.2, "τ", 8.5, c, ha="center")
T(Xs[2] + 4.2, 145.6, "HC", 7.2, MID); T(Xs[2] + 17.8, 145.6, "PD", 7.2, MID)
save(fig, "Fig1")
