"""Shared design system for the article figures (sizes in mm and pt at print scale)."""
import os
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
MM = 1 / 25.4
W = 174                       # Springer double-column width
SRC, EXT, OVL = "#1F3B57", "#CC5A2B", "#1C8C82"   # source, external, overlap/donor
INK, MID, PALE, HAIR = "#1A1F26", "#5C6670", "#EEF1F4", "#C3CAD1"
ARCH = ["VGG19", "ResNet50V2", "Swin-Tiny", "ConvNeXt-Tiny"]
mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "Helvetica"],
    "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 8,
    "axes.linewidth": .6, "axes.edgecolor": MID, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": MID, "ytick.color": INK, "xtick.major.width": .6, "ytick.major.width": 0,
    "xtick.major.size": 2.5, "ytick.major.size": 0, "axes.spines.top": False, "axes.spines.right": False,
    "svg.fonttype": "none", "pdf.fonttype": 42, "ps.fonttype": 42, "axes.unicode_minus": True,
    "mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans", "mathtext.it": "Liberation Sans:italic",
    "mathtext.bf": "Liberation Sans:bold"})
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.environ.get("CM_DATA", os.path.join(ROOT, "Data"))
RES = os.environ.get("CM_RES", os.path.join(ROOT, "results"))
OUT = os.environ.get("CM_OUT", os.path.join(ROOT, "Figures"))
def letter(fig, x, y, s, title=None, h=None):
    """Panel letter and headline at mm coordinates measured from the top-left corner."""
    H = fig.get_figheight() / MM
    fig.text(x / W, 1 - y / H, s, fontsize=10, fontweight="bold", va="baseline", ha="left")
    if title:
        fig.text((x + 5) / W, 1 - y / H, title, fontsize=8.5, fontweight="bold", va="baseline", ha="left")
def axes(fig, x, y, w, h):
    H = fig.get_figheight() / MM
    return fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])
def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    for ext, kw in (("svg", {}), ("pdf", {}), ("eps", {}), ("png", {"dpi": 600})):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), facecolor="white", **kw)
    plt.close(fig)
