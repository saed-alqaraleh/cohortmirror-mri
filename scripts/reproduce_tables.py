"""Rebuild the result tables of the article from the archived aggregate data.

    python scripts/reproduce_tables.py

Writes one Markdown file per table to outputs/tables (or --out) and prints the
main numbers of the abstract. Every value is computed from the archived data.
"""
import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ORDER = ["VGG19", "ResNet50V2", "Swin-Tiny", "ConvNeXt-Tiny"]
TRANSFER = {"A": "NEUROCON → Tao Wu", "B": "Tao Wu → NEUROCON"}
TARGET = {"A": "C", "B": "D"}


def data(number):
    return pd.read_csv(next((ROOT / "Data").glob(f"S{number}_*.csv")))


def pp(value, digits=2, sign=True):
    """Percentage points with a typographic minus sign."""
    value = round(100 * value + 1e-9, digits) + 0.0
    return f"{value:{'+' if sign else ''}.{digits}f}".replace("-", "−")


def interval(row):
    return f"{pp(row.paired_delta)} ({pp(row.ci95_low, sign=False)} to {pp(row.ci95_high, sign=False)})"


def table_2():
    """Mean fold AUC and overlap contrasts."""
    s = data(2).set_index(["experiment", "architecture"])
    rows = []
    for source, target in TARGET.items():
        for a in ORDER:
            inner, outer, gap = s.loc[(source, a)], s.loc[(target, a)], s.loc[(f"{source}-{target}", a)]
            rows.append([TRANSFER[source], a, f"{inner.mean_fold_auc_0:.4f}", f"{inner.mean_fold_auc_100:.4f}",
                         interval(inner), f"{outer.mean_fold_auc_0:.4f}", f"{outer.mean_fold_auc_100:.4f}",
                         interval(outer), interval(gap)])
    return pd.DataFrame(rows, columns=["Transfer", "Architecture", "Source AUC, 0%", "Source AUC, 100%",
                                       "Source Δ (95% interval), pp", "External AUC, 0%", "External AUC, 100%",
                                       "External Δ (95% interval), pp", "Γ (95% interval), pp"])


def table_3():
    """Source leader and its standing in the external cohort."""
    means = data(1).groupby(["experiment", "overlap_pct", "architecture"]).roc_auc.mean()
    rows = []
    for r in data(12).itertuples():
        outer = means[r.external, r.overlap_pct]
        rank = int((outer > outer[r.source_leader] + 1e-12).sum()) + 1
        rows.append([TRANSFER[r.source], f"{r.overlap_pct}%", f"{r.source_leader} ({r.source_auc:.4f})",
                     f"{r.selected_external_auc:.4f}", f"{rank} of 4",
                     f"{r.external_leader} ({r.highest_external_auc:.4f})",
                     pp(r.external_auc_shortfall, sign=False)])
    return pd.DataFrame(rows, columns=["Transfer", "Overlap", "Source leader (source AUC)", "Its external AUC",
                                       "Its external rank", "External leader (external AUC)", "Shortfall (pp)"])


def table_4():
    """Labels assigned at the source threshold, source to external."""
    t = data(9)
    before, after = t.single_class_prediction_source, t.single_class_prediction_external
    rows = []
    for source in TARGET:
        for arm in (0, 100):
            g = (t.experiment_source == source) & (t.overlap_pct == arm)
            rows.append([TRANSFER[source], f"{arm}%", *(int((g & m).sum()) for m in (
                ~before & ~after, ~before & after, before & after, before & ~after, after))])
    out = pd.DataFrame(rows, columns=["Transfer", "Overlap", "Both → both", "Both → one", "One → one",
                                      "One → both", "Single label externally"])
    out.loc[len(out)] = ["All models", "", *out.iloc[:, 2:].sum()]
    return out


def table_s8b():
    """Single-label outcomes in the full cohort and expected at source-fold size."""
    t = data(13)
    rows = []
    for source in TARGET:
        for arm in (0, 100):
            g = t[(t.source == source) & (t.overlap_pct == arm)]
            new = g[~g.source_single_label]
            rows.append([TRANSFER[source], f"{arm}%", int(g.external_single_label.sum()), g.subset_single_label.sum(),
                         int(new.external_single_label.sum()), new.subset_single_label.sum()])
    out = pd.DataFrame(rows, columns=["Transfer", "Overlap", "Single label, full cohort", "Single label, matched size",
                                      "New single label, full cohort", "New single label, matched size"])
    out.loc[len(out)] = ["All", "", *out.iloc[:, 2:].sum()]
    for c in out.columns[2:]:
        out[c] = out[c].map("{:.2f}".format if "matched" in c else "{:.0f}".format)
    return out


def table_s9a():
    """Median absolute external contrast at source-fold size."""
    names = {"balanced_minimum_reuse": "Minimum reuse", "independent_folds": "Independent"}
    f = lambda v: pp(v / 100, sign=False)
    rows = [[names[r.strategy],
             f"{f(r.matched_external_median_pp)} ({f(r.matched_external_q025_pp)} to {f(r.matched_external_q975_pp)})",
             f"{f(r.reduction_median_pp)} ({f(r.reduction_q025_pp)} to {f(r.reduction_q975_pp)})",
             f"{100 * r.fraction_positive_reduction:.1f}%", f"{r.mean_attenuated:.2f}", f"{100 * r.fraction_all8:.2f}%"]
            for r in pd.read_csv(ROOT / "results/matched_size/summary.csv").itertuples()]
    return pd.DataFrame(rows, columns=["Allocation", "External median (pp)", "Attenuation (pp)",
                                       "Attenuation above zero", "Mean number smaller", "All eight smaller"])


def headline():
    """Main results quoted in the abstract."""
    s, t, a = data(2), data(9), data(14).iloc[0]
    pick = data(12)
    auc = s.set_index("experiment")[["mean_fold_auc_0", "mean_fold_auc_100"]]
    # The small offset keeps exact halves such as 0.475 from rounding down.
    span = lambda e: f"{auc.loc[e].min().min() + 1e-9:.2f}–{auc.loc[e].max().max() + 1e-9:.2f}"
    two = t[~t.single_class_prediction_source]
    lost = two[two.single_class_prediction_external]
    m = pd.read_csv(ROOT / "results/matched_size/summary.csv").iloc[0]
    f = lambda v: pp(v, sign=False)
    return pd.DataFrame([
        ["Mean fold AUC at source", span(["A", "B"])],
        ["Mean fold AUC in the external cohort", span(["C", "D"])],
        ["Source leader also led externally", f"{(pick.source_leader == pick.external_leader).sum()} of {len(pick)}"],
        ["Shortfall of the subject-disjoint leaders (pp)",
         " and ".join(f(v) for v in pick[pick.overlap_pct == 0].external_auc_shortfall)],
        ["Models that used both labels at source and one externally", f"{len(lost)} of {len(two)}"],
        ["The same, at 0% and 100% overlap", f"{(lost.overlap_pct == 0).sum()} and {(lost.overlap_pct == 100).sum()}"],
        ["Median absolute overlap effect, source and external (pp)", f"{f(a.median_source)} and {f(a.median_external)}"],
        ["Difference, full external cohorts (pp)", f(a.difference)],
        ["Difference at matched evaluation size (pp)",
         f"{f(m.reduction_median_pp / 100)} ({f(m.reduction_q025_pp / 100)} to {f(m.reduction_q975_pp / 100)})"],
    ], columns=["Quantity", "Value"])


TABLES = {
    "Abstract_numbers": headline, "Table_2": table_2, "Table_3": table_3, "Table_4": table_4,
    "Table_S8b": table_s8b, "Table_S9a": table_s9a,
}


def markdown(frame):
    lines = [list(frame.columns), ["---"] * frame.shape[1], *frame.astype(str).values.tolist()]
    return "\n".join("| " + " | ".join(x) + " |" for x in lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description="Rebuild the article's result tables from archived data.")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "tables")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for name, build in TABLES.items():
        text = markdown(build())
        title = f"{name.replace('_', ' ')}. {build.__doc__}"
        (args.out / f"{name}.md").write_text(f"{title}\n\n{text}", encoding="utf-8")
        if name == "Abstract_numbers":
            print(text)
    print(f"Wrote {len(TABLES)} files to {args.out}")


if __name__ == "__main__":
    main()
