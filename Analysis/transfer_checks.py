"""Exploratory summaries using the supplied checkpoint metrics.

Run python Analysis/transfer_checks.py to verify threshold-size probabilities
and observed AUC shortfalls. With an authorized patient-score table, run
python Analysis/transfer_checks.py --predictions /path/to/patient_predictions_all.csv
from the working directory for fresh outputs and a replay of the bootstrap.
"""
import argparse
from math import comb
from pathlib import Path
import sys
import runpy
from itertools import product
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'Data'

def dataset(number):
    return pd.read_csv(next(DATA.glob(f'S{number}_*.csv')))

def pick_summary(metrics):
    means = metrics.groupby(['experiment', 'overlap_pct', 'architecture']).roc_auc.mean()
    rows = []
    for source, target in ('AC', 'BD'):
        for arm in (0, 100):
            within, external = means[source, arm], means[target, arm]
            first, highest = within.idxmax(), external.idxmax()
            assert (within == within.max()).sum() == (external == external.max()).sum() == 1
            rows.append([source, target, arm, first, highest, within[first],
                         external[first], external[highest], external[highest] - external[first]])
    return pd.DataFrame(rows, columns=['source', 'external', 'overlap_pct',
       'source_leader', 'external_leader', 'source_auc', 'selected_external_auc',
       'highest_external_auc', 'external_auc_shortfall'])

def ratio(k, N, size):
    return comb(int(k), int(size)) / comb(int(N), int(size))

def matched_size(metrics):
    rows = []
    m = metrics.set_index(['experiment', 'architecture', 'source_fold', 'overlap_pct'])
    for target, source in (('C', 'A'), ('D', 'B')):
        for (arch, fold, arm), ext in m.loc[target].iterrows():
            src = m.loc[source, arch, fold, arm]
            k, l = int(src.n_positive), int(src.n_negative)
            case, control = int(ext.n_positive), int(ext.n_negative)
            yes = ratio(ext.tp, case, k) * ratio(ext.fp, control, l)
            no = ratio(ext.fn, case, k) * ratio(ext.tn, control, l)
            rows.append([source, target, arch, fold, arm, k, l,
                         src.single_class_prediction, ext.single_class_prediction,
                         yes, no, yes + no])
    return pd.DataFrame(rows, columns=['source', 'external', 'architecture', 'source_fold',
        'overlap_pct', 'sample_cases', 'sample_controls', 'source_single_label', 'external_single_label',
        'subset_all_pd', 'subset_all_hc', 'subset_single_label'])

def attenuation(bootstrap):
    pairs = list(product(('AC', 'BD'), bootstrap['ARCH']))
    ss = bootstrap['allpoint']
    draws = bootstrap['samples']
    source = np.abs(np.column_stack([draws[s, a] for (s, t), a in pairs]))
    target = np.abs(np.column_stack([draws[t, a] for (s, t), a in pairs]))
    p = np.array([[abs(ss[s, a][2]) for (s, t), a in pairs],
                  [abs(ss[t, a][2]) for (s, t), a in pairs]])
    reduce_medians = np.median(source, axis=1) - np.median(target, axis=1)
    ordered = np.sort(reduce_medians)
    lo, hi = np.quantile(ordered, [0.025, 0.975])
    return pd.DataFrame([dict(median_source=np.median(p[0]),median_external=np.median(p[1]),
            difference=np.median(p[0])-np.median(p[1]),ci95_low=lo,ci95_high=hi,
            n_attenuated=int((p[0]>p[1]).sum()),draws=len(ordered))]), ordered

def example_bins(pred):
    # Left-closed, right-open intervals except for the final right endpoint.
    # Broad bins disclose aggregate counts only.
    g = pred.query("experiment == 'C' and architecture == 'ResNet50V2' and source_fold == 2 and overlap_pct == 0")
    edges = np.array([.60,.615,.63,.65,.67,.69,.71,.73,.75])
    assert len(g) == 40 and np.all(g.probability >= .60) and np.all(g.probability <= .75)
    assert np.all(g.source_validation_threshold == .615)
    out = []
    for label in [0, 1]:
        vals = g.loc[g.class_label == label,'probability']
        counts, _ = np.histogram(vals, bins=edges)
        for lo, hi, count in zip(edges[:-1],edges[1:],counts):
            out.append([label,lo,hi,count])
    names = ['reference_pd', 'bin_left', 'bin_right', 'count']
    return pd.DataFrame(out,columns=names)

def verify():
    m = dataset(1)
    pd.testing.assert_frame_equal(pick_summary(m), dataset(12), check_exact=False, atol=1e-12)
    pd.testing.assert_frame_equal(matched_size(m), dataset(13), check_exact=False, atol=1e-12)
    a = dataset(14).iloc[0]
    p = dataset(2)
    s, t = [p[p.experiment.isin(list(e))].paired_delta.abs().median() for e in ['AB','CD']]
    v = pd.read_csv(ROOT/'Analysis'/'ordered_attenuation.csv.gz').difference
    np.testing.assert_allclose([s,t,s-t,*np.quantile(v,[.025,.975])],
                               a[['median_source','median_external','difference','ci95_low','ci95_high']])
    a0 = p.query("experiment in ['A','B']").sort_values(['experiment','architecture']).paired_delta.abs().to_numpy()
    a1 = p.query("experiment in ['C','D']").sort_values(['experiment','architecture']).paired_delta.abs().to_numpy()
    assert a.draws == len(v) == 3000 and a.n_attenuated == (a0 > a1).sum() and v.is_monotonic_increasing
    h=dataset(15)
    assert len(h) == 16 and (h.groupby('reference_pd')['count'].sum()==20).all()
    c = m.query("experiment=='C' and architecture=='ResNet50V2' and source_fold==2 and overlap_pct==0").iloc[0]
    np.testing.assert_equal(h.loc[h.bin_right<=c.threshold,'count'].sum(), c.tn + c.fn)
    print("PASS: four selection shortfalls, 80 matched-size estimates, median attenuation and case example totals.")

if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--predictions', type=Path)
    args=parser.parse_args()
    if args.predictions is None:
        verify()
    else:
        a=Path(__file__).with_name('bootstrap.py')
        sys.argv=[str(a),str(args.predictions.resolve())]
        b=runpy.run_path(str(a),run_name='__main__')
        pick_summary(dataset(1)).to_csv('S12_model_selection.csv',index=False)
        matched_size(dataset(1)).to_csv('S13_threshold_size_matching.csv',index=False)
        est, ordered=attenuation(b)
        est.to_csv('S14_median_attenuation.csv',index=False)
        pd.DataFrame({'difference':ordered}).to_csv('ordered_attenuation.csv.gz',index=False)
        example_bins(b['raw']).to_csv('S15_threshold_example_bins.csv',index=False)
