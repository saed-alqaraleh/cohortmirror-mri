"""Verify public matched-size outputs against stored aggregate draws and Data S1."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
root=Path(__file__).resolve().parents[1];out=root/'results/matched_size'
s=pd.read_csv(out/'summary.csv');d=pd.read_csv(out/'subset_draws.csv.gz');c=pd.read_csv(out/'count_distribution.csv');a=pd.read_csv(out/'architecture.csv');f=pd.read_csv(out/'fold_auc_replay.csv');meta=json.loads((out/'provenance.json').read_text())
ref=pd.read_csv(next((root/'Data').glob('S1_*.csv')))
for side,col in [('source','source_auc'),('external','external_auc')]:
    j=f.merge(ref,left_on=[side,'architecture','fold','overlap_pct'],right_on=['experiment','architecture','source_fold','overlap_pct'],validate='one_to_one');assert len(j)==80;np.testing.assert_allclose(j[col],j.roc_auc,atol=1e-12,rtol=0)
assert meta['records']==3984 and meta['participants']==83 and meta['evaluations']==160 and len(a)==16 and len(s)==2 and len(d)==2*meta['repetitions'] and len(c)==18
for row in s.itertuples():
    q=d[d.strategy==row.strategy];assert len(q)==row.repetitions==meta['repetitions'];assert q.repetition.is_unique
    np.testing.assert_allclose(q.reduction_pp,row.source_median_pp-q.matched_external_median_pp,rtol=0,atol=1e-10)
    np.testing.assert_allclose(np.quantile(q.matched_external_median_pp,[.025,.5,.975]),[row.matched_external_q025_pp,row.matched_external_median_pp,row.matched_external_q975_pp],rtol=0,atol=1e-10)
    np.testing.assert_allclose(np.quantile(q.reduction_pp,[.025,.5,.975]),[row.reduction_q025_pp,row.reduction_median_pp,row.reduction_q975_pp],rtol=0,atol=1e-10)
    np.testing.assert_allclose([(q.reduction_pp>1e-10).mean(),(q.n_attenuated==8).mean(),q.n_attenuated.mean()],[row.fraction_positive_reduction,row.fraction_all8,row.mean_attenuated],rtol=0,atol=1e-10)
    g=c[c.strategy==row.strategy].sort_values('n_attenuated');np.testing.assert_array_equal(np.bincount(q.n_attenuated,minlength=9),g['count']);np.testing.assert_allclose(g['fraction'],g['count']/len(q))
    h=a[a.strategy==row.strategy];assert len(h)==8;np.testing.assert_allclose([h.source_signed_pp.abs().median(),h.full_external_signed_pp.abs().median()],[row.source_median_pp,row.full_external_median_pp])
print('PASS: 160 reference AUCs, two 20,000-draw conditional distributions, 18 frequency rows and 16 architecture summaries checked.')
