"""Validate aggregate evidence and regenerate all primary endpoints without patient rows."""
from pathlib import Path
import numpy as np
import pandas as pd
base=Path(__file__).resolve().parent
def data(i):
    return pd.read_csv(next((base.parent/'Data').glob(f'S{i}_*.csv')))
def require(x,label):
    if not x: raise ValueError(label)
def same(x,y):
    np.testing.assert_allclose(x,y,rtol=0,atol=1e-10)
m,ci,q,h,f,t,v,a,z=[data(i) for i in range(1,10)]
require([len(x) for x in (m,ci,q,h,f,t,v,a,z)]==[160,24,480,80,80,80,80,80,80],'Table sizes')
key=['experiment','architecture','source_fold','overlap_pct']
m=m.set_index(key,verify_integrity=True).sort_index()
require((m.tn+m.fn+m.tp+m.fp==m.n_patients).all(),'Confusion matrix')
same(m.sensitivity,m.tp/m.n_positive)
same(m.specificity,m.tn/m.n_negative)
same(m.balanced_accuracy,(m.sensitivity+m.specificity)/2)
same(m.positive_prediction_rate,(m.tp+m.fp)/m.n_patients)
same(m.accuracy,(m.tp+m.tn)/m.n_patients)
same(m.f1,2*m.tp/(2*m.tp+m.fp+m.fn))
same(m.mcc,((m.tp*m.tn-m.fp*m.fn)/np.sqrt((m.tp+m.fp)*(m.tp+m.fn)*(m.tn+m.fp)*(m.tn+m.fn))).fillna(0))
require((m.positive_prediction_rate.isin([0,1])==m.single_class_prediction).all(),'Class flags')
for r in f.itertuples():
    x=m.loc[r.experiment,r.architecture,r.source_fold].roc_auc
    same([x[0],x[100],x[100]-x[0]],[r.auc_overlap_0,r.auc_overlap_100,r.delta_auc_100_minus_0])
require(a.audit_status.eq('PASS').all() and (a.filter(regex='^(path_|.*content_overlap)').values==0).all(),'Partitions')
same(a.actual_overlap_pct,a.overlap_pct)
same(a.subject_train_test_overlap,a.test_subjects*a.overlap_pct/100)
for r in a.itertuples():
    x=m.loc[r.experiment,r.model,r.fold,r.overlap_pct]
    same([x.n_patients,x.n_positive,x.seed],[r.test_subjects,r.test_pd_subjects,r.training_seed])
for r in t.itertuples():
    same(m.loc[r.experiment,r.model,r.fold,r.overlap].seed,r.seed)
require(v.frozen_inference.all() and v.checkpoint_sha256.nunique()==80 and v.external_manifest_sha256.nunique()==2,'Provenance')
for r in v.itertuples():
    for e in (r.experiment,r.source_experiment):
        same(m.loc[e,r.architecture,r.source_fold,r.overlap_pct].threshold,r.threshold)
for r in z.itertuples():
    for side in ['source','external']:
        x=m.loc[getattr(r,'experiment_'+side),r.architecture,r.source_fold,r.overlap_pct]
        same([x.seed,x.threshold,x.roc_auc],[r.seed,r.threshold,getattr(r,'roc_auc_'+side)])
        require(x.single_class_prediction==getattr(r,'single_class_prediction_'+side),'Matched labels')
        if x.single_class_prediction: same(x.all_predicted_class,getattr(r,'all_predicted_class_'+side))
counts=z.groupby(['single_class_prediction_source','single_class_prediction_external']).size()
same(counts.values,[48,12,5,15])
ordered=pd.read_csv(base/'ordered_effects.csv.gz')
require(ordered.shape==(3000,24) and (ordered.diff().iloc[1:]>=0).all().all(),'Ordered bootstrap draws')
def delta(e,arch):
    x=m.loc[e,arch].groupby('overlap_pct').roc_auc.mean()
    return x[100]-x[0]
for r in ci.itertuples():
    e=r.experiment
    if len(e)==1:
        same(m.loc[e,r.architecture].groupby('overlap_pct').roc_auc.mean(),[r.mean_fold_auc_0,r.mean_fold_auc_100])
    d=delta(e[0],r.architecture)-(delta(e[2],r.architecture) if len(e)>1 else 0)
    lo,hi=np.quantile(ordered[e+'_'+r.architecture],[.025,.975])
    same([d,lo,hi],[r.paired_delta,r.ci95_low,r.ci95_high])
    print(f'{e:3} {r.architecture:15} {100*d:+.2f} [{100*lo:.2f}, {100*hi:.2f}]')
s=q.pivot(index=['experiment','architecture','metric'],columns='statistic',values='estimate')
same(s.overlap_100-s.overlap_0,s.delta_100_minus_0)
for r in h.itertuples():
    same(s.loc[r.within_experiment,r.architecture,r.metric].delta_100_minus_0-s.loc[r.external_experiment,r.architecture,r.metric].delta_100_minus_0,r.estimate)
for d in [h,q]:
    require(d.bootstrap_iterations.eq(1000).all() and d.bootstrap_valid.eq(1000).all(),'Sensitivity resamples')
print('PASS. All 24 primary contrasts and intervals reproduced. Aggregate consistency checks passed.')
ma,ct=data(10),data(11)
o=pd.read_csv(base/'ordered_margins.csv.gz')
require(o.shape==(3000,84) and (o.diff().iloc[1:]>=0).all().all(),'Ordered margin draws')
require(len(ma)==84 and ma.draws.eq(3000).all() and len(ct)==48,'Exploratory table sizes')
require(not ma.duplicated(['experiment','first','second','contrast']).any(),'Distinct margins')
for r in ma.itertuples():
    def score(arch):
        return m.loc[r.experiment[0],arch].groupby('overlap_pct').roc_auc.mean()
    u=score(r.first)-score(r.second)
    col=o[f'{r.experiment}_{r.first}_{r.second}_{r.contrast}']
    if r.contrast=='gap_margin_change':
        src,ext=r.experiment.split('-')
        estimate=(delta(src,r.first)-delta(ext,r.first))-(delta(src,r.second)-delta(ext,r.second))
    else:
        estimate={'margin_0':u[0],'margin_100':u[100],'margin_change':u[100]-u[0]}[r.contrast]
    same([estimate,*np.quantile(col,[.025,.975])],[r.estimate,r.ci95_low,r.ci95_high])
same(ct.credits,ct.concordant+ct.tied/2)
for (e,a,arm),g in ct.groupby(['experiment','architecture','overlap_pct']):
    z=g.set_index('pairs',verify_integrity=True)[['total','concordant','tied','credits']]
    x=m.loc[e,a].xs(arm,level='overlap_pct')
    n=x.n_positive*x.n_negative
    same(z.loc['within','credits'],(n*x.roc_auc).sum())
    same(z.loc['within','total'],n.sum())
    same(z.loc['pooled','total'],x.n_positive.sum()*x.n_negative.sum())
    same(z.loc['pooled','credits']/z.loc['pooled','total'],s.loc[(e,a,'roc_auc'),'overlap_'+str(arm)])
    same(z.loc['within']+z.loc['between'],z.loc['pooled'])
print('PASS. Reproduced 84 exploratory estimates and intervals and checked all 48 pair counts.')
