"""Primary paired bootstrap from original, non-distributed patient predictions.
Run python bootstrap.py /path/to/patient_predictions_all.csv
The input needs experiment, architecture, overlap_pct, source_fold, subject_id,
class_label and probability. Reproducing the exact seeded sequence requires the
original subject sort order. No training or inference is performed.
"""
import sys
import numpy as np, pandas as pd
from pathlib import Path
P=Path.cwd()
if len(sys.argv)!=2: raise SystemExit('Usage: python bootstrap.py patient_predictions_all.csv')
raw=pd.read_csv(sys.argv[1],dtype={'subject_id':str})
ARCH=['VGG19','ResNet50V2','Swin-Tiny','ConvNeXt-Tiny']
N=3000; SEED=20261201
def check(ok,reason):
    if not ok: raise ValueError(reason)
cols=['experiment','architecture','overlap_pct','source_fold','subject_id','class_label','probability']
check(len(raw)==3984 and not raw[cols].isna().any().any(),'Incomplete input')
check(not raw.duplicated(cols[:5]).any(),'Duplicate participant in evaluation')
check(set(raw.architecture)==set(ARCH) and set(raw.overlap_pct)=={0,100},'Invalid model or arm')
check(set(raw.source_fold)==set(range(1,6)) and raw.probability.between(0,1).all(),'Invalid fold or score')
check(raw.class_label.isin([0,1]).all() and raw.groupby('subject_id').class_label.nunique().max()==1,'Diagnosis mismatch')
check(raw.subject_id.nunique()==83,'Unexpected number of participants')
for w,e,n,k in [('A','D',43,27),('B','C',40,20)]:
    x=raw[raw.experiment==w]; y=raw[raw.experiment==e]
    check(x.subject_id.nunique()==n and set(x.subject_id)==set(y.subject_id),'Cohort mismatch')
    check(x.drop_duplicates('subject_id').class_label.sum()==k,'Case count mismatch')
    check(x.groupby('subject_id').source_fold.nunique().max()==1,'Inconsistent outer fold')
    check(x.groupby('subject_id').size().eq(8).all() and y.groupby('subject_id').size().eq(40).all(),'Incomplete pair')
    check(x.groupby('source_fold').class_label.nunique().eq(2).all(),'Missing fold diagnosis')
# Shared patient index for each cohort. Fold strata come only from OOF source A/B.
cohort={}
for within,external in [('A','D'),('B','C')]:
    g=raw[(raw.experiment==within)&(raw.architecture==ARCH[0])&(raw.overlap_pct==0)].sort_values('subject_id')
    assert g.subject_id.nunique()==len(g)
    id_index={sid:i for i,sid in enumerate(g.subject_id)}
    strata=[np.array([id_index[s] for s in x.subject_id],dtype=int)
            for _,x in g.groupby(['source_fold','class_label'],sort=True)]
    n=len(g)
    draw=np.empty((N,n),dtype=int)
    rng=np.random.default_rng(SEED+int(within=='B'))
    for k in range(N):
        draw[k]=np.concatenate([rng.choice(s,size=len(s),replace=True) for s in strata])
    y=g.class_label.to_numpy()
    # original assignment fold number per patient used for within fold scores
    folds=g.source_fold.to_numpy()
    cohort[within]={'ids':g.subject_id.to_list(),'y':y,'folds':folds,'draw':draw,'index':id_index,'external':external}

def auc(y,s):
    positive=s[y==1];negative=s[y==0]
    if len(positive)==0 or len(negative)==0:return np.nan
    d=positive[:,None]-negative[None,:]
    return float((np.count_nonzero(d>0)+0.5*np.count_nonzero(d==0))/d.size)

# For each exp/arch/overlap create score array per patient per source fold.
scores={}
for within,c in cohort.items():
    ids=c['ids'];ididx=c['index'];external=c['external'];fseq=c['folds']
    for a in ARCH:
        for ov in [0,100]:
            g=raw[(raw.experiment==within)&(raw.architecture==a)&(raw.overlap_pct==ov)]
            p=np.empty(len(ids));p.fill(np.nan)
            for r in g.itertuples():p[ididx[r.subject_id]]=r.probability
            assert np.isfinite(p).all()
            scores[(within,a,ov)]=p
            h=raw[(raw.experiment==external)&(raw.architecture==a)&(raw.overlap_pct==ov)]
            e=np.empty((5,len(ids)));e.fill(np.nan)
            for r in h.itertuples():e[int(r.source_fold)-1,ididx[r.subject_id]]=r.probability
            assert np.isfinite(e).all()
            scores[(external,a,ov)]=e

def m_auc(exp,a,ov,c,idx):
    y=c['y'][idx];s=scores[(exp,a,ov)]
    if exp in ('A','B'):
        f=c['folds'][idx];vals=[]
        for k in range(1,6):
            t=(f==k);vals.append(auc(y[t],s[idx][t]))
        return float(np.mean(vals))
    return float(np.mean([auc(y, x[idx]) for x in s]))

allpoint={};samples={}
for within,c in cohort.items():
    external=c['external']; idx=np.arange(len(c['ids']))
    for exp in [within,external]:
        for a in ARCH:
            p0=m_auc(exp,a,0,c,idx);p1=m_auc(exp,a,100,c,idx)
            allpoint[exp,a]=(p0,p1,p1-p0)
            samples[exp,a]=np.empty(N)
    for b in range(N):
        idx=c['draw'][b]
        for exp in [within,external]:
            for a in ARCH:
                samples[exp,a][b]=m_auc(exp,a,100,c,idx)-m_auc(exp,a,0,c,idx)

records=[]
for (e,a),(p0,p1,delta) in allpoint.items():
    s=samples[e,a]
    records.append(dict(experiment=e,architecture=a,mean_fold_auc_0=p0,mean_fold_auc_100=p1,
                        paired_delta=delta,ci95_low=float(np.quantile(s,.025)),ci95_high=float(np.quantile(s,.975)),
                        bootstrap_iterations=N,seed=SEED,method='fold_and_diagnosis_stratified_patient_bootstrap'))
for w,ext in [('A','C'),('B','D')]:
    for a in ARCH:
        p=allpoint[w,a][2]-allpoint[ext,a][2]
        d=samples[w,a]-samples[ext,a]
        records.append(dict(experiment=f'{w}-{ext}',architecture=a,mean_fold_auc_0=np.nan,mean_fold_auc_100=np.nan,
                            paired_delta=p,ci95_low=float(np.quantile(d,.025)),ci95_high=float(np.quantile(d,.975)),
                            bootstrap_iterations=N,seed=SEED,method='fold_and_diagnosis_stratified_patient_bootstrap'))
out=pd.DataFrame(records)
output=P/'independent_fold_aware_auc_95ci.csv'
out.to_csv(output,index=False)
print('wrote',output)
print(out.round(4).to_string(index=False))

rep={e+'_'+a:v for (e,a),v in samples.items()}
for w,e in [('A','C'),('B','D')]:
    for a in ARCH:rep[w+'-'+e+'_'+a]=samples[w,a]-samples[e,a]
# Individually sorted marginal distributions preserve percentiles without linking draws.
pd.DataFrame({k:np.sort(v) for k,v in rep.items()}).to_csv(P/'ordered_effects.csv.gz',index=False)
