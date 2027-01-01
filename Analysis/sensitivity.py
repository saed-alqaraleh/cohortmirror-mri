"""Original secondary estimator, using the original patient file in its saved row order."""
import sys
from collections import defaultdict
import numpy as np
from scipy.stats import rankdata
import pandas as pd
ARCH = ('VGG19', 'ResNet50V2', 'Swin-Tiny', 'ConvNeXt-Tiny')
STAT_NAMES = ('roc_auc','accuracy','balanced_accuracy','sensitivity','specificity','f1',
              'mcc','brier','pr_auc','positive_prediction_rate')

def fast_metrics(y,p,pred):
    """Numerically equivalent patient metrics; avoids repeated sklearn overhead in bootstrap."""
    y=np.asarray(y,dtype=np.int8);p=np.asarray(p,dtype=float);pred=np.asarray(pred,dtype=np.int8)
    n=len(y);pos=int(y.sum());neg=n-pos
    tp=int(np.count_nonzero((y==1)&(pred==1)))
    tn=int(np.count_nonzero((y==0)&(pred==0)))
    fp=neg-tn;fn=pos-tp
    sens=tp/pos if pos else np.nan
    spec=tn/neg if neg else np.nan
    auc=np.nan
    if pos and neg:
        auc=float((rankdata(p)[y==1].sum()-pos*(pos+1)/2)/(pos*neg))
    ap=np.nan
    if pos:
        # Average precision: group tied scores to match sklearn's step-wise definition.
        order=np.argsort(-p,kind='mergesort'); scores=p[order]; positives=y[order]
        ends=np.r_[np.flatnonzero(np.diff(scores)!=0),len(scores)-1]
        cumulative=np.cumsum(positives)
        previous=np.r_[0,cumulative[ends][:-1]]
        ap=float(np.sum((cumulative[ends]-previous)/pos*(cumulative[ends]/(ends+1))))
    denom=np.sqrt(float((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn)))
    mcc=((tp*tn-fp*fn)/denom) if denom else 0.0
    return {'roc_auc':auc,'accuracy':(tp+tn)/n,'balanced_accuracy':(sens+spec)/2 if pos and neg else np.nan,
        'sensitivity':sens,'specificity':spec,'f1':(2*tp/(2*tp+fp+fn)) if (2*tp+fp+fn) else 0.0,
        'mcc':float(mcc),'brier':float(np.mean((p-y)**2)),'pr_auc':ap,
        'positive_prediction_rate':float(np.mean(pred)),
        'tn':tn,'fp':fp,'fn':fn,'tp':tp,'n_patients':n,'n_positive':pos,'n_negative':neg,
        'single_class_prediction':bool((tp+fp==0) or (tp+fp==n)),
        'all_predicted_class':int(pred[0]) if np.all(pred==pred[0]) else None}

def metric(y,p,t):
    y=np.asarray(y,dtype=int);p=np.asarray(p,dtype=float)
    if len(y)==0: return {k:float('nan') for k in STAT_NAMES}
    return fast_metrics(y,p,(p>=t).astype(int))

def paired_arrays(p):
    """Patient-level keyed pairs. Within-cohort gets 1 OOF prediction / subject / arch;
    external gets 5 predictions / subject / arch (one for each source fold)."""
    result={}
    for (exp,arch),g in p.groupby(['experiment','architecture']):
        keys=['subject_id'] if exp in ('A','B') else ['subject_id','source_fold']
        zero=g[g.overlap_pct==0].set_index(keys).sort_index()
        full=g[g.overlap_pct==100].set_index(keys).sort_index()
        if not zero.index.equals(full.index): raise RuntimeError(f'{exp}/{arch}: unmatched patients')
        result[(exp,arch)]=(zero,full)
    return result

def sample_patients(p,rng):
    # draw stratified patients with replacement; same draws for every model and source fold
    first=p.drop_duplicates('subject_id')[['subject_id','class_label']]
    return np.concatenate([rng.choice(x.subject_id.to_numpy(),size=len(x),replace=True)
                           for _,x in first.groupby('class_label',sort=True)])

def gather_pair(pair,ids):
    a,b=pair
    if 'source_fold' in a.index.names:
        folds=sorted(a.index.get_level_values('source_fold').unique())
        keys=pd.MultiIndex.from_tuples([(sid,f) for f in folds for sid in ids],names=a.index.names)
        return a.loc[keys],b.loc[keys]
    return a.loc[ids],b.loc[ids]

def scores_pair(a,b,external):
    # For external data, average fold-specific metric changes, rather than
    # pretending 5 predictions of one subject are 5 independent patients.
    if external:
        vals=[]
        for fold in sorted(a.index.get_level_values('source_fold').unique()):
            x=a.xs(fold,level='source_fold'); y=b.xs(fold,level='source_fold')
            s0=metric(x.class_label,x.probability,float(x.source_validation_threshold.iloc[0]))
            s1=metric(y.class_label,y.probability,float(y.source_validation_threshold.iloc[0]))
            vals.append((s0,s1))
        return ({k:float(np.nanmean([v[0][k] for v in vals])) for k in STAT_NAMES},
                {k:float(np.nanmean([v[1][k] for v in vals])) for k in STAT_NAMES})
    # Within-cohort thresholds can differ by outer fold; saved per-patient
    # predicted labels must be used rather than any single pooled threshold.
    def pooled(x):
        # Per-patient predictions already reflect the original fold-specific threshold.
        return fast_metrics(x.class_label.to_numpy(),x.probability.to_numpy(),x.predicted_label.to_numpy())
    return pooled(a),pooled(b)

def finite_interval(samples,point,minimum=0.8):
    z=np.asarray(samples,dtype=float); z=z[np.isfinite(z)]
    if len(z)<minimum*len(samples) or len(z)<50: return (None,None,len(z))
    return (float(np.quantile(z,0.025)),float(np.quantile(z,0.975)),len(z))

def bootstrap(p,iterations,seed):
    pairs=paired_arrays(p); rng=np.random.default_rng(seed)
    exp_data={e:grp for e,grp in p.groupby('experiment')}
    point={}
    for key,pair in pairs.items():
        s0,s1=scores_pair(*pair,key[0] in ('C','D'))
        point[key]=(s0,s1)
    # Reuse a single patient-level resample *within* each cohort per iteration.
    # A and D share NEUROCON patients; B and C share Tao Wu patients.
    strata={e:[] for e in exp_data}
    for it in range(iterations):
        sampled_neuro=sample_patients(exp_data['A'],rng)
        sampled_tao=sample_patients(exp_data['B'],rng)
        draws={'A':sampled_neuro,'D':sampled_neuro,'B':sampled_tao,'C':sampled_tao}
        for key,pair in pairs.items():
            a,b=gather_pair(pair,draws[key[0]])
            q0,q1=scores_pair(a,b,key[0] in ('C','D'))
            strata[key[0]].append((key,q0,q1))
    replicates=defaultdict(list)
    for exp,records in strata.items():
        for key,s0,s1 in records:
            for m in STAT_NAMES:
                replicates[(key,m,'zero')].append(s0[m])
                replicates[(key,m,'full')].append(s1[m])
                replicates[(key,m,'delta')].append(s1[m]-s0[m])
    rows=[]
    for key,(q0,q1) in point.items():
        for m in STAT_NAMES:
            for name,value in [('zero',q0[m]),('full',q1[m]),('delta',q1[m]-q0[m])]:
                lo,hi,valid=finite_interval(replicates[(key,m,name)],value)
                rows.append(dict(experiment=key[0],architecture=key[1],metric=m,
                    statistic={'zero':'overlap_0','full':'overlap_100','delta':'delta_100_minus_0'}[name],
                    estimate=float(value) if np.isfinite(value) else None,
                    ci95_low=lo,ci95_high=hi,bootstrap_valid=valid,
                    bootstrap_iterations=iterations,ci_method='stratified_patient_cluster_percentile'))
    differences=[]
    for within,external in [('A','C'),('B','D')]:
        for arch in ARCH:
            for m in STAT_NAMES:
                k0=((within,arch),m,'delta'); k1=((external,arch),m,'delta')
                if k0 not in replicates or k1 not in replicates: continue
                diff=np.asarray(replicates[k0])-np.asarray(replicates[k1])
                val=(point[(within,arch)][1][m]-point[(within,arch)][0][m])-(point[(external,arch)][1][m]-point[(external,arch)][0][m])
                lo,hi,valid=finite_interval(diff,val)
                differences.append(dict(within_experiment=within,external_experiment=external,
                    architecture=arch,metric=m,statistic='within_delta_minus_external_delta',
                    estimate=float(val) if np.isfinite(val) else None,ci95_low=lo,ci95_high=hi,
                    bootstrap_valid=valid,bootstrap_iterations=iterations,
                    note='Difference between overlap effects on different evaluation cohorts; not a causal effect'))
    return pd.DataFrame(rows),pd.DataFrame(differences)


if __name__=="__main__":
    p=pd.read_csv(sys.argv[1],dtype={'subject_id':str})
    a,b=bootstrap(p,1000,20261129)
    a.to_csv('sensitivity_estimates.csv',index=False)
    b.to_csv('sensitivity_contrasts.csv',index=False)
