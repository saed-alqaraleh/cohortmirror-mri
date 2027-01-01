"""Conditional matched-size external AUC sensitivity for CohortMirror.
Run with an authorized, original patient_predictions_all.csv; no identifiers are exported.
Primary: minimum-reuse cyclic allocation from a random permutation per diagnosis,
with randomized fold order. Secondary: independent fold subsets. Both share the
same patients across all architectures and arms within each fold. No retraining.
"""
from pathlib import Path
import argparse, json, hashlib
import numpy as np
import pandas as pd

ARCH=('VGG19','ResNet50V2','Swin-Tiny','ConvNeXt-Tiny')
DIRECTIONS=(('A','C',43,27,40,20),('B','D',40,20,43,27))
SEED=20261216
N=20000
KEY=['experiment','architecture','source_fold','overlap_pct','subject_id']

def credits(p,n):
    d=p[:,None]-n[None,:]
    return (d>0).astype(float)+0.5*(d==0)

def load(path):
    x=pd.read_csv(path,dtype={'subject_id':str})
    required=KEY+['class_label','probability','source_validation_threshold','predicted_label']
    assert len(x)==3984 and not x[required].isna().any().any() and not x.duplicated(KEY).any()
    assert set(x.experiment)==set('ABCD') and set(x.architecture)==set(ARCH)
    assert set(x.source_fold)==set(range(1,6)) and set(x.overlap_pct)=={0,100}
    assert x.probability.between(0,1).all() and x.class_label.isin([0,1]).all()
    assert x.source_validation_threshold.between(0,1).all()
    assert (x.predicted_label==(x.probability>=x.source_validation_threshold)).all()
    assert x.groupby('subject_id').class_label.nunique().max()==1 and x.subject_id.nunique()==83
    assert x.groupby(KEY[:4]).source_validation_threshold.nunique().eq(1).all()
    assert x.groupby(KEY[:4]).ngroups==160
    assert set(x[x.experiment=='A'].subject_id).isdisjoint(x[x.experiment=='B'].subject_id)
    return x

def matrix(g,ids):
    return g.set_index('subject_id',verify_integrity=True).loc[ids,'probability'].to_numpy()

def prepare(x):
    out=[]; foldrows=[]
    for s,t,ns,ps,nt,pt in DIRECTIONS:
        src=x[x.experiment==s]; tar=x[x.experiment==t]
        other=x[x.experiment==('B' if s=='A' else 'A')]
        ref=src[(src.architecture==ARCH[0])&(src.overlap_pct==0)]
        tr=tar[(tar.architecture==ARCH[0])&(tar.overlap_pct==0)&(tar.source_fold==1)]
        assert ref.subject_id.nunique()==len(ref)==ns and ref.class_label.sum()==ps
        assert tr.subject_id.nunique()==len(tr)==nt and tr.class_label.sum()==pt
        assert set(tr.subject_id)==set(other.subject_id)
        assert src.groupby('subject_id').size().eq(8).all() and tar.groupby('subject_id').size().eq(40).all()
        pos=sorted(tr[tr.class_label==1].subject_id); neg=sorted(tr[tr.class_label==0].subject_id)
        counts=[]; diffs=[]; source=[]; external=[]
        for f in range(1,6):
            q=ref[ref.source_fold==f]; p=sorted(q[q.class_label==1].subject_id); n=sorted(q[q.class_label==0].subject_id)
            counts.append((len(p),len(n))); dm=[]; sd=[]; ed=[]
            for a in ARCH:
                ss=[]; ee=[]; thresh=[]
                for ov in [0,100]:
                    u=src[(src.source_fold==f)&(src.architecture==a)&(src.overlap_pct==ov)]
                    v=tar[(tar.source_fold==f)&(tar.architecture==a)&(tar.overlap_pct==ov)]
                    assert set(u.subject_id)==set(q.subject_id) and set(v.subject_id)==set(tr.subject_id)
                    assert u.source_validation_threshold.iloc[0]==v.source_validation_threshold.iloc[0]
                    ss.append(credits(matrix(u,p),matrix(u,n)))
                    ee.append(credits(matrix(v,pos),matrix(v,neg)))
                    foldrows.append([s,t,a,f,ov,len(p),len(n),ss[-1].mean(),ee[-1].mean()])
                dm.append(ee[1]-ee[0]); sd.append((ss[1]-ss[0]).mean()); ed.append((ee[1]-ee[0]).mean())
            diffs.append(np.stack(dm));source.append(sd);external.append(ed)
        out.append(dict(source=s,target=t,counts=counts,diffs=np.stack(diffs),source_delta=np.mean(source,axis=0),external_delta=np.mean(external,axis=0),npos=len(pos),nneg=len(neg)))
    return out,pd.DataFrame(foldrows,columns=['source','external','architecture','fold','overlap_pct','source_pd','source_hc','source_auc','external_auc'])

def sample(rng,n,counts,reps,mode):
    if mode not in ('balanced_minimum_reuse','independent_folds'): raise ValueError(mode)
    if mode=='independent_folds':
        return [np.argsort(rng.random((reps,n)),axis=1)[:,:k] for k in counts]
    perm=np.argsort(rng.random((reps,n)),axis=1)
    order=np.argsort(rng.random((reps,5)),axis=1)
    lengths=np.array(counts)[order]
    starts=np.cumsum(lengths,axis=1)-lengths
    starts=np.take_along_axis(starts,np.argsort(order,axis=1),axis=1)
    picks=[np.take_along_axis(perm,(starts[:,i,None]+np.arange(k))%n,axis=1) for i,k in enumerate(counts)]
    # Every row uses each available person at most ceil(total/n) times, and
    # each fold contains no repeats. Validate for every repetition.
    for v in picks: assert np.all(np.diff(np.sort(v,axis=1),axis=1)!=0)
    c=np.zeros((reps,n),dtype=np.int16); np.add.at(c,(np.arange(reps)[:,None],np.concatenate(picks,axis=1)),1)
    assert (c.max(axis=1)-c.min(axis=1)<=1).all()
    return picks

def simulate(prepared,reps,seed,mode):
    results=[]
    for j,d in enumerate(prepared):
        rng=np.random.default_rng(seed+j)
        p=sample(rng,d['npos'],[x[0] for x in d['counts']],reps,mode)
        n=sample(rng,d['nneg'],[x[1] for x in d['counts']],reps,mode)
        vals=[]
        for f in range(5):
            # shape architecture x repetition x positive x negative
            v=d['diffs'][f][:,p[f][:,:,None],n[f][:,None,:]].mean(axis=(2,3)).T
            vals.append(v)
        results.append(np.mean(vals,axis=0))
    return np.concatenate(results,axis=1)

def summarize(draws,src,ext,mode):
    m=np.median(np.abs(draws),axis=1); r=np.median(abs(src))-m
    cnt=(abs(draws)<abs(src)-1e-12).sum(axis=1)
    def qu(x): return np.quantile(x,[.025,.5,.975])
    q=qu(m); z=qu(r)
    return dict(strategy=mode,repetitions=len(draws),source_median_pp=100*np.median(abs(src)),full_external_median_pp=100*np.median(abs(ext)),matched_external_mean_pp=100*m.mean(),matched_external_q025_pp=100*q[0],matched_external_median_pp=100*q[1],matched_external_q975_pp=100*q[2],reduction_q025_pp=100*z[0],reduction_median_pp=100*z[1],reduction_q975_pp=100*z[2],fraction_positive_reduction=np.mean(r>1e-12),fraction_all8=np.mean(cnt==8),mean_attenuated=cnt.mean(),first_half_fraction_positive=np.mean(r[:len(r)//2]>1e-12),second_half_fraction_positive=np.mean(r[len(r)//2:]>1e-12),first_half_median_pp=100*np.median(m[:len(m)//2]),second_half_median_pp=100*np.median(m[len(m)//2:])),m,r,cnt

def main():
    ap=argparse.ArgumentParser();ap.add_argument('predictions',type=Path);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--reference',type=Path,help='optional supplied Data S1 table');ap.add_argument('--repetitions',type=int,default=N);ap.add_argument('--seed',type=int,default=SEED);args=ap.parse_args()
    x=load(args.predictions); prepared,foldrows=prepare(x)
    if args.reference:
        ref=pd.read_csv(args.reference)
        for side,col in [('source','source_auc'),('external','external_auc')]:
            a=foldrows.merge(ref,left_on=[side,'architecture','fold','overlap_pct'],right_on=['experiment','architecture','source_fold','overlap_pct'],validate='one_to_one')
            assert len(a)==80
            np.testing.assert_allclose(a[col],a.roc_auc,rtol=0,atol=1e-12)
    src=np.concatenate([d['source_delta'] for d in prepared]); ext=np.concatenate([d['external_delta'] for d in prepared]);
    np.testing.assert_allclose([np.median(abs(src)),np.median(abs(ext))],[.036111111111111094,.005259259259259241],atol=1e-12,rtol=0)
    args.out.mkdir(parents=True,exist_ok=True); rows=[]; archrows=[]; freq=[]; long=[]
    for k,mode in enumerate(['balanced_minimum_reuse','independent_folds']):
        draws=simulate(prepared,args.repetitions,args.seed+100*k,mode)
        summary,m,r,cnt=summarize(draws,src,ext,mode);rows.append(summary)
        for i,(d,a) in enumerate((d,a) for d in prepared for a in ARCH):
            v=draws[:,i];q=np.quantile(abs(v),[.025,.5,.975]); archrows.append(dict(strategy=mode,direction=d['source']+'-'+d['target'],architecture=a,source_signed_pp=100*src[i],full_external_signed_pp=100*ext[i],matched_signed_mean_pp=100*v.mean(),matched_signed_mc_se_pp=100*v.std(ddof=1)/np.sqrt(len(v)),matched_absolute_q025_pp=100*q[0],matched_absolute_median_pp=100*q[1],matched_absolute_q975_pp=100*q[2],fraction_attenuated=np.mean(abs(v)<abs(src[i])-1e-12)))
        for c in range(9):freq.append(dict(strategy=mode,n_attenuated=c,count=int(np.sum(cnt==c)),fraction=float(np.mean(cnt==c))))
        long.append(pd.DataFrame(dict(strategy=mode,repetition=np.arange(1,len(m)+1),matched_external_median_pp=100*m,reduction_pp=100*r,n_attenuated=cnt)))
    pd.DataFrame(rows).to_csv(args.out/'summary.csv',index=False);pd.DataFrame(archrows).to_csv(args.out/'architecture.csv',index=False);pd.DataFrame(freq).to_csv(args.out/'count_distribution.csv',index=False)
    pd.concat(long).to_csv(args.out/'subset_draws.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    foldrows.to_csv(args.out/'fold_auc_replay.csv',index=False)
    meta=dict(input_sha256=hashlib.sha256(args.predictions.read_bytes()).hexdigest(),records=len(x),participants=int(x.subject_id.nunique()),evaluations=160,seed=args.seed,repetitions=args.repetitions,source_fold_sizes={d['source']:[list(v) for v in d['counts']] for d in prepared},target_class_sizes={d['target']:[d['npos'],d['nneg']] for d in prepared},reference_all_160_auc_checked=bool(args.reference),interpretation='Conditional finite-cohort subset variation, not confidence intervals or p-values.')
    (args.out/'provenance.json').write_text(json.dumps(meta,indent=2)+'\n');print(pd.DataFrame(rows).to_string(index=False));print('PASS: paired prediction integrity, full-cohort AUC and median replay; matched-size sensitivity complete.')
if __name__=='__main__':main()
