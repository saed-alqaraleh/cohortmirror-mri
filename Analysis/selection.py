"""Exploratory architecture margins and pair counts from the original prediction file.
Usage: python selection.py /path/to/patient_predictions_all.csv
Run in an empty working directory. Also writes the original primary replay outputs.
The only inputs are the same patient table and the distributed bootstrap.py script.
"""
from itertools import combinations
from pathlib import Path
import runpy
import pandas as pd
import numpy as np
# Reuse exactly the primary patient resamples, original order and paired AUC estimator.
b=runpy.run_path(str(Path(__file__).with_name("bootstrap.py")),run_name="__main__")
n=b["N"]
A=b["ARCH"]
point=b["allpoint"]
raw=b["raw"]
coh=b["cohort"]
res={}
for w,c in coh.items():
    for e in [w,c["external"]]:
        for a in A:
            lo=np.array([b["m_auc"](e,a,0,c,i) for i in c["draw"]])
            hi=lo+b["samples"][e,a]
            res[e,a]=np.column_stack([lo,hi,b["samples"][e,a]])
rows=[];ordered={}
for e in "ABCD":
    for a,h in combinations(A,2):
        d=res[e,a]-res[e,h]
        for j,label in enumerate(["margin_0","margin_100","margin_change"]):
            values=d[:,j]; key=f"{e}_{a}_{h}_{label}"
            lo,hi=np.quantile(values,[.025,.975])
            rows.append([e,a,h,label,point[e,a][j]-point[e,h][j],lo,hi,n])
            ordered[key]=np.sort(values)
# Changes in an architecture margin at source minus the analogous change externally.
for w,e in [('A','C'),('B','D')]:
    for a,h in combinations(A,2):
        values=(res[w,a][:,2]-res[w,h][:,2])-(res[e,a][:,2]-res[e,h][:,2])
        lo,hi=np.quantile(values,[.025,.975])
        estimate=(point[w,a][2]-point[w,h][2])-(point[e,a][2]-point[e,h][2])
        rows.append([w+'-'+e,a,h,'gap_margin_change',estimate,lo,hi,n])
        ordered[f'{w}-{e}_{a}_{h}_gap_margin_change']=np.sort(values)
out=pd.DataFrame(rows,columns=["experiment","first","second","contrast","estimate","ci95_low","ci95_high","draws"])
out.to_csv("S10_architecture_margins.csv",index=False)
pd.DataFrame(ordered).to_csv("ordered_margins.csv.gz",index=False)
rows=[]
for e in "AB":
    for a in A:
        for arm in [0,100]:
            g=raw[(raw.experiment==e)&(raw.architecture==a)&(raw.overlap_pct==arm)]
            p=g[g.class_label==1];h=g[g.class_label==0]
            diff=p.probability.to_numpy()[:,None]-h.probability.to_numpy()[None,:]
            match=p.source_fold.to_numpy()[:,None]==h.source_fold.to_numpy()[None,:]
            for k,mask in [("within",match),("between",~match),("pooled",np.ones_like(match))]:
                win=int((diff[mask]>0).sum());tie=int((diff[mask]==0).sum())
                rows.append([e,a,arm,k,mask.sum(),win,tie,win+tie/2])
counts=pd.DataFrame(rows,columns=["experiment","architecture","overlap_pct","pairs","total","concordant","tied","credits"])
counts.to_csv("S11_case_control_pairs.csv",index=False)
print("Wrote 84 descriptive estimates with conditional intervals and 48 pair counts.")
