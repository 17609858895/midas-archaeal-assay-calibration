"""Sequencing-prefix hold-outs and read-depth stress with fixed, native-depth training."""
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import LeaveOneGroupOut
from threadpoolctl import threadpool_limits

from benchmark import evaluate, splits
from model import Cohort, Fold, bray, grouped_fit, h2, load_cohort
from prepare import OUT, SOURCE


FOCUS = "Genus + within residual"


def run():
    data = load_cohort()
    mapping = pd.read_csv(SOURCE/"V4c_metadata.txt", sep="\t", header=None, names=["run","sample"])
    mapping["reactor"] = mapping["sample"].str.rsplit("-", n=1).str[0]
    mapping["prefix"] = mapping.run.str.split("-").str[0]
    assert mapping.groupby("reactor").prefix.nunique().eq(1).all()
    prefix = mapping.groupby("reactor").prefix.first().loc[data.meta.index].to_numpy()
    out, detail = {}, []
    for tr,te in LeaveOneGroupOut().split(data.y, groups=prefix):
        qs,_=grouped_fit(data,tr,te,[FOCUS,"Genus residual"])
        for k in ["Raw V4","Multiplicative","Genus residual",FOCUS]:
            out.setdefault(k,np.zeros_like(data.y))[te]=qs[k]
            detail.append([prefix[te[0]],len(te),k,bray(data.y[te],qs[k]).mean(),h2(data.y[te],qs[k]).mean()])
    evaluate(data,out)[0].to_csv(OUT/"scores_prefix.csv",index=False)
    pd.DataFrame(detail,columns=["run_ID_prefix","n","model","mean_BC","mean_H2"]).to_csv(OUT/"prefix_groups.csv",index=False)
    native = json.loads((OUT/"fit_settings_country_mean.json").read_text())
    rows=[]
    for cap in [25,100,400]:
        for draw in range(8):
            reduced=load_cohort(depth=cap,seed=91080+draw)
            assert np.array_equal(data.meta.index,reduced.meta.index)
            q={name:np.zeros_like(data.y) for name in ["Raw V4","Multiplicative",FOCUS]}
            for idx,(tr,te) in enumerate(splits(data,"country")):
                # Keep every training profile unchanged. Only the held-out V4 reads are thinned.
                a,g=data.asv.copy(),data.genus.copy()
                a[te],g[te]=reduced.asv[te],reduced.genus[te]
                mixed=Cohort(data.meta,a,g,data.b4,data.b13,data.y,data.parent,data.names)
                fold=Fold(mixed,tr,te,extras=False)
                q["Raw V4"][te]=g[te]
                q["Multiplicative"][te]=fold.bias[te]
                q[FOCUS][te]=fold.ridge([("genus",.5),("within",.5)],native[idx][FOCUS],True)
            for name,p in q.items():
                assert np.allclose(p.sum(axis=1),1.)
                rows.append([cap,draw,name,bray(data.y,p).mean(),h2(data.y,p).mean(),
                             (p.argmax(axis=1)==data.y.argmax(axis=1)).mean()])
        print("Read-depth cap",cap,"finished",flush=True)
    pd.DataFrame(rows,columns=["max_archaeal_reads_per_aliquot","draw","model","mean_BC","mean_H2","dominant_agreement"]).to_csv(OUT/"read_depth_stress.csv",index=False)


if __name__=="__main__":
    with threadpool_limits(1):
        run()
