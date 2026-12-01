"""Destroy within-genus variant composition on the training side while keeping genus totals."""
import json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from benchmark import splits
from model import Cohort, Fold, bray, h2, load_cohort
from prepare import OUT


def run():
    d=load_cohort(); country=d.meta.Country.to_numpy()
    native=json.loads((OUT/"fit_settings_country_mean.json").read_text())
    rows=[]
    for draw in range(20):
        rng=np.random.default_rng(55301+draw)
        shuffled=d.asv.copy()
        for group in np.unique(country):
            for g in np.unique(d.parent):
                cols=np.flatnonzero(d.parent==g)
                ix=np.flatnonzero((country==group)&(d.genus[:,g]>0))
                if len(cols)<=1 or len(ix)<2:
                    continue
                donor=rng.permutation(ix)
                shuffled[np.ix_(ix,cols)]=d.asv[np.ix_(donor,cols)]*(d.genus[ix,g]/d.genus[donor,g])[:,None]
        for g in np.unique(d.parent):
            assert np.allclose(d.genus[:,g],shuffled[:,d.parent==g].sum(axis=1))
        q=np.zeros_like(d.y)
        for i,(tr,te) in enumerate(splits(d,"country")):
            x=d.asv.copy(); x[tr]=shuffled[tr]
            tmp=Cohort(d.meta,x,d.genus,d.b4,d.b13,d.y,d.parent,d.names)
            fold=Fold(tmp,tr,te,extras=False)
            q[te]=fold.ridge([("genus",.5),("within",.5)],native[i]["Genus + within residual"],True)
        rows.append([draw,bray(d.y,q).mean(),h2(d.y,q).mean()])
    pd.DataFrame(rows,columns=["draw","mean_BC","mean_H2"]).to_csv(OUT/"within_genus_permutation.csv",index=False)
    print(pd.DataFrame(rows).mean().to_string())


if __name__=="__main__":
    with threadpool_limits(1):
        run()
