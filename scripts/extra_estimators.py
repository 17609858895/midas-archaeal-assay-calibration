"""Nine additional estimator families on the same training-only latent coordinates."""
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.decomposition import PCA
from sklearn.ensemble import AdaBoostRegressor, GradientBoostingRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RationalQuadratic
from sklearn.linear_model import BayesianRidge
from sklearn.neural_network import MLPRegressor
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from threadpoolctl import threadpool_limits
from xgboost import XGBRegressor

from benchmark import evaluate, splits
from model import from_root, load_cohort
from prepare import OUT


def run():
    d=load_cohort(); preds={}; coverage=[]
    for idx,(tr,te) in enumerate(splits(d,"country")):
        xp=PCA(n_components=24,whiten=True,svd_solver="full").fit(np.sqrt(d.asv[tr]))
        yp=PCA(n_components=8,whiten=True,svd_solver="full").fit(np.sqrt(d.y[tr]))
        x,z,t=xp.transform(np.sqrt(d.asv[tr])),yp.transform(np.sqrt(d.y[tr])),xp.transform(np.sqrt(d.asv[te]))
        coverage.append([d.meta.Country.iloc[te[0]],xp.explained_variance_ratio_.sum(),yp.explained_variance_ratio_.sum()])
        fits={
            "Bayesian ridge":lambda:BayesianRidge(),
            "Support vector regression":lambda:SVR(C=3,epsilon=.08),
            "AdaBoost":lambda:AdaBoostRegressor(estimator=DecisionTreeRegressor(max_depth=2),n_estimators=40,learning_rate=.07,random_state=915),
            "Gradient boosting":lambda:GradientBoostingRegressor(n_estimators=65,max_depth=2,learning_rate=.06,random_state=915),
            "LightGBM":lambda:LGBMRegressor(n_estimators=75,num_leaves=9,learning_rate=.05,verbosity=-1,n_jobs=1,force_col_wise=True,random_state=915),
            "XGBoost":lambda:XGBRegressor(n_estimators=65,max_depth=3,learning_rate=.06,tree_method="hist",n_jobs=1,random_state=915),
            "CatBoost":lambda:CatBoostRegressor(iterations=80,depth=4,learning_rate=.07,verbose=False,allow_writing_files=False,thread_count=1,random_seed=915),
        }
        latent={k:np.column_stack([fn().fit(x,z[:,j]).predict(t) for j in range(z.shape[1])]) for k,fn in fits.items()}
        latent["Gaussian process"]=GaussianProcessRegressor(kernel=RationalQuadratic(length_scale=5.,alpha=1.),optimizer=None,alpha=.08).fit(x,z).predict(t)
        latent["Neural network"]=MLPRegressor(hidden_layer_sizes=(36,),early_stopping=True,max_iter=400,learning_rate_init=.003,
                                              n_iter_no_change=18,random_state=915).fit(x,z).predict(t)
        for k,v in latent.items():
            preds.setdefault(k,np.zeros_like(d.y))[te]=from_root(yp.inverse_transform(v),d.y[tr].mean(axis=0))
        if (idx+1)%5==0 or idx==18: print(f"additional estimators {idx+1}/19",flush=True)
    sc,g=evaluate(d,preds)
    sc.to_csv(OUT/"scores_extra_estimators.csv",index=False)
    g.to_csv(OUT/"by_country_extra_estimators.csv",index=False)
    pd.DataFrame(coverage,columns=["held_out","predictor_variance_retained","target_variance_retained"]).to_csv(OUT/"latent_variance.csv",index=False)
    np.savez_compressed(OUT/"oof_extra_estimators.npz",ids=d.meta.index.to_numpy(str),target=d.y,names=d.names,
                        models=np.array(list(preds)),prediction=np.stack(list(preds.values())))
    print(sc.to_string(index=False))


if __name__=="__main__":
    with threadpool_limits(1):
        run()
