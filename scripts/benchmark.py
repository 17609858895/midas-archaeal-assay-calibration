"""Grouped multi-output comparisons, ablations and nested stacking on real paired profiles."""
import argparse
import json

import numpy as np
import pandas as pd
from scipy.linalg import svd
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.ensemble import BaggingRegressor, ExtraTreesRegressor, RandomForestRegressor
from sklearn.linear_model import MultiTaskElasticNet, Ridge
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut
from sklearn.tree import DecisionTreeRegressor
from threadpoolctl import threadpool_limits

from model import bray, close, from_root, grouped_fit, h2, load_cohort
from prepare import OUT


def standard_models(data, tr, te):
    x, y = np.sqrt(data.asv), np.sqrt(data.y)
    avg = data.y[tr].mean(axis=0)
    models = {"PLS regression": PLSRegression(n_components=8, scale=False),
              "Random forest": RandomForestRegressor(n_estimators=100, max_features=.65, min_samples_leaf=2, random_state=915, n_jobs=1),
              "Extra trees": ExtraTreesRegressor(n_estimators=100, max_features=.8, min_samples_leaf=2, random_state=915, n_jobs=1),
              "Regression tree": DecisionTreeRegressor(max_depth=7, min_samples_leaf=4, random_state=915),
              "Bagged trees": BaggingRegressor(n_estimators=70, estimator=DecisionTreeRegressor(min_samples_leaf=3), random_state=915, n_jobs=1),
              "Multitask elastic net": MultiTaskElasticNet(alpha=.0015, l1_ratio=.35, max_iter=2500, tol=3e-5)}
    out = {}
    for key, model in models.items():
        pred = model.fit(x[tr], y[tr]).predict(x[te])
        out[key] = from_root(pred, avg)
    pca = PCA(n_components=15, svd_solver="full").fit(x[tr])
    coeff = Ridge(alpha=.2).fit(pca.transform(x[tr]), y[tr])
    out["Principal component regression"] = from_root(coeff.predict(pca.transform(x[te])), avg)
    model = Ridge(alpha=.15).fit(x[tr], y[tr])
    fit = model.predict(x[tr]) - y[tr].mean(axis=0)
    vectors = svd(fit, full_matrices=False, check_finite=False)[2][:8]
    yte = model.predict(x[te]) - y[tr].mean(axis=0)
    out["Reduced-rank ridge"] = from_root((yte @ vectors.T) @ vectors + y[tr].mean(axis=0), avg)
    return out


def splits(data, scheme):
    country = data.meta.Country.astype(str)
    if scheme == "country":
        return list(LeaveOneGroupOut().split(data.y, groups=country))
    # Missing city names form one conservative block per country. City is only a site proxy.
    city = country + "|" + data.meta.City.fillna("[undisclosed]").astype(str)
    return list(GroupKFold(n_splits=5).split(data.y, groups=city))


def evaluate(data, predictions):
    record, per_group = [], []
    for name, q in predictions.items():
        assert q.shape == data.y.shape and np.isfinite(q).all() and (q >= 0).all()
        assert np.allclose(q.sum(axis=1), 1.)
        r = pd.DataFrame({"country": data.meta.Country, "H2": h2(data.y, q),
                          "BC": bray(data.y, q), "dominant_agreement": (q.argmax(axis=1) == data.y.argmax(axis=1))})
        g = r.groupby("country").agg(n=("H2", "size"), H2=("H2", "mean"), BC=("BC", "mean"),
                                      agreement=("dominant_agreement", "mean")).reset_index()
        g["model"] = name
        per_group.extend(g.to_dict("records"))
        record.append({"model": name, "n": len(r), "countries": len(g), "mean_H2": r.H2.mean(),
                       "mean_BC": r.BC.mean(), "median_BC": r.BC.median(),
                       "country_macro_H2": g.H2.mean(), "country_macro_BC": g.BC.mean(),
                       "dominant_agreement": r.dominant_agreement.mean()})
    return pd.DataFrame(record).sort_values("mean_H2"), pd.DataFrame(per_group)


def run(scheme, view, full, label):
    data = load_cohort(view)
    folds = splits(data, scheme)
    pred, settings = {}, []
    fold_id = np.full(len(data.y), -1)
    for i, (tr, te) in enumerate(folds):
        if scheme == "country":
            assert not set(data.meta.Country.iloc[tr]) & set(data.meta.Country.iloc[te])
        want = None if full else ["Genus residual", "Genus + within residual", "ASV residual", "ASV RBF residual", "ASV ridge", "ASV RBF kernel ridge"]
        models, choices = grouped_fit(data, tr, te, want)
        if full:
            models.update(standard_models(data, tr, te))
        for k, p in models.items():
            pred.setdefault(k, np.zeros_like(data.y))[te] = p
        fold_id[te] = i
        settings.append({"fold": i, "held_out": sorted(data.meta.Country.iloc[te].unique()), **choices})
        if (i+1) % 5 == 0 or i+1 == len(folds):
            print(f"{label}: {i+1}/{len(folds)}", flush=True)
    assert (fold_id >= 0).all()
    scores, country = evaluate(data, pred)
    np.savez_compressed(OUT / f"oof_{label}.npz", ids=data.meta.index.to_numpy(str),
                        target=data.y, names=data.names, models=np.array(list(pred)),
                        prediction=np.stack(list(pred.values())), fold=fold_id)
    scores.to_csv(OUT / f"scores_{label}.csv", index=False)
    country.to_csv(OUT / f"by_country_{label}.csv", index=False)
    (OUT / f"fit_settings_{label}.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    print(scores.to_string(index=False, float_format=lambda x: f"{x:.4f}"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--scheme", choices=["country", "city"], default="country")
    parser.add_argument("--view", choices=["mean", "A_to_B"], default="mean")
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.scheme, args.view, args.full, f"{args.scheme}_{args.view}")
