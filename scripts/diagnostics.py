"""Paired country uncertainty, ecological readouts, and repeatability from held-out predictions."""
import argparse

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import r2_score

from model import bray, close, h2, load_cohort
from prepare import OUT, UNKNOWN


def read_models(tag):
    a = np.load(OUT / f"oof_{tag}.npz")
    return a["ids"], a["target"], a["names"], dict(zip(a["models"].tolist(), a["prediction"]))


def load_results(view):
    ids, y, names, models = read_models("country_" + view)
    controls = OUT / f"oof_controls_{view}.npz"
    if controls.is_file():
        other_ids, other_y, other_names, oth = read_models("controls_" + view)
        assert np.array_equal(other_ids, ids) and np.array_equal(other_names, names)
        assert np.allclose(other_y, y)
        for k in set(models) & set(oth):
            assert np.allclose(models[k], oth[k], atol=1e-9)
        models.update(oth)
    return ids, y, names, models


def bootstrap(y, models, countries, focus):
    groups, pos = np.unique(countries, return_inverse=True)
    sizes = np.bincount(pos)
    rng = np.random.default_rng(91027)
    weights = rng.multinomial(len(groups), np.full(len(groups), 1/len(groups)), size=10000)
    n = weights @ sizes
    contrasts, intervals = [], []
    for metric, fn in {"BC": bray, "H2": h2}.items():
        values = {}
        for name, q in models.items():
            loss = fn(y, q)
            sums = np.bincount(pos, weights=loss)
            draws = (weights @ sums) / n
            values[name] = (loss.mean(), draws, sums / sizes)
            lo, hi = np.quantile(draws, [.025, .975])
            intervals.append([name, metric, loss.mean(), lo, hi])
        mu, s, c = values[focus]
        for name, (other, d, g) in values.items():
            if name == focus:
                continue
            delta_lo, delta_hi = np.quantile(d - s, [.025, .975])
            rel_lo, rel_hi = np.quantile(1. - s/d, [.025, .975])
            contrasts.append([focus, name, metric, other-mu, delta_lo, delta_hi, 1-mu/other,
                              rel_lo, rel_hi, int(np.sum(c < g)), int(np.sum(c > g))])
    pd.DataFrame(intervals, columns=["model","metric","mean","lo95","hi95"]).to_csv(OUT/"country_bootstrap_scores.csv",index=False)
    pd.DataFrame(contrasts, columns=["model","comparator","metric","gain","lo95","hi95","relative_gain","relative_lo95",
                                    "relative_hi95","countries_better","countries_worse"]).to_csv(OUT/"paired_contrasts.csv",index=False)


def run(focus):
    ids, y, names, models = load_results("mean")
    data = load_cohort()
    assert np.array_equal(ids, data.meta.index) and np.allclose(data.y, y)
    q = models[focus]
    bootstrap(y, models, data.meta.Country.to_numpy(), focus)
    keylist = list(dict.fromkeys(["Raw V4", "Multiplicative", "Genus residual",
                                  "Genus + within residual", "Country-grouped stacking", focus]))
    long = pd.DataFrame({"reactor": np.repeat(ids,len(names)), "taxon": np.tile(names,len(ids)),
                         "V35":y.ravel(), **{k:models[k].ravel() for k in keylist}})
    long.to_csv(OUT/"reactor_profiles.csv.gz",index=False, float_format="%.10g")
    genus_scores, groups, top_rows, conf = [], [], [], []
    named = names != UNKNOWN
    for k in keylist:
        p = models[k]
        src = models["Raw V4"]
        for j, name in enumerate(names):
            supported = np.ptp(y[:,j]) > 0
            rho = np.nan if np.ptp(p[:,j]) == 0 or not supported else spearmanr(y[:,j], p[:,j]).statistic
            genus_scores.append([k, name, (src[:,j]>0).sum(), (y[:,j]>0).sum(), (y[:,j]>=.01).sum(),
                                 y[:,j].mean(), src[:,j].mean(), p[:,j].mean(), np.abs(y[:,j]-p[:,j]).mean(),
                                 r2_score(y[:,j],p[:,j]) if supported else np.nan, rho])
        for classification, mask in [("all_categories", np.ones_like(named,dtype=bool)), ("resolved_only", named)]:
            y1, p1 = close(y[:,mask]), close(p[:,mask])
            yy, pp = names[mask][y1.argmax(axis=1)], names[mask][p1.argmax(axis=1)]
            valid = (y1.sum(axis=1)>0) & (p1.sum(axis=1)>0)
            assert valid.all()
            for t in np.unique(yy):
                choose = yy == t
                top_rows.append([k, classification, t, choose.sum(), (pp[choose]==t).mean()])
            top_rows.append([k, classification, "[all]", len(y), (pp==yy).mean()])
            freq = pd.DataFrame({"reference": yy,"prediction": pp}).value_counts()
            for (t, u), count in freq.items():
                conf.append([k, classification,t,u,count])
            top_rows.append([k, classification,"[mean BC]",len(y),bray(y1,p1).mean()])
        for field in ["Primary_substrate","Temperature_range","Replicate_type","Country"]:
            for name, ix in data.meta.reset_index().groupby(field,dropna=False).indices.items():
                groups.append([k,field,str(name),len(ix),h2(y[ix],p[ix]).mean(),bray(y[ix],p[ix]).mean(),
                               (y[ix].argmax(axis=1)==p[ix].argmax(axis=1)).mean()])
    pd.DataFrame(genus_scores,columns=["model","taxon","v4_nonzero","v35_nonzero","v35_at_least_1pct","mean_v35",
                                     "mean_v4","mean_pred","MAE","R2","Spearman"]).to_csv(OUT/"taxon_scores.csv",index=False)
    pd.DataFrame(top_rows,columns=["model","definition","target","n","value"]).to_csv(OUT/"dominant_agreement.csv",index=False)
    pd.DataFrame(conf,columns=["model","definition","reference","prediction","n"]).to_csv(OUT/"dominant_confusion.csv",index=False)
    pd.DataFrame(groups,columns=["model","stratum","group","n","H2","BC","agreement"]).to_csv(OUT/"group_scores.csv",index=False)
    plant = data.meta[["Country","Primary_substrate","Temperature_range","Replicate_type","n_pairs","input_median_arch_reads"]].copy()
    plant["V35_largest"] = names[y.argmax(axis=1)]
    for k in keylist:
        plant[k+"_BC"] = bray(y, models[k])
        plant[k+"_largest"] = names[models[k].argmax(axis=1)]
    plant.to_csv(OUT/"reactor_diagnostics.csv",encoding="utf-8-sig")
    # Within-country feedstock differences are descriptive and use identical reactors for each readout.
    eco = []
    m = data.meta.reset_index()
    for country, subset in m[m.Temperature_range.eq("Mesophilic")].groupby("Country"):
        g = subset.groupby("Primary_substrate").groups
        if "Wastewater sludge" not in g or len(g["Wastewater sludge"]) < 2:
            continue
        for feed in ["Food waste","Industrial","Manure","Other"]:
            if feed not in g or len(g[feed])<2:
                continue
            i, j = np.array(g[feed]), np.array(g["Wastewater sludge"])
            for name in ["Methanothrix","Methanoculleus","Methanosarcina","Methanothermobacter"]:
                col = list(names).index(name)
                actual = y[i,col].mean() - y[j,col].mean()
                for k in keylist:
                    delta = models[k][i,col].mean() - models[k][j,col].mean()
                    eco.append([country,feed,name,len(i),len(j),k,actual,delta,abs(delta-actual)])
    pd.DataFrame(eco,columns=["country","feedstock_vs_sludge","taxon","n_feedstock","n_sludge","model","V35_contrast",
                              "predicted_contrast","absolute_contrast_error"]).to_csv(OUT/"within_country_feedstock_contrasts.csv",index=False)
    # Same-primer A/B distance is an empirical comparator; different replicate types are reported separately.
    m = pd.read_csv(OUT/"sample_audit.csv", index_col=0)
    arc = np.load(OUT/"paired_counts.npz")
    ra = m.loc[m.eligible & m.aliquot.eq("A")].reset_index().set_index("reactor")
    rb = m.loc[m.eligible & m.aliquot.eq("B")].reset_index().set_index("reactor")
    matched = ra.index.intersection(rb.index).sort_values()
    ia = m.index.get_indexer(ra.loc[matched,"SampleID"])
    ib = m.index.get_indexer(rb.loc[matched,"SampleID"])
    ids2, y2, _, cross = load_results("A_to_B")
    assert np.array_equal(ids2,matched)
    repeat = pd.DataFrame({"reactor":matched, "replicate_type":ra.loc[matched,"Replicate_type"].fillna("Unspecified").tolist()})
    for name, arr in [("V4", arc["genus"]), ("V35",arc["target"])]:
        repeat[name+"_same_assay_BC"] = bray(close(arr[ia]),close(arr[ib]))
    for k in keylist:
        if k in cross:
            repeat[k+"_A_to_B_BC"] = bray(y2,cross[k])
    repeat.to_csv(OUT/"replicate_distances.csv",index=False)
    print(f"primary={focus}: {len(ids)} reactors; {len(genus_scores)} taxon-model pairs; {len(eco)} contrasts including comparator repeats")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--focus", default="Genus + within residual")
    run(parser.parse_args().focus)
