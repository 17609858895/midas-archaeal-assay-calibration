"""Out-of-country checks of variant blocks and prioritization of paired archived profiles."""
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut
from threadpoolctl import threadpool_limits

from model import Fold, GRID, bray, close, h2, load_cohort
from prepare import OUT, UNKNOWN
from protocol_switch import (FACTOR, FLAT, MATCH_FIELDS, RAW, SAME, TWO, bootstrap,
                             check_forward, leader, load_pairs, predict_direction)

GENERA = ["Methanothrix", "Methanoculleus", "Methanosarcina", "Methanothermobacter"]
OTHER = "Other genera and unassigned"


def block_predictions(d, tr, te, masks):
    fit = Fold(d, tr, te, extras=False)
    a, g = np.sqrt(d.asv), np.sqrt(d.genus[:, d.parent])
    coef = (a[tr]*g[tr]).sum(0) / np.maximum((g[tr]**2).sum(0), 1e-12)
    within = a - g*coef
    within -= within[tr].mean(0)
    scale = max((within[tr]**2).sum()/len(tr), 1e-12)
    full = fit.k["within"]
    assert np.allclose((within @ within.T)/scale, full)
    out = {}
    for name, remove in masks.items():
        selected = within[:, remove]
        fit.k["trimmed"] = full - (selected @ selected.T)/scale
        terms = [("genus", .5), ("trimmed", .5)]
        out[name] = [fit.ridge(terms, alpha, True) for alpha in GRID]
    return out


def block_ablation():
    d = load_cohort()
    country = d.meta.Country.to_numpy()
    labels = d.names[d.parent]
    masks = {"Full": np.zeros(len(labels), bool), **{g: labels == g for g in GENERA},
             OTHER: ~np.isin(labels, GENERA)}
    masks["Four focal genera together"] = np.isin(labels, GENERA)
    masks["Other assigned genera"] = (~np.isin(labels, GENERA)) & (labels != UNKNOWN)
    # Complete exploratory scan of genus blocks with more than one source variant.
    for g, size in zip(*np.unique(labels, return_counts=True)):
        if size >= 2 and g not in masks:
            masks[g] = labels == g
    pred = {k: np.zeros_like(d.y) for k in masks}
    choices = []
    chosen_pred = np.zeros_like(d.y)
    individual = [str(g) for g in np.unique(labels) if g != UNKNOWN and (labels == g).sum() >= 2]
    for tr, te in LeaveOneGroupOut().split(d.y, groups=country):
        scores = {k: np.zeros(len(GRID)) for k in masks}
        for it, iv in GroupKFold(4).split(tr, groups=country[tr]):
            hold = tr[iv]
            for k, grid in block_predictions(d, tr[it], hold, masks).items():
                scores[k] += [h2(d.y[hold], q).sum() for q in grid]
        selected = max(individual, key=lambda k: scores[k].min())
        choices.append({"country":country[te[0]],"n":len(te),"inner_selected_genus":selected})
        for k, grid in block_predictions(d, tr, te, masks).items():
            pred[k][te] = grid[np.argmin(scores[k])]
        chosen_pred[te] = pred[selected][te]
    pd.DataFrame(choices).to_csv(OUT / "variant_choice_by_country.csv",index=False)
    orig = np.load(OUT / "oof_country_mean.npz")
    assert np.array_equal(d.meta.index, orig["ids"])
    assert np.allclose(pred["Full"], orig["prediction"][list(orig["models"]).index(TWO)])
    distances = pd.DataFrame({key: bray(d.y, q) for key, q in pred.items()}, index=d.meta.index)
    distances["Training-selected genus"] = bray(d.y,chosen_pred)
    distances.to_csv(OUT / "variant_blocks_by_reactor.csv", index_label="reactor")
    rows = []
    for k in masks:
        vals = distances[k] - distances["Full"]
        rows.append({"omitted_block":k, "n_features":int(masks[k].sum()), "mean_BC":distances[k].mean(),
                     **bootstrap(vals, country)})
    rows.append({"omitted_block":"Training-selected genus","n_features":np.nan,
                 "mean_BC":distances["Training-selected genus"].mean(),
                 **bootstrap(distances["Training-selected genus"]-distances["Full"],country)})
    models = dict(zip(orig["models"], orig["prediction"]))
    models = {k: models[k] for k in [RAW,FACTOR,"Genus residual",TWO]}
    models["Without Methanolinea block"] = pred["Methanolinea"]
    unassigned = int(np.flatnonzero(d.names == UNKNOWN)[0])
    methanolinea = int(np.flatnonzero(d.names == "Methanolinea")[0])
    def report_at_resolution(q, resolution):
        if resolution == "All categories":
            return q
        if resolution == "Assigned genera":
            named = np.delete(q,unassigned,axis=1)
            assert np.all(named.sum(axis=1)>0)
            return close(named)
        merged = q.copy()
        merged[:,methanolinea] += merged[:,unassigned]
        return np.delete(merged,unassigned,axis=1)
    scale_rows = []
    for resolution in ["All categories","Assigned genera","Merged Methanolinea and unassigned"]:
        y = report_at_resolution(d.y,resolution)
        base_error = bray(y,report_at_resolution(pred["Full"],resolution))
        for name,q in models.items():
            error = bray(y,report_at_resolution(q,resolution))
            scale_rows.append({"resolution":resolution,"model":name,"mean_BC":error.mean(),
                               **bootstrap(error-base_error,country)})
    pd.DataFrame(scale_rows).to_csv(OUT/"reporting_resolution.csv",index=False)
    contributions = []
    for k in ["Methanolinea","Methanothrix","Four focal genera together",OTHER]:
        change = np.abs(d.y-pred[k])-np.abs(d.y-pred["Full"])
        assert np.isclose(.5*change.sum(1).mean(),(distances[k]-distances["Full"]).mean())
        for j,g in enumerate(d.names):
            contributions.append({"omitted_block":k,"reference_taxon":g,"delta_MAE":change[:,j].mean()})
    pd.DataFrame(contributions).to_csv(OUT/"variant_output_effects.csv",index=False)
    pd.DataFrame(rows).to_csv(OUT / "variant_blocks.csv", index=False)


def fractional_top(score, fraction):
    # Equal inclusion for tied scores at the cutoff; expected counts can be fractional.
    bins, counts = np.unique(score, return_counts=True)
    above = np.cumsum(counts[::-1])[::-1] - counts
    chance = np.clip((len(score)*fraction - above)/counts, 0, 1)
    return chance[np.searchsorted(bins, score)]


def flag_records(ids, country, names, inp, truth, estimates, view):
    mask = names != UNKNOWN
    g, gi = leader(inp, mask)
    h, hi = leader(truth, mask)
    named = names[mask]
    keep = (gi > 1e-12) & (hi > 1e-12)
    out = pd.DataFrame({"reactor":ids, "country":country, "view":view, "unique_raw":gi > 1e-12,
                        "unique_reference":hi > 1e-12, "eligible":keep, "raw_leader":named[g],
                        "reference_leader":named[h], "verified_change":g != h,
                        "Raw margin":-gi})
    # The most frequent reference leader is computed separately outside each held-out country.
    modal_score = np.empty(len(ids))
    for lab in np.unique(country):
        held = country == lab
        dominant = np.bincount(h[~held & (hi > 1e-12)], minlength=len(named)).argmax()
        modal_score[held] = (g[held] != dominant)
    out["Common-genus rule"] = modal_score
    for name, pred in estimates.items():
        p = pred[:, mask]
        top_raw = p[np.arange(len(p)), g]
        others = p.copy()
        others[np.arange(len(p)), g] = -np.inf
        out[name] = others.max(1)-top_raw
    out["verified_change"] = pd.Series(pd.array(g != h,dtype="boolean")).mask(~keep)
    out.loc[gi <= 1e-12,["raw_leader","Raw margin","Common-genus rule",*estimates]] = pd.NA
    out.loc[hi <= 1e-12,"reference_leader"] = pd.NA
    return out


def summarize_flags(all_rows):
    curves, flags = [], []
    for view, full in all_rows.groupby("view", sort=False):
        x = full[full.eligible]
        actual = x.verified_change.to_numpy(dtype=bool)
        country = x.country.to_numpy()
        for model in [FACTOR, TWO, "Common-genus rule", "Raw margin"]:
            score = x[model].to_numpy()
            if model != "Raw margin":
                flagged = score > 1e-12
                rows = {"sensitivity":(flagged,actual), "precision":(actual, flagged),
                        "flagged_fraction":(flagged, np.ones(len(actual),bool))}
                for metric,(num,den) in rows.items():
                    stat=bootstrap(num[den],country[den])
                    flags.append({"view":view,"model":model,"metric":metric,"eligible":len(x),
                                  "TP":sum(flagged & actual), "FP":sum(flagged & ~actual),
                                  "FN":sum(~flagged & actual),"TN":sum(~flagged & ~actual), **stat})
            for fraction in np.linspace(0,1,51):
                for grouping in ["pooled","within_country"]:
                    if grouping=="pooled":
                        selected = fractional_top(score, fraction)
                    else:
                        selected = np.zeros(len(x))
                        for lab in np.unique(country):
                            ix = country == lab
                            selected[ix] = fractional_top(score[ix],fraction)
                    curves.append({"view":view,"model":model,"allocation":grouping,
                                   "fraction":fraction,"capture":np.sum(selected*actual)/np.sum(actual),
                                   "expected_reviewed":selected.sum(),"expected_captured":np.sum(selected*actual)})
    pd.DataFrame(flags).to_csv(OUT/"archive_flag_accuracy.csv",index=False)
    pd.DataFrame(curves).to_csv(OUT/"archive_review_curves.csv",index=False)


def largest_match_context(meta, truth, predictions):
    groups = meta.dropna(subset=MATCH_FIELDS).groupby(MATCH_FIELDS,sort=True).groups
    key = max(groups, key=lambda k: (len(groups[k]), k))
    ids = sorted(groups[key])
    ix = meta.index.get_indexer(ids)
    rows = []
    for model in [RAW,FACTOR,TWO,SAME]:
        matrix = cdist(predictions[model][ix],truth[ix],"cityblock")/2
        for i, source in enumerate(ids):
            for j, candidate in enumerate(ids):
                rows.append((*key,model,source,candidate,matrix[i,j]))
    pd.DataFrame(rows,columns=[*MATCH_FIELDS,"model","query","candidate","BC"]).to_csv(OUT/"matched_context_distances.csv",index=False)


def archive_checks():
    main = np.load(OUT/"oof_country_mean.npz",allow_pickle=False)
    d = load_cohort()
    assert np.array_equal(main["ids"],d.meta.index)
    preds = dict(zip(main["models"],main["prediction"]))
    records = [flag_records(main["ids"], d.meta.Country.to_numpy(), main["names"], preds[RAW], main["target"],
                            {k:preds[k] for k in [FACTOR,TWO]}, "Reactor mean")]
    arc,meta,a,b = load_pairs()
    for view,inp,ref in [("A to B",a,b),("B to A",b,a)]:
        estimates = predict_direction(arc,meta,inp,ref)
        truth = close(arc["target"][ref])
        if view=="A to B":
            check_forward(meta,truth,estimates)
            largest_match_context(meta,truth,estimates)
        records.append(flag_records(meta.index,meta.Country.to_numpy(),arc["names"],estimates[RAW],truth,
                                    {k:estimates[k] for k in [FACTOR,TWO]},view))
    all_rows = pd.concat(records,ignore_index=True)
    all_rows.to_csv(OUT/"archive_flag_by_reactor.csv",index=False)
    summarize_flags(all_rows)


if __name__ == "__main__":
    with threadpool_limits(1):
        block_ablation()
        archive_checks()
