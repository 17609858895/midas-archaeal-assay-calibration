"""Stronger structural controls. Tune smoothing only among the training countries."""
import argparse
import json

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from benchmark import evaluate, splits
from model import Fold, GRID, close, h2, load_cohort
from prepare import OUT


TAU = [.03, .3, 3.]


def estimate_response(x, y, prior, strength, steps=80):
    # Predict C(XW) with nonnegative response W. The prior supplies finite
    # fallback rows, including variants absent from the training reactors.
    x = csr_matrix(x)
    xt = x.T.tocsr()
    weight = prior.copy()
    for _ in range(steps):
        raw = np.maximum(x @ weight, 1e-14)
        numerator = weight * (xt @ (y / raw)) + strength * prior
        denominator = (xt @ (1. / raw.sum(axis=1)))[:, None] + strength
        weight = numerator / denominator
    return weight


def candidates(data, tr, te):
    fold = Fold(data, tr, te, extras=False)
    outputs = {}
    variants = {
        "Genus + flat ASV residual": ([("genus", .5), ("asv", .5)], True),
        "Hierarchy without anchor": ([("genus", .5), ("within", .5)], False),
        "Genus + within residual": ([("genus", .5), ("within", .5)], True),
    }
    for name, (kernels, anchor) in variants.items():
        outputs[name] = [(alpha, fold.ridge(kernels, alpha, anchor)) for alpha in GRID]
    # With a flexible kernel weight, flat and within-genus representations each
    # receive the same search budget. This distinguishes the representation from tuning.
    for feature, name in [("asv", "Tuned flat blend"), ("within", "Tuned within blend")]:
        outputs[name] = [([alpha, w], fold.ridge([("genus", 1-w), (feature, w)], alpha, True))
                         for w in [.15, .5, .85] for alpha in GRID]
    mean = data.y[tr].mean(axis=0)
    beta = np.exp(fold.beta)
    beta /= np.mean(data.genus[tr] @ beta)
    seed = beta[:, None] * (.97 * np.eye(len(beta)) + .03 * mean[None, :])
    xg, xa, y = data.genus[tr], data.asv[tr], data.y[tr]
    # A genus-level response is learned first; all ASVs of a genus use it as their prior.
    genus_maps = [estimate_response(xg, y, seed, tau) for tau in TAU]
    outputs["Nonnegative genus map"] = [(tau, close(data.genus[te] @ w)) for tau, w in zip(TAU, genus_maps)]
    genus_prior = genus_maps[1][data.parent]
    asv_prior = seed[data.parent]
    for label, prior in [("Hierarchical nonnegative map", genus_prior), ("Flat nonnegative ASV map", asv_prior)]:
        outputs[label] = [(tau, close(data.asv[te] @ estimate_response(xa, y, prior, tau))) for tau in TAU]
    return outputs


def run(view):
    data = load_cohort(view)
    pred, settings = {}, []
    for i, (tr, te) in enumerate(splits(data, "country")):
        accumulated = {}
        inner = GroupKFold(4).split(tr, groups=data.meta.Country.to_numpy()[tr])
        for lt, lv in inner:
            cand = candidates(data, tr[lt], tr[lv])
            for name, trials in cand.items():
                errors = np.array([h2(data.y[tr[lv]], p).sum() for _, p in trials])
                accumulated[name] = accumulated.get(name, 0.) + errors
        cand = candidates(data, tr, te)
        choice = {"country": data.meta.Country.iloc[te[0]]}
        for name, trials in cand.items():
            par, q = trials[np.argmin(accumulated[name])]
            pred.setdefault(name, np.zeros_like(data.y))[te] = q
            choice[name] = par
        settings.append(choice)
        if (i+1) % 5 == 0 or i == 18:
            print(f"structural controls {view} {i+1}/19", flush=True)
    scores, country = evaluate(data, pred)
    tag = "controls_" + view
    np.savez_compressed(OUT / f"oof_{tag}.npz", ids=data.meta.index.to_numpy(str), target=data.y,
                        names=data.names, models=np.array(list(pred)), prediction=np.stack(list(pred.values())))
    scores.to_csv(OUT / f"scores_{tag}.csv", index=False)
    country.to_csv(OUT / f"by_country_{tag}.csv", index=False)
    (OUT / f"fit_settings_{tag}.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    print(scores.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--view", choices=["mean", "A_to_B"], default="mean")
    args = parser.parse_args()
    with threadpool_limits(1):
        run(args.view)
