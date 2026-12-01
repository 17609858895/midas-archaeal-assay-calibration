"""Paired assay prediction. All fitted transforms accept an explicit training index."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from sklearn.model_selection import GroupKFold

from prepare import OUT


def close(a):
    a = np.maximum(a, 0.)
    sums = a.sum(axis=1, keepdims=True)
    return np.divide(a, sums, out=np.zeros_like(a, dtype=float), where=sums > 0)


def from_root(root, fallback):
    pred = close(np.maximum(root, 0.) ** 2)
    empty = pred.sum(axis=1) == 0
    if empty.any():
        pred[empty] = fallback
    return pred


def h2(y, pred):
    return np.clip(1. - np.sqrt(y * pred).sum(axis=1), 0., 1.)


def bray(y, pred):
    return .5 * np.abs(y - pred).sum(axis=1)


@dataclass
class Cohort:
    meta: pd.DataFrame
    asv: np.ndarray
    genus: np.ndarray
    b4: np.ndarray
    b13: np.ndarray
    y: np.ndarray
    parent: np.ndarray
    names: np.ndarray


def load_cohort(view="mean", depth=None, seed=8102):
    archive = np.load(OUT / "paired_counts.npz", allow_pickle=False)
    meta = pd.read_csv(OUT / "sample_audit.csv", index_col=0, encoding="utf-8-sig")
    assert np.array_equal(meta.index, archive["sample"])
    usable = meta.eligible.to_numpy()
    input_ok, target_ok = usable.copy(), usable.copy()
    if view == "A_to_B":
        input_ok &= meta.aliquot.eq("A").to_numpy()
        target_ok &= meta.aliquot.eq("B").to_numpy()
    elif view != "mean":
        raise ValueError(view)
    reactors = sorted(set(meta.reactor[input_ok]) & set(meta.reactor[target_ok]))
    win = meta.loc[input_ok].groupby("reactor").first().loc[reactors].copy()
    win["n_pairs"] = meta.loc[usable].groupby("reactor").size().loc[reactors]
    win["input_median_arch_reads"] = meta.loc[input_ok].groupby("reactor").v4_arch.median().loc[reactors]
    def average(array, mask):
        return pd.DataFrame(close(array[mask]), index=meta.reactor[mask]).groupby(level=0).mean().loc[reactors].to_numpy()
    asv = archive["asv"].copy()
    parent = archive["parent"]
    if depth is not None:
        rng = np.random.default_rng(seed)
        for i in np.flatnonzero(input_ok):
            if asv[i].sum() > depth:
                asv[i] = rng.multivariate_hypergeometric(asv[i].astype(np.int64), depth)
    x = average(asv, input_ok)
    source_genus = np.zeros((len(x), len(archive["names"])))
    for j, g in enumerate(parent):
        source_genus[:, g] += x[:, j]
    return Cohort(win, x, source_genus, average(archive["bac4"], input_ok),
                  average(archive["bac13"], input_ok), average(archive["target"], target_ok),
                  parent, archive["names"])


def multiplicative(x, y, tr):
    """Learn genus multipliers on paired training compositions by Hellinger loss."""
    active = x[tr].sum(axis=0) > 0
    x0, y0 = x[tr][:, active], y[tr][:, active]
    def loss(beta):
        q = close(x0 * np.exp(beta))
        overlap = np.sqrt(q * y0)
        objective = 1. - overlap.sum(axis=1).mean() + 1e-5 * np.dot(beta, beta)
        grad = .5 * (q * overlap.sum(axis=1, keepdims=True) - overlap).mean(axis=0)
        return objective, grad + 2e-5 * beta
    opt = minimize(loss, np.zeros(int(active.sum())), jac=True, method="L-BFGS-B",
                   bounds=[(-6, 6)] * int(active.sum()), options={"ftol": 1e-11, "maxiter": 300})
    if not opt.success:
        raise RuntimeError(opt.message)
    beta = np.zeros(x.shape[1])
    beta[active] = opt.x
    return close(x * np.exp(beta)), beta


def root_kernel(features, tr):
    centered = features - features[tr].mean(axis=0)
    scale = np.sum(centered[tr] ** 2) / len(tr)
    return (centered @ centered.T) / max(scale, 1e-12)


def centered_gram(gram, tr):
    avg = gram[:, tr].mean(axis=1, keepdims=True)
    gram = gram - avg - avg.T + avg[tr].mean()
    return gram / max(np.mean(np.diag(gram)[tr]), 1e-12)


class Fold:
    def __init__(self, data, tr, te, extras=True):
        self.tr, self.te, self.y = tr, te, data.y
        self.mean = data.y[tr].mean(axis=0)
        self.bias, self.beta = multiplicative(data.genus, data.y, tr)
        self.x = data.genus
        self.root_y = np.sqrt(data.y)
        root_a, root_g = np.sqrt(data.asv), np.sqrt(data.genus)
        parent_root = root_g[:, data.parent]
        scale = np.sum(parent_root[tr] * root_a[tr], axis=0) / np.maximum(
            1e-12, (parent_root[tr] ** 2).sum(axis=0))
        # Residualize each variant only on its own genus, using the training plants.
        within = root_a - parent_root * scale
        self.k = {"genus": root_kernel(root_g, tr), "within": root_kernel(within, tr),
                  "asv": root_kernel(root_a, tr)}
        if extras:
            self.k["bac4"] = root_kernel(np.sqrt(data.b4), tr)
            self.k["bac13"] = root_kernel(np.sqrt(data.b13), tr)
        self.distance = cdist(root_a, root_a, "sqeuclidean")
        tri = self.distance[np.ix_(tr, tr)][np.triu_indices(len(tr), k=1)]
        self.width = max(np.median(tri), 1e-12)
        self.k["rbf"] = centered_gram(np.exp(-self.distance / self.width), tr)

    def ridge(self, kernels, alpha, anchor):
        tr, te = self.tr, self.te
        gram = sum(self.k[key] * weight for key, weight in kernels)
        base = np.sqrt(self.bias) if anchor else np.zeros_like(self.y)
        response = self.root_y[tr] - base[tr]
        intercept = response.mean(axis=0)
        reg = gram[np.ix_(tr, tr)].copy()
        reg.flat[::len(tr)+1] += alpha
        weight = cho_solve(cho_factor(reg, check_finite=False), response - intercept, check_finite=False)
        return from_root(base[te] + intercept + gram[np.ix_(te, tr)] @ weight, self.mean)

    def neighbor(self, k, gaussian=False):
        d = self.distance[np.ix_(self.te, self.tr)]
        if gaussian:
            w = np.exp(-d / (self.width * k))
        else:
            indices = np.argsort(d, axis=1)[:, :k]
            w = np.zeros_like(d)
            np.put_along_axis(w, indices, 1 / np.maximum(np.take_along_axis(d, indices, 1), 1e-8), axis=1)
        return close(w) @ self.y[self.tr]


CONFIG = {
    "Genus ridge": ([("genus", 1)], False),
    "ASV ridge": ([("asv", 1)], False),
    "ASV RBF kernel ridge": ([("rbf", 1)], False),
    "V4 bacteria only": ([("bac4", 1)], False),
    "V13 bacteria only": ([("bac13", 1)], False),
    "Genus residual": ([("genus", 1)], True),
    "Within-genus residual": ([("within", 1)], True),
    "Genus + within residual": ([("genus", .5), ("within", .5)], True),
    "ASV residual": ([("asv", 1)], True),
    "ASV RBF residual": ([("rbf", 1)], True),
    "Genus + within + bacteria": ([("genus", .4), ("within", .4), ("bac4", .2)], True),
}
GRID = [.03, .15, .7, 3., 12.]
BASES = ["Multiplicative", "Genus residual", "Genus + within residual", "ASV RBF residual"]


def simple(fold, label):
    if label == "Train mean":
        return np.broadcast_to(fold.mean, (len(fold.te), len(fold.mean)))
    if label == "Raw V4":
        return fold.x[fold.te]
    if label == "Multiplicative":
        return fold.bias[fold.te]
    raise KeyError(label)


def select_weights(preds, target):
    def loss(weight):
        p = np.maximum(np.einsum("m,mij->ij", weight, preds), 1e-14)
        score = 1 - np.sqrt(p * target).sum(axis=1).mean()
        gradient = -.5 * np.einsum("ij,mij->m", np.sqrt(target / p), preds) / len(target)
        return score, gradient
    start = np.full(len(preds), 1 / len(preds))
    opt = minimize(loss, start, jac=True, method="SLSQP", bounds=[(0, 1)] * len(start),
                   constraints={"type": "eq", "fun": lambda w: w.sum() - 1},
                   options={"ftol": 1e-10, "maxiter": 100})
    if not opt.success:
        raise RuntimeError(opt.message)
    w = np.maximum(opt.x, 0)
    return w / w.sum()


def grouped_fit(data, tr, te, wanted=None):
    labels = list(CONFIG) if wanted is None else [k for k in CONFIG if k in set(wanted) | set(BASES)]
    inner = GroupKFold(n_splits=4).split(tr, groups=data.meta.Country.to_numpy()[tr])
    cube = {k: np.zeros((len(GRID), len(tr), data.y.shape[1])) for k in labels}
    cal_oof = np.zeros_like(data.y[tr])
    for loc_t, loc_v in inner:
        fold = Fold(data, tr[loc_t], tr[loc_v], extras=any("bac" in k or "bacteria" in k for k in labels))
        cal_oof[loc_v] = simple(fold, "Multiplicative")
        for key in labels:
            kernels, anchor = CONFIG[key]
            for j, alpha in enumerate(GRID):
                cube[key][j, loc_v] = fold.ridge(kernels, alpha, anchor)
    outer = Fold(data, tr, te, extras=any("bac" in k or "bacteria" in k for k in labels))
    outputs = {key: simple(outer, key) for key in ["Train mean", "Raw V4", "Multiplicative"]}
    settings, best_oof = {}, {"Multiplicative": cal_oof}
    for key in labels:
        scores = [h2(data.y[tr], p).mean() for p in cube[key]]
        best = int(np.argmin(scores))
        kernels, anchor = CONFIG[key]
        outputs[key] = outer.ridge(kernels, GRID[best], anchor)
        best_oof[key] = cube[key][best]
        settings[key] = GRID[best]
    weights = select_weights(np.stack([best_oof[k] for k in BASES]), data.y[tr])
    outputs["Country-grouped stacking"] = np.einsum("m,mij->ij", weights, np.stack([outputs[k] for k in BASES]))
    settings["stack_weights"] = weights.tolist()
    outputs["ASV nearest neighbors"] = outer.neighbor(5)
    outputs["ASV kernel smoother"] = outer.neighbor(.22, gaussian=True)
    return outputs, settings
