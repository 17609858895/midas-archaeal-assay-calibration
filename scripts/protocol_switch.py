"""Protocol-switch analysis on paired digester observations; no time ordering is assumed."""
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut
from threadpoolctl import threadpool_limits

from model import Cohort, Fold, GRID, close, h2
from prepare import OUT, UNKNOWN


TWO = "Genus + within residual"
FLAT = "Genus + flat ASV residual"
FACTOR = "Multiplicative"
SAME = "V35 same-assay repeat"
RAW = "Raw V4"
KERNELS = {TWO: [("genus", .5), ("within", .5)],
           FLAT: [("genus", .5), ("asv", .5)]}
MATCH_FIELDS = ["Country", "Primary_substrate", "Temperature_range"]


def load_pairs():
    arc = np.load(OUT / "paired_counts.npz", allow_pickle=False)
    m = pd.read_csv(OUT / "sample_audit.csv", index_col=0, encoding="utf-8-sig")
    assert np.array_equal(arc["sample"], m.index)
    eligible = m.loc[m.eligible]
    ids = eligible.groupby("reactor").size().loc[lambda x: x.eq(2)].index.sort_values()
    a, b = [m.index.get_indexer(ids + "-" + label) for label in ["A", "B"]]
    assert (a >= 0).all() and (b >= 0).all()
    meta = m.iloc[a].copy()
    meta.index = ids
    for field in MATCH_FIELDS + ["Replicate_type"]:
        assert np.array_equal(m[field].iloc[a].fillna("[unknown]").to_numpy(),
                              m[field].iloc[b].fillna("[unknown]").to_numpy())
    date_a, date_b = m.Sampling_date.iloc[a], m.Sampling_date.iloc[b]
    same_date = date_a.notna().to_numpy() & (date_a.to_numpy() == date_b.to_numpy())
    meta["confirmed_same_date"] = same_date
    meta["min_v4_arch_reads"] = np.minimum(m.v4_arch.iloc[a].to_numpy(), m.v4_arch.iloc[b].to_numpy())
    return arc, meta, a, b


def predict_direction(arc, meta, inp, ref):
    """All model choices are fixed or selected by the previous country's inner Hellinger rule."""
    data = Cohort(meta, close(arc["asv"][inp]), close(arc["genus"][inp]),
                  np.empty((len(inp), 0)), np.empty((len(inp), 0)),
                  close(arc["target"][ref]), arc["parent"], arc["names"])
    country = meta.Country.to_numpy()
    out = {name: np.zeros_like(data.y) for name in [FACTOR, TWO, FLAT]}
    for tr, te in LeaveOneGroupOut().split(data.y, groups=country):
        assert not set(country[tr]) & set(country[te])
        scores = {name: np.zeros(len(GRID)) for name in KERNELS}
        for it, iv in GroupKFold(4).split(tr, groups=country[tr]):
            fit = Fold(data, tr[it], tr[iv], extras=False)
            for name, kernels in KERNELS.items():
                scores[name] += [h2(data.y[tr[iv]], fit.ridge(kernels, alpha, True)).sum() for alpha in GRID]
        outer = Fold(data, tr, te, extras=False)
        out[FACTOR][te] = outer.bias[te]
        for name, kernels in KERNELS.items():
            out[name][te] = outer.ridge(kernels, GRID[int(np.argmin(scores[name]))], True)
    return {RAW: data.genus, **out, SAME: close(arc["target"][inp])}


def check_forward(meta, ref, pred):
    for filename, methods in [("oof_country_A_to_B.npz", [RAW, FACTOR, TWO]),
                              ("oof_controls_A_to_B.npz", [FLAT])]:
        orig = np.load(OUT / filename, allow_pickle=False)
        assert np.array_equal(orig["ids"], meta.index) and np.allclose(orig["target"], ref)
        for k in methods:
            idx = list(orig["models"]).index(k)
            assert np.allclose(orig["prediction"][idx], pred[k], rtol=1e-8, atol=1e-9), k


def leader(p, mask):
    restricted = p[:, mask]
    top_two = np.partition(restricted, -2, axis=1)[:, -2:]
    gap = top_two.max(axis=1) - top_two.min(axis=1)
    return restricted.argmax(axis=1), gap


def bootstrap(values, groups):
    values = np.asarray(values, dtype=float)
    labels, ix = np.unique(groups, return_inverse=True)
    sizes = np.bincount(ix)
    w = np.random.default_rng(74017).multinomial(len(labels), np.full(len(labels), 1/len(labels)), size=10000)
    draws = (w @ np.bincount(ix, weights=values)) / (w @ sizes)
    return {"n": len(values), "countries": len(labels), "estimate": values.mean(),
            "lo95": np.quantile(draws, .025), "hi95": np.quantile(draws, .975),
            "numerator_or_sum": values.sum()}


def dominance(arc, meta, a, b, predictions):
    summaries, records = [], []
    input_p = [close(arc["genus"][a]), close(arc["genus"][b])]
    ref_p = [close(arc["target"][a]), close(arc["target"][b])]
    for definition, mask in [("genus_assigned", arc["names"] != UNKNOWN),
                             ("all_archaeal_categories", np.ones(len(arc["names"]), dtype=bool))]:
        names = arc["names"][mask]
        (xa, xb, ya, yb), gaps = zip(*(leader(p, mask) for p in input_p + ref_p))
        min_gap = np.min(gaps, axis=0)
        unique = min_gap > 1e-12
        stable = unique & (xa == xb) & (ya == yb)
        country = meta.Country.to_numpy()
        strata = {"all_four_unique": unique, "both_protocols_repeat_stable": stable,
                  "stable_known_same_date": stable & meta.confirmed_same_date.to_numpy(),
                  "stable_all_margins_ge_5pp": stable & (min_gap >= .05),
                  "stable_both_V4_ge_100": stable & (meta.min_v4_arch_reads.to_numpy() >= 100),
                  "stable_wastewater_sludge": stable & meta.Primary_substrate.eq("Wastewater sludge").to_numpy(),
                  "stable_biological": stable & meta.Replicate_type.eq("Biological").to_numpy(),
                  "stable_technical": stable & meta.Replicate_type.eq("Technical").to_numpy()}
        records.append(pd.DataFrame({"reactor": meta.index, "country": country, "definition": definition,
                                     "four_unique": unique, "both_repeat_stable": stable, "min_gap": min_gap,
                                     "v4_A": names[xa], "v4_B": names[xb], "v35_A": names[ya], "v35_B": names[yb]}))
        for direction, ref in [("A_to_B", yb), ("B_to_A", ya)]:
            for model, p in predictions[direction].items():
                lead, gap = leader(p, mask)
                for stratum, keep in strata.items():
                    # All four observed calls are unique in the pre-defined subsets. A tied prediction
                    # would not identify a unique leading genus and is counted as a disagreement.
                    error = ((lead != ref) | (gap <= 1e-12))[keep]
                    summaries.append({"definition": definition, "direction": direction, "stratum": stratum,
                                      "model": model, "metric": "leading_genus_disagreement",
                                      **bootstrap(error, country[keep])})
    pd.concat(records).to_csv(OUT / "switch_measured_leaders.csv", index=False)
    pd.DataFrame(summaries).to_csv(OUT / "switch_dominance.csv", index=False)


def matching(meta, ref, predictions, direction):
    # Only biological context and group membership define candidate sets; no predicted or reference
    # abundance is used to choose competitors. Each digester gets one vote within an analysis.
    info = meta.reset_index(drop=True)
    subset = info.dropna(subset=MATCH_FIELDS)
    groups = subset.groupby(MATCH_FIELDS, sort=True).groups
    rec = []
    for key, rows in groups.items():
        ix = rows.to_numpy()
        if len(ix) < 2:
            continue
        for model, p in predictions.items():
            d = cdist(p[ix], ref[ix], metric="cityblock") / 2.
            own = np.diag(d)
            less = (d < own[:, None] - 1e-12).sum(axis=1)
            equal = (np.abs(d - own[:, None]) <= 1e-12).sum(axis=1)
            first = (less == 0) / equal
            for j, idx in enumerate(ix):
                rec.append({"direction": direction, "reactor": info.reactor.iloc[idx], "country": key[0],
                            "substrate": key[1], "temperature": key[2], "pool_size": len(ix), "model": model,
                            "correct_top1": first[j], "own_BC": own[j], "chance": 1/len(ix)})
    return pd.DataFrame(rec)


def summarize_matching(frame):
    rows = []
    # Replicate labels have no time ordering. Average the two indicators within
    # each reactor before resampling countries, keeping one observation per reactor.
    group_keys = ["reactor", "country", "substrate", "temperature", "pool_size", "model"]
    repeats = frame.groupby(group_keys, sort=False)
    assert repeats.size().eq(2).all() and repeats.direction.nunique().eq(2).all()
    symmetric = repeats[["correct_top1", "chance"]].mean().reset_index()
    symmetric["direction"] = "symmetric_mean"
    all_directions = pd.concat([frame, symmetric], ignore_index=True)
    for direction, d in all_directions.groupby("direction"):
        for cutoff in [2, 3, 5]:
            s = d.loc[d.pool_size >= cutoff]
            for stratum, table in [("all_supported", s), ("wastewater_sludge", s[s.substrate == "Wastewater sludge"])]:
                w = table.pivot(index=["country", "reactor"], columns="model", values="correct_top1")
                labels = w.index.get_level_values("country").to_numpy()
                groups = table[["country", "substrate", "temperature"]].drop_duplicates().shape[0]
                index = {"direction": direction, "minimum_candidates": cutoff, "stratum": stratum,
                         "context_groups": groups}
                for model in w:
                    rows.append({**index, "model": model, "comparison": "top1", **bootstrap(w[model], labels)})
                for comp in [RAW, FACTOR, FLAT]:
                    rows.append({**index, "model": TWO, "comparison": "gain_vs_" + comp,
                                 **bootstrap(w[TWO] - w[comp], labels)})
                random = table[table.model == RAW].set_index(["country", "reactor"]).chance.reindex(w.index)
                rows.append({**index, "model": "Uniform candidate", "comparison": "top1",
                             **bootstrap(random, labels)})
    pd.DataFrame(rows).to_csv(OUT / "switch_identity_summary.csv", index=False)


def run():
    arc, meta, a, b = load_pairs()
    all_pred, matching_rows = {}, []
    for direction, inp, ref in [("A_to_B", a, b), ("B_to_A", b, a)]:
        p = predict_direction(arc, meta, inp, ref)
        y = close(arc["target"][ref])
        if direction == "A_to_B":
            check_forward(meta, y, p)
        all_pred[direction] = p
        matching_rows.append(matching(meta, y, p, direction))
        print(direction, len(meta), "digesters; country splits verified", flush=True)
    dominance(arc, meta, a, b, all_pred)
    paired = pd.concat(matching_rows, ignore_index=True)
    paired.to_csv(OUT / "switch_identity_by_reactor.csv", index=False)
    summarize_matching(paired)


if __name__ == "__main__":
    with threadpool_limits(1):
        run()

