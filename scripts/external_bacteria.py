"""Frozen second-task transfer from digester bacteria to the MiDAS 4 activated sludge survey."""
import hashlib
import json

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.sparse import csr_matrix
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from model import GRID, bray, centered_gram, from_root, h2, multiplicative
from prepare import OUT, SOURCE


def variant_hashes(path):
    hashes, seq, name = {}, [], None
    with path.open() as stream:
        for line in stream:
            if line.startswith(">"):
                if name is not None:
                    hashes[name] = hashlib.sha256("".join(seq).upper().encode()).hexdigest()
                name, seq = line[1:].strip().split()[0], []
            else:
                seq.append(line.strip())
        hashes[name] = hashlib.sha256("".join(seq).upper().encode()).hexdigest()
    return hashes


def bacterial_table(prefix, mapping, feature_keys=None):
    taxa = pd.read_csv(SOURCE / f"{prefix}_ASV_vs_MiDAS_5.2.sintax", sep="\t", header=None,
                       index_col=0, keep_default_na=False)[3]
    taxa = taxa[taxa.str.contains(r"(?:^|,)d:Bacteria(?:,|$)",regex=True)]
    labels = taxa.str.extract(r"(?:^|,)g:([^,]+)", expand=False).fillna("Unclassified_bacterial_genus")
    categories = sorted(labels.unique())
    gcodes = {g:i for i,g in enumerate(categories)}
    v4 = prefix.endswith("V4")
    seq = variant_hashes(SOURCE / f"{prefix}_ASV.fa") if v4 else {}
    keys = {a:(seq[a],g) for a,g in labels.items()} if v4 else {}
    if feature_keys is None:
        feature_keys = sorted(set(keys.values()))
    lookup = {k:i for i,k in enumerate(feature_keys)}
    counts = SOURCE / f"{prefix}_ASVtab.txt"
    col = pd.read_csv(counts, sep="\t", nrows=0).columns[1:]
    sample_names = [mapping[c] if mapping is not None else c.split("-",1)[1] for c in col]
    assert len(sample_names)==len(set(sample_names))
    genus = np.zeros((len(categories),len(col)), dtype=np.int32)
    variants = np.zeros((len(feature_keys),len(col)),dtype=np.int32)
    for chunk in pd.read_csv(counts, sep="\t", index_col=0, chunksize=384):
        keep = chunk.loc[chunk.index.intersection(labels.index, sort=False)]
        if keep.empty:
            continue
        val = keep.to_numpy(dtype=np.int32)
        rows = [gcodes[labels[a]] for a in keep.index]
        np.add.at(genus, rows, val)
        if v4:
            ii, jj = [], []
            for i,a in enumerate(keep.index):
                if keys[a] in lookup:
                    ii.append(i)
                    jj.append(lookup[keys[a]])
            if ii:
                np.add.at(variants,jj,val[ii])
    return pd.DataFrame(genus.T,index=sample_names,columns=categories), variants.T, feature_keys


def paired(input_profile, output_profile, asvs):
    common = input_profile.index.intersection(output_profile.index)
    ia, ib = input_profile.loc[common], output_profile.loc[common]
    keep = (ia.sum(axis=1)>=100) & (ib.sum(axis=1)>=100)
    ids = common[keep]
    reactor = ids.str.rsplit("-",n=1).str[0]
    assert ids.str.rsplit("-",n=1).str[-1].isin(["A","B"]).all()
    x, y = ia.loc[ids], ib.loc[ids]
    observed = x.sum(axis=1)
    g = x.div(observed, axis=0).groupby(reactor).mean().sort_index()
    t = y.div(y.sum(axis=1),axis=0).groupby(reactor).mean().reindex(g.index)
    a = pd.DataFrame(asvs[input_profile.index.get_indexer(ids)] / observed.to_numpy()[:,None],
                     index=reactor).groupby(level=0).mean().reindex(g.index).to_numpy()
    return g,t,a,{"paired_IDs":len(common),"adequate_pairs":len(ids),"site_IDs":len(g)}


def sparse_kernels(x, a, parent, tr):
    # Algebraic expansion of within = sqrt(ASV) - sqrt(parent) * training slope.
    # Test-only variants have zero cross-product with all training variants.
    s, g = csr_matrix(np.sqrt(a)), csr_matrix(np.sqrt(x))
    cross = s[tr].multiply(g[tr][:,parent]).sum(axis=0).A1
    denom = np.maximum(x[tr].sum(axis=0)[parent],1e-12)
    mu = cross / denom
    mapping = csr_matrix((mu,(np.arange(len(parent)),parent)), shape=(len(parent),x.shape[1]))
    sq_sum = np.bincount(parent,weights=mu**2,minlength=x.shape[1])
    cross_term = (s @ mapping @ g.T).toarray()
    ka = (s @ s.T).toarray()
    kw = ka - cross_term - cross_term.T + (g.multiply(sq_sum) @ g.T).toarray()
    kg = (g@g.T).toarray()
    return centered_gram(kg,tr), centered_gram(kw,tr), centered_gram(ka,tr)


def fit(x,a,y,parent,tr,te):
    kg, kw, ka = sparse_kernels(x,a,parent,tr)
    cal, _ = multiplicative(x,y,tr)
    base = np.sqrt(cal)
    target = np.sqrt(y[tr])-base[tr]
    intercept = target.mean(axis=0)
    fallback = y[tr].mean(axis=0)
    out = {"Raw V4": x[te], "Multiplicative": cal[te]}
    for key,k in [("Genus residual",kg),("Genus + within residual",.5*(kg+kw)),
                  ("Genus + flat ASV residual",.5*(kg+ka))]:
        at = k[np.ix_(tr,tr)]
        ev = k[np.ix_(te,tr)]
        out[key] = []
        for alpha in GRID:
            reg = at.copy()
            reg.flat[::len(tr)+1]+=alpha
            fitted=cho_solve(cho_factor(reg,check_finite=False),target-intercept,check_finite=False)
            out[key].append(from_root(base[te]+intercept+ev@fitted,fallback))
    return out


def run():
    def mapfile(name):
        return pd.read_csv(SOURCE/name,sep="\t",header=None,index_col=0)[1].to_dict()
    x,a,keys = bacterial_table("V4",mapfile("V4c_metadata.txt"))
    y,_,_ = bacterial_table("V13",mapfile("V13_metadata.txt"))
    print("Digester bacterial tables ready",flush=True)
    xe,ae,_ = bacterial_table("MiDAS4_V4",None,keys)
    ye,_,_ = bacterial_table("MiDAS4_V13",None)
    xt,yt,at,src = paired(x,y,a)
    xe,ye,ae,dst = paired(xe,ye,ae)
    names = sorted(set(xt) | set(yt) | set(xe) | set(ye))
    # External taxonomy labels only define reporting axes; source training sees no external observations.
    x = pd.concat([xt,xe]).reindex(columns=names).fillna(0.).to_numpy()
    y = pd.concat([yt,ye]).reindex(columns=names).fillna(0.).to_numpy()
    a = np.vstack([at,ae])
    assert np.allclose(at.sum(axis=1),1.) and np.all(ae.sum(axis=1)<=1+1e-8)
    lookup={g:i for i,g in enumerate(names)}
    parent = np.array([lookup[g] for _,g in keys])
    countries=xt.index.str.split("-").str[0].to_numpy()
    tune={name:np.zeros(len(GRID)) for name in ["Genus residual","Genus + within residual","Genus + flat ASV residual"]}
    for tr,te in GroupKFold(4).split(xt,groups=countries):
        test = fit(x[:len(xt)],at,y[:len(xt)],parent,tr,te)
        for k in tune:
            tune[k] += np.array([h2(y[te],p).sum() for p in test[k]])
    tr,te=np.arange(len(xt)),np.arange(len(xt),len(x))
    external=fit(x,a,y,parent,tr,te)
    settings={k:GRID[np.argmin(v)] for k,v in tune.items()}
    predictions={k:(v[np.argmin(tune[k])] if k in tune else v) for k,v in external.items()}
    country=xe.index.str.split("-").str[0].str.replace(r"\d+$","",regex=True)
    res=[]
    per_site=pd.DataFrame({"site_ID":xe.index,"country_prefix":country,"V4_mass_seen_ASVs":ae[:,at.sum(axis=0)>0].sum(axis=1)})
    for k,p in predictions.items():
        assert np.isfinite(p).all() and np.allclose(p.sum(axis=1),1.)
        bc=bray(y[te],p); h=h2(y[te],p); acc=p.argmax(axis=1)==y[te].argmax(axis=1)
        per_site[k+"_BC"]=bc; per_site[k+"_H2"]=h
        res.append([k,len(te),h.mean(),bc.mean(),np.median(bc),acc.mean()])
    summary=pd.DataFrame(res,columns=["model","n_external_sites","mean_H2","mean_BC","median_BC","dominant_agreement"])
    summary.to_csv(OUT/"external_bacteria_scores.csv",index=False)
    per_site.to_csv(OUT/"external_bacteria_sites.csv",index=False)
    info={"training":src,"external":dst,"regularization":settings,"eligible_shared_variants":int(((ae.sum(axis=0)>0)&(at.sum(axis=0)>0)).sum()),
          "mean_external_V4_mass_training_variants":float(per_site.V4_mass_seen_ASVs.mean()),
          "n_external_prefixes_after_digits_removed":int(country.nunique()),"union_category_count":len(names)}
    (OUT/"external_bacteria_design.json").write_text(json.dumps(info,indent=2),encoding="utf-8")
    print(info,flush=True); print(summary.to_string(index=False),flush=True)


if __name__=="__main__":
    with threadpool_limits(2):
        run()
