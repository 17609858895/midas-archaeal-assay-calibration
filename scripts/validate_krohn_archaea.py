"""Freeze source-only models, match external variants and score paired archaeal profiles."""
import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from model import Fold, GRID, close, from_root, load_cohort, h2
from prepare import OUT, SOURCE, UNKNOWN
from process_krohn_reads import PROCESSED
from protocol_switch import FACTOR, RAW, TWO, KERNELS

SOURCE_MODELS = ("Non-Australian source", "Full source")
TAXONOMIES = ("Published exact labels", "Independent SINTAX")
RESOLUTIONS = ("Extended labels","Original 54 labels")
PHYSICAL = ["ARCSR_02_Meso","ARCSR_03_Meso","ARCSR_03_Thermo"]


def freeze():
    d = load_cohort()
    countries = d.meta.Country.to_numpy()
    a = np.load(OUT/"paired_counts.npz")
    old = np.load(OUT/"oof_country_mean.npz")
    assert np.array_equal(d.meta.index,old["ids"])
    settings = json.loads((OUT/"fit_settings_country_mean.json").read_text())
    saved = next(z[TWO] for z in settings if z["held_out"] == ["Australia"])
    info = []
    for i,name in enumerate(SOURCE_MODELS):
        train = np.flatnonzero(countries != "Australia") if i == 0 else np.arange(len(countries))
        scores = np.zeros(len(GRID))
        for it,iv in GroupKFold(4).split(train,groups=countries[train]):
            fold = Fold(d,train[it],train[iv],extras=False)
            scores += [h2(d.y[train[iv]],fold.ridge(KERNELS[TWO],alpha,True)).sum() for alpha in GRID]
        alpha = GRID[np.argmin(scores)]
        assert i == 1 or alpha == saved
        check = np.flatnonzero(countries == "Australia") if i==0 else np.arange(len(countries))
        full = Fold(d,train,check,extras=False)
        genus,asv = np.sqrt(d.genus[train]),np.sqrt(d.asv[train])
        parent = genus[:,d.parent]
        slopes = (asv*parent).sum(0) / np.maximum((parent**2).sum(0),1e-12)
        within = asv-parent*slopes
        gcent,wcent = genus-genus.mean(0),within-within.mean(0)
        kg,kw = full.k["genus"][np.ix_(train,train)],full.k["within"][np.ix_(train,train)]
        precision = .5*(kg+kw)
        precision.flat[::len(train)+1] += alpha
        response = np.sqrt(d.y[train])-np.sqrt(full.bias[train])
        dual = cho_solve(cho_factor(precision,check_finite=False),response-response.mean(0))
        state = dict(beta=full.beta,parent=d.parent,slopes=slopes,gmean=genus.mean(0),wmean=within.mean(0),
                     gcoef=.5*gcent.T@dual/max((gcent**2).sum()/len(train),1e-12),
                     wcoef=.5*wcent.T@dual/max((wcent**2).sum()/len(train),1e-12),
                     intercept=response.mean(0),fallback=d.y[train].mean(0),
                     source_ids=d.meta.index[train].to_numpy(str),names=d.names,asv_names=a["asv_names"],
                     observed_asv=(d.asv[train].sum(0)>0),alpha=np.asarray(alpha))
        frozen = predict(state,d.genus[check],d.asv[check])
        assert np.allclose(frozen[TWO],full.ridge(KERNELS[TWO],alpha,True),atol=1e-12,rtol=0)
        assert np.allclose(frozen[FACTOR],full.bias[check],atol=1e-12,rtol=0)
        if i==0:
            for model in [FACTOR,TWO]:
                assert np.allclose(frozen[model],old["prediction"][list(old["models"]).index(model),check],
                                   atol=1e-10,rtol=0)
        np.savez_compressed(OUT/f"krohn_frozen_source_{i}.npz",**state)
        info.append(dict(model_source=name,reactors=len(train),countries=len(set(countries[train])),
                         ridge=alpha,candidate_grid=GRID,inner_sum_H2=scores.tolist(),
                         source_has_no_external_labels=True,check_units=len(check)))
    (OUT/"krohn_frozen_settings.json").write_text(json.dumps(info,indent=2),encoding="utf-8")
    print(info,flush=True)


def predict(state, x, a):
    g = np.sqrt(x)
    w = np.sqrt(a)-g[:,state["parent"]]*state["slopes"]
    fixed = close(x*np.exp(state["beta"]))
    q = np.sqrt(fixed)+state["intercept"]+(g-state["gmean"])@state["gcoef"]+(w-state["wmean"])@state["wcoef"]
    return {FACTOR:fixed,TWO:from_root(q,state["fallback"])}


def fasta(path):
    seqs,parts,name = {},[],None
    for line in Path(path).read_text(encoding="ascii").splitlines():
        if line.startswith(">"):
            if name is not None:
                seqs[name]="".join(parts)
            name,parts=line[1:].split()[0],[]
        else:
            parts.append(line.strip().upper())
    seqs[name]="".join(parts)
    return seqs


def classification(path):
    data = pd.read_csv(path,sep="\t",header=None,names=["id","score","strand","accepted"],
                       keep_default_na=False).set_index("id").accepted
    return data.map(lambda s: tuple(next(iter(re.findall(r"(?:^|,)"+rank+r":([^,]+)",s)),"")
                                    for rank in ["d","g"]))


def annotate():
    pieces = {}
    crosswalk=[]
    for assay,prefix,reference_name in [("V4_U","V4","V4_ASV.fa"),("V3V5_A","V35","V35_reverse_250bp_ASV.fa")]:
        ref = fasta(SOURCE/reference_name)
        by_sequence = {s:k for k,s in ref.items()}
        assert len(by_sequence)==len(ref)
        published = classification(SOURCE/f"{prefix}_ASV_vs_MiDAS_5.2.sintax")
        external = fasta(PROCESSED/(assay+"_variants.fa"))
        clas = classification(PROCESSED/(assay+"_taxonomy.tsv"))
        counts = pd.read_csv(PROCESSED/(assay+"_otu.tsv"),sep="\t",index_col=0)
        assert set(counts.index) == set(external) == set(clas.index)
        if prefix=="V35": assert {len(s) for s in external.values()}=={250}
        items = []
        for asv,seq in external.items():
            match = by_sequence.get(seq,"")
            de_novo = clas[asv]
            tax = published[match] if match else de_novo
            item = dict(assay=assay,asv=asv,length=len(seq),sequence_sha256=hashlib.sha256(seq.encode()).hexdigest(),
                        matched_source_id=match,independent_domain=de_novo[0],independent_genus=de_novo[1],
                        primary_domain=tax[0],primary_genus=tax[1],assigned_reads=int(counts.loc[asv].sum()))
            items.append(item)
        crosswalk.extend(items)
        pieces[assay]=(counts,pd.DataFrame(items).set_index("asv").loc[counts.index])
    pd.DataFrame(crosswalk).to_csv(OUT/"krohn_taxonomy_crosswalk.csv",index=False)
    return pieces


def assay_matrix(piece, rule, model):
    counts, info = piece
    name = "primary" if rule == TAXONOMIES[0] else "independent"
    domain = info[name+"_domain"]
    genus = info[name+"_genus"].replace("",UNKNOWN)
    arch = domain.eq("Archaea")
    arche = counts.loc[arch]
    genera = arche.groupby(genus[arch]).sum().T
    variants = np.zeros((len(genera),len(model["asv_names"])),dtype=np.int64)
    if info.assay.iloc[0]=="V4_U":
        indexes = {s:i for i,s in enumerate(model["asv_names"])}
        for u,row in info.loc[arch].iterrows():
            j = indexes.get(row.matched_source_id)
            if j is not None and genus.loc[u]==model["names"][model["parent"][j]]:
                variants[:,j] += counts.loc[u].to_numpy()
    qc = pd.DataFrame(dict(archaeal_reads=arche.sum(0),bacterial_reads=counts.loc[domain.eq("Bacteria")].sum(0),
                       no_domain_reads=counts.loc[domain.eq("")].sum(0),
                       other_domain_reads=counts.loc[~domain.isin(["Archaea","Bacteria",""])].sum(0),
                       archaeal_unassigned_genus=counts.loc[arch & genus.eq(UNKNOWN)].sum(0),
                       archaeal_exact_source_sequence=counts.loc[arch & info.matched_source_id.ne("")].sum(0),
                       source_seen_variant_reads=variants[:,model["observed_asv"]].sum(1)))
    assert np.array_equal(genera.to_numpy().sum(1),qc.archaeal_reads)
    assert np.array_equal(qc.iloc[:,:4].sum(1),counts.sum(0))
    return genera,pd.DataFrame(variants,index=genera.index),qc


def primary_axes(matrix, names):
    result=matrix.reindex(columns=names,fill_value=0.).copy()
    outside=matrix.columns.difference(names)
    if len(outside):
        result[UNKNOWN]=result[UNKNOWN]+matrix.loc[:,outside].sum(1)
    assert np.allclose(result.sum(1),matrix.sum(1))
    return result


def prepare_views(pieces, taxonomy, state, flow, minimum_target_reads=100):
    def ordered(assay):
        return flow.loc[flow.assay.eq(assay)].sort_values(["digester","replicate"])
    v4,vari,iq=assay_matrix(pieces["V4_U"],taxonomy,state)
    v35,_,tq=assay_matrix(pieces["V3V5_A"],taxonomy,state)
    m4,m35=ordered("V4_U"),ordered("V3V5_A")
    assert m4[["digester","replicate"]].equals(m35[["digester","replicate"]].set_axis(m4.index))
    mi=pd.MultiIndex.from_frame(m4[["digester","replicate"]])
    g=v4.loc[m4.run].set_axis(mi); y=v35.loc[m35.run].set_axis(mi)
    a=vari.loc[m4.run].set_axis(mi)
    ok=(g.sum(1)>=1)&(y.sum(1)>=minimum_target_reads)
    if not ok.any():
        raise ValueError("No eligible paired libraries.")
    iq["paired_eligible"]=pd.Series(ok.to_numpy(),index=m4.run)
    tq["paired_eligible"]=pd.Series(ok.to_numpy(),index=m35.run)
    audit=pd.concat([iq,tq]).rename_axis("run").reset_index().merge(flow,on="run",validate="one_to_one")
    counts=g.loc[ok].sum(1)
    a=a.loc[ok].div(counts,axis=0)
    g=g.loc[ok].div(counts,axis=0)
    y=y.loc[ok].div(y.loc[ok].sum(1),axis=0)
    repeats=[("Technical pair",g,y,a)]
    mean=[("Digester mean",*[v.groupby(level="digester").mean() for v in (g,y,a)])]
    return repeats+mean,audit


def score():
    states=[dict(np.load(OUT/f"krohn_frozen_source_{i}.npz")) for i in range(2)]
    pieces=annotate()
    flow=pd.read_csv(PROCESSED/"read_flow.csv")
    profiles,records,audits,repeats=[],[],[],[]
    for name,state in zip(SOURCE_MODELS,states):
        for taxonomy in TAXONOMIES:
            views,audit=prepare_views(pieces,taxonomy,state,flow)
            audit["training_source"]=name; audit["taxonomy"]=taxonomy
            audits.append(audit)
            if name==SOURCE_MODELS[0] and taxonomy==TAXONOMIES[0]:
                # Separately show the effect of admitting the low-depth reference. The
                # original eligibility flag, primary summaries and frozen models stay fixed.
                permissive,_=prepare_views(pieces,taxonomy,state,flow,minimum_target_reads=1)
                views.extend(("All positive-depth: "+unit,g,y,a) for unit,g,y,a in permissive)
            for unit,g,y,a in views:
                if name==SOURCE_MODELS[0] and taxonomy==TAXONOMIES[0] and unit=="Technical pair":
                    for assay,matrix in [("V4_U",g),("V3V5_A",y)]:
                        for site,group in matrix.groupby(level="digester"):
                            values=group.to_numpy()
                            labels=group.index.get_level_values("replicate")
                            for left in range(len(values)):
                                for right in range(left+1,len(values)):
                                    delta=.5*np.abs(values[left]-values[right]).sum()
                                    repeats.append(dict(digester=site,assay=assay,replicate_a=labels[left],
                                                        replicate_b=labels[right],within_assay_BC=delta))
                xx=primary_axes(g,state["names"])
                preds=predict(state,xx.to_numpy(),a.to_numpy())
                for resolution in RESOLUTIONS:
                    if resolution==RESOLUTIONS[0]:
                        cols=list(state["names"])+sorted((set(g)|set(y))-set(state["names"]))
                        raw,truth=g.reindex(columns=cols,fill_value=0.),y.reindex(columns=cols,fill_value=0.)
                    else:
                        cols=list(state["names"]); raw,truth=xx,primary_axes(y,cols)
                    pred={RAW:raw.to_numpy(),**{m:pd.DataFrame(q,columns=state["names"]).reindex(
                          columns=cols,fill_value=0.).to_numpy() for m,q in preds.items()}}
                    target=truth.to_numpy()
                    named=np.asarray(cols)!=UNKNOWN
                    for model,q in pred.items():
                        assert np.isfinite(q).all() and np.all(q>=0) and np.allclose(q.sum(1),1.)
                        assert np.isfinite(target).all() and np.allclose(target.sum(1),1.)
                        for i,key in enumerate(g.index):
                            reactor,rep=key if isinstance(key,tuple) else (key,0)
                            common=dict(training_source=name,taxonomy=taxonomy,resolution=resolution,
                                level=unit,digester=reactor,replicate=rep,model=model)
                            tl,ql=np.asarray(cols)[target[i].argmax()],np.asarray(cols)[q[i].argmax()]
                            tname,qname=np.asarray(cols)[named][target[i,named].argmax()],np.asarray(cols)[named][q[i,named].argmax()]
                            records.append(dict(**common,BC=.5*np.abs(q[i]-target[i]).sum(),
                               H2=float(h2(target[i:i+1],q[i:i+1])[0]),target_leader=tl,predicted_leader=ql,
                               correct_leader=tl==ql,target_named_leader=tname,predicted_named_leader=qname,
                               correct_named_leader=tname==qname))
                            if resolution==RESOLUTIONS[0] and taxonomy==TAXONOMIES[0]:
                                for j,genus in enumerate(cols):
                                    profiles.append(dict(**common,genus=genus,predicted=q[i,j],measured=target[i,j]))
    scores=pd.DataFrame(records)
    scores.to_csv(OUT/"krohn_external_scores.csv",index=False)
    columns=["training_source","taxonomy","resolution","level","model"]
    summary=scores.groupby(columns,sort=False).agg(n=("BC","size"),digesters=("digester","nunique"),
               mean_BC=("BC","mean"),mean_H2=("H2","mean"),correct_leaders=("correct_leader","sum"),
               correct_named_leaders=("correct_named_leader","sum"),min_BC=("BC","min"),max_BC=("BC","max")).reset_index()
    summary.to_csv(OUT/"krohn_external_summary.csv",index=False)
    audit_table=pd.concat(audits)
    audit_table.to_csv(OUT/"krohn_read_qc.csv",index=False)
    # Keep unseen variants and their assigned genera in the record, including reads
    # from an otherwise ineligible pair. Coverage summaries can then use the true denominator.
    v4,annotation=pieces["V4_U"]
    assigned=annotation.primary_domain.eq("Archaea")
    observed=set(states[0]["asv_names"][states[0]["observed_asv"]])
    novel=annotation.index[assigned & ~annotation.matched_source_id.isin(observed)]
    primary=audit_table[(audit_table.taxonomy==TAXONOMIES[0]) &
                        (audit_table.training_source==SOURCE_MODELS[0]) &
                        (audit_table.assay=="V4_U")].set_index("run")
    missing=v4.loc[novel].T
    assert np.array_equal(missing.sum(1), (primary.archaeal_reads-primary.source_seen_variant_reads).loc[missing.index])
    contributions=[]
    for run,row in missing.iterrows():
        detail=primary.loc[run]
        for asv,count in row.items():
            contributions.append(dict(run=run,digester=detail.digester,replicate=detail.replicate,
                paired_eligible=detail.paired_eligible,external_asv=asv,genus=annotation.at[asv,"primary_genus"],
                reads=int(count),archaeal_reads=int(detail.archaeal_reads),share=count/detail.archaeal_reads))
    pd.DataFrame(contributions).to_csv(OUT/"krohn_unseen_v4_variants.csv",index=False)
    pd.DataFrame(profiles).to_csv(OUT/"krohn_external_profiles.csv.gz",index=False)
    pd.DataFrame(repeats).to_csv(OUT/"krohn_technical_repeat_distances.csv",index=False)
    main=summary.loc[(summary.training_source==SOURCE_MODELS[0])&(summary.taxonomy==TAXONOMIES[0])&
                     (summary.resolution==RESOLUTIONS[0])]
    print(main.to_string(index=False),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--freeze-only",action="store_true")
    p.add_argument("--score-only",action="store_true")
    flags=p.parse_args()
    assert not (flags.freeze_only and flags.score_only)
    with threadpool_limits(1):
        if not flags.score_only:freeze()
        if not flags.freeze_only:score()
