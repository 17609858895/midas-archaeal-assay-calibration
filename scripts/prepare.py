"""Build paired, domain-specific count matrices from the released MiDAS 5 tables."""
import os
from pathlib import Path
import json

import numpy as np
import pandas as pd


PROJECT = Path(__file__).resolve().parents[1]
SOURCE = Path(os.environ.get("MIDAS5_DATA", PROJECT.parent / "Figshare原始数据包" / "MiDAS5_data"))
OUT = PROJECT / "results"
UNKNOWN = "Unclassified_archaeal_genus"


def read_assay(prefix, table, mapping_name, ids):
    mapping = pd.read_csv(SOURCE / mapping_name, sep="\t", header=None,
                          names=["run", "SampleID"], index_col="run")
    counts = pd.read_csv(SOURCE / table, sep="\t", index_col=0)
    tax = pd.read_csv(SOURCE / f"{prefix}_ASV_vs_MiDAS_5.2.sintax", sep="\t",
                      header=None, names=["asv", "scores", "strand", "accepted"],
                      index_col="asv", keep_default_na=False)
    assert counts.index.is_unique and mapping.index.is_unique and mapping.SampleID.is_unique
    assert tax.index.is_unique and set(counts.index) <= set(tax.index)
    assert set(counts.columns) == set(mapping.index) and set(mapping.SampleID) == set(ids)
    counts = counts.rename(columns=mapping.SampleID).loc[:, ids]
    assert (counts.to_numpy() >= 0).all()
    accepted = tax.loc[counts.index, "accepted"]
    domain = accepted.str.extract(r"(?:^|,)d:([^,]+)", expand=False)
    genus = accepted.str.extract(r"(?:^|,)g:([^,]+)", expand=False)
    arch = counts.loc[domain.eq("Archaea")]
    arch_genus = genus.loc[arch.index].fillna(UNKNOWN)
    bac = counts.loc[domain.eq("Bacteria")]
    bac_genus = genus.loc[bac.index].fillna("Unclassified_bacterial_genus")
    return arch.T, arch_genus, bac.groupby(bac_genus).sum().T, counts.sum()


def main():
    OUT.mkdir(exist_ok=True)
    meta = pd.read_csv(SOURCE / "DataS1_AD_metadata_231220.txt", sep="\t",
                       encoding="latin1").set_index("SampleID")
    meta["reactor"] = meta.index.str.rsplit("-", n=1).str[0]
    meta["aliquot"] = meta.index.str.rsplit("-", n=1).str[-1]
    assert meta.index.is_unique and meta.groupby("reactor").size().eq(2).all()
    assert meta.groupby("reactor").Country.nunique().eq(1).all()
    assays = {"v4": ("V4", "V4_ASVtab.txt", "V4c_metadata.txt"),
              "v35": ("V35", "V35_reverse_250bp_ASVtab.txt", "V35_metadata.txt"),
              "v13": ("V13", "V13_ASVtab.txt", "V13_metadata.txt")}
    data = {k: read_assay(*params, meta.index) for k, params in assays.items()}
    a, a_label, b4, _ = data["v4"]
    b, b_label, _, _ = data["v35"]
    genera = sorted(set(a_label) | set(b_label))
    # The public MiDAS dictionary fixes the column names; no response prevalence filter is used.
    y = b.T.groupby(b_label).sum().T.reindex(columns=genera, fill_value=0)
    x = a.T.groupby(a_label).sum().T.reindex(columns=genera, fill_value=0)
    for key, (arch, _, bac, total) in data.items():
        meta[f"{key}_all"] = total
        meta[f"{key}_arch"] = arch.sum(axis=1)
        meta[f"{key}_bac"] = bac.sum(axis=1)
    meta["eligible"] = (meta.v4_arch >= 1) & (meta.v35_arch >= 100)
    meta.to_csv(OUT / "sample_audit.csv", encoding="utf-8-sig")
    np.savez_compressed(OUT / "paired_counts.npz", sample=meta.index.to_numpy(str),
                        asv=a.to_numpy(np.int32), parent=np.array([genera.index(g) for g in a_label]),
                        asv_names=a.columns.to_numpy(str), genus=x.to_numpy(np.int32),
                        target=y.to_numpy(np.int32), names=np.array(genera),
                        bac4=b4.to_numpy(np.int32), bac13=data["v13"][2].to_numpy(np.int32))
    assert np.array_equal(y.sum(axis=1), meta.v35_arch)
    assert np.array_equal(x.sum(axis=1), meta.v4_arch)
    summary = {"raw_samples": len(meta), "raw_reactors": meta.reactor.nunique(),
               "raw_countries": meta.Country.nunique(), "eligible_samples": int(meta.eligible.sum()),
               "eligible_reactors": int(meta.loc[meta.eligible, "reactor"].nunique()),
               "v4_archaeal_asvs": a.shape[1], "v35_archaeal_asvs": b.shape[1],
               "v4_categories": a_label.nunique(), "v35_categories": b_label.nunique(),
               "shared_categories": len(set(a_label) & set(b_label)), "union_categories": len(genera),
               "raw_asvs": {key: int(sum(1 for _ in open(SOURCE / spec[1], encoding="utf-8")) - 1)
                            for key, spec in assays.items()},
               "depth_quantiles": {key: meta[key].quantile([0, .25, .5, .75, 1]).to_dict()
                                   for key in ["v4_arch", "v35_arch", "v13_bac"]}}
    (OUT / "data_audit.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
