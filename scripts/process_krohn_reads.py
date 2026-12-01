"""Apply the MiDAS 5 read geometry, USEARCH pipeline and MiDAS 5.2 taxonomy to Krohn FASTQs."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import pandas as pd
import requests

from download_krohn_reads import DATA, FULL_MANIFEST, MANIFEST, RAW, md5
from cutadapt28_runtime import cutadapt_command

REF_URL = "https://www.midasfieldguide.org/files/downloads/taxonomies/SINTAX.fa%20MiDAS%205.2.fa"
REF_SHA = "3f5fc0709dd63362e43ee5917e3d1bb3c1b8968deb523edef4e589469c20b440"
BIN_NAME = "usearch11.0.667_win64.exe"
BIN_URL = "https://raw.githubusercontent.com/rcedgar/usearch_old_binaries/master/bin/" + BIN_NAME
BIN_MD5 = "d7ffd84f5d2aed3ad9ce2fb75a3e8ea6"
TOOL_DIR = Path(tempfile.gettempdir()) / "midas5_krohn_tools"
PROCESSED = DATA / "processed"


def ensure_reference(work):
    compressed = DATA / "MiDAS_5.2_SINTAX.fa.gz"
    if not compressed.is_file():
        tmp = compressed.with_suffix(".partial")
        with requests.get(REF_URL,stream=True,timeout=(25,150)) as response:
            response.raise_for_status()
            with gzip.open(tmp,"wb",compresslevel=2) as f:
                for chunk in response.iter_content(524288):
                    f.write(chunk)
        with gzip.open(tmp,"rb") as f:
            if hashlib.file_digest(f,"sha256").hexdigest() != REF_SHA:
                raise ValueError("Incorrect MiDAS SINTAX reference")
        tmp.replace(compressed)
    ref = work / "midas52.fa"
    with gzip.open(compressed,"rb") as inp, ref.open("wb") as out:
        shutil.copyfileobj(inp,out)
    with ref.open("rb") as f:
        assert hashlib.file_digest(f,"sha256").hexdigest() == REF_SHA


def executable(provided):
    if provided:
        return str(Path(provided).resolve())
    TOOL_DIR.mkdir(exist_ok=True)
    binary = TOOL_DIR / BIN_NAME
    if not binary.is_file():
        if os.name != "nt":
            raise ValueError("Pass --usearch with the local USEARCH 11.0.667 executable.")
        r = requests.get(BIN_URL,timeout=60)
        r.raise_for_status()
        if hashlib.md5(r.content).hexdigest() != BIN_MD5:
            raise ValueError("Unexpected USEARCH binary")
        binary.write_bytes(r.content)
    assert md5(binary) == BIN_MD5
    return str(binary)


def read_counts(path, fastq):
    counts = Counter()
    with path.open("rb") as f:
        for n,line in enumerate(f):
            if (fastq and n % 4 == 0) or (not fastq and line.startswith(b">")):
                counts[line[1:].split(b".",1)[0].decode("ascii")] += 1
    return counts


def combine(rows, destination):
    with destination.open("wb") as out:
        for row in rows.itertuples(index=False):
            source = RAW / row.file
            assert source.stat().st_size == row.local_bytes and md5(source) == row.local_md5
            with gzip.open(source,"rb") as stream:
                n = 0
                for header in stream:
                    seq,plus,quality = stream.readline(),stream.readline(),stream.readline()
                    if not (header.startswith(b"@") and plus.startswith(b"+") and len(seq)==len(quality)):
                        raise ValueError(f"Invalid FASTQ for {row.run}")
                    n += 1
                    out.write(f"@{row.run}.{n}\n".encode("ascii"))
                    out.write(seq); out.write(b"+\n"); out.write(quality)
            assert n == row.spots


def process(usearch,work,cutadapt=None):
    PROCESSED.mkdir(parents=True,exist_ok=True)
    cutter,env = cutadapt_command(TOOL_DIR,cutadapt)
    commands = []
    def run(*args):
        record = subprocess.run(args,cwd=work,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        with (work/"pipeline.log").open("ab") as f:
            f.write((" ".join(str(a) for a in args)+"\n").encode("utf-8"))
            f.write(record.stdout+b"\n")
        if record.returncode:
            raise RuntimeError(f"{args}: {record.stdout[-1800:].decode(errors='replace')}")
        commands.append([Path(args[0]).name,*args[1:]])
        return record.stdout.decode(errors="replace").strip()
    version = run(usearch,"-version")
    assert "11.0.667" in version
    cut_version = run(*cutter,"--version")
    assert cut_version == "2.8", cut_version
    ensure_reference(work)
    run(usearch,"-makeudb_usearch","midas52.fa","-output","midas52.udb")
    manifest = pd.read_csv(MANIFEST).merge(pd.read_csv(FULL_MANIFEST)[
        ["run","mate","file","local_bytes","local_md5","vdb_validated"]],
        on=["run","mate"],validate="one_to_one")
    assert len(manifest)==60 and manifest.vdb_validated.all()
    qc = []
    for assay in ["V4_U","V3V5_A"]:
        rows = manifest.loc[manifest.mate.eq(2) & manifest.assay.eq(assay)].sort_values("run")
        assert len(rows)==15
        print(assay,"preparing 15 R2 libraries",flush=True)
        combine(rows,work/"raw.fq")
        if assay == "V4_U":
            # -g with an anchored first adapter requires both members of a linked pair.
            run(*cutter,"-g","^GGACTACHVGGGTWTCTAAT...TTACCGCGGCKGCTGGCAC",
                "--discard-untrimmed","-o","window.fq","raw.fq")
        else:
            run(usearch,"-filter_phix","raw.fq","-output","nonphix.fq","-threads","4")
            run(usearch,"-fastx_truncate","nonphix.fq","-stripleft","17","-trunclen","250",
                "-fastqout","window.fq")
        run(usearch,"-fastx_revcomp","window.fq","-fastqout","oriented.fq")
        run(usearch,"-fastq_filter","oriented.fq","-fastq_ascii","33","-fastq_maxee","1.0",
            "-fastaout","passed.fa")
        trimmed = read_counts(work/"window.fq", True)
        passed = read_counts(work/"passed.fa", False)
        print(assay,"quality-passing reads",sum(passed.values()),flush=True)
        run(usearch,"-fastx_uniques","passed.fa","-sizeout","-fastaout","unique.fa",
            "-relabel","Unique")
        run(usearch,"-unoise3","unique.fa","-zotus","variants.fa")
        run(usearch,"-otutab","passed.fa","-zotus","variants.fa","-strand","plus",
            "-threads","4","-otutabout","otu.tsv")
        run(usearch,"-sintax","variants.fa","-db","midas52.udb","-strand","both",
            "-sintax_cutoff","0.8","-randseed","1","-threads","1","-tabbedout","taxonomy.tsv")
        tab = pd.read_csv(work/"otu.tsv",sep="\t",index_col=0)
        assert set(tab.columns) == set(rows.run)
        for row in rows.itertuples(index=False):
            mapped = int(tab[row.run].sum())
            assert 0 < mapped <= passed[row.run] <= trimmed[row.run] <= row.spots
            qc.append(dict(assay=assay,run=row.run,digester=row.digester,replicate=row.replicate,
                           raw_pairs=row.spots,window_reads=trimmed[row.run],
                           maxee1_reads=passed[row.run],mapped_to_ASVs=mapped))
        for f in ["variants.fa","otu.tsv","taxonomy.tsv"]:
            shutil.copyfile(work/f, PROCESSED/(assay+"_"+f))
        print(assay,len(tab),"inferred variants",flush=True)
    pd.DataFrame(qc).to_csv(PROCESSED/"read_flow.csv",index=False)
    (PROCESSED/"commands.json").write_text(json.dumps(dict(usearch=version,cutadapt=cut_version,
        taxonomy_url=REF_URL,taxonomy_sha256=REF_SHA,commands=commands),indent=2),encoding="utf-8")
    with (work/"pipeline.log").open("rb") as inp, gzip.open(PROCESSED/"pipeline.log.gz","wb") as out:
        shutil.copyfileobj(inp,out)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--usearch")
    p.add_argument("--cutadapt",help="Path to a Cutadapt 2.8 command, if absent from PATH.")
    p.add_argument("--work-dir",type=Path,help="Retain intermediate files in this directory.")
    args = p.parse_args()
    if args.work_dir:
        args.work_dir.mkdir(exist_ok=True,parents=True)
        process(executable(args.usearch),args.work_dir.resolve(),args.cutadapt)
    else:
        with tempfile.TemporaryDirectory(prefix="midas_krohn_") as directory:
            process(executable(args.usearch),Path(directory),args.cutadapt)
