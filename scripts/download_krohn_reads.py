"""Fetch NCBI full-quality archives and verify both mates of the 15 untreated pairs."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
from pathlib import Path
import gzip
import os
import shutil
import subprocess
import tempfile
import time
import zipfile

import pandas as pd
import requests

PROJECT = Path(__file__).resolve().parents[1]
DATA = PROJECT / "external_data" / "Krohn2024"
RAW = DATA / "fastq_full_quality"
ENA_CHECK = DATA / "ena_fastq_audit"
MANIFEST = DATA / "ena_manifest.csv"
FULL_MANIFEST = DATA / "full_quality_manifest.csv"
REPORT = "https://www.ebi.ac.uk/ena/portal/api/filereport"


def manifest():
    pairs = pd.read_csv(PROJECT / "evidence" / "Krohn2024_paired_accessions.csv")
    pairs = pairs.loc[pairs.condition.eq("UntreatedControl")]
    assert len(pairs) == 15 and pairs.groupby("digester").size().eq(5).all()
    fields = ("run_accession,experiment_title,sample_accession,library_layout,"
              "instrument_model,read_count,base_count,fastq_ftp,fastq_bytes,fastq_md5")
    response = requests.get(REPORT, params={"accession":"PRJNA1077478", "result":"read_run",
                            "fields":fields, "format":"tsv", "limit":0}, timeout=90)
    response.raise_for_status()
    runs = pd.read_csv(io.StringIO(response.text), sep="\t").set_index("run_accession",
                                                                        verify_integrity=True)
    entries = []
    for p in pairs.itertuples(index=False):
        for assay in ("V4_U", "V3V5_A"):
            run = getattr(p, assay)
            r = runs.loc[run]
            assert r.library_layout == "PAIRED"
            expected = f"{p.digester}_{p.replicate:02}{assay}{p.condition}"
            assert r.experiment_title.endswith(expected), (run, r.experiment_title, expected)
            urls, sizes, checks = [str(r[k]).split(";") for k in ("fastq_ftp","fastq_bytes","fastq_md5")]
            assert len(urls) == len(sizes) == len(checks) == 2
            for mate,(url,size,digest) in enumerate(zip(urls,sizes,checks),start=1):
                assert url.endswith(f"{run}_{mate}.fastq.gz")
                entries.append(dict(digester=p.digester,replicate=p.replicate,condition=p.condition,
                                    assay=assay,run=run,biosample=r.sample_accession,mate=mate,
                                    spots=int(r.read_count),bases=int(r.base_count),title=r.experiment_title,
                                    url="https://"+url,bytes=int(size),md5=digest))
    df = pd.DataFrame(entries)
    df.to_csv(MANIFEST,index=False)
    return df


def md5(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "md5").hexdigest()


def checksum_etag(path, etag, chunk):
    if "-" not in etag:
        return md5(path)
    blocks=[]
    with path.open("rb") as f:
        while data:=f.read(chunk):
            blocks.append(hashlib.md5(data).digest())
    return hashlib.md5(b"".join(blocks)).hexdigest()+"-"+str(len(blocks))


def retrieve_sra(run):
    directory=DATA/"sra"
    directory.mkdir(exist_ok=True)
    url=f"https://sra-pub-run-odp.s3.amazonaws.com/sra/{run}/{run}"
    for retry in range(4):
        try:
            meta=requests.head(url,timeout=35);meta.raise_for_status()
            size=int(meta.headers["Content-Length"]);etag=meta.headers["ETag"].strip('"')
            chunk=0
            if "-" in etag:
                part=requests.head(url,params={"partNumber":1},timeout=35);part.raise_for_status()
                chunk=int(part.headers["Content-Length"])
            final=directory/(run+".sra");temporary=directory/(run+".sra.partial")
            def valid(path):
                return path.is_file() and path.stat().st_size==size and checksum_etag(path,etag,chunk)==etag
            if not valid(final):
                if not valid(temporary):
                    with requests.get(url,stream=True,timeout=(20,90)) as response,temporary.open("wb") as out:
                        response.raise_for_status()
                        for data in response.iter_content(524288):
                            out.write(data)
                if not valid(temporary):
                    raise ValueError(f"S3 object checksum mismatch: {run}")
                temporary.replace(final)
            return dict(run=run,url=url,bytes=size,s3_etag=etag,chunk_bytes=chunk,md5=md5(final))
        except (OSError,ValueError,requests.RequestException):
            if retry==3:raise
            time.sleep(2**retry)


def toolkit():
    faster=shutil.which("fasterq-dump")
    validator=shutil.which("vdb-validate")
    if faster and validator:
        return Path(faster),Path(validator)
    root=Path(tempfile.gettempdir())/"midas5_krohn_tools"
    loc=root/"sratoolkit.3.2.1-win64"/"bin"
    if not (loc/"fasterq-dump.exe").is_file():
        if os.name!="nt":
            raise RuntimeError("Install NCBI SRA Toolkit 3.2.1 on PATH.")
        url="https://ftp-trace.ncbi.nlm.nih.gov/sra/sdk/3.2.1/sratoolkit.3.2.1-win64.zip"
        response=requests.get(url,timeout=120);response.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(response.content)) as z:
            for name in z.namelist():
                if not (root/name).resolve().is_relative_to(root.resolve()):
                    raise ValueError("Unexpected toolkit archive member")
            z.extractall(root)
    return loc/"fasterq-dump.exe",loc/"vdb-validate.exe"


def fastq_content(path, compressed):
    sequence,quality=hashlib.sha256(),hashlib.sha256()
    chars=set();lines=0;bases=0
    with (gzip.open if compressed else open)(path,"rb") as stream:
        for header in stream:
            seq=stream.readline().rstrip();plus=stream.readline();q=stream.readline().rstrip()
            assert header.startswith(b"@") and plus.startswith(b"+") and len(seq)==len(q)>0
            sequence.update(seq+b"\n");quality.update(q+b"\n");chars.update(q)
            lines+=1;bases+=len(seq)
    return dict(spots=lines,bases=bases,sequence_sha256=sequence.hexdigest(),quality_sha256=quality.hexdigest(),
                quality_levels=len(chars),phred_values=",".join(str(c-33) for c in sorted(chars)))


def extract(run, original, faster, validator):
    with tempfile.TemporaryDirectory(prefix="krohn_fastq_") as td:
        wd=Path(td)
        shutil.copyfile(DATA/"sra"/(run+".sra"),wd/(run+".sra"))
        validation=subprocess.run([validator,run+".sra"],cwd=wd,capture_output=True,check=True)
        assert b"is consistent" in validation.stderr+validation.stdout
        subprocess.run([faster,"--split-files","-e","2",run+".sra"],cwd=wd,capture_output=True,check=True)
        records=[]
        for r in original.sort_values("mate").itertuples(index=False):
            name=f"{run}_{r.mate}.fastq";infile=wd/name;out=RAW/(name+".gz")
            info=fastq_content(infile,False)
            assert info["spots"]==r.spots and info["quality_levels"]>2
            with (wd/(name+".gz")).open("wb") as f,infile.open("rb") as raw:
                with gzip.GzipFile(filename="",mode="wb",fileobj=f,mtime=0,compresslevel=5) as writer:
                    shutil.copyfileobj(raw,writer)
            local=wd/(name+".gz")
            temp=out.with_suffix(".partial");shutil.copyfile(local,temp)
            assert md5(temp)==md5(local)
            temp.replace(out)
            rec=dict(run=run,mate=r.mate,file=out.name,local_bytes=out.stat().st_size,
                     local_md5=md5(out),vdb_validated=True,**info)
            alternate=ENA_CHECK/out.name
            if alternate.is_file():
                assert md5(alternate)==r.md5
                other=fastq_content(alternate,True)
                assert (info["spots"],info["bases"],info["sequence_sha256"])==(
                        other["spots"],other["bases"],other["sequence_sha256"])
                rec.update(ena_archive_md5=r.md5,ena_sequence_sha256=other["sequence_sha256"],
                           ena_quality_sha256=other["quality_sha256"],ena_quality_levels=other["quality_levels"],
                           ena_phred_values=other["phred_values"],same_quality=(info["quality_sha256"]==other["quality_sha256"]))
            records.append(rec)
        assert sum(r["bases"] for r in records)==original.bases.iloc[0]
        return records


if __name__ == "__main__":
    RAW.mkdir(parents=True,exist_ok=True)
    table = pd.read_csv(MANIFEST) if MANIFEST.is_file() else manifest()
    assert len(table)==60 and table.run.nunique()==30
    runs=table.run.unique().tolist()
    with ThreadPoolExecutor(max_workers=8) as pool:
        objects=list(pool.map(retrieve_sra,runs))
    pd.DataFrame(objects).to_csv(DATA/"sra_objects.csv",index=False)
    print("30 full-quality SRA objects verified against S3 ETags",flush=True)
    faster,validator=toolkit()
    print(subprocess.check_output([faster,"--version"]).decode().strip(),flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs=[pool.submit(extract,run,table[table.run==run],faster,validator) for run in runs]
        entries=[]
        for i,job in enumerate(jobs,1):
            entries.extend(job.result())
            if i%5==0:print(f"{i}/30 validated and extracted",flush=True)
    df=pd.DataFrame(entries)
    assert len(df)==60 and df.local_md5.is_unique
    tmp=FULL_MANIFEST.with_suffix(".pending");df.to_csv(tmp,index=False);tmp.replace(FULL_MANIFEST)
    print("Full-quality FASTQ manifest saved",flush=True)
