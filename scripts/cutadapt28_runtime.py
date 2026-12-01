"""Locate Cutadapt 2.8 or build its pinned upstream sources for this Windows workstation."""
import hashlib
import io
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import zipfile

import requests

PACKAGES = {
    "cutadapt":("2.8","31c4ffffa000b854ea0dba6ec502332fe484ef1a06d33dcc99d24d196c1afd73"),
    "dnaio":("0.4.2","fa55a45bfd5d9272409b714158fb3a7de5dceac1034a0af84502c7f503ee84f8"),
    "xopen":("0.8.4","2947ddd6eb1e63996a6d446eb7e4af1ed05fb603ebe2052929872b7a7c787f47"),
}


def cutadapt_command(cache, cli=None):
    env=os.environ.copy()
    candidate=cli or shutil.which("cutadapt")
    if candidate and subprocess.run([candidate,"--version"],capture_output=True,text=True).stdout.strip()=="2.8":
        return [candidate],env
    if os.name!="nt":
        raise ValueError("Put Cutadapt 2.8 on PATH or pass --cutadapt.")
    python=Path(subprocess.check_output(["py","-3.9","-c","import sys;print(sys.executable)"],text=True).strip())
    deps=cache/"legacy_deps";deps.mkdir(exist_ok=True,parents=True)
    env["PYTHONPATH"]=str(deps)
    command=[str(python),"-m","cutadapt"]
    def ready():
        v=subprocess.run(command+["--version"],env=env,capture_output=True,text=True)
        return v.returncode==0 and v.stdout.strip()=="2.8"
    if ready():
        return command,env
    for name,(version,digest) in PACKAGES.items():
        response=requests.get(f"https://pypi.org/pypi/{name}/{version}/json",timeout=30)
        response.raise_for_status()
        asset=next(f for f in response.json()["urls"] if f["digests"]["sha256"]==digest)
        src=requests.get(asset["url"],timeout=75)
        src.raise_for_status()
        assert hashlib.sha256(src.content).hexdigest()==digest
        if asset["filename"].endswith(".whl"):
            with zipfile.ZipFile(io.BytesIO(src.content)) as z:
                z.extractall(deps)
        else:
            with tarfile.open(fileobj=io.BytesIO(src.content)) as tar:
                tar.extractall(cache,filter="data")
            shutil.copytree(cache/f"{name}-{version}"/"src"/name,deps/name,dirs_exist_ok=True)
    zig=cache/"zig-wheel"/"ziglang"/"zig.exe"
    if not zig.exists():
        subprocess.run([sys.executable,"-m","pip","install","--target",str(cache/"zig-wheel"),
                        "ziglang==0.13.0"],check=True)
    for part in ["cutadapt/_align","cutadapt/qualtrim","dnaio/_core"]:
        subprocess.run([str(zig),"cc","-target","x86_64-windows-gnu","-O2","-shared","-DMS_WIN64",
                        "-I"+str(python.parent/"include"),str(deps/(part+".c")),
                        str(python.parent/"libs"/"python39.lib"),"-o",str(deps/(part+".pyd"))],check=True)
    if not ready():
        raise RuntimeError("Could not initialize Cutadapt 2.8.")
    return command,env
