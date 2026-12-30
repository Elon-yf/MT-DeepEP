"""Build on the serving host with the serving interpreter. Never copy a .so across hosts."""
from pathlib import Path
import hashlib
import importlib.util
import json
import os
import subprocess
import sysconfig
import tempfile

here = Path(__file__).resolve().parent
for name, checksum in json.loads((here / "pr1-sources.json").read_text())["sha256"].items():
    if hashlib.sha256((here / "pr1" / name).read_bytes()).hexdigest() != checksum:
        raise ValueError(f"PR1 source drift: {name}")
headers = Path(importlib.util.find_spec("torch").origin).parent / "include"
target = here / ("q4_pr1_cpu" + sysconfig.get_config_var("EXT_SUFFIX"))
with tempfile.TemporaryDirectory(dir=here) as stage:
    tmp = Path(stage) / target.name
    subprocess.run([os.getenv("CXX", "g++"), "-O3", "-fvisibility=hidden", "-shared", "-fPIC",
                    "-fno-fast-math", "-ffp-contract=off", "-std=c++17", "-I" + str(headers),
                    "-I" + sysconfig.get_path("include"), str(here / "admission.cpp"), "-o", str(tmp)],
                   check=True)
    tmp.replace(target)
print(target.name, hashlib.sha256(target.read_bytes()).hexdigest())
