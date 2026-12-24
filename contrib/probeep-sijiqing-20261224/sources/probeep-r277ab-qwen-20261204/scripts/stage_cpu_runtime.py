#!/usr/bin/python3
"""Reconstruct and verify the local R277AB experiment copy in the private 83 container."""

import argparse
import base64
import difflib
import hashlib
import json
from pathlib import Path
import sys
import tarfile
import zlib


HERE = Path(__file__).resolve().parents[1]
EVIDENCE = Path("/home/elongao/.codex/reviews/prefill-live-20261201/predictor-competition/"
                "qwen-baseline-20261204")
LIVE29 = ("/home/elongao/Paper/big/reproduction-worktrees/promoe/reproduction/"
          "predictor-probeep-design-20261125/adapter-work-20261127/live29")
sys.path.insert(0, LIVE29)
from portable83 import call  # noqa: E402
from portable_channel import fleet  # noqa: E402


ARCHIVE_SHA = "f380690c3c50a6775609e6f7cc721259bfcba764d379b794f05aaaab4db3aa80"
OLD_ARCHIVE = EVIDENCE / ("host-source-search-20261204T110910Z/source-" + ARCHIVE_SHA + ".tar.gz")
REMOTE_OLD = "/tmp/probeep-r79-74a8796577fb4b1fbae895bd668b1125/source.tar.gz"
TARGET = "83"
CONTAINER = "a81c189aec98043fd25662cf0e13812956bd8e7d96cb4a33c6595f7e587ba54b"
PYTHON = "/root/.virtualenvs/sglang-default/bin/python"
LABEL = "r277ab-qwen-cpu-f4c7fa10da18ef7d"
REMOTE_SOURCE = "/home/mccuseradmin/yf-probeep-r277ab-qwen-cpu-20261204/source"
PREFIX = "probeep-cuda/src/deepep-probeep/"
PRIOR_RUNTIME = "runtime-4da053eaa85db439"
REFERENCE_SNAPSHOT = Path(
    "/home/elongao/.codex/checkpoints/probeep-r277ab-qwen-20261204/"
    "20261204T151807272820Z-b3af24b96b0b4a47/source.tar.gz"
)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def encode(data):
    return base64.b64encode(data).decode("ascii")


def build_envelope(group, accuracy_inputs=None):
    """Use exact base bytes for transport; qualify each staged output against this mirror."""
    assert sha(OLD_ARCHIVE.read_bytes()) == ARCHIVE_SHA
    with tarfile.open(OLD_ARCHIVE, "r:gz") as archive:
        old = {
            member.name: archive.extractfile(member).read()
            for member in archive
            if member.isfile() and member.name.startswith((PREFIX, "musa_compat/"))
        }
    with tarfile.open(REFERENCE_SNAPSHOT, "r:gz") as archive:
        previous = {m.name: archive.extractfile(m).read() for m in archive
                    if m.isfile() and m.name.startswith("probeep_runtime/")}
    if group == "runtime":
        files = [p for p in (HERE / "probeep_runtime").iterdir()
                 if p.suffix == ".py" or p.name == "learned-checkpoints.json"]
    elif group == "native":
        files = [p for p in (HERE / "native/r277ab").rglob("*") if p.is_file()]
        files.append(HERE / "scripts/build_qwen_native.py")
    else:
        files = list((HERE / "adapter").glob("*.py"))
    if not files:
        raise ValueError(f"no {group} sources to stage")
    records = {}
    for p in sorted(files):
        name = p.relative_to(HERE).as_posix()
        final = p.read_bytes()
        ref = None
        base = None
        if name in previous:
            ref, base = "runtime/" + name, previous[name]
        elif name.startswith("native/r277ab/source/"):
            ref = PREFIX + name.removeprefix("native/r277ab/source/")
            base = old.get(ref)
        elif name.startswith("native/r277ab/musa_compat/"):
            ref = name.removeprefix("native/r277ab/")
            base = old.get(ref)
        if base is None:
            records[name] = [sha(final), None, None, encode(final)]
            continue
        if base == final:
            records[name] = [sha(final), ref, sha(base), []]
            continue
        lines = base.splitlines(keepends=True)
        after = final.splitlines(keepends=True)
        edits = [
            [i, j, encode(b"".join(after[k:l]))]
            for tag, i, j, k, l in difflib.SequenceMatcher(a=lines, b=after, autojunk=False).get_opcodes()
            if tag != "equal"
        ]
        records[name] = [sha(final), ref, sha(base), edits]
    if accuracy_inputs is not None:
        if group != "adapter":
            raise ValueError("only the private adapter release can carry the diagnostic inputs")
        payload = accuracy_inputs.read_bytes()
        records["adapter/qwen-accuracy-inputs.json"] = [sha(payload), None, None, encode(payload)]
    return records


GUARD = f"""
d=Path({REMOTE_SOURCE!r})
assert d.resolve(strict=True)==d and d.stat().st_uid==os.getuid()
"""


def materialize(evidence, group, records):
    payload = zlib.compress(json.dumps(records, sort_keys=True, separators=(",", ":")).encode(), 9)
    pin = sha(payload)
    root = GUARD + f"\nparts=d/'.incoming'/{pin!r}\n"
    for index, offset in enumerate(range(0, len(payload), 1400)):
        part = payload[offset:offset + 1400]
        row = call(TARGET, evidence, f"r277ab-stage-{group}-piece", root + f"""
parts.mkdir(mode=0o700,parents=True,exist_ok=True)
assert not parts.is_symlink() and parts.stat().st_uid==os.getuid()
f=parts/{str(index)!r}
b=base64.b64decode({encode(part)!r})
if not f.exists():
 with f.open('xb') as out:out.write(b)
assert f.read_bytes()==b
result={{'part':{index},'sha':hashlib.sha256(b).hexdigest()}}
""", timeout=18)
        if row != {"part": index, "sha": sha(part)}:
            raise RuntimeError(f"stage acknowledgment differs: {row}")
    release = f"{group}-{pin[:16]}"
    return call(TARGET, evidence, f"r277ab-stage-{group}-materialize", root + f"""
import tarfile
h=lambda b:hashlib.sha256(b).hexdigest()
raw=b''.join((parts/str(i)).read_bytes() for i in range({index+1}))
assert h(raw)=={pin!r}
rows=json.loads(zlib.decompress(raw))
old=Path({REMOTE_OLD!r})
assert h(old.read_bytes())=={ARCHIVE_SHA!r}
dest=d/{release!r}
dest.mkdir(mode=0o755,exist_ok=True)
assert dest.resolve()==dest
audit={{}}
with tarfile.open(old,'r:gz') as tf:
 for name,(final,ref,prev,ops) in rows.items():
  n=Path(name);assert n.parts[0] in ('probeep_runtime','native','adapter','scripts') and '..' not in n.parts
  if prev is None: data=base64.b64decode(ops)
  else:
   if ref.startswith('runtime/'):
    p=d/{PRIOR_RUNTIME!r}/ref.removeprefix('runtime/');assert p.resolve()==p
    src=p.read_bytes()
   else: src=tf.extractfile(ref).read()
   assert h(src)==prev
   lines=src.splitlines(keepends=True);parts=[];k=0
   for i,j,s in ops:
    assert k<=i<=j<=len(lines)
    parts.extend((b''.join(lines[k:i]),base64.b64decode(s)));k=j
   parts.append(b''.join(lines[k:]));data=b''.join(parts)
  assert h(data)==final
  f=dest/n;f.parent.mkdir(mode=0o755,parents=True,exist_ok=True)
  assert f.resolve()==f
  if not f.exists():
   with f.open('xb') as out:out.write(data)
  assert h(f.read_bytes())==final
  audit[name]=final
manifest=dest/'release-audited.json'
payload=json.dumps(dict(files=audit),sort_keys=True).encode()+bytes([10])
assert manifest.resolve()==manifest
if not manifest.exists():
 with manifest.open('xb') as out:out.write(payload)
assert manifest.read_bytes()==payload
result={{'release':dest.name,'files':len(audit),'inventory_sha':h(json.dumps(audit,sort_keys=True).encode())}}
""", timeout=22)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=("runtime", "native", "adapter"), default="runtime", nargs="?")
    parser.add_argument("--accuracy-inputs", type=Path)
    args = parser.parse_args()
    evidence = EVIDENCE / "private83-cpu-stage"
    evidence.mkdir(mode=0o700, exist_ok=True)
    records = build_envelope(args.group, args.accuracy_inputs)
    expected = sha(json.dumps({n: r[0] for n, r in records.items()}, sort_keys=True).encode())
    row = materialize(evidence, args.group, records)
    if row.get("inventory_sha") != expected or row["files"] != len(records):
        raise RuntimeError(f"staged files do not match the independent local workspace: {row}")
    fleet.atomic(evidence / ("staged-" + args.group + "-" + expected[:16] + ".json"), row)
    print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
