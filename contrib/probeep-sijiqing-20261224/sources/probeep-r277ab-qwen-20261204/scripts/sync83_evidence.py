"""Read status and archive exact completed job files on the verified 83 session."""

import argparse
import base64
import fcntl
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import tarfile
import tempfile

from stage_cpu_runtime import EVIDENCE, TARGET, REMOTE_SOURCE, call
from portable_channel import fleet


ROOT = Path(REMOTE_SOURCE).parent


def paths(job):
    if not re.fullmatch(r"qwen-[a-z0-9-]{4,35}", job):
        raise ValueError("expected a private Qwen job name")
    build = bool(re.fullmatch(r"qwen-planner-[0-9]+", job))
    evidence = EVIDENCE / ("private83-cpu-stage" if build else "private83-gpu")
    paths = (ROOT / (job + "-launch"), ROOT / "build-out" / job) if build else (ROOT / "gpu-out" / job,)
    return evidence, paths


def check(job):
    evidence, locations = paths(job)
    row = call(TARGET, evidence, "r277ab-job-status", f"""
p=Path({str(locations[0])!r})
assert p.resolve()==p and p.stat().st_uid==os.getuid()
def tail(n,size):
 f=p/n
 if not f.is_file():return None
 with f.open('rb') as fp:
  fp.seek(max(0,f.stat().st_size-size));return fp.read().decode(errors='replace')
result={{'rc':tail('terminal.rc',16),'stderr':tail('stderr.log',1200),'tail':tail('server.log',1600),
 'ready':(p/'model-info.json').is_file(),'warmup':(p/'warmup-response.json').is_file(),
 'responses':len(list((p/'workload').glob('response-*.json'))),
 'result':tail('service-result.json',2600)}}
""", timeout=16, frame_width=200)
    fleet.atomic(evidence / f"{job}-status.json", row)
    return row


def safe_unpack(archive, target):
    with tempfile.TemporaryDirectory(prefix=".r277ab-evidence-", dir=target.parent) as tmp:
        restored = Path(tmp) / "verified"
        restored.mkdir()
        members = {}
        seen = set()
        with tarfile.open(archive, "r:gz") as tf:
            for item in tf:
                item_path = PurePosixPath(item.name)
                f = restored / item_path
                if item_path.is_absolute() or ".." in item_path.parts or item_path in seen:
                    raise ValueError("unexpected path in private job archive")
                seen.add(item_path)
                if item.isdir():
                    f.mkdir(parents=True, exist_ok=True)
                elif item.isfile():
                    f.parent.mkdir(parents=True, exist_ok=True)
                    with f.open("xb") as out, tf.extractfile(item) as inp:
                        shutil.copyfileobj(inp, out)
                    if f.stat().st_size != item.size:
                        raise RuntimeError("file size after restoring differs")
                    with f.open("rb") as contents:
                        h = sha256()
                        while block := contents.read(1024 * 1024):
                            h.update(block)
                    members[item_path.as_posix()] = {"bytes": item.size, "sha256": h.hexdigest()}
                else:
                    raise ValueError("expected only ordinary files in private job archive")
        if not members:
            raise RuntimeError("empty private job archive")
        restored.rename(target)
    return members


def sync(job, cap=None, metadata_only=False):
    evidence, locations = paths(job)
    if metadata_only and len(locations) != 2:
        raise ValueError("small metadata archive applies only to a planner build")
    label = job + "-records" if metadata_only else job
    proof = evidence / f"{label}-verified-local.json"
    if proof.is_file():
        return json.loads(proof.read_text())
    dest = evidence / (label + "-files")
    with (evidence / f".{label}.sync.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        remote = ROOT / "retained" / (label + ".tgz")
        members = tuple(locations)
        if metadata_only:
            members = (locations[0], *(locations[1] / n for n in (
                "build-command.json", "build.log", "import.stdout.log",
                "import.stderr.log", "result.json")))
        head = call(TARGET, evidence, "r277ab-prepare-evidence", f"""
import tempfile
p=Path({str(locations[0])!r})
assert p.resolve()==p and p.stat().st_uid==os.getuid()
terminal=p/'terminal.rc'; assert terminal.is_file() and (p/'ended.utc').is_file()
root=Path({str(ROOT)!r})
out=Path({str(remote)!r});out.parent.mkdir(mode=0o700,exist_ok=True)
assert out.parent.resolve()==out.parent and out.parent.stat().st_uid==os.getuid()
def signature(s):return [s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns]
if not out.exists():
 fd,name=tempfile.mkstemp(prefix='.r277ab-',dir=out.parent)
 pending=Path(name)
 try:
  with os.fdopen(fd,'wb') as fs:
   proc=subprocess.run(['tar','-czf','-','-C',str(root),*{[p.relative_to(ROOT).as_posix() for p in members]!r}],stdout=fs,stderr=subprocess.PIPE,timeout=15)
  assert proc.returncode==0,proc.stderr.decode(errors='replace')
  os.link(pending,out)
 finally:
  pending.unlink()
assert out.resolve()==out and out.stat().st_uid==os.getuid()
with out.open('rb') as fs:
 before=signature(os.fstat(fs.fileno()));h=hashlib.sha256()
 while b:=fs.read(1<<20):h.update(b)
 assert before==signature(os.fstat(fs.fileno()))
result={{'sha':h.hexdigest(),'signature':before,'rc':int(terminal.read_text())}}
""", timeout=22, frame_width=160)
        if "signature" not in head:
            raise RuntimeError(head)
        expected = head["signature"]
        total = expected[2]
        pane = fleet.proof(TARGET)[0]
        width, height = map(int, fleet.tm(TARGET, "display-message", "-p", "-t", pane,
                                          "#{pane_width} #{pane_height}").split())
        frame = min(width - 3, 268)
        step = min(10240, int((frame * (height - 15) - 800) / 1.47))
        if step < 960:
            raise RuntimeError("verified terminal too small for evidence transfer")
        parts = evidence / f".{label}-parts-{head['sha'][:16]}-{step}"
        parts.mkdir(mode=0o700, exist_ok=True)
        transferred = 0
        chunks = []
        for start in range(0, total, step):
            stop = min(start + step, total)
            piece = parts / f"{start}-{stop}"
            if not piece.is_file():
                if cap is not None and transferred >= cap:
                    return {"completed": False, "already_retained": start, "total": total,
                            "remote_unchanged": True, "rc": head["rc"]}
                row = call(TARGET, evidence, "r277ab-evidence-piece", f"""
with os.fdopen(os.open({str(remote)!r},os.O_RDONLY|os.O_NOFOLLOW),'rb') as f:
 def s():
  st=os.fstat(f.fileno());return [st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns]
 assert s()=={expected!r}
 f.seek({start});b=f.read({stop-start})
 assert s()=={expected!r}
result={{'offset':{start},'sha':hashlib.sha256(b).hexdigest(),'data':base64.b64encode(b).decode()}}
""", timeout=23, frame_width=frame)
                raw = base64.b64decode(row["data"], validate=True)
                if row["offset"] != start or len(raw) != stop-start or sha256(raw).hexdigest() != row["sha"]:
                    raise RuntimeError("damaged evidence frame")
                piece.write_bytes(raw)
                transferred += 1
            chunks.append(piece)
        archive = evidence / (label + "-" + head["sha"][:16] + ".tgz")
        tmp = archive.with_suffix(".incoming")
        try:
            h = sha256()
            with tmp.open("wb") as f:
                for chunk in chunks:
                    data = chunk.read_bytes()
                    f.write(data)
                    h.update(data)
            if tmp.stat().st_size != total or h.hexdigest() != head["sha"]:
                raise RuntimeError("private archive differs from the verified remote bytes")
            tmp.replace(archive)
        finally:
            tmp.unlink(missing_ok=True)
        members = safe_unpack(archive, dest)
        row = {"completed": True, "metadata_only": metadata_only, "job": job, "archive": str(archive),
               "sha256": head["sha"], "local": str(dest), "rc": head["rc"], "files": members}
        fleet.atomic(proof, row)
        return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("status", "sync"))
    parser.add_argument("job")
    parser.add_argument("--cap", type=int)
    parser.add_argument("--metadata-only", action="store_true")
    args = parser.parse_args()
    row = check(args.job) if args.command == "status" else sync(args.job, args.cap, args.metadata_only)
    if isinstance(row.get("files"), dict):
        row = {**row, "files": len(row["files"])}
    print(json.dumps(row, ensure_ascii=False), flush=True)
