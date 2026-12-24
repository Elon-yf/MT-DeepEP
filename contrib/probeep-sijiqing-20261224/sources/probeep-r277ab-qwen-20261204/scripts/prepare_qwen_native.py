"""Materialize the exact R277AB planner source and local include shim."""

import argparse
import hashlib
import io
from pathlib import Path, PurePosixPath
import tarfile
import tempfile


BUNDLE_SHA = "09625dca9dc4f26d7ac9d17016f157319c4fb65f42301a41a593c9e6c61f14da"
SOURCE_SHA = "4af9646a7472711b243e80578cfcfe738ce0459781ff7894163ba16122851e22"
PREFIX = "probeep-cuda/src/deepep-probeep/"
OVERLAY_PREFIX = "r58-ep8/planner-src/src/deepep-probeep/"
OVERLAY = {
    "csrc/planner_only.cpp": "e1a1c99aa15b0c9311af7a5cc8379b6082dc7f56e2cb4e9373ae14499d881e29",
    "csrc/kernels/moonep_plan.cu": "f2f70b703bafc42aab9d85078e0d82e2c44fc263b6c068bc8e5560c4c460ef2d",
    "csrc/kernels/moonep_plan.cuh": "2e3fb2145bc37da7b0d525562fff590750e03459057b19682ca43e8e031a005b",
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def checked_member(archive, name):
    entries = [member for member in archive.getmembers() if member.name == name]
    if len(entries) != 1 or not entries[0].isfile():
        raise ValueError(f"expected one regular archive member: {name}")
    return archive.extractfile(entries[0]).read()


def source_files(bundle_path):
    package = bundle_path.read_bytes()
    if digest(package) != BUNDLE_SHA:
        raise ValueError("wrong R277AB candidate package")
    with tarfile.open(fileobj=io.BytesIO(package), mode="r:gz") as bundle:
        inner = checked_member(bundle, "source.tar.gz")
        if digest(inner) != SOURCE_SHA:
            raise ValueError("wrong R277AB developer source")
        files = {}
        with tarfile.open(fileobj=io.BytesIO(inner), mode="r:gz") as base:
            for item in base.getmembers():
                name = item.name
                if name.startswith(PREFIX + "csrc/") or name == PREFIX + "setup.py":
                    relative = "source/" + name.removeprefix(PREFIX)
                elif name.startswith("musa_compat/"):
                    relative = name
                else:
                    continue
                if item.isdir():
                    continue
                path = PurePosixPath(relative)
                if not item.isfile() or path.is_absolute() or ".." in path.parts or relative in files:
                    raise ValueError(f"unsafe or duplicate source member: {name}")
                files[relative] = base.extractfile(item).read()
            for name in ("LICENSE", "NOTICE"):
                files[name + ".md"] = checked_member(base, PREFIX + name)
        for name, expected in OVERLAY.items():
            data = checked_member(bundle, OVERLAY_PREFIX + name)
            if digest(data) != expected or "source/" + name not in files:
                raise ValueError(f"unexpected planner source overlay: {name}")
            files["source/" + name] = data
    if "musa_compat/probeep_musa_port.h" not in files:
        raise ValueError("R277AB input is missing its MUSA portability header")
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1] / "native"
    root.mkdir(exist_ok=True)
    destination = root / "r277ab"
    files = source_files(args.bundle)
    if destination.exists():
        existing = {p.relative_to(destination).as_posix(): p.read_bytes()
                    for p in destination.rglob("*") if p.is_file()}
        if existing != files:
            raise RuntimeError("existing native sources differ; preserve for review")
    else:
        with tempfile.TemporaryDirectory(prefix=".prepare-", dir=root) as temporary:
            tree = Path(temporary) / "r277ab"
            tree.mkdir()
            for name, content in files.items():
                target = tree / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(content)
            tree.rename(destination)
    print(f"{len(files)} native source and license files: {destination}")


if __name__ == "__main__":
    main()
