#!/usr/bin/env python3
"""Materialize immutable Strata revisions and apply the local overlays once."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess as sp
import tempfile

from overlay import apply

root = Path(__file__).resolve().parents[1]
src = Path(os.environ.get("WORK", root / "work")).resolve() / "src"
pins = json.loads((root / "revisions.json").read_text())
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("target", choices=["all", *pins], nargs="?", default="all")
parser.add_argument("--offline", type=Path, help="Local Git repositories named as in revisions.json")
args = parser.parse_args()
targets = list(pins) if args.target == "all" else [args.target]
if "qwen-api" not in targets:
    targets.append("qwen-api")

def run(path, *cmd):
    sp.run(["git", "-C", path, *cmd], check=True)

def checksum(path):
    digest = hashlib.sha256()
    for f in sorted(path.rglob("*")):
        if ".git" not in f.parts and f.is_file() and "__pycache__" not in f.parts:
            digest.update(f.relative_to(path).as_posix().encode() + b"\0")
            digest.update(f.read_bytes())
    return digest.hexdigest()

src.mkdir(parents=True, exist_ok=True)
for target in targets:
    owner, commit = pins[target]
    url = f"https://github.com/{owner}/Strata.git"
    dst = src / target
    marker = src / (target + ".sha256")
    version = hashlib.sha256((commit + checksum(root / "patches") + checksum(root / "kernels")
                              + (root / "scripts/overlay.py").read_text() + Path(__file__).read_text()).encode()).hexdigest()
    if dst.exists():
        if not marker.is_file() or marker.read_text() != version:
            raise SystemExit(f"Refusing to overwrite {dst}. Choose a fresh WORK directory.")
        print("Reusing", dst)
        continue
    paths = ["engine"]
    if target == "qwen-api":
        paths.append("terminal")
    with tempfile.TemporaryDirectory(dir=src) as tmp:
        base = Path(tmp)
        tree = base / target
        if args.offline:
            # Read the committed subtrees only, including in sparse clones.
            origin = (args.offline / target).resolve()
            tree.mkdir()
            run(tree, "init", "-q")
            (tree / "LICENSE").write_bytes(sp.check_output(["git", "-C", origin, "show", commit + ":LICENSE"]))
            for subdir in paths:
                archive = base / (subdir + ".tar")
                run(origin, "archive", "-o", archive, commit + ":" + subdir)
                (tree / subdir).mkdir()
                sp.run(["tar", "-xf", archive, "-C", tree / subdir], check=True)
        else:
            tree.mkdir()
            run(tree, "init", "-q")
            run(tree, "remote", "add", "origin", url)
            run(tree, "sparse-checkout", "init", "--cone")
            run(tree, "sparse-checkout", "set", *paths)
            run(tree, "fetch", "--no-tags", "--depth=1", "--filter=blob:none", "origin", commit)
            run(tree, "checkout", "--detach", commit)
            got = sp.check_output(["git", "-C", tree, "rev-parse", "HEAD"], text=True).strip()
            if got != commit:
                raise RuntimeError(f"Unexpected commit for {target}")
        apply(root, base, target)
        tree.rename(dst)
        marker.write_text(version)
    print("Prepared", target, commit)
