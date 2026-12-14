"""Freeze a private compiled candidate with its source and binary identities."""
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as source:
        for part in iter(lambda: source.read(4 * 1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()

name = sys.argv[1]
assert name.startswith("build-prefill-") and "/" not in name
destination = ROOT / name
assert not destination.exists(), "Frozen build already exists"
destination.mkdir()
shutil.copytree(ROOT / "build-prefill/bin", destination / "bin", symlinks=True)
(destination / "source.patch").write_bytes(subprocess.check_output(
    ["git", "-C", str(ROOT / "src"), "diff", "--binary"]))
shutil.copy2(ROOT / "build-prefill/CMakeCache.txt", destination / "CMakeCache.txt")
identity = {
    "head": subprocess.check_output(["git", "-C", str(ROOT / "src"), "rev-parse", "HEAD"], text=True).strip(),
    "files": {str(f.relative_to(destination)): sha(f)
              for f in destination.rglob("*") if f.is_file() and not f.is_symlink()},
    "engine_sources": {str(f.relative_to(ROOT / "src")): sha(f)
                       for f in (ROOT / "src/llama.cpp").rglob("*")
                       if f.is_file() and f.suffix in (".cu", ".cuh", ".cpp", ".h")},
}
(destination / "manifest.json").write_text(json.dumps(identity, indent=2) + "\n")
print(json.dumps({"snapshot": str(destination), "files": len(identity["files"]),
                  "manifest_sha256": sha(destination / "manifest.json")}))
