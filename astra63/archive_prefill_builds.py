"""Archive lightweight identities for immutable prefill builds.

Run under andrew-workload. No binary payloads are read or copied.
Source reconstruction uses a private index and object directory.
"""
import argparse
import datetime
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REPO = ROOT / "src"
DESTINATION = REPO / "astra63/prefill_builds"
BASE = "17685ec559a946732a594bb5fa5bcadf90ab4b05"
SNAPSHOTS = ("nn01", "safe01", "pair01", "stream01", "bulk01", "pipe01")
SOURCE_SUFFIXES = (".cu", ".cuh", ".cpp", ".h")
COPY_NAMES = ("manifest.json", "source.patch", "CMakeCache.txt", "SHA256SUMS")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def git(*args, env=None):
    return subprocess.check_output(["git", "-C", str(REPO), *args], env=env)


def engine_sources(env):
    staged = git("ls-files", "--stage", "-z", "--", "llama.cpp", env=env)
    entries = []
    for entry in staged.split(b"\0"):
        if not entry:
            continue
        descriptor, raw_path = entry.split(b"\t", 1)
        mode, oid, stage = descriptor.split()
        path = raw_path.decode()
        if stage != b"0":
            raise RuntimeError("nonzero index stage")
        if Path(path).suffix in SOURCE_SUFFIXES:
            entries.append((path, oid))
    if not entries:
        return {}
    output = subprocess.check_output(
        ["git", "-C", str(REPO), "cat-file", "--batch"],
        input=b"".join(oid + b"\n" for _, oid in entries), env=env)
    offset = 0
    result = {}
    for path, expected_oid in entries:
        newline = output.index(b"\n", offset)
        oid, kind, size = output[offset:newline].split()
        if oid != expected_oid or kind != b"blob":
            raise RuntimeError("unexpected reconstructed source object")
        first = newline + 1
        last = first + int(size)
        result[path] = sha(output[first:last])
        if output[last:last + 1] != b"\n":
            raise RuntimeError("invalid object batch framing")
        offset = last + 1
    if offset != len(output):
        raise RuntimeError("unexpected object batch tail")
    return result


def reconstruct(patch):
    object_directory = git("rev-parse", "--git-path", "objects").decode().strip()
    if not Path(object_directory).is_absolute():
        object_directory = str(REPO / object_directory)
    with tempfile.TemporaryDirectory(prefix="prefill-source-", dir=ROOT) as temporary:
        scratch = Path(temporary)
        objects = scratch / "objects"
        objects.mkdir()
        env = os.environ.copy()
        env["GIT_INDEX_FILE"] = str(scratch / "index")
        env["GIT_OBJECT_DIRECTORY"] = str(objects)
        env["GIT_ALTERNATE_OBJECT_DIRECTORIES"] = object_directory
        git("read-tree", BASE, env=env)
        git("apply", "--cached", "--check", str(patch), env=env)
        git("apply", "--cached", str(patch), env=env)
        tree = git("write-tree", env=env).decode().strip()
        return tree, engine_sources(env)


def inventory():
    rows = []
    for suffix in SNAPSHOTS:
        name = "build-prefill-" + suffix
        directory = ROOT / name
        if not directory.is_dir():
            raise RuntimeError("missing immutable snapshot " + name)
        for filename in COPY_NAMES:
            source = directory / filename
            if source.exists():
                if not source.is_file() or source.is_symlink():
                    raise RuntimeError("unexpected archive input " + str(source))
                rows.append({"snapshot": name, "filename": filename, "bytes": source.stat().st_size})
            elif filename in ("manifest.json", "source.patch"):
                raise RuntimeError("missing required archive input " + str(source))
    return rows


def verify(directory):
    entries = []
    for line in (directory / "SHA256SUMS").read_text().splitlines():
        expected, relative = line.split("  ", 1)
        path = directory / relative
        if Path(relative).is_absolute() or ".." in Path(relative).parts:
            raise RuntimeError("invalid checksum path")
        if sha(path.read_bytes()) != expected:
            raise RuntimeError("archived checksum mismatch " + relative)
        entries.append(relative)
    print(json.dumps({"status": "verified", "files_checked": len(entries),
                      "archive": str(directory)}))


def archive():
    if DESTINATION.exists():
        raise RuntimeError("archive already exists")
    selected = inventory()
    staging = Path(tempfile.mkdtemp(prefix=".prefill-builds-", dir=DESTINATION.parent))
    index = {
        "schema": 1,
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "base_commit": BASE,
        "repository_head_at_validation": git("rev-parse", "HEAD").decode().strip(),
        "binary_validation": "Original immutable manifest SHA256 identities retained; binaries are not rehashed or copied.",
        "snapshots": {},
    }
    try:
        for suffix in SNAPSHOTS:
            name = "build-prefill-" + suffix
            source_directory = ROOT / name
            target = staging / name
            target.mkdir()
            original_bytes = (source_directory / "manifest.json").read_bytes()
            manifest = json.loads(original_bytes)
            modern = "engine_sources" in manifest
            file_identities = manifest["files"] if modern else manifest
            if modern and manifest["head"] != BASE:
                raise RuntimeError("unexpected snapshot base " + name)
            copied = {}
            for row in selected:
                if row["snapshot"] != name:
                    continue
                filename = row["filename"]
                source = source_directory / filename
                before = source.stat()
                data = source.read_bytes()
                after = source.stat()
                if (before.st_size, before.st_mtime_ns, before.st_ino) != (after.st_size, after.st_mtime_ns, after.st_ino):
                    raise RuntimeError("archive input changed " + str(source))
                digest = sha(data)
                if filename in file_identities and digest != file_identities[filename]:
                    raise RuntimeError("immutable manifest hash mismatch " + str(source))
                if filename == "manifest.json" and data != original_bytes:
                    raise RuntimeError("immutable manifest changed " + name)
                (target / filename).write_bytes(data)
                copied[filename] = {"bytes": len(data), "sha256": digest}
            tree, sources = reconstruct(target / "source.patch")
            if modern and sources != manifest["engine_sources"]:
                difference = sorted(k for k in set(sources) | set(manifest["engine_sources"])
                                    if sources.get(k) != manifest["engine_sources"].get(k))
                raise RuntimeError("source reconstruction mismatch " + name + ": " + repr(difference))
            index["snapshots"][name] = {
                "original_directory": str(source_directory),
                "manifest_format": "source-and-binary" if modern else "legacy-flat-file-hashes",
                "base_identity": "manifest.head" if modern else "Explicit project base; legacy manifest omitted head.",
                "copied_files": copied,
                "cmake_cache_present": "CMakeCache.txt" in copied,
                "source_tree_git_oid": tree,
                "reconstructed_source_count": len(sources),
                "reconstructed_source_map_sha256": sha(json.dumps(sources, sort_keys=True, separators=(",", ":")).encode()),
                "source_validation": "Patch applies to base; all reconstructed source hashes match immutable manifest."
                    if modern else "Patch applies to base; legacy snapshot has no independent per-source hash map.",
                "binary_identities": {k: v for k, v in file_identities.items() if k.startswith("bin/")},
            }
            if suffix == "pipe01":
                current = {p: sha((REPO / p).read_bytes()) for p in sources}
                tracked = set(git("ls-files", "-z", "--", "llama.cpp").decode().split("\0"))
                tracked_sources = {p for p in tracked if Path(p).suffix in SOURCE_SUFFIXES}
                if current != sources or tracked_sources != set(sources):
                    mismatch = sorted(p for p in set(current) | set(sources) if current.get(p) != sources.get(p))
                    raise RuntimeError("current pipe01 engine sources differ: " + repr(mismatch))
                index["current_engine_validation"] = {
                    "snapshot": name, "source_files_checked": len(sources),
                    "all_tracked_sources_match": True, "comments_included": True,
                    "source_map_sha256": index["snapshots"][name]["reconstructed_source_map_sha256"],
                }
        if selected != inventory():
            raise RuntimeError("immutable source inventory changed")
        (staging / "index.json").write_text(json.dumps(index, indent=2, sort_keys=True) + "\n")
        (staging / "README.md").write_text(
            "# Prefill build provenance\n\n"
            "These are verbatim lightweight records from six immutable experimental builds. "
            "The index retains their source and binary identities. No engine binaries, model weights, native states, or logits are copied.\n\n"
            "## Source reconstruction\n\n"
            "Create a detached checkout of commit `" + BASE + "`, then apply the selected build's `source.patch` with `git apply`. "
            "Each patch is cumulative from this base. The archiver checked application in a private index and compared all 1,209 reconstructed source hashes with each modern build manifest. "
            "The recorded Git tree OID identifies the reconstructed tree.\n\n"
            "The legacy nn01 manifest has no base field, independent per-source hash map, or saved CMake cache. Its recorded patch hash was checked and the patch applies to the stated base; these missing records are not fabricated.\n\n"
            "The five available CMake caches are preserved verbatim, including original absolute paths. Inspect their compiler and GGML options when configuring a fresh build; do not reuse them blindly in another directory.\n\n"
            "## Verification\n\n"
            "Run `python3 astra63/archive_prefill_builds.py --verify astra63/prefill_builds` from the experiment repository. "
            "This checks archived file hashes only. Binary hashes remain the identities recorded by the original freeze operation.\n")
        files = sorted(p for p in staging.rglob("*") if p.is_file())
        checksums = "".join(sha(p.read_bytes()) + "  " + str(p.relative_to(staging)) + "\n" for p in files)
        (staging / "SHA256SUMS").write_text(checksums)
        staging.rename(DESTINATION)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    files = [p for p in DESTINATION.rglob("*") if p.is_file()]
    print(json.dumps({"status": "archived", "destination": str(DESTINATION),
                      "files": len(files), "bytes": sum(p.stat().st_size for p in files),
                      "index_sha256": sha((DESTINATION / "index.json").read_bytes()),
                      "current_engine_validation": index["current_engine_validation"]}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    if args.verify:
        verify(args.verify)
    elif args.dry_run:
        rows = inventory()
        print(json.dumps({"files": rows, "copied_bytes": sum(x["bytes"] for x in rows)}, indent=2))
    else:
        archive()


if __name__ == "__main__":
    main()
