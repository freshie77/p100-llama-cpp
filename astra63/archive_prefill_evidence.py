#!/usr/bin/env python3
"""Archive selected synthetic experiment runs, retaining every selected failure.

Default output is Git-backed astra63/prefill_evidence/NAME. Large traces, model
weights and native state/logit payloads remain at their original paths with
SHA-256 identities. This tool performs no GPU, service, Git-write or network work.
"""
import argparse
import collections
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUNS = ROOT / "runs"
MODELS = ROOT.parent.parent / "models"
EVIDENCE = HERE / "prefill_evidence"
TEXT_SUFFIXES = {".json", ".jsonl", ".csv", ".tsv", ".log", ".txt", ".md", ".patch"}
EXTERNAL_SUFFIXES = {".f32", ".bin", ".gguf", ".safetensors", ".npy", ".npz", ".pt", ".pth"}
NAME = re.compile(r"[a-z0-9][a-z0-9-]*\Z")


def digest_file(path, target=None):
    before = path.stat()
    value = hashlib.sha256()
    output = target.open("xb") if target is not None else None
    try:
        with path.open("rb") as source:
            for data in iter(lambda: source.read(4 * 1024 * 1024), b""):
                value.update(data)
                if output is not None:
                    output.write(data)
    finally:
        if output is not None:
            output.close()
    after = path.stat()
    if (before.st_ino, before.st_size, before.st_mtime_ns) != (
            after.st_ino, after.st_size, after.st_mtime_ns):
        raise RuntimeError(f"source changed while archiving: {path}")
    return value.hexdigest()


def parsed_json(path):
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        return {"archive_parse_error": str(exc)}


def strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from strings(item)


def fingerprint(path):
    info = path.lstat()
    return (info.st_mode, info.st_ino, info.st_size, info.st_mtime_ns)


def inventory(run_paths):
    entries, directories = {}, []
    for run in run_paths:
        for path in sorted(run.rglob("*")):
            if path.is_symlink():
                entries[path] = fingerprint(path)
            elif path.is_file():
                entries[path] = fingerprint(path)
            elif path.is_dir():
                directories.append(str(path))
    return entries, directories


def policy(path, relative):
    if path.is_symlink():
        return "external_symlink", "link target is recorded without traversing it"
    if path.name == "kernels.csv":
        return "external", "large raw GPU timeline retained outside Git"
    if "states" in relative.parts or path.suffix.lower() in EXTERNAL_SUFFIXES:
        return "external", "native state/logit/model payload retained outside Git"
    if path.suffix.lower() in TEXT_SUFFIXES:
        return "copy", "raw results, metadata, error log, or telemetry"
    return "external", "unrecognized payload explicitly inventoried outside Git"


def failure_inventory(runs_root, selected_names):
    failures = []
    for path in sorted(runs_root.glob("*/*/exit.json")):
        value = parsed_json(path)
        if not isinstance(value, dict) or value.get("returncode") != 0:
            failures.append(dict(path=str(path), sha256=digest_file(path),
                                 selected=path.parents[1].name in selected_names, exit=value))
    return failures


def session_description(run):
    blocks = []
    for directory in sorted(path for path in run.iterdir() if path.is_dir()):
        launch = parsed_json(directory / "launch.json")
        native = isinstance(launch, dict) and "native" in launch
        item = dict(directory=str(directory), native=native,
                    launch_present=(directory / "launch.json").exists(),
                    ready_present=(directory / "ready.json").exists(),
                    exit=parsed_json(directory / "exit.json"),
                    files_present={name: (directory / name).exists() for name in
                                   ("results.jsonl", "launch.json", "artifacts.json", "ready.json",
                                    "exit.json", "native.log", "server.log", "gpu.csv", "host.tsv")})
        results = directory / "results.jsonl"
        if results.exists() and not native:
            errors, failures, lines = [], [], 0
            with results.open(errors="replace") as source:
                for lines, line in enumerate(source, 1):
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        errors.append(lines)
                        continue
                    if isinstance(row, dict) and row.get("passed") is False:
                        failures.append({key: row.get(key) for key in ("case", "rep", "passed")})
            item.update(server_result_lines=lines, invalid_json_lines=errors,
                        explicit_behavior_failures=failures)
        blocks.append(item)
    return dict(run=run.name, source=str(run),
                protocol_present=(run / "protocol.json").exists(),
                before_receipt_present=(run / "before.json").exists(),
                restored_receipt_present=(run / "restored.json").exists(),
                blocks=blocks)


def archive_runs(run_paths, destination, runs_root=RUNS, models_root=MODELS,
                 max_copy_bytes=16 * 1024 * 1024, max_total_copy_bytes=256 * 1024 * 1024,
                 dry_run=False):
    runs_root, models_root = runs_root.resolve(), models_root.resolve()
    run_paths = sorted({path.resolve() for path in run_paths})
    if not run_paths:
        raise ValueError("select at least one complete run directory")
    for run in run_paths:
        if run.parent != runs_root or not run.is_dir() or not NAME.fullmatch(run.name):
            raise ValueError(f"run must be directly inside {runs_root}: {run}")
    if destination.exists():
        raise FileExistsError(f"archive already exists and will not be overwritten: {destination}")

    source_entries, directories = inventory(run_paths)
    planned, models = [], collections.defaultdict(set)
    copy_total = 0
    for path, stamp in source_entries.items():
        relative = path.relative_to(runs_root)
        action, reason = policy(path, relative)
        if action == "copy":
            if stamp[2] > max_copy_bytes:
                raise ValueError(f"required text evidence exceeds per-file copy limit ({stamp[2]} bytes): {path}")
            copy_total += stamp[2]
        planned.append(dict(path=path, relative=relative, action=action, reason=reason, bytes=stamp[2]))
        if action == "copy" and path.suffix == ".json":
            for value in strings(parsed_json(path)):
                candidate = Path(value)
                if candidate.is_absolute() and candidate.suffix.lower() in (".gguf", ".safetensors"):
                    candidate = candidate.resolve()
                    if not candidate.is_relative_to(models_root) or not candidate.is_file():
                        raise ValueError(f"referenced model is missing or outside the model store: {candidate}")
                    models[candidate].add(str(path))
    if copy_total > max_total_copy_bytes:
        raise ValueError(f"required copied evidence is {copy_total} bytes, above total limit {max_total_copy_bytes}")
    selected_names = {run.name for run in run_paths}
    failures = failure_inventory(runs_root, selected_names)
    summary = dict(selected_runs=sorted(selected_names), files=len(planned),
                   file_actions=dict(collections.Counter(item["action"] for item in planned)),
                   copied_bytes=copy_total,
                   external_payload_bytes=sum(item["bytes"] for item in planned if item["action"] != "copy"),
                   model_references=len(models),
                   model_payload_bytes=sum(path.stat().st_size for path in models),
                   unselected_native_failures=sum(not row["selected"] for row in failures))
    if dry_run:
        return dict(dry_run=True, destination=str(destination), **summary,
                    note="No archive, copies, or large-payload hashes were generated; source inventory and copy limits were checked, and native failure receipts were hashed.",
                    native_failure_inventory=failures)

    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".archive-staging-", dir=destination.parent))
    try:
        files = []
        for item in planned:
            path = item["path"]
            entry = {key: item[key] for key in ("action", "reason", "bytes")}
            entry["source"] = str(path)
            entry["source_relative_path"] = str(item["relative"])
            if item["action"] == "external_symlink":
                target = os.readlink(path)
                entry.update(link_target=target,
                             link_text_sha256=hashlib.sha256(os.fsencode(target)).hexdigest(),
                             payload_followed=False)
            else:
                output = None
                if item["action"] == "copy":
                    relative = Path("runs") / item["relative"]
                    output = staging / relative
                    output.parent.mkdir(parents=True, exist_ok=True)
                    entry["archive_relative_path"] = str(relative)
                entry["sha256"] = digest_file(path, output)
            files.append(entry)
        for path, references in sorted(models.items()):
            files.append(dict(action="external", reason="referenced production model/projector",
                              source=str(path), bytes=path.stat().st_size, sha256=digest_file(path),
                              referenced_by=sorted(references)))
        after, _ = inventory(run_paths)
        if after != source_entries:
            raise RuntimeError("selected run inventory changed while archiving; no final archive was published")
        manifest = dict(
            schema="astra-prefill-evidence-v1", archiver_sha256=digest_file(Path(__file__)),
            source_runs_root=str(runs_root), selected_runs=[str(run) for run in run_paths],
            summary=summary, sessions=[session_description(run) for run in run_paths],
            native_failure_inventory=failures, directories_considered=directories, files=files,
            policy=[
                "Every file in each selected run is copied or explicitly inventoried externally; no exit-code, success, or quality filter is applied.",
                "Native stdout named results.jsonl is copied verbatim, including plain text. Malformed server results and failed behavioral checks are retained and described.",
                "Raw JSON/JSONL metadata, session receipts, error/server logs, and GPU/host telemetry are copied without rewriting their bytes.",
                "kernels.csv, state snapshots, native .f32/.bin payloads, model weights and unknown payloads stay outside Git with original paths and hashes.",
                "Symlink targets are not traversed; the link target and link-text hash are recorded explicitly.",
                "Failure inventory also lists nonzero native exits from unselected runs so their exclusion is visible; it does not silently expand the chosen run set.",
                "Missing ready/exit/restored receipts describe incomplete or failed experiments; they do not cause those experiments to be dropped.",
                "SHA-256 identity is archival integrity, not a declaration of numerical or behavioral correctness.",
            ],
        )
        data = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
        (staging / "manifest.json").write_bytes(data)
        manifest_sha = hashlib.sha256(data).hexdigest()
        (staging / "manifest.sha256").write_text(manifest_sha + "  manifest.json\n")
        if destination.exists():
            raise FileExistsError(destination)
        staging.rename(destination)
        return dict(destination=str(destination), manifest_sha256=manifest_sha, **summary)
    except BaseException:
        shutil.rmtree(staging)
        raise


def verify_archive(directory, external=False):
    data = (directory / "manifest.json").read_bytes()
    expected = (directory / "manifest.sha256").read_text().split()[0]
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("manifest hash mismatch")
    manifest = json.loads(data)
    checked = skipped = 0
    for item in manifest["files"]:
        if item["action"] == "copy":
            path = (directory / item["archive_relative_path"]).resolve()
            if not path.is_relative_to(directory.resolve()):
                raise ValueError("archive-relative path escapes archive")
        elif not external:
            skipped += 1
            continue
        else:
            path = Path(item["source"])
        if item["action"] == "external_symlink":
            actual = hashlib.sha256(os.fsencode(os.readlink(path))).hexdigest()
            expected = item["link_text_sha256"]
        else:
            actual, expected = digest_file(path), item["sha256"]
        if actual != expected:
            raise ValueError(f"evidence hash mismatch: {path}")
        checked += 1
    return dict(status="verified", checked_files=checked, external_files_not_checked=skipped)


def self_test():
    with tempfile.TemporaryDirectory(prefix="astra-archive-test-", dir=ROOT) as temp:
        base = Path(temp)
        runs, models, output = base / "runs", base / "models", base / "archive"
        models.mkdir()
        model = models / "fixture.gguf"
        model.write_bytes(b"small synthetic model stand-in")
        failed = runs / "failed-run" / "00-native"
        failed.mkdir(parents=True)
        (failed / "launch.json").write_text(json.dumps({"native": ["fixture", str(model)]}))
        (failed / "exit.json").write_text('{"returncode": -6}\n')
        (failed / "results.jsonl").write_text("captured ordinary native stdout\n")
        (failed / "native.log").write_text("synthetic assertion failure\n")
        (failed / "states").mkdir()
        (failed / "states/state.bin").write_bytes(b"\x00state")
        (failed / "scores.f32").write_bytes(b"\x00\x00\x80\x3f")
        (failed / "kernels.csv").write_text("synthetic raw timeline\n")
        behavior = runs / "behavior-run" / "00-server"
        behavior.mkdir(parents=True)
        (behavior / "launch.json").write_text("{}\n")
        (behavior / "results.jsonl").write_text('{"case":"behavior-test","rep":0,"passed":false}\nmalformed retained row\n')
        (behavior / "gpu.csv").write_text("timestamp,utilization.gpu\n0,99\n")
        omitted = runs / "unselected-failure" / "00-native"
        omitted.mkdir(parents=True)
        (omitted / "exit.json").write_text('{"returncode":1}\n')
        selected = [failed.parent, behavior.parent]
        result = archive_runs(selected, output, runs, models)
        manifest = json.loads((output / "manifest.json").read_text())
        assert result["unselected_native_failures"] == 1
        assert (output / "runs/failed-run/00-native/results.jsonl").read_text().startswith("captured")
        assert not (output / "runs/failed-run/00-native/states/state.bin").exists()
        assert sum(row.get("reason") == "referenced production model/projector" for row in manifest["files"]) == 1
        server = next(row for row in manifest["sessions"] if row["run"] == "behavior-run")["blocks"][0]
        assert server["invalid_json_lines"] == [2] and len(server["explicit_behavior_failures"]) == 1
        verify_archive(output, external=True)
        try:
            archive_runs(selected, output, runs, models)
        except FileExistsError:
            pass
        else:
            raise AssertionError("existing archive was overwritten")
    return dict(status="pass", cases=["native_plaintext_failure", "behavior_failure_and_malformed_row",
                                    "external_trace_state_logits_model", "unselected_failure_catalog",
                                    "hash_verification", "no_overwrite"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="*", help="explicit run IDs directly inside the experiment runs directory")
    parser.add_argument("--name", help="new archive directory name")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--verify", type=Path)
    parser.add_argument("--verify-external", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--max-copy-bytes", type=int, default=16 * 1024 * 1024)
    parser.add_argument("--max-total-copy-bytes", type=int, default=256 * 1024 * 1024)
    args = parser.parse_args()
    if args.self_test:
        if args.runs or args.name or args.verify:
            parser.error("--self-test is a standalone mode")
        result = self_test()
    elif args.verify:
        if args.runs or args.name:
            parser.error("--verify is a standalone mode")
        result = verify_archive(args.verify, args.verify_external)
    else:
        if not args.name or not NAME.fullmatch(args.name) or not args.runs:
            parser.error("provide --name and explicit run IDs")
        if any(not NAME.fullmatch(name) for name in args.runs):
            parser.error("run IDs may contain lowercase letters, digits and hyphens only")
        result = archive_runs([RUNS / name for name in args.runs], EVIDENCE / args.name,
                              max_copy_bytes=args.max_copy_bytes,
                              max_total_copy_bytes=args.max_total_copy_bytes,
                              dry_run=args.dry_run)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
