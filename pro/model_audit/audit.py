#!/usr/bin/env python3
"""Read model metadata and source/build provenance without loading inference."""
import argparse
import collections
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "llama.cpp/gguf-py"))
import gguf

MODEL = Path("/mnt/archive-disks/disk13/andrew-runtime-storage/models/qwen3.5-9b-defiant-fable-uncensored/Qwen3.5-9B-The-Defiant-Fable-Uncnr-Heretic-NEO-MAX-Q4_K_M.gguf")
TEMPLATE = Path("/mnt/archive-disks/disk13/andrew-runtime-storage/unified-p100-incremental-20/cognitive-qwen35.jinja")
BUILD = Path("/mnt/archive-disks/disk13/andrew-runtime-storage/engineering/builds/primary-priority-e9fcc42-20261212/build/CMakeCache.txt")
DEPLOY = Path("/mnt/archive-disks/disk13/andrew-runtime-storage/unified-p100-resident-e9fcc42")

def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()

def content_digest(value):
    raw = json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise SystemExit("Refuse overwriting prior evidence")
    initial = MODEL.stat()
    r = gguf.GGUFReader(MODEL, mode="r")
    large = {"tokenizer.ggml.tokens", "tokenizer.ggml.merges", "tokenizer.ggml.token_type"}
    metadata = {}
    tokenizer = {}
    for key, field in r.fields.items():
        value = field.contents()
        if key in large:
            tokenizer[key] = {"entries": len(value), "json_utf8_sha256": content_digest(value)}
        elif key == "tokenizer.chat_template":
            tokenizer[key] = {"utf8_bytes": len(value.encode()), "sha256": hashlib.sha256(value.encode()).hexdigest()}
        else:
            metadata[key] = value
    tokens = r.fields["tokenizer.ggml.tokens"].contents()
    tokenizer["special_ids"] = {k: {"id": v, "piece": tokens[v]} for k, v in metadata.items()
                                if k.startswith("tokenizer.") and k.endswith("_token_id")}
    tensors = [{"name": t.name, "type": t.tensor_type.name, "shape": [int(n) for n in t.shape],
                "elements": int(t.n_elements), "bytes": int(t.n_bytes), "offset": int(t.data_offset)}
               for t in r.tensors]
    counts = collections.Counter(t["type"] for t in tensors)
    sizes = collections.Counter()
    for tensor in tensors:
        sizes[tensor["type"]] += tensor["bytes"]
    sha = digest(MODEL)
    final = MODEL.stat()
    if (initial.st_size, initial.st_mtime_ns, initial.st_ino) != (final.st_size, final.st_mtime_ns, final.st_ino):
        raise SystemExit("Model changed during audit")
    result = {"created_utc": datetime.now(timezone.utc).isoformat(),
              "model": {"path": str(MODEL), "bytes": initial.st_size, "sha256": sha},
              "metadata": metadata, "tokenizer": tokenizer, "tensors": tensors,
              "tensor_type_counts": dict(counts), "tensor_type_bytes": dict(sizes),
              "production_template": {"path": str(TEMPLATE), "sha256": digest(TEMPLATE), "bytes": TEMPLATE.stat().st_size,
                "differs_from_embedded": digest(TEMPLATE) != tokenizer["tokenizer.chat_template"]["sha256"]},
              "build_cache": {"path": str(BUILD), "sha256": digest(BUILD)},
              "build_manifest": json.loads((DEPLOY / "build-manifest.json").read_text()),
              "production_binary_sha256": digest(DEPLOY / "bin/llama-server"),
              "scope": "Read-only GGUF/source metadata. No inference or GPU workload."}
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    (args.out.parent / "production-CMakeCache.txt").write_bytes(BUILD.read_bytes())
    (args.out.parent / "production-chat-template.jinja").write_bytes(TEMPLATE.read_bytes())
    (args.out.parent / "production-build-manifest.json").write_bytes((DEPLOY / "build-manifest.json").read_bytes())
    print(json.dumps({"model_sha256": sha, "model_bytes": initial.st_size, "metadata_output": str(args.out),
                      "tensor_types": dict(counts), "tensor_type_bytes": dict(sizes)}, sort_keys=True))

if __name__ == "__main__":
    main()
