# Prefill build provenance

These are verbatim lightweight records from six immutable experimental builds. The index retains their source and binary identities. No engine binaries, model weights, native states, or logits are copied.

## Source reconstruction

Create a detached checkout of commit `17685ec559a946732a594bb5fa5bcadf90ab4b05`, then apply the selected build's `source.patch` with `git apply`. Each patch is cumulative from this base. The archiver checked application in a private index and compared all 1,209 reconstructed source hashes with each modern build manifest. The recorded Git tree OID identifies the reconstructed tree.

The legacy nn01 manifest has no base field, independent per-source hash map, or saved CMake cache. Its recorded patch hash was checked and the patch applies to the stated base; these missing records are not fabricated.

The five available CMake caches are preserved verbatim, including original absolute paths. Inspect their compiler and GGML options when configuring a fresh build; do not reuse them blindly in another directory.

## Verification

Run `python3 astra63/archive_prefill_builds.py --verify astra63/prefill_builds` from the experiment repository. This checks archived file hashes only. Binary hashes remain the identities recorded by the original freeze operation.
