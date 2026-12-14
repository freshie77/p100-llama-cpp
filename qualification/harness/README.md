# Foreground / maintenance benchmark helper

common.py and prefill_workload.py are the exact stdlib-only helpers used for
the combined-engine concurrent and 512-token maintenance-generation runs.

The longconcurrent mode was added for the 2026-12-14 512-token maintenance
output qualification. It uses a fixed 8K resident foreground prefix, a 16K
background maintenance prompt, matched foreground arrivals at 250/650/1050 ms
after background progress, 32 foreground output tokens and 512 background
output tokens. It emits JSONL including token IDs, text, timing and cache
accounting. The normal concurrent mode remains the 32-token background test.

These helpers run against a private localhost benchmark server started and
supervised by combined-harness/prefill_session.sh; they do not write Runtime
conversations or modify production archives. The run evidence is retained under
engineering/qwen35-9b-astra63-20261213/runs/combined-20261214-m and -n.
