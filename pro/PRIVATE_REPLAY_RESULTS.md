# Private actual-input replay: public structural findings

Session `20261213T221949Z-private-replay` completed and recovered the original production service successfully. It compared three selected historical ordered-message arrays in the original and candidate engines. Each pair produced exactly identical complete output bytes, with matching reconstructed request hashes, prompt counts, output counts and finish reasons. This is evidence of no observed output difference for those three selected inputs under the recorded replay envelope.

**Independent semantic quality review is incomplete.** The automatic approval reviewer rejected the proposed action of printing raw private messages or model generations into the tool transcript. The reviewer did not retry that raw read or use another route to expose the content. The permitted review used local deterministic equality, hash, usage, finish and payload-free JSON-structure checks. It does not certify either engine's factual accuracy, grounding, task fulfillment, requested-format compliance or conversational continuity. [Approved public review](results/completed/20261213T221949Z-private-replay/public-structural-review.json).

## Inputs and equivalent replay conditions

The three fixtures contain 35, 47 and 64 ordered messages, including their existing Runtime foundation, with 9937, 15097 and 20398 native prompt tokens respectively. Inputs were not shortened or padded. Historical prompt-token counts and replay prompt-token counts match in every case, and the direct full-input and reconstructed effective-request hashes match across variants.

The historical HTTP tools/schema/sampling envelope was not retained. Replay therefore used an explicit recorded envelope: temperature 0, seed 42, output limit 1024, streaming with usage, disabled prompt reuse, slot 0, no cognitive-maintenance classification, thinking disabled and append-tools enabled. No tools or response schema were reconstructed. Each variant received the same reconstructed request. These details matter because this replay cannot establish compliance with an unavailable original response contract. [Method and recovery metadata](results/completed/20261213T221949Z-private-replay/private-replay-method.json).

| Public fixture label | Messages | Prompt tokens | Generated tokens in each variant | Finish | Complete output equality | JSON observation |
| --- | ---: | ---: | ---: | --- | --- | --- |
| production-short-v1 | 35 | 9937 | 61 | stop | Exact bytes | Parses as a JSON object in both |
| production-medium-v1 | 47 | 15097 | 52 | stop | Exact bytes | Parses as a JSON object in both |
| production-full-v1 | 64 | 20398 | 79 | stop | Exact bytes | Identical non-JSON text in both |

All six completions stopped before the 1024-token output limit, so equality is not based on clipped prefixes. The streaming token-ID arrays are empty in these OpenAI-compatible responses; they supply no generation-token-ID evidence. The claim is exact complete output-byte equality and matching usage/finish data. [Public comparison summary](results/completed/20261213T221949Z-private-replay/public-summary.json).

## Shared format observation

The full fixture's output fails strict JSON parsing at the beginning in both variants. The local payload-free diagnostic also found no complete Markdown code fence, embedded parseable JSON container or reasoning/tool-call wrapper. The two variants nevertheless produced identical complete bytes and stopped normally.

This is a shared format observation under a reconstructed envelope. It is not evidence of a candidate-specific output regression, and it is not proof that the original output satisfied the historical task. Because the original response schema is unavailable and content review is incomplete, this report does not assign a semantic or historical-format acceptance verdict.

## Evidence and limits

The published package contains exactly three files: the public hash/count/JSON-status summary, the filtered method/recovery metadata, and the explicitly approved public structural-review receipt. The receipt's source SHA256 is `5077342b444dcb064d2d14df2cc4b3d7d3c59b4cc28f0df5706673fd97e93bec`. The collector verifies that reviewed digest before including it. Raw private input arrays, generated text, request envelopes with payloads, measurements, server logs and the adjacent private review notes remain outside the repository.

There is one original and one candidate observation per fixture. These fixtures are excluded from shared cross-experiment performance rankings. The results do not establish arbitrary unseen-input equivalence, generation-logit equality, full Runtime routing/publication, image/audio behavior, autobiographical continuity or baseline factual quality. The exact-byte result is still useful: within the three tested reconstructed requests, the candidate introduces no changed output for a semantic reviewer to distinguish.

Original-service recovery is verified with no errors. Its public method receipt includes the terminal recovery status and a fingerprint of the private source state, while the approved structural receipt independently records verified recovery. Restoration of identical warmed production slot contents is not claimed; that limit is described in the [engineering report](REPORT.md).
