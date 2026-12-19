# Qwen4-35B-A3B on the dual RTX 3060: pool ladder, and the deployment

**Date:** 2026-12-19
**Status:** deployed. The secondary GPU server's boot-resident card default is now Qwen4-35B-A3B on the Strata q4-lite engine; the 27B fallback it replaced stays installed as the rollback.

## Goal

Qwen4-35B-A3B (35B total, ~3B active, 256 experts per layer, 30 of 40 blocks recurrent) had been running since 2026-12-08 on the BD775i node (single RTX 3060, 96 GB host RAM). The question here was whether the **secondary GPU server** — an i5-7400 with 31 GB RAM and two RTX 3060 12 GB cards, no P2P — can serve the same model as a permanent, multi-consumer endpoint, and at what pool shape. The box's previous resident model was the [Qwen3.8-27B 3-bit dual-3060 fallback](../models/qwen3.8-27b-dual3060.md), which stays as rollback.

Two hard constraints from the start: no RAM upgrade, and no routine SSD streaming of experts. That makes host RAM the binding resource, not VRAM.

## Setup

**Engine:** Strata q4-lite **0.1.84**, CUDA 13 release prebuilt (`strata-q4-lite-0.1.84-linux-x86_64-cuda-cuda13.tar.gz`), sha256 `3af144ef6d58f1a8a57a7f4a4a6f600716858158715700a61e32e7ddbf293163` verified against the release `SHA256SUMS.txt`, all nine component hashes in `engine-component.json` verified, `--geometry` reports `q4_lite`, `sm_86` in the arch list, min driver 580.65 against an installed 595.71.05. Auto-update is off (`STRATA_NO_AUTO_UPDATE=1`). This is the second use of the prebuilt exception described in [docs/strata.md](../docs/strata.md); the same supply-chain treatment applies.

**Serving data:** the prepared set rather than the raw HF shards: `trunk40-UD-IQ4_XS.gguf` 19,922,402,432 B, `expert-profile-40x256.bin` 81,944 B, the pack (`dense.bin` 809,652,736 B plus index and tokenizer), and the engram shard `Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf` 11,520,258,240 B read directly from Hugging Face on the box. Every file hash-matched the BD775i copies. Vision: `mmproj-BF16.gguf` 902,822,144 B, sha256 `db3ccef727493272bd338ca87a3e186caaf5fe442118de1c561f7e07ac15a70e`.

**Host facts (measured):** 31 GiB RAM, 23.8 GiB free with the 27B stopped; disk is a single 465 GB SATA SSD on an LVM-thin pool, 91 % full after cleanup; sequential read 491 MB/s, 4K random 141 MB/s (O_DIRECT). Card 1 sits in a 4-lane slot; the engine still reports PCIe Gen3 x16 under load for the primary card.

## Commands

The deployed launch line, as the engine itself logs it:

```
strata --serve --pack <pack> --native <trunk40-UD-IQ4_XS.gguf> --native-dense-gguf <same file>
  --ple-gguf <engram shard 00002-of-00002> --expert-profile <expert-profile-40x256.bin>
  --expert-cache auto --resident-budget-gib 12 --ram-keep-gib 6
  --conversation-cache-mib 0 --prefill 3072 --ple-io direct
  --ple-row-cache 1048576 --ple-inflight 256 --vram-reserve-mib 512
  --kv int8 --max-context 393216 --kv-resident 0
  --layer-split auto --batch 4 --batch-groups 1
  --spec 2 --suffix-draft 0 --lookup-max-t 0 --vision
```

with `STRATA_SHARED_KV_POOL=1`, `STRATA_SHARED_KV_CELLS=524288`, `STRATA_PREFIX_COW=1`, `STRATA_NO_AUTO_UPDATE=1` in the environment, and the vision sidecar on the CPU (`gpu: false`, `threads: 4`, `max_tokens: 1024`).

Cells are tokens: one cell per token of context. The shared pool is one arena shared by the main sequence and the four batch slots, so it must cover the **sum** of live sessions, not the largest one.

## Observations

**The published dual-3060 numbers reproduce exactly, and they are per stage.** A public dual-3060 report of 112-115 t/s decode and ~2,100 t/s prefill at 262K matched this box. The KV arena is reported per stage and the two stages differ because the ten KV-carrying layers do not split evenly: at 524,288 cells it is 3,168 MiB on CUDA0 plus 2,112 MiB on CUDA1. Max context costs VRAM on its own: at the same 524,288 cells, raising max context from 262,144 to 393,216 grew the CUDA0 arena from 2,640 to 3,168 MiB and cut resident experts from 6,600 to 5,234.

**MTP is a net loss at this shape, and it cost a whole benchmark arm.** The draft layer takes 1,188 MiB of VRAM that the expert cache then cannot use. It raises decode ~11-16 % and lowers prefill ~26 %, so wall time for a cold 128K prompt gets *worse* (62.6 s with MTP against 51.8 s without). Batched slots get no drafts at all unless `--batch-mtp` is set, which was not tested. MTP is off in the deployment. A configuration leak during the first ladder run (the serve config kept the MTP keys from an earlier arm) is why every arm below was verified by reading the engine's own argv before benchmarking: `--spec 2 --suffix-draft 0 --lookup-max-t 0` and no `--mtp`.

**The pool ladder is decided by host RAM, not VRAM.** Above 524,288 cells the engine keeps fewer experts on the cards, puts more of them in host RAM, and the RAM it needs is page-locked (`mlock`), which is what pushes the box into swap. At 786,432 cells the engine reported `0.24 GiB really free for a 11.02 GiB page-locked complement; the model files' cached pages were released: 13.22 GiB free` and then read 17-353 MB of experts per long request off the SSD with the expert hit rate falling to 0.92-0.95. That is the routine expert streaming the constraints rule out.

**Prefix copy-on-write is load-bearing.** After a 375K plus a 128K pair the four slots reported holding 679,203 tokens between them inside a 524,288-cell pool, because sessions built from the same prefix share physical pages. Any capacity rule has to count distinct prefixes, not sessions.

**Vision on the CPU is good enough to keep.** The encoder stays resident at ~918 MB of RAM and the feature costs about 1.9 GB of host RAM. A 1000x700 synthetic invoice costs 719 prompt tokens and reads correctly; a 1280x800 synthetic panel costs 1,045 tokens and reads correctly. Wall time is 20.3 s and 33.6 s on a cold encoder, 3.2 s and 3.4 s once the encoder is warm and the image is small. Four encoder threads beat two (20.3 s against 31.6 s for the same invoice). A text request running beside a vision request costs about 65 % more wall time, and that is the shared batch slot, not the encoder's threads: 85.8 s at four threads against 86.2 s at two.

**Pool exhaustion is an engine fact, not a policy.** The engine answers an over-subscribed pool with `HTTP 400 shared_kv_pool: out of physical pages`. The mux now owns admission: it estimates the request (a floor of 1 token per 6 chars for the "can this ever fit" decision, a working estimate of 1 token per 4 chars for the "should I wait" decision, measured 4.8 chars/token on prose and about 3.5 on code), queues up to 45 s for room, admits anyway when the wait expires and lets the engine decide, and translates the engine's pool error into a structured 503 with the occupancy numbers. A prompt that cannot fit the session ceiling gets a 400 naming the real token count. Nothing truncates.

**Two defects found in the router on the way in.** Its pre-load VRAM check read only the first of two cards, and it ran even when nothing had been evicted, so a request whose own engine was already loading waited 180 s for VRAM that engine was holding, then failed. And the router auto-switched the card for any chat request, so a stray request for the retired 27B evicted the new default within the same second it came up (measured: loaded at 17:48:16, evicted at 17:48:16). The router now refuses that with `409 card_default_protected` and names the deliberate way to switch.

## Metrics

All arms: INT8 KV, shared pool with prefix CoW, batch 4 / groups 1, CPU vision on, max session 393,216, MTP off. Prompts tokenized and identical across arms. Wall time is prompt plus a short answer.

| | 524,288 cells | 655,360 cells | 786,432 cells |
|---|---|---|---|
| resident experts of 10,240 | 6,059 | 5,247 | 4,434 |
| KV arena, both stages | 5,280 MiB | 6,600 MiB | 7,920 MiB |
| 8K cold | 5.63 s / 2,095 t/s | 7.52 s / 1,464 | 7.52 s / 1,464 |
| 128K cold | **51.73 s / 2,572** | 55.62 s / 2,392 | 60.48 s / 2,200 |
| 256K cold | **113.37 s / 2,333** | 121.0 s / 2,187 | 130.48 s / 2,027 |
| 375K cold | **181.04 s / 2,134** | 191.51 s / 2,017 | 205.13 s / 1,882 |
| four clients 128+64+32+16K | **146.2 s** | 165.5 s | 186.7 s |
| 375K and 128K together | **332.4 s** | 366.2 s | 403.2 s |
| expert bytes read from SSD | 0 | 0 | 17-20 MB per long request |
| expert hit rate | 0.983-0.991 | 0.965-1.000 | 0.950-0.987 |
| swap written during the arm | 1.2 MB | 2.74 GB | 801 MB |
| swap in use at the arm's peak | 2.00 GB | 5.03 GB | 5.37 GB |

The 524,288-cell arm is the fastest at every context length *and* the only one that neither streams experts nor writes to swap. The preference order one would guess from pool size is reversed by measurement.

Against the 27B it replaced, on the same box: 128K cold 51.7 s against 154 s (2.0x faster), warm reuse 0.7 s against 2.2 s, decode 55.7 t/s against 34.3-35.5 t/s.

Production acceptance, measured through the model router rather than against the engine directly:

| test | result |
|---|---|
| streaming text | 1.48 s, 33 chunks, `finish_reason: stop` |
| streaming tool call | 1.61 s, 19 chunks, `finish_reason: tool_calls` |
| CPU vision, document | 719 prompt tokens, total and reference code correct |
| CPU vision, panel screenshot | 1,045 prompt tokens, all four asked values correct |
| 8K recall | 4.4 s, 2,207 t/s prefill, 55.1 t/s decode |
| 128K recall | 51.6 s, 2,577 t/s prefill, 57.3 t/s decode |
| 375K recall | 384,057 tokens, correct retrieval |
| prefix reuse | cold 51.6 s, warm 0.72 s, 131,124 of 131,128 tokens reused |
| four concurrent sessions | 145.98 s total, 245,977 tokens across four slots, all four answers correct |
| pool exhaustion, two 375K at once | one served, one refused with occupancy numbers, no raw engine error reached the client |
| over-ceiling prompt (420K) | 400: `prompt (420047 tokens) leaves no room to answer in the context (393216); requests are never truncated` |
| rollback | 27B loaded explicitly, answered under its own model id, default restored afterwards |

## Conclusion

Deployed on the secondary GPU server: **524,288 shared INT8 cells, 393,216 maximum session context, prefix CoW, batch 4 with one group, expert cache auto, resident budget 12 GiB, ram-keep 6 GiB, conversation cache off, prefill chunk 3072, PLE I/O direct, MTP off, CPU vision with four threads and 1024 image tokens.** The context roster offered to consumers is 64K, 80K, 128K, 160K, 200K, 256K, 300K and 384K, all ceilings on the one engine and the one pool. The practical concurrency rule is that the sum of distinct-prefix tokens across live sessions stays under 524,288: 384K plus 128K fits, 384K plus 160K does not.

What this box cannot do is a 768K pool. It is not a tuning problem: 786,432 cells need more page-locked host memory than 31 GB of RAM can give without swap, and the engine's alternative is reading experts off the SSD on every long request. On 31 GB the honest ceiling is a 512K pool with a 384K session.

## Addendum, same day: the full acceptance suite, and one cell that reads differently than expected

The suite was re-run end to end against the final router build. Eleven of twelve cells pass as written. The twelfth is instructive rather than broken.

| test | result |
|---|---|
| streaming text, streaming tool call | pass |
| CPU vision (document, panel screenshot) | pass |
| 8K / 128K / 375K recall | pass |
| prefix reuse | **131,124 of 131,128 prompt tokens reused, but 46.62 s warm** (against 0.72 s warm in the earlier run) |
| four concurrent sessions | pass, 146 s |
| pool exhaustion (two 384K at once) | pass: one served, one refused 503 with occupancy numbers, no raw engine error reached the client |
| over-ceiling prompt (420K) | pass: 400 naming the real token count |
| rollback to the 27B and back | pass |

The prefix-reuse cell ran immediately after a 384K recall and a four-session test, so the pool was already holding most of its 524,288 cells. The router's admission queue then did exactly what it is designed to do: it waited its full 45 s for room before letting the request through, and the engine still reused 131,124 of the 131,128 tokens. **Warm latency is a function of pool crowding, not only of prefix reuse.** The reuse number is the honest measure of CoW; the warm wall time is only meaningful on a quiet pool, where this deployment measures 0.72 s. A capacity rule that quotes 0.7 s warm reuse without saying the pool was empty is quoting the best case as the contract.
