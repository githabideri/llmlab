# 2026-12-20 — Qwen4 (BD775i): what the "shared KV pool" actually is on this node, and what two concurrent 1M-class sessions really do

**Date:** 2026-12-20 · **Node:** the BD775i node (96 GiB DDR5, RTX 3060 12 GB) · **Engine:** Strata q4-lite 0.1.84 (v0.2.34) · **Status:** definitive; corrects the pool attribution in the two earlier 12-20 reports and in the [Qwen4 model card](../models/qwen4-35b-a3b.md)

**Goal:** The 0.1.84 upgrade and the conversation-cache work had described this node as running "a 2M-cell shared KV pool with prefix CoW (~24 GiB of shared RAM)". This report resolves, with the 0.1.84 source plus live process inspection, exactly which KV memory exists on the node, what is shared, what is private, and what the two active concurrent sessions do when they arrive together.

## Setup

Production shape at test time (the 12-20 afternoon decision): `--max-context 1048576 --kv int8 --kv-resident 20480 --batch 2 --batch-groups 1`, 40 GiB conversation cache (8 slots, 8 GiB minimum-free admission), MTP off, `STRATA_SHARED_KV_POOL=1 STRATA_SHARED_KV_CELLS=2097152 STRATA_PREFIX_COW=1` in the unit environment. For comparison, the secondary GPU server (dual RTX 3060) runs the same engine with `--kv-resident 0 --batch 4` and a 524,288-cell pool.

## 1. The pool gate: the environment variables are inert on this node

The 0.1.84 source (v0.2.34) decides at startup whether to create the shared pool in `engine/src/program/generate.cpp`:

```cpp
const bool shared_kv_want = (strata::core::shared_kv_pool_enabled() || kqp_skv_default)
    && o.serve && o.batch >= 2 && o.kv_resident <= 0
    && !strata::core::qsa_kv_elastic() && !split_same && g.n_qsa_layers() > 0;
```

The gate requires **`kv_resident <= 0`**. This node runs `--kv-resident 20480` (the 0.1.84 streaming minimum: the 20K hot window in VRAM), so `shared_kv_want` is false and the pool is **never created** — silently (the `WARNING: STRATA_SHARED_KV_POOL=1 disabled (...)` line is only printed when the gate passes and arena creation fails; here creation is not even attempted). The same `kv_resident <= 0` condition guards the RTX-30 automatic default that would set the two environment variables by itself.

The gate is not the only lock. The arena itself is a **GPU allocation**: `shared_kv_create_arena()` in `engine/src/core/shared_kv_pool.cpp` does a single `cudaMalloc` of the whole paged arena (page size 4 tokens for QSA KV). At INT8 that is ~2.3 GiB per QSA layer: the 2,097,152-cell (2M-token) pool would be **~22.8 GiB of VRAM** — it cannot co-exist with the weights, the two slot sessions and the expert cache on a 12 GB card under any configuration. The secondary GPU server's 524,288-cell pool is ~5.7 GiB of VRAM, which is the size that fits there; its `--kv-resident 0` passes the gate, and its prefix CoW behaviour is the measured one (131,124/131,128 tokens reused across a repeated 128K turn; four slots holding more tokens than the pool contains).

So, precisely: **on the BD775i node the three pool environment variables are set but do nothing.** No shared KV pool exists in this process, in VRAM or in RAM. (The variables stay in the unit because the 0.1.76→0.1.84 upgrade was the vehicle that introduced the features, and removing them is a cosmetic change with no runtime effect; see the node's runtime notes.)

## 2. What the "~24 GiB of shared memory" actually is

The engine's own startup census (0.1.84, this exact config):

```
KV streaming: 20480 of 1048576 cells per QSA layer in VRAM, the K/V in 10.31 GiB of pinned RAM
--batch 2: a slot's K/V takes 10.31 GiB of pinned RAM, 66.5 GiB are available and the
engine still loads 56.2 GiB (the experts' arena, the conversation cache's
--conversation-cache-mib): only 0 slots would keep 8 GiB free, and the system may end
the engine when memory runs out. All 2 are carved as asked; ... STRATA_SLOT_RAM_RESERVE_GIB=<GiB>
carves only the slots that leave that much free
```

and the live process (`/proc/<pid>/smaps`, engine 0.1.84 at rest after the tests below):

| Region (per `/proc` accounting) | Size | What it is | Shared? |
|---|---|---|---|
| Two anonymous page-locked arenas (driver VMM, shown as `/dev/zero` shared mappings) | **2 × 10.31 GiB** | the full 1M KV of each batch slot, INT8, mlocked, committed on touch | **no — one private arena per slot** |
| One page-locked arena (driver VMM) | 12.0 GiB | the expert-cache complement (the experts the GPU cache does not hold, pinned for the decode read) | no |
| File-backed mmap, mlocked | 10.7 GiB | the 160M-row engram/PLE table (locked from the model file) | no (one process) |
| File page cache | ~11.3 GiB touched | the GGUF weight shards, read in place | kernel page cache, private to the process's reads |
| Anonymous (grows on use) | up to 40 GiB | the conversation cache (parked conversations) | no |

What `free` reports as "shared" on this node (14.5-24 GiB through the day, 43 GiB by evening) is a **resident** number, and it must be distinguished from the **mapped** sizes of the arenas above - my first draft of this report conflated the two ("2 x 10.31 + 12 = 24" was not arithmetic over the same quantity: 32.62 GiB was the *mapped* size of the VMM regions at window time, while the 24 GiB in `free` is the *resident physical* fraction of those regions at that moment). Measured per region from `/proc/<pid>/smaps` (evening, after the 1M-class traffic: the VMM region had grown to 43.64 GiB mapped **and** resident; the whole process maps 112.6 GiB with 86.0 GiB resident):

| Region | Mapped | Resident |
|---|---|---|
| `/dev/zero` VMM: the slots' KV arenas + the expert-cache complement (driver VMM, file-backed, page-locked when touched) | 43.64 GiB | 43.64 GiB (fully touched) |
| Anonymous, incl. the 40 GiB conversation-cache arena (committed on use) | 27.07 GiB | 10.93 GiB |
| GGUF model files (demand-paged) | 18.55 GiB | 9.31 GiB |
| PLE table (file, `mlock`-ed) | 10.73 GiB | 10.73 GiB |
| Binary, driver, stacks | ~1.0 GiB | ~0.2 GiB |

Three points: (a) `free`'s shared column is the kernel's accounting of those VMM `/dev/zero (deleted)` mappings - it counts **resident pages**, so it moves with usage (24 at window time, 43.6 in the evening) and can never equal the mapped total; (b) the regions are **not a single object**: the two slots' KV arenas and the expert complement are separate allocations, no page is shared between the two slots, and nothing is shared between processes; (c) the arenas **grow with the conversations** that use them - they are committed chunks that follow demand, not a fixed-size pool.

What *is* real and measured here is the engine's **in-process prefix cache**: a conversation re-sent to the same engine reuses its already-computed KV (130,690/130,694 tokens reused, 85.5 s → 0.53 s; the tests below show `reused: 16384` on same-corpus prompts). That cache is per-process and independent of the pool; it is what the 0.1.84 upgrade's user-visible re-send speedup came from.

## 3. The five layers, stated once

| Layer | Size on this node | Location | Lifetime |
|---|---|---|---|
| 1. Active concurrent sessions | **2** (batch 2) | one 1.78 GiB slot session each in VRAM | while a conversation is being served |
| 2. Per-session KV, full context | 10.31 GiB per 1M session (INT8, ~10.3 KB/token across the 10 QSA layers) | pinned host RAM, one arena per slot | as long as the session lives (parked = moved to layer 5) |
| 3. Hot KV window | 20,480 tokens per QSA layer | VRAM (part of the slot's 1.78 GiB) | refreshed while the session is active |
| 4. Model weights | 10.7 GiB PLE table (locked file mmap) + 12 GiB expert complement (page-locked) + the rest file-cache | RAM | for the life of the engine |
| 5. Parked conversation cache | up to 40 GiB (8 slots, 8 GiB minimum-free admission, no SSD spill) | RAM | across engine requests; a ceiling, not a reservation (~16-20 GiB measured with 6-8 parked 128K-312K conversations) |

There is no layer-0 shared pool on this node (see §1). The numbers in the two earlier 12-20 reports that described "~24 GiB pool" or "the pool is the physical backing" referred to the regions in this table misread as one object.

## 4. What two concurrent 1M-class sessions actually do (measured today)

Two live runs against the production endpoint (no restart, no config change), each firing two requests simultaneously at 127.0.0.1:8095, 768 generated tokens each, streaming:

| Run | Prompts (measured) | Prefills | Decodes | Outcome |
|---|---|---|---|---|
| A | 298,234 + 284,034 tokens | 255.2 s + 219.2 s, **one at a time** | 48.4 t/s (solo) + 13.7 t/s (while the other's prefill ran) | decode phases did not overlap |
| B | 137,647 + 124,854 tokens | 101.0 s + 73.3 s, **one at a time** | 53.3 t/s (solo) + 14.8 t/s (while the other's prefill ran) | decode phases did not overlap |

Findings:

1. **Both requests are admitted at once** (`running: 2` in the engine dashboard the whole time); batch 2 means two sessions live concurrently, not two at a time.
2. **Large prefills are serialized**: the second prompt's prefill starts when the first one finishes, not when both arrive. Both run at (nearly) solo prefill speed (1,360-1,700 t/s), so two ~130K prompts cost ~3 min end-to-end, not ~90 s. The likely mechanism is the engine's single prompt-path lend region (one shared expert-staging area for prompt computation), but that is an inference, not something the source states.
3. **A decode degrades to ~14-15 t/s while the other slot's prefill runs** (vs 48-53 t/s solo) — the prefill saturates the CPU/PCIe path the decode shares.
4. **True dual decode** (both slots generating at the same time) requires the two prefills to finish at the same moment, which my size-mismatched prompts never produced. It was measured in the afternoon dual window instead: two concurrent 128K/64K conversations, **7.7 s of overlapping streaming at 53.0 and 64.4 t/s per stream** (engine log), and two 256K-class conversations answering fully. Aggregate concurrent decode throughput is therefore bounded by the sum of the per-stream rates, ~105-130 t/s, in the overlap window.
5. **SSE delivery under `--batch-groups 1` is coarse:** in run A the streaming responses carried no per-token deltas to the clients (0 content chunks) even though the engine generated 768 tokens each; in run B the deltas arrived in coarse batches (329 chunks for 768 tokens, ~2.4 tokens/chunk). Clients that depend on fine-grained streaming should treat this engine shape as near-batch delivery for large prompts.
6. **Parked and active coexist:** through both runs the conversation cache held 1 → 6 parked conversations (4.2 → 19.8 GiB of the 40 GiB) with **zero evictions**, while two active sessions were served. The 8 GiB minimum-free admission never tripped; system RAM peaked at ~77 of 92 GiB, no swap, PSI full 0.00.

## 5. The 1M capability, stated precisely

| Claim | State |
|---|---|
| One 1M session (1,020,766-token prompt) prefills and decodes | **measured**: 833.6 t/s prefill (~20 min), 42.3 t/s decode (batch 2, MTP off); planted fact at the 1M mark recalled |
| Two 1M slots are allocated by the engine | **measured at load**: each carves 10.31 GiB pinned RAM (20.6 GiB total), 1.78 GiB VRAM each; the engine's census and the process both show it |
| Two 1M sessions populated *simultaneously* | **not tested** (the two concurrent runs above went to 138K/298K; a dual-1M run is ~40 min of prefill and was deliberately not done) — the memory arithmetic fits (20.6 GiB KV + 56 GiB engine load + 8 GiB floor < 92 GiB), but "fits on paper" is not "tested" |
| Context past 262,144 tokens - the engine's "trained context" | The owner's correction (12-20 evening) splits three distinct claims. **(1) The model's native context is 1M, officially:** the release config for `Qwen4-35B-A3B` (Hugging Face, verified live 12-20) carries `max_position_embeddings: 1048576`, `rope_type: "default"`, `rope_theta: 10000000` (architecture `Qwen4MoeForConditionalGeneration`), and the official model card states native 1M. **(2) The engine's 262,144 is a metadata fallback, not a model boundary:** Strata's rope configuration takes its "trained context" (`rope.orig_ctx`) from the model file; our GGUF shards carry no rope/context metadata (`kv=0` in the GGUF meta), so the loader falls back to the Qwen family default (`context_length 262144` - the source's own test case, `engine/src/split/tools/rope_test.cpp`: "no keys, context_length 262144"). It read what the file *does* carry (base 1e7, 64 rotated dims - matching the official `rope_theta`). The warning "1M is past the model's trained context of 262144" is the engine comparing our `--max-context` against its own fallback. The 1M window therefore runs with **no rope scaling** - which is the right state, because the model was trained with the plain rotation (`rope_type: default`), so the native rotation *is* the trained rotation. **(3) Owner decision: do not enable YaRN** - it would be an extrapolation correction applied to a window the model never learned to scale, and the number it would "fix" is an engine artifact. The clean fix for the warning itself is to give the GGUF its proper rope metadata (trained 1M) the next time the model files are touched - a data fix, no scaling. **(4) Quality between ~256K and 1M is the genuinely open question:** batteries ran at 256K and below (all passed); one 1M recall test (planted fact at the 1M mark) passed; no battery at 262K-1M depth. If degradation ever shows up in that band, that is a measured model behavior to investigate (a deliberate, benchmarked YaRN run in a research slot would be the controlled experiment) - never a silent production change |
| Parked conversations + two active sessions | **measured** (run A/B above; also the second-window 3×256K + 512K) |

The 8 GiB "minimum free" figure in the load warning is a **RAM admission floor** (`--conversation-cache-min-free-mib 8192`): the engine refuses to park a conversation when parking would drop the machine below 8 GiB of free RAM, and the load-time warning is its worst-case arithmetic (two full 1M slots + the full 56 GiB engine load would leave 0). It is not a disk constraint, and it is a ceiling on parking, not a reservation: actual usage is committed on demand. The lever `STRATA_SLOT_RAM_RESERVE_GIB` exists to carve fewer slots than asked if that worst case ever becomes real.

## 6. The hub's "ctx" number is recent load, not a limit

The llm-hub's context display reads the engine's dashboard and shows **the deepest prompt in flight or among the last five completed requests** (engine-reported `prompt_tokens`; `llm-hub.py` `__engine_json_ctx`). A "ctx 312k" reading means "a 312,429-token conversation was just served here" — on this node that was a real long session (312,429 in, 60 out, 247 s prefill; 284,064 in, 155 out, 222 s prefill, both the afternoon of this report) that is now parked in the conversation cache. It is not the context limit (1,048,576 configured and natively trained per the official release config; 262,144 is the engine's metadata fallback, not a boundary - see §5). Because the figure includes *completed* requests, it does not represent live occupancy - the display is labelled "recent max prompt" accordingly, with that definition in its tooltip.

## 7. Performance table (current production shape: batch 2, MTP off, 1M, INT8 KV, 20K hot)

| Test | Result | Source |
|---|---|---|
| Single-stream decode | 8K: 55.8 · 128K: 59.0 · 256K: 59.0 · 1M: 42.3 t/s | 12-20 battery (batch 2, MTP off) |
| Single-stream decode (historical batch 1) | 49.9 / 63.1 / 64.3 / — t/s (MTP off) · 50.0 / 68.9 / 85.9 / 62.0 t/s (MTP-3) | 12-20 battery |
| Prefill, warm expert tier | 8K: 1,618-2,112 · 128K: 1,560-1,944 · 256K: 1,376-1,670 · 142K: 1,466-1,528 · 1M: 833.6 t/s | 12-20 battery + dual window |
| Prefill, first after engine start (cold tier) | 142K: 225-249 s (~570 t/s), one-time per start | dual window |
| TTFT cold vs warm | 142K: 225-249 s cold vs 93-97 s warm | dual window |
| Concurrent, two ~130K, 768 each | prefills 73.3 s + 101.0 s (serialized); decode 53.3 t/s solo, 14.8 t/s under the other's prefill; no decode overlap | this report, run B |
| Concurrent, two ~290K, 768 each | prefills 219.2 s + 255.2 s (serialized); decode 48.4 t/s solo, 13.7 t/s under the other's prefill | this report, run A |
| Concurrent decode overlap (true dual) | 7.7 s of simultaneous streaming at 53.0 + 64.4 t/s per stream (aggregate ~117 t/s) | dual window |
| Parked-restore | 0.53-0.97 s continuation · 2.0 s re-send · 3.71 s return-after-interleave | second-window campaign |
| QFN comparison (same node, 0.1.62, dual 256K) | 47.8 / 48.2 t/s per stream simultaneous | 2026-12-16 QFN dual report |

## 8. What stays unverified

- Two 1M sessions populated simultaneously (memory fits per the census; not run).
- Full 40 GiB conversation-cache saturation (8 × 1M-class parked).
- 1M-class parked-restore (parked and restored at 1M depth).
- Quality between 262K and 1M - the engine's fallback boundary (the model's official window is 1M; the band is unmeasured, one planted fact only, no rope scaling active).
- The 312K/284K afternoon clients' identities (the engine dashboard does not record client identity; they are parked in the cache, not on disk).

**Superseded:** the pool attributions in [2026-12-20-bd775i-qwen4-0.1.84-upgrade-1m-pool-cow](2026-12-20-bd775i-qwen4-0.1.84-upgrade-1m-pool-cow.md) and [2026-12-20-bd775i-qwen4-dual-concurrency-batch2](2026-12-20-bd775i-qwen4-dual-concurrency-batch2.md) as described in this report. The conversation-cache mechanics of [2026-12-20-bd775i-qwen4-conversation-cache-40gib](2026-12-20-bd775i-qwen4-conversation-cache-40gib.md) are unaffected (the cache is independent of the pool).

---

## Addendum - owner corrections (2026-12-20 evening)

Three corrections, applied in place above and recorded here for the audit trail:

1. **Qwen4 is natively 1M.** The official release config (`max_position_embeddings: 1048576`, `rope_theta: 10000000`, `rope_type: "default"`) and the official model card establish the native window. The 262K in Strata's warning is the engine's fallback for a model file without rope metadata (source-confirmed: the Qwen family default `context_length 262144`, applied when the file carries no keys; the file's base 1e7 and 64 rotated dims were read correctly). **YaRN is explicitly not to be enabled** - with `rope_type: default` the trained rotation is the plain one, and scaling it risks degrading quality to "satisfy" an engine artifact. The three notions are now kept separate everywhere: the model's native context (1M, official), the engine's reported metadata (262K, fallback), and our own quality validation (256K+ batteries; 1M one recall test; the band between unmeasured).
2. **Mapped vs resident.** The first draft attributed "24 GiB of shared" to 2 x 10.31 + 12 GiB, which sums to 32.62 GiB - that was the *mapped* size of the VMM regions at window time; the 24 GiB in `free` is the *resident physical* fraction at that moment. They are different quantities of different things and neither equals the other (the evening measurement: 43.64 GiB mapped and resident, after a day of 1M-class traffic grew the arenas; whole process 112.62 mapped / 86.02 resident). §2 now states the distinction with the per-region table.
3. **The hub cell is "recent max prompt"**, not "ctx now": the value includes *completed* requests, so it is a measure of recent load, not of live occupancy.

Also from the owner's closing note: the three inert shared-pool environment variables are to be removed in the next regularly scheduled config change (not now - no restarts today), and the next direction of interest for this machine is **llamAmpere** (genuine shared-KV allocation, up to 4 concurrent sessions, separate RAM conversation caching), whose open problem is efficient host-backed 8-bit KV paging.
