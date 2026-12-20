# Qwen4-35B-A3B

**Model:** Qwen4-35B-A3B — Qwen's 35B-total / ~3B-active MoE (256 experts per layer: 8 routed + 1 shared, expert dim 512) over 40 blocks, of which 30 are recurrent Gated-DeltaNet (zero KV, context-free) and 10 carry Qwen Sparse Attention (Q 16 / KV 2 heads, dim 256, MQA indexer, the only layers that grow a KV cache: ~10.3 KB/token INT8). On top: a 20.5B-parameter n-gram **engram/PLE** table (160M slots, 128-dim, ~4-bit quant; each token reads 16 rows) and a 2B MTP head (one block, multi-step). Multimodal in (text + image + video), text out. Apache 2.0, released 2026-12-03. **1,048,576-token context window** per the release (4× the 262,144-token trained window the engine treats as its reference — the local GGUF shards carry no KV metadata to verify against, so past 262K the 1M window is an extrapolation the engine warns about, run without rope scaling; see the 12-20 forensics). The recurrent layers make long context nearly free; the QSA layers stay small. Direct successor of Qwen3.6-35B-A3B — the deltas are the attention block in the 10 full-attention layers, the engram table, and the 4× longer window.

**Tested quantization:** Unsloth `UD-IQ4_XS` (20.5 GB) + independently quantized engram `IQ4_NL` (11.5 GB) + MTP head (Q5_K/Q8_0), ~35.7 GB on disk. Strata reads the official GGUF as `qwen4exp` geometry (hidden 2048, 40 trunk blocks + 41st MTP block, 30 GDN + 10 QSA).

**Status:** ✅ **Served on two nodes.** (1) The BD775i node — **boot-resident default**, unit `qwen4-serve`, port 8095, fronted by the node's mux on 8080 (canonical id). Strata q4-lite 0.1.84 (since 2026-12-20; 0.1.76 before), **1M window** (20K hot INT8 KV in VRAM per slot, the rest in a private 10.31 GiB pinned arena per slot; the shared-pool env vars are set but inert here — see config note), **batch 2 (two concurrent sessions)**, MTP off (see config note), `effort high` default, thinking on. Text-only on this node (no mmproj; the second node is the estate's Qwen4 vision face). Registered in the pi-web registry as a personal-eval lane (base + 64k/128k/256k/512k preset rows) and in llm-hub (decision changed 2026-12-20: the row got a full model hint). Since 2026-12-08. (2) The secondary GPU server (dual RTX 3060) — **boot-resident card default** since 2026-12-19, Strata q4-lite 0.1.84, **524,288-cell shared INT8 pool active (kv-resident 0), prefix CoW measured**, 393,216 max session, MTP off, CPU vision, hub-registered. See the second-deployment section below.

---

## Production config (live since 2026-12-08; re-verified 2026-12-13)

**Hardware:** the BD775i node — Ryzen 7 7745HX (8C/16T), RTX 3060 12 GB, **96 GB DDR5 dual-channel (2×48 GiB, 5200 MT/s) since 2026-12-13** (single-channel 1×48 before that), 512 GB NVMe, NixOS 26.11. [Hardware profile](../docs/hardware/bd775i.md).

**Engine:** Strata q4-lite **0.1.84** (CUDA 13 prebuilt, upgraded 2026-12-20 from 0.1.76 — the first released engine line with the Qwen4 hybrid main-engine path; 0.1.84 also ships the shared-KV-pool / prefix-CoW features, which are *active* on the secondary GPU server (kv-resident 0) and *inert on this node* — see the config note). The deployment runs the released prebuilt, re-linked against the OS driver and hash-pinned: since 12-20 it is the **identical hash set as the second deployment** (the v0.2.34 release, sha256 + md5-verified against that node), so the 12-13 "prebuilt exception" note in [docs/strata.md](../docs/strata.md) is resolved. Vision is not wired on this node (no mmproj present; the secondary GPU server carries it).

**Config (2026-12-20 shape):** `1048576` max context (the release window; the engine's own warning names **262,144** as the trained context and 1M as an extrapolation without rope scaling — one planted fact at the 1M mark is recalled, quality past 262K is unverified) · INT8 KV with `kv-resident 20480` (the 0.1.84 streaming minimum; the 20K hot window lives in VRAM, the rest streams from **this slot's private 10.31 GiB pinned-RAM arena** — each of the two batch slots has its own; there is no shared KV pool on this node: the engine gates the pool on `kv_resident <= 0` and the arena is a single GPU-VRAM allocation (~22.8 GiB for 2M cells INT8) that cannot fit a 12 GB card, so the `STRATA_SHARED_KV_POOL=1 / STRATA_SHARED_KV_CELLS=2097152 / STRATA_PREFIX_COW=1` env vars in the unit are inert — the "~24 GiB of shared memory" `free` shows is the two 10.31 GiB slot arenas plus the 12 GiB page-locked expert complement, a driver-VMM accounting artifact, one per slot; the measured re-send speedup is the engine's **in-process** prefix cache, which reproduces with all three env vars unset — [forensics report](../reports/2026-12-20-bd775i-qwen4-kv-allocation-forensics.md)) · **40 GiB conversation cache, 8 slots, 8 GiB minimum-free admission (a RAM floor, not a disk one), no SSD spilling** (the node's multi-conversation warmth budget; a ceiling, not a reservation — 6-8 parked 128K-312K conversations cost ~16-20 GiB real RAM) · **batch 2, batch-groups 1** (two concurrent sessions; large prefills run one at a time, a decode drops to ~14-15 t/s while the other slot's prefill runs, true dual decode was measured 53-64 t/s per stream in the dual window) · **MTP off** — under batch 2 it accepted drafts 79-80% but cut prefill ~6× (128K: 95 s → 593 s) for a 12-19% decode gain, so the node's prefill-heavy multi-conversation use loses more than it gains (on batch 1 the same engine made MTP a prefill *gain*; the interaction is batch-mode-specific). The 0.1.76-era mtp-rt component (version 1) is still accepted as-is by 0.1.84, so re-enabling MTP is a config edit, not a rebuild. · `effort high` default · thinking on · `vram-reserve 512` · expert-cache auto · prefill chunk 4096.

## Measured

Context ladder, decode t/s (the 12-13 column is the 96 GB re-bench; the 12-08 column ran on 48 GB single-channel):

| Prompt | Prefill 12-13 | Decode 12-13 | Decode 12-08 | MTP accepted (12-13) |
|---|---|---|---|---|
| 3.3K | 2,147 | 96.9 | ~95 | 28/37 |
| 13K | 2,186 | 92.2 | ~95 | 26/44 |
| 52K | 2,099 | 93.9 | ~90 | 28/42 |
| 105K | 1,876 | 91.9 | ~90 | 27/40 |
| 210K | 1,592 | 95.7 | ~85-90 | 32/40 |
| 256K (baseline) | — | 85-100 flat | 85-100 | 60-75% |

Decode is **flat from 4K to 210K** — the 3B-active core plus 30/40 recurrent layers make per-token cost that of a small dense model, and only 10 layers accumulate KV. MTP acceptance runs 60-75% (27-40 of 36-54 per window) and contributes a meaningful share of the rate, though a clean MTP-off baseline is still blocked by a serve quirk (below). **The 96 GB re-bench is unchanged within noise** — this deployment's decode is not host-RAM-bandwidth-bound; the second SO-DIMM's beneficiaries are the host-KV / arena-streaming shapes on the same node, not this one.

**Why it is fast (measured 2026-12-08, non-disruptive probe around a live decode):** VRAM flat ~11.3 GB through decode (nothing spills); the 16.25 GiB routed experts sit in *anonymous* RAM (copied out of the GGUF at load, `mlocked = 0`, no per-token faults); the 10.7 GiB engram is the only file-backed block (reclaimable mmap); over a full 210K-context window the measured actual NVMe read was **1 MB** (expert-cache hit 96.9%, +0.1% of routed experts over PCIe); the PCIe link runs Gen4 x16 under load and downclocks to Gen1 only when fully idle (a power state, not degradation); GPU power 12 W idle → 36-82 W in decode, ~159 W spike in prefill, well under the 170 W cap. No wall-plug meter on the node yet, so no energy figure.

## Memory model (measured 2026-12-08 at 256K)

~35 GiB process RSS = 16.25 GiB routed experts (anon) + ~2.8 GiB dense/attention + ~0.9 GiB MTP head (anon) + 10.7 GiB engram (file-backed) + 2.58 GiB pinned KV at 256K. Address space is reserved eagerly for the full `--max-context` and committed on touch.

**The 1M prediction (now validated 2026-12-20):** the hypothesis above — that at 96 GB a 1,048,576-token context is a fully-resident stable profile — was validated by the 0.1.84 upgrade: a 1,020,766-token prompt prefills at 833.6 t/s (~20 min), the planted fact at the 1M mark is recalled, and the KV lives in the slot's **private 10.31 GiB pinned arena** (two slots = 20.6 GiB; not a shared pool) with the 20K hot window in VRAM; decode at 1M is 42.3 t/s (batch 2, MTP off). The remaining cost is time-to-first-token, not memory. See the 12-20 measured table and the forensics report below.

## Measured — 2026-12-20 (engine 0.1.84, 1M, the current production shape)

Planted-fact recall cells, INT8 KV, prefill chunk 4096, 96 GB node (no shared pool active on this node — see config):

| Prompt | Prefill t/s | Decode t/s (batch 2, MTP off) | Decode t/s (batch 1, MTP off) | Decode t/s (batch 1, MTP-3) | MTP accepted |
|---|---|---|---|---|---|
| 8K | 1,618-2,112 | 55.8 | 49.9 | 50.0 | 11/17 |
| 128K | 1,560-1,944 | 59.0 | 63.1 | 68.9 | 19/25 |
| 256K | 1,376-1,670 | 59.0 | 64.3 | **85.9** | 18/23 |
| **1M (1,020,766)** | 833.6 (MTP off) / 964.5 (MTP on; ~18-20 min wall) | 42.3 | — | 62.0 | — |

## Measured — 2026-12-20 afternoon (batch 2, MTP off — the current production shape)

| Test | Result |
|---|---|
| Two concurrent 400-token generations | 7.7 s of overlapping streaming, both at solo rates (engine log: 172 tokens @ 53.0 t/s, 170 @ 64.4 t/s) |
| 142K cold prefill, warm expert tier | 93-97 s (1466-1528 t/s; batch 1 ran 1600-2100 at 128K) |
| 142K first cold prefill after an engine start | 225-249 s (≈ 570 t/s; the expert-tier warming cost, paid once per start) |
| MTP on, same dual shape | 222 tokens @ 63.8 / 221 @ 72.3 t/s, drafts accepted 80.4% / 78.9%; prefill 510.5 s / 592.7 s for the same 142K |
| Memory at load | VRAM 11187/12288 MiB (MTP variant +252 MiB); RAM 65/92 GiB used, ~44 GiB shared (pool + cache), 26 GiB free, PSI full 0.00, no swap |
| 142K conversation re-sent | 2.0 s (in-process prefix cache hit) |

The 2×512K fallback from the window's brief was not needed: two 1M slots fit (each carves ~10.3 GiB pinned RAM) with the 8 GiB admission floor keeping headroom, and the 1M session capability is retained. Engine findings from this window: `--batch` hard-disables the adaptive expert prefetch (the env var is ignored while batch is set — the warm-tier prefill above is with it disabled, and lands within ~10% of batch 1), and the MTP×batch prefill interaction above. Downtime 13:02-14:23 (81 min, over the 15-25 min target: three client-side test-script crashes and the MTP environment investigation; the engine itself loaded in 25-35 s every time). [Report](../reports/2026-12-20-bd775i-qwen4-dual-concurrency-batch2.md).

Prefill decays superlinearly with depth (1.6-2.1K at 8-256K → 833 at 1M). The 0.1.76 12-13/12-08 tables above stay as the historical record for that engine (92-97 t/s at 4-210K, MTP-3). **Prefix reuse measured 12-20:** a 128K conversation re-sent after the first turn = 85.5 s cold → **0.53 s warm** (130,690/130,694 prompt tokens reused) — and a control run with all three pool env vars unset reproduces 68.1 s → 0.54 s. That control is now explained exactly, not just by elimination: the pool is gated off on this node (`kv_resident > 0`), so there was never a pool to turn off — the re-send speedup is entirely the engine's in-process prefix cache. Two 256K-class sessions decode concurrently under batch 2 (both answers correct, 278 s total wall). VRAM ~11.2-11.4 GiB of 12 GB across all shapes; the RAM picture is the five-layer table in the forensics report (two 10.31 GiB private slot arenas, 12 GiB page-locked expert complement, 10.7 GiB locked PLE table, the 40 GiB conversation-cache ceiling holding ~10-20 GiB in practice).

## Measured — 2026-12-20 (forensics closeout: concurrency at larger prompts, current production shape)

Two simultaneous requests per run, 768 generated tokens each, against the running production endpoint (no restart):

| Run | Prompts | Prefills (one at a time) | Decode | Decodes overlapped? |
|---|---|---|---|---|
| 2 × ~290K | 298,234 + 284,034 | 255.2 s + 219.2 s | 48.4 t/s solo · 13.7 t/s under the other's prefill | no |
| 2 × ~130K | 137,647 + 124,854 | 101.0 s + 73.3 s | 53.3 t/s solo · 14.8 t/s under the other's prefill | no |

Large prefills are serialized (the second starts when the first finishes; both run at nearly solo speed); a decode degrades to ~14-15 t/s while the other slot's prefill runs; true dual decode requires the prefills to finish together (measured in the dual window above: 7.7 s overlap, 53.0/64.4 t/s per stream). SSE delivery under batch-groups 1 is coarse for large prompts (one run carried no per-token deltas to the client, the other ~2.4 tokens/chunk). Through both runs the conversation cache held 1-6 parked conversations (4.2-19.8 GiB) with zero evictions while two active sessions were served. [Report](../reports/2026-12-20-bd775i-qwen4-kv-allocation-forensics.md).

## Second deployment: the secondary GPU server (dual RTX 3060), since 2026-12-19

**Hardware:** the secondary GPU server — i5-7400 (4C/4T), 31 GB DDR4, two RTX 3060 12 GB (one CPU x16, one chipset x4-class via riser), no P2P, single 465 GB SATA SSD. [Hardware profile](../docs/hardware/secondary-gpu-server.md).

**Engine:** Strata q4-lite **0.1.84** (CUDA 13 prebuilt, hash-pinned, auto-update off) behind the box's model mux; the engine API is keyed and reachable only through the mux.

**Config (the benchmarked shape, verified by reading the engine's own argv):** `--max-context 393216` · `--kv int8` · `STRATA_SHARED_KV_POOL=1` with `STRATA_SHARED_KV_CELLS=524288` and `STRATA_PREFIX_COW=1` · `--batch 4 --batch-groups 1` · `--layer-split auto` · `--expert-cache auto` · `--resident-budget-gib 12 --ram-keep-gib 6` · `--conversation-cache-mib 0` · `--prefill 3072` · `--ple-io direct` · `--vram-reserve-mib 512` · **MTP off** (`--spec 2 --suffix-draft 0 --lookup-max-t 0`) · vision on the CPU (`strata-vision`, `mmproj-BF16.gguf`, 4 threads, 1024 image tokens).

**Measured (2026-12-19, identical tokenized prompts):**

| Prompt | Cold wall | Prefill t/s | Decode t/s |
|---|---|---|---|
| 8K | 5.63 s | 2,095 | 40.1 |
| 128K | 51.73 s | 2,572 | 55.7 |
| 256K | 113.37 s | 2,333 | 52.6 |
| 375K | 181.04 s | 2,134 | 51.6 |
| 128K warm (prefix reuse) | 0.74 s | — | 52.8 |

Four concurrent sessions (128+64+32+16K) complete in 146 s with all four answers correct; a 375K and a 128K session together in 332 s; 131,124 of 131,128 prompt tokens reused on a repeated 128K turn. 6,059 of the model's 10,240 experts stay on the cards, the rest in host RAM, **zero expert bytes read from the SSD in any request, and no swap written during a 20-minute benchmark arm**. Vision: a 1000x700 document costs 719 prompt tokens and reads correctly, a 1280x800 panel 1,045 tokens and reads correctly; 20.3 s and 33.6 s cold, 3.2 s and 3.4 s warm.

**Why this shape and not a bigger pool:** host RAM is the binding resource, not VRAM. At 655,360 cells the box wrote 2.74 GB to swap during the same benchmark; at 786,432 it read 17-20 MB of experts per long request off the SSD with the expert hit rate falling to 0.95 and swap peaking at 5.37 GB, and it was 13 % slower at 375K. The engine's own note for the 768K shape was `0.24 GiB really free for a 11.02 GiB page-locked complement`. On 31 GB of RAM the honest ceiling is a 512K pool with a 384K session. **MTP is off because it is a net loss here:** the draft layer costs 1,188 MiB of VRAM the expert cache then cannot use, decode rises 11-16 %, prefill falls 26 %, and cold 128K wall time gets worse (62.6 s against 51.8 s).

**Consumer contract:** one engine, one pool. The context presets offered (64K, 80K, 128K, 160K, 200K, 256K, 300K, 384K) are client-side ceilings, not reservations. Cells are tokens, and the shared pool must cover the **sum** of live sessions, so 384K plus 128K fits and 384K plus 160K does not; identical prefixes share physical pages (prefix CoW), which is why the sum of tokens held by the four slots can exceed the pool. Pool exhaustion is handled at the mux: queue up to 45 s for room, then let the engine decide, and translate the engine's `shared_kv_pool: out of physical pages` into a structured 503 carrying the occupancy numbers. A prompt over the session ceiling gets a 400 naming its real token count. **Nothing is ever truncated.** Full deployment detail and the pool ladder: [2026-12-19 report](../reports/2026-12-19-qwen4-dual3060-deployment.md).

## Known issues

- **MTP-off via the 0.1.76 serve was broken** (`qwen4_mtp_mode=off` triggered a plain-spec reconfig that fell back to a 32K shape and the engine never became servable). **The 0.1.84 upgrade removed this quirk:** the 12-20 MTP-off shapes (no `drafting` key / lookup drafting only) load and serve normally — the clean off-baseline is no longer blocked. The 0.1.84 MTP on/off is config-driven (`drafting: mtp` + the qwen4_mtp component path). The serve also prints its "ready" banner ~6 s before the engine is actually up (both versions).
- **`effort high` over-thinks:** a trivial prompt spent 19 of a 20-token budget on reasoning (finish `length`); a small `max_tokens` starves the visible answer. Send a lower per-request thinking level (or a generous budget) for quick tasks.
- **The reported model id is coupled to the pack name** (`qwen4-35b-a3b-ud-iq4_xs`): renaming the serve's `model_name` drops `--pack`/`--expert-profile`/`--mtp` from the engine argv and the engine dies. The node's mux carries the canonical id and translates both ways (row-id ≠ backend-id).
- **The 12-13 ladder's top rung 400'd:** the bench fixture expands a `target` ~1.6× into prompt tokens, so the 262,144 target produced a 419,455-token prompt against the 262,144 window and the engine rejected it ("requests are never truncated"). A bench-fixture overflow, not an engine fault — the 256K baseline serve is healthy.
- **Engine auto-update: off, declaratively (2026-12-13):** `STRATA_NO_AUTO_UPDATE=1`
  is set in the unit (a one-line declarative change; the running process
  inherits it, verified). The 0.1.76 control layer consumes no variable of
  that name; its update path is consent-gated (an update never starts by
  itself while a model is loaded; a service stops before any download) and
  is not wired into the service entrypoints. No update activity in the
  service journal since the 12-08 deployment, and no cached version-check
  state exists. The release manifest's published hashes and the local
  post-patchelf executable hashes are pinned in the node's runtime notes
  (report addendum, same date). Everything else about the deployment
  follows the strata.md rules.

## Vendor context (day-zero, not our measurements)

Against Qwen3.8-27B (the fleet's primary dense driver) the vendor 12-benchmark chart has Qwen4 winning 10, tying 1, losing only GPQA (86.9 vs 89.2); the Artificial Analysis index has it at 25 vs 20 for the 27B (at `xhigh` effort, which also inflates its latency to ~14 min/task — raw t/s misrepresents reasoning models). Against Qwen3.8-Flash-Next it is a 6-6 split (Qwen4 wins DeepSWE/NL2Repo/HealthBench/Chartography/VideoIndex/AutomationBench; Flash-Next wins the hard frontier-coding set). Independent single-rig report: ~1.4× faster per token than Flash-IXS on a 3090 and passing more agentic tests. **None of this is our measurement; our own 90-fixture battery against the archived 27B references is a campaign item.**

## Changelog

- **2026-12-20 (forensics closeout):** the shared-KV-pool attribution is corrected — the pool env vars are inert on this node (engine gate `kv_resident <= 0`; the arena is a GPU-VRAM allocation that cannot fit 12 GB), the "~24 GiB shared" is two private 10.31 GiB per-slot KV arenas + the 12 GiB page-locked expert complement (driver-VMM accounting), and there is no cross-slot CoW here. The 1M window is restated: 262,144 is the engine's trained-context reference, 1M is the release window run as an unverified extrapolation without rope scaling (one planted fact recalled). Concurrency at larger prompts measured (prefill serialization, decode-under-prefill degradation, no decode overlap in size-mismatched arrivals; true dual decode stands at 53-64 t/s per stream from the dual window). The 8 GiB minimum-free is a RAM parking floor, not a disk one. The hub's "ctx" display is relabelled "ctx now" (deepest recent prompt, not a limit). No engine change: the production shape is the afternoon one. [Report](../reports/2026-12-20-bd775i-qwen4-kv-allocation-forensics.md).
- **2026-12-20 (afternoon):** **batch 1 → batch 2** (the 24/7 multi-conversation shape): two concurrent 1M sessions decode at full per-session rates (measured 7.7 s overlap, 53-64 t/s each), 40 GiB conversation cache retained, MTP turned off (its batch-mode prefill cost, ~6×, outweighs the 12-19% decode gain). Rollback = the previous config file (batch 1 + MTP) or the 0.1.76 install. [Report](../reports/2026-12-20-bd775i-qwen4-dual-concurrency-batch2.md).
- **2026-12-08:** deployed on the BD775i node (Strata q4-lite 0.1.76, 262K, INT8 KV, MTP-3) as the node's boot-resident default; the Qwen4 row landed in the node's mux (v1.1) and in the pi-web registry (personal-eval lane). 48 GB single-channel at the time.
- **2026-12-20 (second window, after the 0.1.84 upgrade and the conversation cache):** 40 GiB conversation cache (8 slots, 8 GiB minimum-free, no spilling) deployed as the node's multi-conversation warmth mechanism; the "shared KV pool" attribution corrected (the re-send is the engine's in-process prefix cache; the pool is the physical backing). 3×256K + 512K held warm: continuation 0.97 s, return after the 512K 3.71 s, tool call after restore ok, all planted facts recalled; RAM 43 → 62 of 92 GiB, PSI full 0.00, swap 49 MB. Full-budget saturation and a 1M-class parked-restore test deferred. [Report](../reports/2026-12-20-bd775i-qwen4-conversation-cache-40gib.md).
- **2026-12-20:** engine 0.1.76 → **0.1.84** (owner request: "the KV-cache niceness we got on the secondary GPU server"). The pool/CoW env vars are engine-version-gated (0.1.8x; absent from 0.1.76), so the upgrade was the only path to them. Supply = the v0.2.34 release, hash-identical to the second deployment's copy (the 12-13 prebuilt exception resolved); NixOS patchelf recipe carried over; the 0.1.76 tree stays as dormant rollback. The **1M context went from prediction to measured** (owner correction: the model is native 1M; the old 262144 was a VRAM budget — verified: no kv metadata in the local shards, the engine's 262144 is its family fallback, and 1M = 4× that window, matching the Qwen4 scaling). Measured: 1M prompt 833.6 t/s prefill (~20 min), recall intact at the 1M mark; prefix CoW 128K re-send 85.5 s → 0.53 s (130,690/130,694 tokens reused); MTP re-qualified on Linux (65-78% accepted; the #10046 first-generation crash is Windows-only); the pool/CoW env costs nothing measurable vs no-pool; production shape = batch 1 / 1M / MTP-3 / 2M-cell pool. Same-card community reference (issue #10372, 3060 12GB, 1M profile): 81-98 t/s decode at 160-358K. The 12-13/14 agentic batteries ran on 0.1.76; a 0.1.84 re-run is queued (the engine's decode path changed). [Report](../reports/2026-12-20-bd775i-qwen4-0.1.84-upgrade-1m-pool-cow.md).
- **2026-12-13:** node moved to 96 GB dual-channel; re-bench unchanged (decode 92-97, prefill 1,592-2,186); the supervised reboot test passed with the unit boot-resident. [Report](../reports/2026-12-13-bd775i-96gb-qwen4-deployment.md).
- **2026-12-13 (later the same day):** engine auto-update set declaratively off in the unit (supply-chain policy); the 0.1.76 update path investigated and found consent-gated and unwired in services; journal clean since 12-08; executable hash pins recorded. [Report addendum](../reports/2026-12-13-bd775i-96gb-qwen4-deployment.md).
- **2026-12-14:** the engram precision screen: the Q8_0 table (21.8 GB, unsloth) is tensor-compatible with the production pack and boots in the same 0.1.76 engine; IQ4_NL vs Q8_0 produce **token-identical answers on 12 planted-fact questions at 116K and 234K** with equal prefill (61.0 vs 61.6 s) and the same short-battery profile — retrieval precision at or below the noise floor, one run per fixture, no quality verdict on coding/agentic work (that battery is next; both artifacts are local, no downloads). Operational: the 0.1.76 serve double-forks (killing it orphans the engine and ~11 GB VRAM — transitions must verify GPU release); the serve keeps an intra-process token-level KV cache across conversations (no disk persistence), which the 512K/1M admission test must account for. [Report](../reports/2026-12-14-bd775i-96gb-qfn-engine-tournament-and-qwen4-engram-screen.md).
- **2026-12-14 (afternoon, agentic battery, measured):** the next step after the token-identical retrieval screen above: a 12-task deterministic tool-use battery (the Inkling 11-29 agentic corpus, pre-registered per-task assertions), same 0.1.76 engine and config, only the pack differs — **production UD-IQ4_XS + IQ4_NL engram: 9/12 (97/101 asserts, 167 tool calls, 1 tool error); Q8_0 engram: 11/12 (100/101, 203 calls, 0 errors); ISTA IQ3_XXS transformer + Q8_0: 8/12 (86/91, 298 calls, 0 errors)**. The Q8_0 engram is a lever for agentic quality even though retrieval was indistinguishable (the two extra passes came with ~22% more tool calls — whether that is better exploration or verification is for the larger benchmark). The ISTA arm differs from production in two variables at once (third-party transformer quant + Dec-7 MTP revision, 17 of 30 blk.40 tensors) and its quant was tuned against the BF16 engram, so it does not isolate the transformer quant: the tested ISTA configuration was the worst arm (8/12), and the publisher-aligned ISTA+BF16 configuration is queued (storage permitting). One task fails on all three arms (common difficulty). A 12-task single-seed screen: it ranks the arms, it does not measure the magnitude; a Q8_0 promotion decision waits on the larger agentic benchmark in preparation. [Report](../reports/2026-12-14-bd775i-96gb-qfn-quant-prefetch-llama-moe-cache-and-qwen4-engram-agentic.md).

- **2026-12-14 (evening, candidate registration, unmeasured):** llamAmpere v0.9.0.3 (commit b4616a8, a llama.cpp-mainline fork with `sm_86` kernels, SJ-KVaRN 4-bit KV and Dynamic Tiered KV) published **101.0 t/s decode / 2,262 t/s prefill at ~100K** for a 3.5 bpw (15.51 GB) quant on a 12 GB RTX 3060 (`12qwen4` preset). The preset (read from the source) includes built-in MTP kept on GPU, 4-bit KV, tiered KV and a VRAM expert cache, on weights different from ours — same family of numbers as the long-open 59.45 t/s reference. Queued as a later-wave candidate on the 12 GB node with an exact-mode control (no drafter, q8_0 KV, captured runtime settings) once the current agentic extension finishes; its n-gram retrieval is a different mechanism from the Strata engram, so any comparison declares all differing variables at once. No downloads, no arm changes.

- **2026-12-15 (agentic extension benchmark, waves 1 and 1c, measured):** the frozen 12-task benchmark [methodology](../reports/2026-12-14-bd775i-agentic-extension-benchmark-methodology.md) ran on this node with the production 0.1.76 serve (three config arms) plus the 0.1.62 control and the 27B reference arm: **41/60 wave-1 cells pass (68%)**; one 0.1.76 config arm (B) fails T08 on the tool budget where the 27B arm passes; the three all-arm failures are T01/T02/T07, with T02 the designed trap that also stays unsolved under both history conditions in wave 1c (16/20 h32 cells pass; T06 shows history doing harm two different ways on the 27B arm). Measured on the 12 GB card: the engine aborts a 200K-token prompt on 0.1.76 and 0.1.62 alike (24.7K mid passes, auto-revive under 5 s), so the 128K history condition was not runnable on this node (recorded as not-run, not a model failure). [Results](../reports/2026-12-15-bd775i-agentic-extension-results.md).

- **2026-12-19:** **second deployment: the secondary GPU server (dual RTX 3060, 31 GB RAM), boot-resident card default** (owner-authorized cutover). Strata q4-lite 0.1.84 CUDA 13 prebuilt, hash-pinned, auto-update off; 524,288-cell shared INT8 pool with prefix CoW, 393,216 max session, batch 4 / groups 1, resident budget 12 GiB, ram-keep 6 GiB, prefill 3072, PLE direct, **MTP off**, CPU vision (mmproj-BF16, 4 threads, 1024 image tokens). It replaced that box's [Qwen3.8-27B 3-bit fallback](qwen3.8-27b-dual3060), which stays installed and rollback-verified in both directions. The pool ladder (512K / 640K / 768K) is in the [deployment report](../reports/2026-12-19-qwen4-dual3060-deployment.md): 512K is the only shape with no SSD expert reads and no swap growth, and it is also the fastest at every context length. Distinct served id (the model name plus this node's suffix) so the two nodes' Qwen4 rows can never be confused; hub-registered with vision tier 6.

## Links

- [2026-12-19: Qwen4 on the dual RTX 3060, pool ladder and deployment](../reports/2026-12-19-qwen4-dual3060-deployment.md)
- [2026-12-15: agentic extension benchmark waves 1 and 1c](../reports/2026-12-15-bd775i-agentic-extension-results.md)
- [2026-12-13: the 96 GB upgrade and the Qwen4 deployment](../reports/2026-12-13-bd775i-96gb-qwen4-deployment.md)
- [Hardware profile: BD775i SE](../docs/hardware/bd775i.md) · [Strata semantics and supply chain](../docs/strata.md)
- Predecessor card: [Qwen3.6-35B-A3B](qwen3.6-35b-a3b.md)
