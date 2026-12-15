# Qwen4-35B-A3B

**Model:** Qwen4-35B-A3B — Qwen's 35B-total / ~3B-active MoE (256 experts per layer: 8 routed + 1 shared, expert dim 512) over 40 blocks, of which 30 are recurrent Gated-DeltaNet (zero KV, context-free) and 10 carry Qwen Sparse Attention (Q 16 / KV 2 heads, dim 256, MQA indexer, the only layers that grow a KV cache: ~10.3 KB/token INT8). On top: a 20.5B-parameter n-gram **engram/PLE** table (160M slots, 128-dim, ~4-bit quant; each token reads 16 rows) and a 2B MTP head (one block, multi-step). Multimodal in (text + image + video), text out. Apache 2.0, released 2026-12-03. **1,048,576-token native context** (gguf-header-verified, not a marketing number: the recurrent layers make long context nearly free, the QSA layers stay small). Direct successor of Qwen3.6-35B-A3B — the deltas are the attention block in the 10 full-attention layers, the engram table, and the 4× longer window.

**Tested quantization:** Unsloth `UD-IQ4_XS` (20.5 GB) + independently quantized engram `IQ4_NL` (11.5 GB) + MTP head (Q5_K/Q8_0), ~35.7 GB on disk. Strata reads the official GGUF as `qwen4exp` geometry (hidden 2048, 40 trunk blocks + 41st MTP block, 30 GDN + 10 QSA).

**Status:** ✅ **Served on the BD775i node, boot-resident default** — unit `qwen4-serve`, port 8095, fronted by the node's mux on 8080 (which carries the canonical id). Strata q4-lite 0.1.76, 262K window, INT8 KV, MTP-3, `effort high` default, thinking on, drafting off. Registered in the pi-web registry as a personal-eval lane; deliberately not in llm-hub (decision). Since 2026-12-08.

---

## Production config (live since 2026-12-08; re-verified 2026-12-13)

**Hardware:** the BD775i node — Ryzen 7 7745HX (8C/16T), RTX 3060 12 GB, **96 GB DDR5 dual-channel (2×48 GiB, 5200 MT/s) since 2026-12-13** (single-channel 1×48 before that), 512 GB NVMe, NixOS 26.11. [Hardware profile](../docs/hardware/bd775i.md).

**Engine:** Strata q4-lite **0.1.76** — the first released engine line with the Qwen4 hybrid main-engine path. The deployment runs the released prebuilt, re-linked against the OS driver and hash-pinned at deploy time; the supply-chain treatment (and why it is the one exception to the build-from-source rule) is in [docs/strata.md](../docs/strata.md).

**Config:** `262144` max context · INT8 KV (`kv-resident 4096`) · MTP spec 3 on · `effort high` default (per-request thinking override honoured) · thinking on · drafting off · `vram-reserve 512` · expert-cache auto · prefill chunk 4096.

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

**The 1M prediction (hypothesis, not validated):** at 96 GB (92 usable) a 1,048,576-token context is ≈ 10.3 GiB KV + ~20 GiB anon + 10.7 GiB engram + overhead ≈ 44-45 GiB — i.e. *predicted* to be a fully-resident stable profile (the 48 GB ceiling was engram-eviction pressure, which disappears at 92 GiB). Allocation is not usability: a correctly allocated 1M context is not a usable 1M-token conversation. The context ladder toward 1M, with retention and comprehension cells at depth, is the first item of the node's next campaign.

## Known issues

- **MTP-off via the serve is broken:** `qwen4_mtp_mode=off` triggers the serve's plain-spec reconfig path, which falls back to a 32K shape and the engine never becomes servable. A clean off-baseline requires launching the engine directly (queued in the campaign). The serve also prints its "ready" banner ~6 s before the engine is actually up.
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

- **2026-12-08:** deployed on the BD775i node (Strata q4-lite 0.1.76, 262K, INT8 KV, MTP-3) as the node's boot-resident default; the Qwen4 row landed in the node's mux (v1.1) and in the pi-web registry (personal-eval lane). 48 GB single-channel at the time.
- **2026-12-13:** node moved to 96 GB dual-channel; re-bench unchanged (decode 92-97, prefill 1,592-2,186); the supervised reboot test passed with the unit boot-resident. [Report](../reports/2026-12-13-bd775i-96gb-qwen4-deployment.md).
- **2026-12-13 (later the same day):** engine auto-update set declaratively off in the unit (supply-chain policy); the 0.1.76 update path investigated and found consent-gated and unwired in services; journal clean since 12-08; executable hash pins recorded. [Report addendum](../reports/2026-12-13-bd775i-96gb-qwen4-deployment.md).
- **2026-12-14:** the engram precision screen: the Q8_0 table (21.8 GB, unsloth) is tensor-compatible with the production pack and boots in the same 0.1.76 engine; IQ4_NL vs Q8_0 produce **token-identical answers on 12 planted-fact questions at 116K and 234K** with equal prefill (61.0 vs 61.6 s) and the same short-battery profile — retrieval precision at or below the noise floor, one run per fixture, no quality verdict on coding/agentic work (that battery is next; both artifacts are local, no downloads). Operational: the 0.1.76 serve double-forks (killing it orphans the engine and ~11 GB VRAM — transitions must verify GPU release); the serve keeps an intra-process token-level KV cache across conversations (no disk persistence), which the 512K/1M admission test must account for. [Report](../reports/2026-12-14-bd775i-96gb-qfn-engine-tournament-and-qwen4-engram-screen.md).
- **2026-12-14 (afternoon, agentic battery, measured):** the next step after the token-identical retrieval screen above: a 12-task deterministic tool-use battery (the Inkling 11-29 agentic corpus, pre-registered per-task assertions), same 0.1.76 engine and config, only the pack differs — **production UD-IQ4_XS + IQ4_NL engram: 9/12 (97/101 asserts, 167 tool calls, 1 tool error); Q8_0 engram: 11/12 (100/101, 203 calls, 0 errors); ISTA IQ3_XXS transformer + Q8_0: 8/12 (86/91, 298 calls, 0 errors)**. The Q8_0 engram is a lever for agentic quality even though retrieval was indistinguishable (the two extra passes came with ~22% more tool calls — whether that is better exploration or verification is for the larger benchmark). The ISTA arm differs from production in two variables at once (third-party transformer quant + Dec-7 MTP revision, 17 of 30 blk.40 tensors) and its quant was tuned against the BF16 engram, so it does not isolate the transformer quant: the tested ISTA configuration was the worst arm (8/12), and the publisher-aligned ISTA+BF16 configuration is queued (storage permitting). One task fails on all three arms (common difficulty). A 12-task single-seed screen: it ranks the arms, it does not measure the magnitude; a Q8_0 promotion decision waits on the larger agentic benchmark in preparation. [Report](../reports/2026-12-14-bd775i-96gb-qfn-quant-prefetch-llama-moe-cache-and-qwen4-engram-agentic.md).

- **2026-12-14 (evening, candidate registration, unmeasured):** llamAmpere v0.9.0.3 (commit b4616a8, a llama.cpp-mainline fork with `sm_86` kernels, SJ-KVaRN 4-bit KV and Dynamic Tiered KV) published **101.0 t/s decode / 2,262 t/s prefill at ~100K** for a 3.5 bpw (15.51 GB) quant on a 12 GB RTX 3060 (`12qwen4` preset). The preset (read from the source) includes built-in MTP kept on GPU, 4-bit KV, tiered KV and a VRAM expert cache, on weights different from ours — same family of numbers as the long-open 59.45 t/s reference. Queued as a later-wave candidate on the 12 GB node with an exact-mode control (no drafter, q8_0 KV, captured runtime settings) once the current agentic extension finishes; its n-gram retrieval is a different mechanism from the Strata engram, so any comparison declares all differing variables at once. No downloads, no arm changes.

- **2026-12-15 (agentic extension benchmark, waves 1 and 1c, measured):** the frozen 12-task benchmark [methodology](../reports/2026-12-14-bd775i-agentic-extension-benchmark-methodology.md) ran on this node with the production 0.1.76 serve (three config arms) plus the 0.1.62 control and the 27B reference arm: **41/60 wave-1 cells pass (68%)**; one 0.1.76 config arm (B) fails T08 on the tool budget where the 27B arm passes; the three all-arm failures are T01/T02/T07, with T02 the designed trap that also stays unsolved under both history conditions in wave 1c (16/20 h32 cells pass; T06 shows history doing harm two different ways on the 27B arm). Measured on the 12 GB card: the engine aborts a 200K-token prompt on 0.1.76 and 0.1.62 alike (24.7K mid passes, auto-revive under 5 s), so the 128K history condition was not runnable on this node (recorded as not-run, not a model failure). [Results](../reports/2026-12-15-bd775i-agentic-extension-results.md).

## Links

- [2026-12-15: agentic extension benchmark waves 1 and 1c](../reports/2026-12-15-bd775i-agentic-extension-results.md)
- [2026-12-13: the 96 GB upgrade and the Qwen4 deployment](../reports/2026-12-13-bd775i-96gb-qwen4-deployment.md)
- [Hardware profile: BD775i SE](../docs/hardware/bd775i.md) · [Strata semantics and supply chain](../docs/strata.md)
- Predecessor card: [Qwen3.6-35B-A3B](qwen3.6-35b-a3b.md)
