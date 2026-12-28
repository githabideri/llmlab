# Model Profiles

This directory contains per-model documentation for local LLMs tested in llmlab.

## Purpose

Experiments in `reports/` are dated raw logs. This directory **distills findings** into reusable model profiles that document:

- Performance characteristics (speed, VRAM, context)
- Known issues and failure modes
- Recommended configurations
- Hardware requirements

## In production (2026-12)

Status: **primary** · **vision** · **on-demand**. Every other card in this directory is a frozen test record; a card without a link below means the model is not in production use.

- [Qwen3.8-27B (dual RTX 3090)](qwen3.8-27b-rtx3090.md) — **primary** — **live 2026-11-08: vLLM 0.32 PTH per-token-head INT8 KV (reversible trial; 0.28.0 fp8 is the one-step rollback)**, MTP k=3 probabilistic, 262K, 673K-token pool, 4 seqs, vision, 220 W/card, behind the vllm-mux front on port 8080 + 6 ctx-budget aliases (2026-09-16); since 2026-09-26 the card is swappable with the TP1 single-3090 stopgap (150K, `qwen3.8-27b`) from the hub — since 2026-09-08
- [Qwen3.8-27B 3-bit (dual RTX 3060)](qwen3.8-27b-dual3060.md) — **rollback on its box (card default 2026-11-15 → 2026-12-19)** — the secondary GPU server's 27B (i5-7400, no P2P): llama.cpp b12383 layer split, **256K/2, MTP f16 draft, q4_0 KV, CPU projector**, ~25 t/s @16K / ~15 t/s @128K, cold-startable in ~13 s; the 2026-11-15/16 max-context campaign measured three deployable profiles (balanced placement 1978/1012 MiB headroom, unified 200K-flexible with 182K prefix reuse at 1.6 s, 288K/144K largest stable pool; 320K is the measured ceiling). **Since 2026-12-19 the box's boot-resident model is [Qwen4-35B-A3B](qwen4-35b-a3b.md); this card stays installed and rollback-verified in both directions** — since 2026-11-15 ([qualification](../reports/2026-11-14-fallback-dual-3060-27b.md), [max-context campaign](../reports/2026-11-15-dual3060-27b-maxctx-multi-consumer.md), [cutover](../reports/2026-12-19-qwen4-dual3060-deployment.md))
- [Ling-3.0-tiny](ling-3.0-tiny.md) — **on-demand** — the 7.9B/1.3B-active MoE on the **Pascal laptop** (GTX 1060 6 GB): upstream llama.cpp, Q4_K_M, **128K native** (KDA/MLA hybrid keeps the KV at ~0.45 GB), text + thinking + tool calls, ~64 t/s decode — behind the laptop's one-endpoint model mux, VRAM-exclusive with the 2-bit 35B (one-click swap via the llm-hub) — since 2026-10-19
- [Qwen3.6-35B-A3B](qwen3.6-35b-a3b.md) — **vision** — interim host: single-3060 secondary box (Q4_K_XL MTP variant, 128K) since 2026-09-08, when its dual-3060 home on the primary box was dismantled; also served by the single-3060 backup box in its backup window ([2026-06-30 report](../reports/2026-06-30-qwen3.6-35b-a3b-mtp-single-3060.md)). The same family also runs on the **Pascal laptop** (GTX 1060 6 GB) as an ISTA GSQ-hybrid 2-bit, text-only, 96K endpoint — **Strata engine since 2026-10-11** (llama.cpp 2-bit 96K kept as one-rebuild rollback; [report](../reports/2026-10-11-strata-sm61-prefill-port-pascal-35b-96k.md)); since 2026-10-19 the laptop's one endpoint is a model mux with [Ling-3.0-tiny](ling-3.0-tiny.md) (VRAM-exclusive, one-click swap)
- [Qwen3.8-27B 3-bit (single 3060)](qwen3.8-27b-gsqrco-single3060.md) — **on-demand** — the user-facing 27B on *both* single-3060 boxes (secondary + backup): ISTA GSQ-RCO IQ3_XXS + MTP, 64K (the MTP ceiling), ~25–29 t/s, via each box's model-mux — since 2026-09-19 ([report](../reports/2026-09-18-ista-3bit-27b-single-3060.md))
- [Qwen4-35B-A3B](qwen4-35b-a3b.md) — **active (boot-resident default on two nodes)** — 35B/3B-active MoE + 20.5B engram table, UD-IQ4_XS: **BD775i node** (96 GB) on Strata 0.1.84 since 2026-12-20 — **1M window, natively** (official release config: `max_position_embeddings 1048576`, `rope_type default`; the 262K in the engine's warning is its metadata fallback, no YaRN; 20K hot KV window per slot; the 2M-cell shared-pool env vars are set but inert on this node — kv-resident 20480 gates the pool off and the arena cannot fit 12 GB VRAM; the re-send speedup is the in-process prefix cache — [forensics](../reports/2026-12-20-bd775i-qwen4-kv-allocation-forensics.md)), batch 2 (two concurrent 1M sessions, MTP off — its batch-mode prefill cost, ~6×, outweighs the 12-19% decode gain; large prefills serialize, a decode drops to ~14-15 t/s under the other's prefill): 50-86 t/s decode 8K-1M (batch-1 morning battery), 53-64 t/s per stream measured under dual with 7.7 s of true overlapping generation, 128K re-sent 85.5 s → 0.53 s (163×), 833-964 t/s prefill at 1M (warm-tier 142K: 93-97 s), 40 GiB conversation cache holding 3-8 parked 128K-312K conversations (4-20 GiB real, zero evictions; parked + two active coexist), parked restore 0.5-3.7 s — registered in pi-web and in the llm-hub (the hub row's **"recent max prompt"** cell shows the deepest prompt across recent requests, incl. completed ones — measured load, not live occupancy, not a limit); **secondary GPU server** (31 GB) boot-resident card default since 2026-12-19, 0.1.84, **524,288-cell shared pool active there (kv-resident 0), prefix CoW measured**, 393,216 max session, MTP off, CPU vision; 2,572 t/s prefill and 55.7 t/s decode at 128K, four concurrent sessions in 146 s; 512K is the measured ceiling on 31 GB ([card](qwen4-35b-a3b.md), [12-13 deployment](../reports/2026-12-13-bd775i-96gb-qwen4-deployment.md), [12-20 upgrade](../reports/2026-12-20-bd775i-qwen4-0.1.84-upgrade-1m-pool-cow.md), [12-20 conversation cache](../reports/2026-12-20-bd775i-qwen4-conversation-cache-40gib.md), [12-20 forensics](../reports/2026-12-20-bd775i-qwen4-kv-allocation-forensics.md), [12-19 cutover](../reports/2026-12-19-qwen4-dual3060-deployment.md)); **2026-12-14: the Q8_0 engram wins the 12-task agentic battery 11/12 vs the production IQ4_NL's 9/12 (0 tool errors) while retrieval was token-identical — the engram quant is a quality lever (screen, not a promotion decision; retained IQ4_NL per the 12-28 brief)**; **2026-12-28: repair on both nodes — 0.2.35-class tool-call parser backported into the 0.1.84 control (the 12-27 mid-turn death class, original kept, one-step rollback) + LPFchan v3.2 multilingual head baked from our trunk (515 MiB Q8_0, 540,358,304 B, `--native-head-gguf`, the three measured leaks removed, tool dispatch intact); the 12-28 shared-KV isolation study on the secondary server found no cross-conversation contamination in any configuration and keeps the pool (it is also the more VRAM-efficient provider)**
- [Inkling 2 Mini](inkling-2-mini.md) — **console serve (BD775i node, port 8094)** — 26.4B/3.4B-active looped MoE, PolyStrata + ISTA IQ3_S, q8_0 KV, 262K, 2 slots, thinking medium, 52.3→18.3 t/s 8K→256K; 6 h adoption gate passed (0 errors, 54/54 canaries); vision via the stock engine (VRAM-exclusive) — adopted 2026-12-01
- [Qwen3.8-Flash-Next (Qwen4Exp)](qwen3.8-flash-next.md) — **on-demand** — the 125B/6B-active MoE on the single-3060 backup box — **second deployment on the BD775i node** (since 2026-11-18): IQ3_XXS, 24 GiB two-conversation (200K+128K, batch 2) on Strata 0.1.41 + 32 GiB single-user on 0.1.45, on-demand; **96 GB tournament 2026-12-14: 0.1.62 is the node's fastest QFN engine (33.9-42.0 t/s @128K exact routing, 36.96 @200K, 46.4 @4K; the skip variant reaches 48.7), promotion candidate after soak; no 32 GiB pin penalty shown (clean test pending), buffered I/O now beats O_DIRECT**; **afternoon battery 2026-12-14: the 83.6 GB IQ3_S pack (~10% bigger) is a net loss as tested at the 32 GiB pin (25-30% slower, 42.9% psi, 4K degrades across reps — a probable working-set pathology; the quant-size question above that pin stays open), L3 prefetch belongs off, 0.1.64 with prefetch off is the stronger of the two promotion candidates (build-path confound pending), and llama.cpp (the build carrying the new MoE-cache, cache disabled at runtime) is not a contender — 263 vs ~1,020 t/s at 128K prefill, the only apples-to-apples row** ([report](../reports/2026-12-14-bd775i-96gb-qfn-quant-prefetch-llama-moe-cache-and-qwen4-engram-agentic.md)); **Strata v0.1.41** (since 2026-10-08) — IQ2_XS mmap'd from NVMe + **19 GiB resident budget**, 98K, KV int8, MTP spec 4: **~23 t/s @90K / ~22.9 @16K** (n=3; n=5 pending), ~500 t/s warm prefill, 181.8 s true-cold 98K; **the 35B is offline while this runs** (42 GiB cgroup, no co-residency) — the llama.cpp expert-pool config (09-20→10-08: UD-Q2_K_XL 64-slot cache, ~14.5 t/s; then expert-pool IQ2_XS 96K, ~8.5 @90K) is the frozen record it replaced ([2026-10-08 report](../reports/2026-10-08-strata-v0141-single-3060.md))
- ~~[Qwen3.8-27B-Uncensored (Dual RTX 3060)](legacy/qwen3.8-27b-uncensored-dual3060.md)~~ — **no longer served 2026-09-08** — its dual-3060 home was dismantled for the second 3090; card moved to [legacy](legacy/)

Every other card in this directory is a **historic test record** — a frozen point-in-time snapshot that is deliberately not maintained.

## Profile Template

Each model gets a markdown file named after the model (e.g., `nemotron-3-nano-30b-a3b.md`).

See any existing profile for the format, or use this skeleton:

```markdown
# Model Name

## Quick Facts
| Param | Value |
|-------|-------|
| Parameters | ... |
| Quant tested | ... |
| Context | ... |
| VRAM requirement | ... |

## Performance
(speeds, benchmarks)

## Known Issues
(failure modes, quirks)

## Recommended Config
(llama.cpp flags, etc.)

## Changelog
(dated updates)
```

## Contributing

When you discover something about a model:
1. Check if a profile exists
2. If yes: add to the relevant section
3. If no: create a new profile from the template

Keep findings **model-specific**. General llama.cpp tips go in `docs/`.
