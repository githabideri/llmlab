# QFN on a 12 GB card: the quant knee, the L3-prefetch A/B, the engine ladder, and the llama.cpp MoE-cache comparison — plus the Qwen4 engram agentic battery

2026-12-14 afternoon window on the 96 GB node (RTX 3060 12 GB, 96 GB DDR5 dual-channel, 512 GB NVMe, NixOS; [the morning report](2026-12-14-bd775i-96gb-qfn-engine-tournament-and-qwen4-engram-screen.md) covers the engine tournament and routing verification on the same node). Production `qwen4-serve` (Qwen4-35B-A3B, 0.1.76) was stopped per-experiment and restored between every experiment; the final state was verified against its baseline config and is serving. All QFN cells: IQ3_XXS or IQ3_S, 32 GiB expert pin, exact routing (`STRATA_ROUTE_TAIL_SKIP=0 STRATA_ROUTE_PRIOR=0`), stock clocks, 512 output tokens, three reps, one engine at a time. The 0.1.64/0.1.73 engines were hand-built (see the build-infrastructure section; the build-path difference versus the nix-built 0.1.62 reference is a declared confound).

## 1. Quant size at the 32 GiB pin: IQ3_XXS is the knee

| Quant | 4K (r1–r3) t/s | 128K (r1–r3) t/s | 200K (r2–r3) t/s | peak psi_full (10 s) | min RAM avail |
|-------|----------------|------------------|------------------|----------------------|---------------|
| IQ3_XXS (0.1.62, 75.8 GB) | 37.9 / 41.08 / — | 38.27 / 33.95 / — | 36.96 | 15.8–21.7 % (overnight run) | 21.9–40.9 GiB |
| IQ3_S (0.1.62, 83.6 GB) | 14.2 / 4.9 / 3.45 | 20.4 / 25.6 / 28.4 | 25.5 / 27.8 | **42.9 %** | 18.5 GiB |

Doubling the quant pushes ~70 GB of experts outside the 32 GiB RAM pin onto the file tier. Measured cost: ~25–30% slower decode at 128K/200K, real memory pressure (42.9% psi full over 10 s, peak RAM 73 GiB), and a 4K cell that degrades across reps (14.2 → 3.45 t/s) as page-cache contention with the streamed experts grows. **At a 32 GiB pin the larger quant is a net loss; the IQ3_XXS point on the quant/VRAM curve is the knee on this node.** (A larger pin could change this; not tested here.)

## 2. L3 expert prefetch A/B (0.1.64 / 0.1.73, same build, same quant, only the flag differs)

| Engine | `STRATA_L3_PF` | 4K t/s (r1–3) | 128K (r1–3) | 200K (r1–3) | peak psi_full |
|--------|----------------|---------------|-------------|-------------|---------------|
| 0.1.64 | 1 (on)  | 44.7 / 42.9 / 49.1 | 37.5 / 38.5 / 37.3 | 37.0 / 36.6 / 38.1 | 16.5 % |
| 0.1.64 | 0 (off) | 45.8 / 41.1 / 42.2 | 38.5 / 37.3 / 38.0 | 39.0 / 39.2 / 38.9 | 10.6 % |
| 0.1.73 | 1 (on)  | 39.4 / 41.4 / 38.8 | 36.1 / 37.6 / 36.7 | 35.6 / 35.2 / 36.5 | 7.5 % |
| 0.1.73 | 0 (off) | 42.9 / 45.2 / 38.7 | 37.1 / 36.8 / 37.5 | 38.5 / 38.4 / 39.4 | 6.5 % |

L3 prefetch **on** costs memory (16.5% vs 10.6% psi on 0.1.64) and is 5–8% slower at 200K (0.1.64: 37.2 vs 39.0; 0.1.73: 35.8 vs 38.7) with parity at 4K/128K. **`L3_PF=0` is the better default on this node** (it was auto-on in these engines' low-VRAM branch; the flag exists since 0.1.63). VRAM peak 11.4–11.6 GiB across all arms; RAM peak 70–71 GiB.

**0.1.73 vs 0.1.64:** 0.1.73 is marginally slower everywhere (200K with prefetch off: 38.7 vs 39.0; 4K: 38.7 vs 42.2 average). No measurable engine-upgrade gain; **0.1.62/0.1.64 remain the promotion candidates** from the morning tournament. (First rep of each cell includes the cold 120–330 s prefill, so its TTFT and the r1 speed are not comparable to warm reps.)

## 3. llama.cpp (commit `ade3100`, PR #33963: MoE expert cache in the computation graph) vs Strata, same model, same card

The 12 GB card caps the config: with the 28.8 GB per-layer token-embedding (PLE) file hardlinked to the model, `ngl 28`/`24` OOM the 128K context probe on KV allocation; `ngl 20` is the first that fits.

| Runtime | Config | pp131072 t/s | tg512 t/s |
|---------|--------|--------------|-----------|
| llama.cpp `ade3100` (1.1.1-dev) | ngl 20, 40 MoE layers on CPU, q8 KV | 263.3 ± 0.5 | 12.60 ± 0.02 |
| Strata 0.1.62 | 32 GiB pin, exact routing (measured: morning window) | ~1,020 @128K | 33.9–38.3 @128K |

At an equal 12 GB VRAM budget, Strata's routing-aware tiering wins by ~3× on decode and ~4× on prefill for this model; llama.cpp's CPU-MoE hybrid does not close the gap. The 128K-CLI leg was cut: the CLI loader rejects the separate PLE file outright ("illegal split file idx: 1" from the file's internal split metadata) while the bench loader accepts it after a rename off the `NNNNN-of-NNNNN` shard pattern. (The morning window's 59.45 t/s external reference remains open with its variables listed; it is not reproducible on any configuration this card holds.)

**Build footnotes (reproducible on NixOS 26.11):** (a) a naive cmake build of both engines silently links the CUDA **stub** library from the nix store's `cuda-merged/lib/stubs` instead of the real driver at `/run/opengl-driver/lib` — the engine runs, uses 0% GPU, and only a utilization smoke check catches it; the fix is a `patchelf` RUNPATH rewrite plus verification. (b) The box's nix 2.34.8 broke every cmake-era build from the Sept-2026 nixpkgs (`cmake-4.4.2/nix-support/setup-hook: $1: unbound variable`; a forced rebuild of a known-good 0.1.62 derivation fails identically), so the 0.1.64/0.1.73/llama.cpp binaries are hand-built from sha256-pinned tarballs against the store toolchain — a build-path difference vs the nix-built 0.1.62 that is declared, not controlled for.

## 4. Qwen4 engram agentic battery: the Q8_0 engram wins where retrieval was a null

The morning window's engram screen (IQ4_NL vs Q8_0) was **token-identical on planted-fact retrieval** — a clean null. This window ran the next step: a 12-task agentic battery (deterministic tool-use tasks recovered from the Inkling agentic corpus of 11-29, with pre-registered per-task assertions; one task needed an `LC_ALL=C` locale fix in its assert script, found in dry-run). Same 0.1.76 engine and config, only the pack differs.

| Arm | Pack | Tasks passed | Assertions | Tool calls | Tool errors |
|-----|------|--------------|------------|------------|-------------|
| E0 | production UD-IQ4_XS + IQ4_NL engram | **9/12** | 97/101 | 167 | 1 |
| E1 | UD-IQ4_XS + **Q8_0** engram (21.76 GB) | **11/12** | 100/101 | 203 | **0** |
| E2 | ISTA IQ3_XXS transformer + Q8_0 engram | 8/12 | 86/91 | 298 | 0 |

**Verdict: at equal engine and effort, the Q8_0 engram outperforms the production IQ4_NL engram on agentic execution (11/12 vs 9/12, zero tool errors)** — the engram quant is a real lever for agentic quality even though it was invisible on retrieval. Swapping only the transformer to the third-party ISTA build drops quality to 8/12: that build carries the Dec-7 MTP revision (17 of 30 blk.40 tensors differ from the production pack), and the engram quant — not the transformer quant — is the quality lever at equal effort. One task failed on all three arms (common difficulty, not arm-specific). This is a 12-task, single-seed screen: it ranks the arms but does not establish the magnitude; a larger agentic benchmark is in preparation.

## 5. The two-consumer 200K+128K contract: VOID (client failure, not a measurement)

The 0.1.45 two-conversation profile (24 GiB pin, batch 2, max 208896) served both sessions; the engine processed the 200K prompt end to end (204,856 tokens prefilled in 162 s, KV streaming 94.99% VRAM hit, expert file tier 41.9 MB of OS reads for 9.99 GB of expert reads, MTP 16/24 drafts accepted) — but every client-side run returned zero content characters (three client revisions: a 30 s per-read timeout that died during prefill, a name-collision crash, and a clean client that still got no stream, because the serve emits no data until prefill completes and the client gave up before that). The question — can one 24 GiB two-session profile host a 200K+128K pair — remains open; a fixed client (900 s read timeout) is staged for a dedicated re-run.

## Limitations

- Single node, 1–3 reps per cell (P5: 3 reps; P4: 3 reps; the first rep of every cell includes its cold prefill).
- P5/P6/llama.cpp binaries are hand-built (build-path confound vs the nix-built 0.1.62, declared in section 3); all engines otherwise pinned and hash-recorded.
- The Qwen4 agentic battery is 12 tasks × one seed per arm: a ranking screen, not a magnitude estimate.
- IQ3_S at 32 GiB ran under 43% psi full; its numbers are what this configuration does, with that pressure disclosed.
- P7 produced no measurement (void, section 5).
- No owner-visible service was modified: production stopped per-experiment, restored and verified against its baseline before closeout.
