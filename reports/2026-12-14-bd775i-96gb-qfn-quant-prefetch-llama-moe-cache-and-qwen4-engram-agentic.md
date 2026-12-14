# QFN on a 12 GB card: the quant-size result at the 32 GiB pin, the L3-prefetch A/B, the engine ladder, the llama.cpp comparison — plus the Qwen4 engram agentic battery

2026-12-14 afternoon window on the 96 GB node (RTX 3060 12 GB, 96 GB DDR5 dual-channel, 512 GB NVMe, NixOS; [the morning report](2026-12-14-bd775i-96gb-qfn-engine-tournament-and-qwen4-engram-screen.md) covers the engine tournament and routing verification on the same node). Production `qwen4-serve` (Qwen4-35B-A3B, 0.1.76) was stopped per-experiment and restored between every experiment; the final state was verified against its baseline config and is serving. All QFN cells: IQ3_XXS or IQ3_S, 32 GiB expert pin, exact routing (`STRATA_ROUTE_TAIL_SKIP=0 STRATA_ROUTE_PRIOR=0`), stock clocks, 512 output tokens, three reps, one engine at a time. The 0.1.64/0.1.73 engines were hand-built (see the build-infrastructure section; the build-path difference versus the nix-built 0.1.62 reference is a declared confound).

## 1. Quant size at the 32 GiB pin: IQ3_S is a net loss as tested (the knee question stays open above this pin)

| Quant | 4K (r1–r3) t/s | 128K (r1–r3) t/s | 200K (r2–r3) t/s | peak psi_full (10 s) | min RAM avail |
|-------|----------------|------------------|------------------|----------------------|---------------|
| IQ3_XXS (0.1.62, 75.8 GB) | 37.9 / 41.08 / — | 38.27 / 33.95 / — | 36.96 | 15.8–21.7 % (overnight run) | 21.9–40.9 GiB |
| IQ3_S (0.1.62, 83.6 GB) | 14.2 / 4.9 / 3.45 | 20.4 / 25.6 / 28.4 | 25.5 / 27.8 | **42.9 %** | 18.5 GiB |

The pack grows **~10%** (75.8 → 83.6 GB), not a factor of two; at the fixed 32 GiB pin both packs already stream most of the model from the file tier, and the file-tier share grows by only ~8 GB. Measured cost: ~25–30% slower decode at 128K/200K, real memory pressure (42.9% psi full over 10 s, peak RAM 73 GiB, 18.5 GiB minimum available), and a 4K cell that degrades across reps (14.2 → 4.9 → 3.45 t/s). The size delta is small relative to the magnitude of that degradation, which points at a **pathological memory working-set behaviour under the pin** (page-cache / expert-residency interaction) rather than an inherent quantization penalty — the mechanism is not identified in this window. **As tested, at a fixed 32 GiB pin, the larger quant is a net loss.** That pin was the deliberate constant of this campaign: whether IQ3_S wins at a larger pin — the whole point of the 96 GB node — is queued with targeted memory profiling (physical NVMe reads, page-cache residency, per-cell psi). The knee claim is restricted to this pin size and not closed above it.

## 2. L3 expert prefetch A/B (0.1.64 / 0.1.73, same build, same quant, only the flag differs)

| Engine | `STRATA_L3_PF` | 4K t/s (r1–3) | 128K (r1–3) | 200K (r1–3) | peak psi_full |
|--------|----------------|---------------|-------------|-------------|---------------|
| 0.1.64 | 1 (on)  | 44.7 / 42.9 / 49.1 | 37.5 / 38.5 / 37.3 | 37.0 / 36.6 / 38.1 | 16.5 % |
| 0.1.64 | 0 (off) | 45.8 / 41.1 / 42.2 | 38.5 / 37.3 / 38.0 | 39.0 / 39.2 / 38.9 | 10.6 % |
| 0.1.73 | 1 (on)  | 39.4 / 41.4 / 38.8 | 36.1 / 37.6 / 36.7 | 35.6 / 35.2 / 36.5 | 7.5 % |
| 0.1.73 | 0 (off) | 42.9 / 45.2 / 38.7 | 37.1 / 36.8 / 37.5 | 38.5 / 38.4 / 39.4 | 6.5 % |

L3 prefetch **on** costs memory (16.5% vs 10.6% psi on 0.1.64) and is 5–8% slower at 200K (0.1.64: 37.2 vs 39.0; 0.1.73: 35.8 vs 38.7) with parity at 4K/128K. **`L3_PF=0` is the better default on this node** (it was auto-on in these engines' low-VRAM branch; the flag exists since 0.1.63). VRAM peak 11.4–11.6 GiB across all arms; RAM peak 70–71 GiB.

**0.1.73 vs 0.1.64:** 0.1.73 is marginally slower everywhere (200K with prefetch off: 38.7 vs 39.0; 4K: 38.7 vs 42.2 average). No measurable engine-upgrade gain. **0.1.62 and 0.1.64 both remain promotion candidates**, and the direct comparison here tilts toward 0.1.64 with prefetch off: it is faster than the nix-built 0.1.62 at 4K (42.2 vs 39.5 average), at parity at 128K (37.9 vs 36.1, with 0.1.62's second rep the outlier) and ~5–6% faster at 200K (39.0 vs 36.96), with the most consistent cells of the whole window (39.0 / 39.2 / 38.9). The morning tournament's "0.1.62 wins" was relative to 0.1.45, not to 0.1.64. The one uncontrolled difference is the build path (0.1.62 nix-built; 0.1.64/0.1.73 hand-built — see below), so final qualification waits on a build-matched comparison once the node's nix toolchain is repaired. (First rep of each cell includes the cold 120–330 s prefill, so its TTFT and the r1 speed are not comparable to warm reps.)

## 3. llama.cpp (commit `ade3100`, the build that carries PR #33963's MoE expert cache) vs Strata — with two methodological caveats that shrink the claim

The 12 GB card caps the config: with the 28.8 GB per-layer token-embedding (PLE) file hardlinked to the model, `ngl 28`/`24` OOM the 128K context probe on KV allocation; `ngl 20` is the first that fits. (The bench's display name "qwen4exp A3B" is a mislabel in the pack's gguf metadata; the loaded file is the QFN IQ3_XXS single-file model, 176.94 B parameters, 70.62 GiB — the PLE is inside that file, and a separate PLE shard is what the CLI leg chokes on below.)

| Runtime | Config | pp131072 t/s | tg512 t/s |
|---------|--------|--------------|-----------|
| llama.cpp `ade3100` (1.1.1-dev) | ngl 20, 40 MoE layers on CPU, q8 KV | 263.3 ± 0.5 | 12.60 ± 0.02 |
| Strata 0.1.62 | 32 GiB pin, exact routing (measured: morning window) | ~1,020 @128K | 33.9–38.3 @128K-occupied |

**Two caveats, verified against the tool's source in the build tree:**

- `pp131072` is a 131,072-token prefill — a genuinely 128K-occupied measurement. `tg512` is **not**: in this llama.cpp build the generation test is standalone — it runs in its own context sized to the 512 generated tokens (memory cleared per rep, no prompt loaded before generation). The "128K" in the invocation only sized the KV allocation for the prompt test. So **12.6 t/s is cold, empty-context decode, not 128K-occupied decode**, and it cannot be compared directly to Strata's 128K-occupied 33.9–38.3. The one apples-to-apples row is the prefill: 263 t/s vs ~1,020 t/s, both genuinely at 128K occupancy.
- The PR #33963 expert cache is a **runtime feature** (`--moe-cache-mib`, default 0 = disabled); these runs did not pass it. What was measured is the stock llama.cpp CPU-MoE path (40 layers streaming from RAM), not the new cache. Whether the cache narrows the gap on this card — and what 128K-occupied decode does on it — is queued (with the occupancy-matched decode test), not established here.

Even so, the verdict stands in direction: at an equal 12 GB VRAM budget the ~4× prefill gap at equal occupancy is far beyond what an expert cache plausibly closes, so llama.cpp research on this card is demoted; Strata's routing-aware tiering is the path. The 128K-CLI leg was cut: the CLI loader rejects the separate PLE file outright ("illegal split file idx: 1" from the file's internal split metadata) while the bench loader accepts it after a rename off the `NNNNN-of-NNNNN` shard pattern. (The morning window's 59.45 t/s external reference remains open with its variables listed; it is not reproducible on any configuration this card holds.)

**Build footnotes (reproducible on NixOS 26.11):** (a) a naive cmake build of both engines silently links the CUDA **stub** library from the nix store's `cuda-merged/lib/stubs` instead of the real driver at `/run/opengl-driver/lib` — the engine runs, uses 0% GPU, and only a utilization smoke check catches it; the fix is a `patchelf` RUNPATH rewrite plus verification. (b) The box's nix 2.34.8 broke every cmake-era build from the Sept-2026 nixpkgs (`cmake-4.4.2/nix-support/setup-hook: $1: unbound variable`; a forced rebuild of a known-good 0.1.62 derivation fails identically), so the 0.1.64/0.1.73/llama.cpp binaries are hand-built from sha256-pinned tarballs against the store toolchain — a build-path difference vs the nix-built 0.1.62 that is declared, not controlled for.

## 4. Qwen4 engram agentic battery: the Q8_0 engram wins where retrieval was a null

The morning window's engram screen (IQ4_NL vs Q8_0) was **token-identical on planted-fact retrieval** — a clean null. This window ran the next step: a 12-task agentic battery (deterministic tool-use tasks recovered from the Inkling agentic corpus of 11-29, with pre-registered per-task assertions; one task needed an `LC_ALL=C` locale fix in its assert script, found in dry-run). Same 0.1.76 engine and config, only the pack differs.

| Arm | Pack | Tasks passed | Assertions | Tool calls | Tool errors |
|-----|------|--------------|------------|------------|-------------|
| E0 | production UD-IQ4_XS + IQ4_NL engram | **9/12** | 97/101 | 167 | 1 |
| E1 | UD-IQ4_XS + **Q8_0** engram (21.76 GB) | **11/12** | 100/101 | 203 | **0** |
| E2 | ISTA IQ3_XXS transformer + Q8_0 engram | 8/12 | 86/91 | 298 | 0 |

**Verdict: at equal engine and effort, the Q8_0 engram outperforms the production IQ4_NL engram on agentic execution (11/12 vs 9/12, zero tool errors)** — the engram quant is a real lever for agentic quality even though it was invisible on retrieval; the two additional passes came with ~22% more tool calls (203 vs 167), so whether that extra budget bought better exploration, better verification, or merely more effort is a question for the larger benchmark. One task failed on all three arms (common difficulty, not arm-specific). This is a 12-task, single-seed screen: it ranks the arms but does not establish the magnitude. **The ISTA arm (E2) does not isolate the transformer quant:** it differs from production in two variables at once — the third-party transformer quantization and the Dec-7 MTP revision (17 of 30 blk.40 tensors differ) — and the publisher's quant was tuned against its BF16 engram, not the Q8_0 table used here. What is established is that *the particular ISTA configuration tested* scored worst (8/12, ~47% more tool calls than E1); the question "is the transformer quant a quality lever?" stays open, and the publisher-aligned configuration (ISTA transformer + BF16 engram) is the queued follow-up (storage permitting).

## 5. The two-consumer 200K+128K contract: VOID (client failure, not a measurement)

The 0.1.45 two-conversation profile (24 GiB pin, batch 2, max 208896) served both sessions; the engine processed the 200K prompt end to end (204,856 tokens prefilled in 162 s, KV streaming 94.99% VRAM hit, expert file tier 41.9 MB of OS reads for 9.99 GB of expert reads, MTP 16/24 drafts accepted) — but every client-side run returned zero content characters (three client revisions: a 30 s per-read timeout that died during prefill, a name-collision crash, and a clean client that still got no stream, because the serve emits no data until prefill completes and the client gave up before that). The question — can one 24 GiB two-session profile host a 200K+128K pair — remains open; a fixed client (900 s read timeout) is staged for a dedicated re-run.

## Limitations

- Single node, 1–3 reps per cell (P5: 3 reps; P4: 3 reps; the first rep of every cell includes its cold prefill).
- P5/P6/llama.cpp binaries are hand-built (build-path confound vs the nix-built 0.1.62, declared in section 3); all engines otherwise pinned and hash-recorded.
- The Qwen4 agentic battery is 12 tasks × one seed per arm: a ranking screen, not a magnitude estimate.
- IQ3_S at 32 GiB ran under 43% psi full; its numbers are what this configuration does, with that pressure disclosed.
- P7 produced no measurement (void, section 5).
- No owner-visible service was modified: production stopped per-experiment, restored and verified against its baseline before closeout.

## Same-day corrections (later 12-14, after external review of the published tables)

1. **"Doubling the quant" was wrong** (section 1): the pack grows ~10% (75.8 → 83.6 GB), and "pushes ~70 GB of experts outside the pin" misstated the mechanism (both packs already stream most of the model at the 32 GiB pin; the file-tier delta is ~8 GB). The knee verdict is restricted to the 32 GiB pin; the 4K rep-degradation (14.2 → 3.45) with 42.9% psi now reads as a probable memory working-set pathology, and larger-pin runs with memory profiling are queued rather than foreclosed.
2. **Section 3 is not, as titled, an MoE-cache measurement**: the PR #33963 cache was compiled in but disabled at runtime (default 0, no `--moe-cache-mib` passed), and `tg512` is a standalone empty-context generation test in this build, not a 128K-occupied decode. The prefill row (263 vs ~1,020, both at genuine 128K occupancy) remains the valid apples-to-apples comparison; the decode comparison is a geometry mismatch; an occupancy-matched run with the cache enabled is queued.
3. **The ISTA verdict was overstated**: E2 differs from production in two variables (transformer quant + MTP revision) and its quant was tuned against a different engram precision, so it cannot isolate "the transformer quant" as a lever. What holds: the tested ISTA configuration was the worst arm.
4. **0.1.64 with prefetch off is the stronger direct-comparison candidate** (section 2): faster than the nix-built 0.1.62 at 4K, parity at 128K, ~5–6% ahead at 200K, with the window's most consistent cells — but hand-built, so final qualification waits on a build-matched comparison (the node's nix 2.34.8 toolchain repair is the blocker).
