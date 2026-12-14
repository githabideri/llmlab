# Qwen3.8-Flash-Next (Qwen4Exp)

**Model:** Qwen3.8-Flash-Next — "Qwen4Exp" MoE: 125 B total, ~6 B active per token, 48 layers, plus a 51 B-parameter per-layer lookup table (PLE; `per_layer_token_embd.weight`) that is streamed per-token from host memory  
**Tested Quantization:** Unsloth `UD-Q2_K_XL` (3-shard GGUF, 78.9 GB) + `mtp-…-shared-Q8_0` draft (2.8 GB). GGUF **v3** header format — only llama.cpp at/after PR #27742 (`6c84c7d5`) can load it.  
**Status:** ✅ **Served on the backup/inference box (single 3060) — engine swapped to Strata v0.1.41 on 2026-10-08** (IQ2_XS, 98K, 19 GiB resident budget; the 35B service is offline for the duration of the Strata window, they cannot share the 42 GiB cgroup). The llama.cpp config below was the live one since 2026-09-20 and is now a frozen record. The three-GPU config further below remains a **frozen test record**. **Second deployment: the BD775i node** (since 2026-11-18) — IQ3_XXS, 24 GiB two-conversation + 32 GiB solo, Strata 0.1.41/0.1.45; see the 2026-12-13 update at the end of this card.

---

## Strata v0.1.41 production config (live, since 2026-10-08)

**Hardware:** backup/inference box — i3-9100 (4C/4T), RTX 3060 12 GB, 46.8 GB RAM, no swap, NVMe, 42 GiB hard cgroup limit. **Engine:** [Strata](https://github.com/Niko1221/Strata) v0.1.41 (`fb58e0d`, CUDA 13.1): experts **mmap'd from the NVMe** with a **19 GiB page-locked resident budget** (#1250), 3748-slot / 5.04 GiB auto GPU expert cache, PLE table SSD-streamed, in-VRAM MTP draft, KV int8, 98K context. **Config:** `--spec 4 --spec-min-p 0.5 --kv int8 --mmap-experts --resident-budget-gib 19 --expert-cache auto --prefill auto --max-context 98304`, env `STRATA_STAGE_PIN=0 STRATA_PREFILL_CPU_SHARE=0`, own unit (port 8181), `Restart=on-failure`.

**Measured (2026-10-08, medians of 3; n=5 confirmations pending):** resident ladder **16 GiB 19.81 → 17 GiB 21.82 → 19 GiB 22.85 → 21 GiB 22.01 t/s** @16K (32K geometry; peak at 19 GiB) · **23.02 t/s @90K / 17.72 @16K** (98K geometry, +24.5% over the in-window 16 GiB re-run) · prefill 2.2–4.6 ms/tok warm, **181.8 s true-cold 98K** (faster than the 16 GiB engine's 240.7 s — the 19th GiB changes the cold fault-in pattern) · first-token overhead ~2.5 s on short interactive requests. Canary battery byte-identical to the llama.cpp-era baseline at every arm; zero OOM/allocfail (cgroup max 38.9 GiB).

**Reading `/metrics`:** the live reading is `spec: 6 / mtp_max: 4 / lookup: 3` — the reported `spec` is the effective verify window, not the flag (`--spec 4` plus the default drafter widening), so this is not config drift. Field semantics: [docs/strata.md](../docs/strata.md).

**Window semantics:** while this unit runs, the box's 35B service is **offline** (42 GiB cgroup — co-residency impossible; same exclusivity as the old model-mux switch, now a design decision). Stop the unit + start the 35B to give the box back. MTP is mandatory in v0.1.41 for this quant (`--spec 0` is refused; spec 2 measures 15.03 vs 19.81 for spec 4 in serve mode).

Full campaign: [`reports/2026-10-08-strata-v0141-single-3060.md`](../reports/2026-10-08-strata-v0141-single-3060.md); predecessor: [`reports/2026-10-08-strata-v0139-single-3060.md`](../reports/2026-10-08-strata-v0139-single-3060.md).

---

## llama.cpp single-3060 config (live 2026-09-20 → 2026-10-08; frozen record)

**Hardware:** backup/inference box — i3-9100 (4C/4T, DDR4-2400 2-ch ≈ 38 GB/s), RTX 3060 12 GB, 40 GB RAM. **Engine:** codacus llama.cpp fork `27c54b4b` (base `b10818`). **Config:** CPU experts + **64-slot MoE hot cache** (profile: 12 traces → 307,776 access rows) + 64K ctx (the card's ceiling at this slot count; 128K won't load, 80 slots OOM on long-prompt prefill) + `-t 4` (one thread per core), no MTP (measured neutral on this CPU-bound card).

**Measured:** **14.3–14.9 t/s decode** warm (vs 10.7 no-cache on this box; the video reference: 24.4 on a 5600X/61 GB), **48–53 t/s** at 9.6K-token prefill (40 GB-RAM tier, no cliff), GPU 48 W in decode (≈0.09 Wh/1K tokens GPU-only). First load ~1–2 min (81.7 GB from NVMe); the first minutes after a 35B↔125B mux switch run 5–9 t/s until the PLE/expert page cache re-fills. Text-only (no vision). On-demand only: takes the whole 12 GB card; the box's model-mux handles the exclusive switch with the resident 35B.

Full numbers, cell matrix, and the OOM/crash findings: [`reports/2026-09-20-flash-next-single-3060-moe-cache-backup.md`](../reports/2026-09-20-flash-next-single-3060-moe-cache-backup.md). The fork's hot-cache path is not bit-identical to cache-off under greedy decoding (see the 2026-09-13 single-3090 report).

**Update (2026-09-23):** the pinned ubatch path (`GGML_CUDA_REGISTER_HOST=1`) is **not runnable on this host** — it page-locks mmap'd expert pages, pinning the CT cgroup at ~40 GB against the 40 GiB soft limit and hard-rebooting the 46 GiB no-swap box ([report](../reports/2026-09-23-flash-next-pinned-path-oom-unpinned-ub-sweep.md)). Unpinned quick test: the prod **ub 512** setting (45.8 t/s cold prefill @9.6K) already beats ub 1024 (26.1 t/s) on this box, so there is no ub gain to harvest here; fast-path numbers need a bigger-RAM host.

---

## Three-GPU campaign (frozen record)

**Hardware:** GPU server, 3 cards: RTX 3060 12 GB (chipset, PCIe 4.0 x4), RTX 3060 12 GB (CPU, x8), RTX 3090 24 GB (CPU, PCIe 4.0 x8 in the 3-GPU config). **Runtime:** llama.cpp master `b81c99b4` (fitter auto-placement), PR #28136 build retained for direct-read PLE.

## Quick Facts

| Parameter | Value |
|-----------|-------|
| **Architecture** | `qwen4exp` (MoE, per-layer PLE lookup, SSM/hyper-connection/indexer subsystems in the GGUF) |
| **Parameters** | 125 B total / ~6 B active; PLE table 51 B params (RAM/SSD-resident) |
| **Layers** | 48 |
| **GGUF size** | 78.9 GB (UD-Q2_K_XL) — non-PLE weights 45.9 GB (experts 0.89 GB/layer), fits 48.6 GB aggregate VRAM |
| **Context tested** | 32,768 (32K; 128K/262K gated on RAM) |
| **Best measured** | **30.2 t/s sustained decode** (finalist median — the canonical number; 35.3 t/s with MTP is a single clean run, promising, not established) · **~390 prefill t/s under warm-cache conditions only** (34–437 across PLE page-cache states) · ~40 t/s on a prompt-cache hit (a different serving regime, not the model's decode speed) |
| **Per-token traffic (decode)** | PCIe RX 10–50 KB · SSD 2–14 KB · GPU power 68–142 W → **~0.5–1.7 Wh/1K tokens, GPU-only** (dmon sum, no idle subtraction, no wall meter) |
| **Speculative decoding** | MTP: +17 % (single run — promising, not established; soak before any production use). N-gram: pathological on the tested code fixture (0.13 t/s; prose neutral) — do not enable router-wide without content gating. |

---

## Config — fitter auto-placement (the only working path on the `b81c99b4` build)

**KV Cache:** q8_0 / q8_0 · **Batch:** `-b 4096 -ub 1024` · **Threads:** 6 / batch 12 · single slot

```bash
/opt/llama.cpp-master/build/bin/llama-server \
  --device CUDA0,CUDA1,CUDA2 \
  -m /path/to/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
  --ctx-size 32768 --parallel 1 \
  --cache-type-k q8_0 --cache-type-v q8_0 \
  --batch-size 4096 --ubatch-size 1024 \
  --threads 6 --threads-batch 12 \
  --flash-attn on --jinja
# optional MTP: --spec-type draft-mtp --spec-draft-model /path/to/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf
```

- **No `--gpu-layers`, no `--tensor-split`, no `--override-tensor`.** The fitter (`common_fit_params`) auto-places: all 48 layers' non-expert weights + shared experts on the GPUs, selective expert spill to RAM, PLE auto-pinned to CPU (VRAM landed at 11.2 / 10.7 / 23.0 GiB).
- On this build, any explicit placement flag **disables** the fitter and the resulting hand-balancing OOMs (12.9 GB demanded from a 12 GB card). `--cpu-moe` / `--n-cpu-moe N` fail the same way.
- Only the **last** `--override-tensor` flag is honored (deprecation: use comma-separated values) — if you must pin tensors, combine them in one flag.
- `CUDA_DEVICE_ORDER=PCI_BUS_ID` is required on this box (default FASTEST_FIRST maps cells to the wrong physical cards).
- Fitter VRAM margin knob: `--fit-target <MiB>` (default 1024; 512–3072 made no difference in testing).

## Stage-1 baseline (for reference)

Explicit-flag mode (build `6c84c7d5`): `--gpu-layers 44 --split-mode layer --tensor-split 1,1,2` with `--override-tensor per_layer_token_embd.weight=CPU --load-mode mmap` → 23.6 t/s decode / 72 prefill. Whole-layer spill is the prefill killer; the knee is ngl 44 (3090 nearly full), ngl 48+ OOMs.

## Caveats

- Prefill numbers are **page-cache-state dependent** (34–437 t/s across cache states); a true-cold test needs hypervisor-level `drop_caches`.
- MTP was verified on a single clean 256-token run (+17 %); longer soak recommended before production.
- Energy figures are the sum of the three GPUs' dmon power readings (no wall-plug meter on this box).

## ISTA GSQ-RCO variants (evaluated 2026-09-25, not deployed)

ISTA-DASLab published per-tensor GSQ-RCO quantizations of this model (Q2_0, IQ2_XS, IQ3_XXS). On the single-3060 backup box the Q2_0 variant is **not viable** (no optimized x86 Q2_0 vec-dot kernel in the tested codacus build; VNNI PR open but N/A on Coffee Lake i3-9100 → 2.4 t/s CPU floor) and the IQ2_XS variant reaches **7.1–7.3 t/s** (64-slot cache) — 2× behind the existing UD-Q2_K_XL deployment. The ISTA models' intended target is a machine with enough VRAM for full GPU residency (e.g. dual-3090, 48 GB aggregate). Details: [`reports/2026-09-25-ista-gsq-rcos-single-3060-q2-0-no-x86-simd.md`](../reports/2026-09-25-ista-gsq-rcos-single-3060-q2-0-no-x86-simd.md).

**Update (2026-09-28):** the IQ2_XS variant under the **expert-pool** branch (per-tensor 64-slot balanced pool) reaches **21.1 t/s at 32K** — 4.2× over the codacus baseline and ahead of the UD-Q2_K_XL deployment's 14.3–14.9 on this box — so the "2× behind" statement above applies only to the codacus build, not to expert-pool placement. At depth the picture narrows: **f16 KV lifts 16K decode to 19.2 t/s (+28%) but brings no gain at 64K and OOMs at 96K ctx on 12 GB** (64K works; exact ceiling unmapped — q8_0 remains the deep-context KV), the **sparse-attention path is structurally unreachable for this model's (512, 256) QSA head config** in current upstream, and the primary identified per-token cost at 64K–90K is the **QSA indexer (O(n_kv) per token)**, with dense full-KV attention remaining a possible co-contributor. Details: [`reports/2026-09-28-flash-next-sparse-qsa-f16-kv-single-3060.md`](../reports/2026-09-28-flash-next-sparse-qsa-f16-kv-single-3060.md).

**Update (2026-09-29):** the two load-bearing 09-28 claims were re-adjudicated with n=3 cold/warm controls and attribution runs — and **both change**. (1) The "f16 KV +28% at 16K" was a **cold-vs-warm measurement artifact**: cold-vs-cold, q8 14.3 vs f16 15.1 t/s (~6%, noise); a real but small f16 edge appears only at 64K (12.6 vs ~10), and mixed KV (K=f16/V=q8) is actively harmful (9.0/6.8/4.6 t/s), so **q8_0 stays the default at every depth on this box**. (2) The **QSA indexer is ~0% of decode cost**: ablating its entire score+top-k pass changed nothing at 16K or 90K, and a working **compact-gather decode port** (gather the 2051 selected K/V rows + their visibility values into 2304-row f16 buffers; dense FA on 2304 instead of masked dense over the full n_kv — canary-correct at every depth) also changed nothing: 90K stays 8.1–9.1 t/s. **Decode at depth on this 4-core box is CPU-MoE-bound** — the GPU attention path (indexed, masked-dense, or compact-gather) is off the critical path, which is why the upstream 5×3090 2× compact-gather gain does not reproduce here. Final profiles: 16K ~18.8 (warm), 32K ~14, 90K ~8.5 t/s — all expert-pool 64 + q8_0. Also settled: the LXC runs the 65 GB model at ~39 GB peak RSS (93% of the 42 GB limit, no swap) — overlapping two large loads OOM-kills; and llama-server's single slot keeps an unchanged prefix in VRAM across requests (a 74,749-token repeat cost 4 tokens). Details: [`reports/2026-09-29-flash-next-3060-compact-gather-cpu-moe-bound.md`](../reports/2026-09-29-flash-next-3060-compact-gather-cpu-moe-bound.md). The profile was **promoted to the on-demand production unit the same day** (expert-pool build + IQ2_XS + 96K preset; 54 s cold load, exclusive-GPU auto-switch verified both directions against the resident 35B).

**Update (2026-11-18):** the **IQ3_XXS** variant — never deployed before — produced its first inference on the new [BD775i SE](../docs/hardware/bd775i.md) 3060 node, with Strata v0.1.41 **built declaratively from the upstream tag on NixOS** (nixpkgs CUDA 13, sm_86, native CPU — no installer, no image) and the native IQ pack (experts streamed from the model's own shards on NVMe; the tree's shipped generic profile for the residency table). First contact, 5-token prompt: **~14.4 t/s decode, ~1.1–1.5 s TTFT, 11.2 GB of the 12 GB card in use during decode** (4.3 GB before the expert cache fills), coherent and factually correct output ([report](../reports/2026-11-18-bd775i-strata-iq3xxs-first-inference.md)). Not a profile: depth, true-cold I/O and the Q2 comparison are the follow-up campaign, and the node is not yet a serving endpoint.

**Update (2026-11-18):** the node became a serving endpoint the same day: the declarative `strata-serve` NixOS unit (engine + python layer from the flake), the measured two-session config (24 GiB expert pin, int8 KV kv-resident 20,480, batch 2, MTP, 208,896 max context), 200K + 128K conversations verified end-to-end, 8 h soak, WOL recovery. [Verdict report](../reports/2026-11-18-bd775i-flashnext-always-on-verdict.md).

**Update (2026-11-20, llm-hub onboarding):** the BD775i node is registered in the fleet's llm-hub as its own card with **two selectable profiles** — the same model in two placements behind the box's own mux (the fleet's established front pattern): `qwen3.8-flash-next-iq3xxs-dual` (24 GiB pin, batch 2, the two-consumer service) and `...-solo` (32 GiB pin, batch 1, single-user). The mux owns the card's public port and the profile switch (202-async, ~46 s warm / ~2.5–4 min cold); requests carrying the plain model id route to the active profile byte-transparently, which is how the pre-mux consumers were carried across the cutover with zero client change. The same change shipped the hub's **picker UI**: a card shows its active profile in full and the others as one-line pickers (quant · ctx · measured rate · tested-matrix relation), with a live `switching…` state while a mux switch runs. [Report](../reports/2026-11-20-llm-hub-picker-and-bd775i-onboarding.md).

**Update (2026-11-20, the solo long-context campaign):** a second, on-demand NixOS profile was added on the [BD775i SE](../docs/hardware/bd775i.md) (`strata-solo`, port 8081, not started by default; `switch-profile {solo|dual}` swaps the two): **32 GiB pinned experts, batch 1, int8 KV streamed, MTP** — the fastest reliable single-user configuration measured on the 48 GB node: **21.6 tps sustained at 200K / 21.7 at 128K / 23.2 at 32K** (medians of 3), ~2x the two-consumer configuration at depth, correct long-context answers at all five depths, 30-turn 6 h soak clean. The full arena (37.3 GiB pin, no file tier) is *not* faster (19.4 to 21.7, 20 to 22% of routed experts still streamed over PCIe into the 12 GB card's expert cache), and the trained MTP drafter adds only 1 to 6% at 128K+ (verification cost scales with acceptance) though it keeps its ~1.5 to 2x role at short prompts. The 24 GiB two-consumer deployment is unchanged and remains the running default. [Full report](../reports/2026-11-20-bd775i-solo-long-context-decode.md) (arm matrix, bottleneck attribution, batch-2 penalty, correctness battery, 6 h soak, memory ledger, 96 GB prediction).

**Update (2026-11-19, the prefill optimization campaign):** the unit gained one environment variable, `STRATA_UNBUFFERED_LOAD=1`. In this config the 16 GiB file-tier expert complement is larger than the page-cache headroom (~15 GiB after the 24 GiB pin), so the v0.1.41 auto policy's 3 GiB / 5% keep-floor made the cache churn instead of help: 2.5x to 2.7x physical NVMe re-reads and a 1,029 s re-prefill for a 200K follow-up turn. O_DIRECT reads each byte once. Measured effect on the served two-session config: **2.2 to 2.8x faster prefill at every context length (32K 200 to 71 s, 64K 358 to 142 s, 128K 684 to 283 s, 200K 499 to 423 s), decode unchanged, major faults down ~40x, physical NVMe volume down ~2x**. Engine, model, quantization, MTP, KV and pin settings all unchanged; the previous config is a one-variable rollback. The report series for the campaign: [root cause](../reports/2026-11-19-bd775i-strata-prefill-root-cause.md) (report A), [optimization matrix](../reports/2026-11-19-bd775i-strata-prefill-optimization-matrix.md) (B), [engine comparison at constrained RAM](../reports/2026-11-19-bd775i-strata-engine-comparison-constrained-ram.md) (C; v0.1.45 is 7% slower at 64K, v0.1.41 stays), [final config](../reports/2026-11-19-bd775i-strata-prefill-final-config.md) (D), and [the 96 GB plan](../reports/2026-11-19-bd775i-strata-96gb-plan.md) (E: with the second SO-DIMM the complement fits the cache, the direct-read win reverses, and the full-arena two-session config becomes viable — the plan measures both before deploying).

**Update (2026-11-22, engine promoted to Strata v0.1.45):** after the three-way campaign (v0.1.41 vs upstream v0.1.45 vs the public HotRod fork; the fork failed at long context and is not deployed), **the node's active solo lane (32 GiB pin, batch 1, the boot-resident default) now runs Strata v0.1.45** — the same llama.cpp commit as the v0.1.41 build, so the swap changes the Strata layer only. Measured on this node: **+38 / +39 / +23% sustained solo decode at 32K / 128K / 200K** vs the deployed v0.1.41 in the production serve shape (22.3 / 20.9 / 22.7 → ~30.9 / 29.1 / 27.9 t/s), +2.5% prefill. Gates passed: an 80-probe paired quality battery (math + executable-code, both arms 74/80, four single-sided disagreements inspected, none systematic — verdict: no material regression), the corrected H-ablation (the fork's approximation machinery is off by default in either version — replacement margin 0 — and enabling it on this model buys no speed, so the running 0.1.45 lane runs exact routing), and a cutover with the rollback exercised end-to-end in both directions (~60 s warm each way; the v0.1.41 generation stays in the nix store and a config backup is held). The lane entered a monitored 24 h production probation (5-minute health + canary, one-shot automatic rollback on three consecutive failures). The two-consumer (24 GiB, batch 2) profile is unchanged and still on v0.1.41 — promoting it is a later decision (its memory regime is the 96 GB plan's). The 83.6 GiB IQ3_S on-label pack is downloaded and verified on the node and is loadable on the 48 GB node in the same pin + streamed-complement architecture as the IQ3_XXS deployment (its on-label measurement is a next step; the 96 GB plan decides the I/O regime there, not a load gate). [Final campaign report](../reports/2026-11-22-bd775i-strata-0.1.45-cutover-final.md); [three-way interim](../reports/2026-11-21-bd775i-strata-three-way-hotrod.md).

**Update (2026-12-13 — the BD775i node is now 96 GB):** the node took its second 48 GiB SO-DIMM (2×48 dual-channel, 5200 MT/s; memcpy 50-59 GB/s, STREAM triad 86.5-89.2 official formula; [hardware profile](../docs/hardware/bd775i.md), [report](../reports/2026-12-13-bd775i-96gb-qwen4-deployment.md)). With ~92 GiB usable, the 11-19 96 GB plan's central question — buffered vs `O_DIRECT` once the 9.4 GiB file-tier complement fits the page cache — is live: `STRATA_UNBUFFERED_LOAD=1` was removed from the node's strata units on 2026-12-13 on that expectation (**the reversal is a config change; the A/B is the next campaign's measurement, not an established result**). The plan's headline config B (40 GiB full arena, two-conversation 200K+128K, ~54 GiB used of 92 available) now fits and is the campaign's other item; the 83.6 GiB IQ3_S on-label pack is now fully cache-resident. Until the battery runs, 24 GiB pin + buffered remains the deployment.

**Update (2026-12-14 — the 96 GB engine tournament, measured):** three engines from pinned sources, all exact routing (verified, see the report), stock clocks, 32/48 GiB pin, IQ3_XXS: **0.1.45** (the card's production engine) 25.7-26.6 t/s @128K, 24.3 @200K; **0.1.55** (the external 59.45 reference's own commit, which self-identifies as 0.1.55, not the 0.1.52 the issue names) 25.9-28.2 @128K; **0.1.62 (tag v0.2.16, hermetic in-tree ggml) is the fastest QFN engine on this node so far: 33.9-42.0 @128K, 36.96 @200K, up to 46.4 @4K, all exact routing** (48.7 @4K is the rank-7 tail-skip variant, a separate lever with a documented output cost; the 32/48 GiB pin difference is unproven, see the report's corrections). Prefill flat ~1,020 t/s @128K across all three. At 96 GB no pin penalty shows (24/32/36/arena within noise at 0.1.45; the 32 vs 48 GiB test at 0.1.62 is confounded and pending a clean re-run) and **buffered I/O beats O_DIRECT by ~6% at 128K** (the 11-19 workaround was a 48 GB necessity; the reversal is for the tested single-consumer configuration). The pre-0.1.63 engines default to a rank-7 route-tail-skip on CUDA serve (measured +5% @4K / +19% @128K on 0.1.62, at the documented small output cost); the tournament and the [59.45 investigation](../reports/2026-12-14-bd775i-96gb-qfn-engine-tournament-and-qwen4-engram-screen.md) ran with it explicitly off. The external 59.45 t/s reference did not reproduce on this node (25.9-28.3 on its own commit, stock clocks) and stays open. The 48 GB to 96 GB comparison at a constant engine (0.1.45: 29.1/27.9 on 48 GB per the 11-21 three-way vs 25.8/26.7 on 96 GB) shows no solo-decode benefit from the RAM upgrade and possibly a small regression; the protocols differ, so a matched re-run is queued. The 96 GB value is headroom (pins, page-cache complement, concurrency, higher quants), not speed. **0.1.62 is the promotion candidate**; the deployed on-demand lane stays on 0.1.45 until a soak says otherwise.

## Links

- **Update (2026-10-08):** engine swapped llama.cpp → **Strata v0.1.41** (see the production section above): IQ2_XS, 98K, 19 GiB resident budget, ~2.7× the deep-context decode of the expert-pool profile (23.02 vs ~8.5 t/s @90K) and ~2.5–5× warm prefill; the llama.cpp config above is the frozen record. [Report](../reports/2026-10-08-strata-v0141-single-3060.md).

- Campaign report: [`reports/2026-09-02-qwen4exp-flash-next-three-gpu-campaign.md`](../reports/2026-09-02-qwen4exp-flash-next-three-gpu-campaign.md)
- Methodology: [`docs/benchmarks.md`](../docs/benchmarks.md), [`docs/multi-gpu-model-placement.md`](../docs/multi-gpu-model-placement.md)
- llama.cpp PR #27742 (Qwen4Exp), PR #28136 (direct-read lazy PLE)
