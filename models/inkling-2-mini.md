# Inkling 2 Mini

**Model:** Inkling 2 Mini — Thinking Machines' 26.4B looped-MoE, **3.4B active per token** (3,072 routed experts), **1M native context**, reasoning with a graded `reasoning_effort` budget. The looped-MoE design is the family's signature: few layers, iterated computation, a small active set.

**Tested quantizations:** ISTA GSQ-RCO `IQ3_S` (11.43 GB, the daily quant), `IQ3_XXS` (10.61 GB), `Q2_K_XL` (9.79 GB); Unsloth `UD-Q2_K_XL` (9.14 GB). All four loaded and measured; `IQ3_S` is the deployment quant. On the 8-prompt shallow battery both Q2 variants are quality-neutral vs IQ3_S (8/8 each, tool calls included), but UD-Q2 is *not* a safe daily substitute at the deeper agentic battery.

**Status:** ✅ **Served on the BD775i node, port 8094** — **PolyStrata `42e489d1`** + ISTA IQ3_S, q8_0 KV on GPU, 262,144 window, 2 slots, thinking `medium`, no drafter. **Adopted 2026-12-01** after passing the standing 6-hour adoption gate (0 errors, 54/54 canaries, zero drift, flat memory). The stock engine (strata-inkling 0.1.70, pin `4560d037`) stays installed as the vision option — the PolyStrata build has no vision path (the stock engine's vision addendum: 5/5 tasks, 36/36 assertions, ~0.6 s per image, zero text regression).

---

## Adopted config (live since 2026-12-01)

**Hardware:** the BD775i node — Ryzen 7 7745HX, RTX 3060 12 GB, 96 GB DDR5 dual-channel since 2026-12-13 (single-channel at adoption), 512 GB NVMe, NixOS 26.11. [Hardware profile](../docs/hardware/bd775i.md).

**Engine:** PolyStrata fork at `42e489d1` (+ the separate vision add-on build for the stock option). PolyStrata's two measured properties that matter here: it reuses its prefix cache across requests (a full 256K prompt re-read in under 65 ms), and it carries the bounded thinking-budget behaviour that turns the model's signature long-task runaway into a clean timeout.

**Config:** `262144` max context · q8_0 KV on GPU · 2 slots (chosen for parking-arena capacity, **not** speed — the engine serializes regardless) · thinking `medium` · no drafter.

## Measured

Context ladder, decode t/s (PolyStrata + IQ3_S, the adopted shape):

| Occupied | 8K | 16K | 24K | 32K | 48K | 64K | 96K | 128K | 160K | 192K | 224K | 256K |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| decode | 52.3 | 49.3 | 46.7 | 44.2 | 39.8 | 37.0 | 28.2 | 24.3 | 21.1 | 19.9 | 19.1 | 18.3 |
| prefill t/s | 1,067 | — | — | — | — | — | — | — | — | — | — | 463 |

No prefill cliff at the window edge. The engine A/B against the stock 0.1.70 at 32K/64K/128K: **43.9 / 38.0 / 28.3** (PolyStrata) vs **25.7 / 17.5 / 10.3** (stock) decode — the stock engine loses 41-64%, and 6-7× on prefill (a dead TG=1 tensor-core path; 0.1.71's TG=8 fixes it 3.0-3.9×, which is upstream issue material, not something we patched locally). **Quality: 9/12 vs 7/12** on the 17-task agentic corpus. **Retention: 12/12** needles at all three tested depths and all 12 ladder depths, on both engines.

**Parking (the point of the 2 slots):** a parked conversation survives 30-minute reactivation at 99.93-99.99% cache reuse; at 3-6 hours the reuse decays to 0% (time-based cache expiry — the honest multi-hour form is a 23 s re-prefill at 24K, not a resurrection). **6 h adoption gate:** 0 errors, 54/54 canaries, zero drift, flat memory. **Power:** 12.1 W idle, 170 W cap in prefill and decode.

**DFlash2** (the family's drafting system): not a lever on a 12 GB card in multi-slot serve — drafts only fire at ≤8K and lose there, zero drafts at ≥20K in every arm tested (including the upstream #7388 GPU-codebook fix, whose 24 GB numbers do not transfer to a 12 GB hybrid-residency card). In forced 1-slot mode it is a small 32-50K lever (~+10%). Stays off.

## What 96 GB does and does not do here (established 2026-12-01, re-confirmed at the 12-13 upgrade)

The adopted shape is **GDDR6-bandwidth-bound**: at 32K-128K both engines hold all 3,072 experts in VRAM, and decode traffic stays on the card — PCIe and host DDR are off its path. The node's 2026-12-13 move from 48 GB single-channel to 96 GB dual-channel therefore does not move this deployment. The binding limit on this model here is the 12 GB card itself; the natural home for deep multi-consumer Inkling is a 24 GB+ card (an owner decision, out of scope on this node).

## Known issues

- The engine **serializes** regardless of slot count: 2 slots buy parking capacity, not parallel decode.
- The stock engine's flat ~145 t/s prefill (the TG=1 dead path) and the reply-budget cliff on long agentic replies are stock-engine defects; the adopted shape sidesteps both (the budget cliff lives in the stock serve, the TG=1 fix is upstream 0.1.71+).
- Vision is stock-engine-only on this node (the PolyStrata build has no vision path); the two are VRAM-exclusive on the one card.

## Changelog

- **2026-11-29:** the engine optimization campaign against native strata-inkling 0.1.70 (the native-vs-PolyStrata gap, the DFlash2 null, the Q2 quality-neutrality on the shallow battery). [Report](../reports/2026-11-29-inkling-2-mini-strata-campaign.md)
- **2026-12-01:** follow-up campaign under the amended objective (self-contained best-configuration, agentic quality primary); PolyStrata + IQ3_S adopted as the 8094 console serve; the seven corrections to the 11-29 report; the vision addendum. [Report](../reports/2026-12-01-inkling-2-mini-3060-follow-up-campaign.md)
- **2026-12-13:** node moved to 96 GB dual-channel. No change to this deployment (VRAM-bound; section above).

## Links

- [2026-11-29 campaign](../reports/2026-11-29-inkling-2-mini-strata-campaign.md) · [2026-12-01 follow-up and adoption](../reports/2026-12-01-inkling-2-mini-3060-follow-up-campaign.md)
- [Hardware profile: BD775i SE](../docs/hardware/bd775i.md) · [Strata semantics and supply chain](../docs/strata.md)
