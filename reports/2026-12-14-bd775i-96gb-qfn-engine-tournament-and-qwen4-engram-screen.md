# BD775i 96 GB: the QFN engine tournament, the 59.45 reference, and the Qwen4 engram screen

**Node:** the BD775i SE (Ryzen 7 7745HX, RTX 3060 12 GB, 96 GB DDR5 dual-channel since [2026-12-13](2026-12-13-bd775i-96gb-qwen4-deployment.md), 512 GB NVMe, NixOS). **Model:** Qwen3.8-Flash-Next (Qwen4Exp) ISTA GSQ-RCO IQ3_XXS (75.8 GB, resident on the node). **Engines:** three Strata builds from pinned sources, all on stock GPU clocks. One overnight measurement window (production service stopped, restored and verified at close), plus a short routing-verification window the next morning.

**Headlines (measured):**

- **Strata 0.1.62 (tag v0.2.16) is the fastest QFN engine measured on this node so far: +30-55% decode vs 0.1.45 and 0.1.55** at equal model, pin, routing, and clocks (128K: 36.8-38.3 vs 25.7-26.6 vs 25.9-28.2 t/s; 4K up to 48.7; 200K 36.96). Prefill is unchanged across the three (~1,020 t/s at 128K).
- **The comparison is under exact routing, verified, not assumed.** The pre-0.1.63 engines enable a route-tail-skip approximation by default on CUDA serve (rank 7, an "owner decision" from 0.1.42 per the source). A controlled three-way run (env unset / `STRATA_ROUTE_TAIL_SKIP=0` / `=7`) this morning established which mode each overnight arm ran in: all six were explicit `=0` (exact routing, 0.1.41-equivalent bytes). The same A/B also measures the skip lever itself: on 0.1.62 it is +5% at 4K and +19% at 128K, at the documented quality cost (answers differ slightly from the exact path).
- **The external 59.45 t/s single-3060 reference did not reproduce, and the open question stays open with its variables listed.** The reporter's own distribution commit, built here, does 25.9-28.3 t/s. We correct our earlier reading of the source: the 59.45 figure is the route-prior-**off** number (the 78.2 figure is the prior-on variant), so approximation does not explain it; the remaining unisolated variables are the reporter's +850 GPU-memory overclock, k8v4 KV, elastic-VRAM/expert-cache geometry, PLE I/O, and whether his build ran with the then-default tail skip on.
- **Qwen4-35B-A3B engram precision (IQ4_NL vs Q8_0): a clean screen, not a verdict.** The Q8_0 table (21.8 GB, unsloth) boots in the production 0.1.76 engine (tensor-compatible) and produces token-identical answers to the production IQ4_NL table on 12 planted-fact questions at 116K and 234K, with identical prefill (61.0 vs 61.6 s). Retrieval precision is at or below the noise floor; the community's agentic-quality claim (coding, reasoning, tool calling) was not tested here and is the next battery. Both artifacts are now local, so that experiment costs no downloads.

## Goal

1. Run the QFN engine tournament the 11-19 96 GB plan left open: 0.1.45 (the node's historical solo control) vs the 59.45-reporter's commit vs 0.1.62 (the last pre-regression release), plus the 48 GB-era questions now answerable at 96 GB (pin size, buffered vs direct I/O).
2. Investigate the external 59.45 t/s reference (Strata issue #4978) as far as this node can.
3. Screen the Qwen4 engram precision question (production IQ4_NL vs Q8_0) on the production engine.

## Setup

**Builds (pinned, supply-chain hardening: no auto-update, no installer, hash-pinned ELFs in the private evidence store):**

| Engine | Built from | Notes |
|---|---|---|
| 0.1.45 | tag `v0.1.45`, llama.cpp pinned `3cf03257` | the 11-19 solo-lane engine (that lane ran 0.1.41 until Nov 21, 0.1.45 from Nov 22; the engine self-reports its version, arms are labelled by that line) |
| 0.1.55 | commit `c62d5e3a` (the 59.45 reporter's distribution commit; v0.2.9) | **self-identifies as engine 0.1.55**, not the 0.1.52 the issue names; llama.cpp pin as 0.1.45 |
| 0.1.62 | tag `v0.2.16` | hermetic in-tree ggml vendor (cleanest build story of the three: no external submodule fetch) |

**Common shape:** native IQ pack (GGUF mmap'd in place, PLE table in RAM per the engine's residency policy), `--spec 4` + MTP drafter, int8 KV, 208,896 max context, 32 GiB or 48 GiB expert pin (the "arena"), single consumer, temperature 0, stock GPU clocks (the reporter's +850 memory overclock was deliberately not reproduced), exact routing: `STRATA_ROUTE_TAIL_SKIP=0 STRATA_ROUTE_PRIOR=0` in the serve environment. Cells: 512 output tokens at 4K / 128K / 200K occupied context, 1-2 reps, sustained t/s over all streamed tokens (the model is a thinking model; the measured rate includes its reasoning stream, which is the number a single consumer experiences).

**Routing verification (the next morning, 0.1.62, 32 GiB pin, one cell each):**

| Serve environment | Engine banner | 4K t/s | 128K t/s |
|---|---|---:|---:|
| unset (the built-in default) | `STRATA_ROUTE_TAIL_SKIP=7 is ON (default): ... (+10..20% decode ...); =0 turns it off` | 47.5 | 43.8 |
| `=0` (the overnight arms' setting) | (no line; rank 0) | 45.0 | 36.8 |
| `=7` (explicit) | `STRATA_ROUTE_TAIL_SKIP=7 is ON: ...` | 48.7 | 44.5 |

Three facts follow: the built-in default is the rank-7 skip (explicit `=7` reproduces it within noise); `=0` is the silent case, and all six overnight engine logs are silent while their measured cells sit on the `=0` side of this table, not the default side; therefore every tournament arm ran exact routing. The same block is present and identical in the 0.1.45/0.1.55 sources. Run-to-run spread on a fixed config is ±5% (three 128K measurements of the `=0` config across two days: 38.3 / 33.9 / 36.8).

**Qwen4 engram arms (production engine 0.1.76, unchanged config, 262K window, INT8 KV, MTP-3):** E0 = the production pack (UD-IQ4_XS transformer + IQ4_NL engram, 11.5 GB); E1 = the same transformer with the Q8_0 engram (21.8 GB, unsloth's `engram/` directory; the table's tensor name and shape are identical, which is the compatibility gate). Short battery: 3 agentic tool-call, 2 executable-code, 2 reasoning, 1 1024-token generation, plus 65K/131K-context items; long-context: 12 planted facts each in a 116K and a 234K document, cold runs.

## Results

**QFN decode (sustained t/s; exact routing; medians of the reps):**

| Engine | 4K | 128K | 200K |
|---|---:|---:|---:|
| 0.1.45, 32 GiB pin | 25.2 / 28.1 | 25.7 / 26.6 | 24.3 |
| 0.1.45, 32 GiB pin + O_DIRECT file tier | 18.3 / 19.7 | 24.7 / 24.3 | - |
| 0.1.45, 36 GiB / full arena | 27.1 / 26.3, 27.7 / 30.3 | 27.7 / 27.1, 26.6 / 26.9 | 27.8 |
| 0.1.55 (reporter commit), 32 / 48 GiB | 26.0 / 25.5, 28.3 | 25.9, 28.2 | - |
| **0.1.62, 32 / 48 GiB** | **37.9 / 41.1 / 46.4** | **38.3 / 33.9, 44.5 (default-skip)** | **36.96 (repeat)** |

Prefill: ~1,020 t/s at 128K on all three engines (the 128K cold read of 128,051 tokens in 122-129 s). Resources were never the constraint: RAM peaked at 45-70 of 92 usable GiB, memory PSI 0-22% full, VRAM ~11.5 of 12 GiB on every arm.

**Against the 48 GB history (measured 2026-11-19, same 0.1.41/0.1.45 lane, single channel):** the 32 GiB pin did 21.7 t/s at 128K and 10-13 at 200K. At 96 GB, 0.1.45 does 25.7-26.6 at 128K (+19%) and 24.3 at 200K (about 2x): the 48 GB node's pin ceiling (32 GiB was the max that fit) is gone, and the 200K cliff is gone too. The 32 GiB pin is enough: 24/32/36/full-arena all landed within noise of each other on 0.1.45, and bigger pins bought nothing on 0.1.62 either (32 GiB 38.3 vs 48 GiB 44.5 at 128K is the rep spread plus the default-skip confound, not a pin effect; see the A/B table above, which holds the pin fixed). **Do not generalize the 32 GiB-pin result to concurrent workloads: it is a single-consumer shape.** Buffered I/O beat O_DIRECT by ~6% at 128K on 0.1.45: at 96 GB the file-tier complement fits the page cache, so the 11-19 O_DIRECT workaround (a 48 GB necessity) is now a liability in the tested configuration.

**The 59.45 reference (external, Strata issue #4978).** A single RTX 3060 (12 GB), 62 GB RAM, CachyOS, engine 0.1.52-era distribution (`c62d5e3a`), k8v4 KV, 960 MiB VRAM reserve, elastic VRAM, spec 4 + MTP, GPU memory overclock +850, 170 W power limit. The reporter's own numbers: **59.45 t/s with route-prior off; 78.2 with route-prior on** (prior-on is an approximation that biases routing toward resident experts; it degrades output). His A/B/A found enabling expert residency made *his* configuration slower (49.55 to 45.75), which he attributed to pinned experts starving the streaming working set at 62 GB.

Status on this node: not reproduced, and not closed. We built his exact commit (it self-identifies as engine **0.1.55**; the issue says 0.1.52, and the tag carrying 0.1.52 is v0.2.7. We record the discrepancy with the source evidence, and we note a later commenter in the issue identifies 0.1.55 on a different, dual-3090 system, so the version line in that thread is not uniform). His commit measured 25.9-28.3 t/s here with exact routing and stock clocks. Since the 59.45 figure is *not* the route-prior number, the remaining unisolated variables are: the +850 memory overclock (we deliberately did not reproduce it), k8v4 vs int8 KV, the elastic-VRAM/expert-cache geometry against our 32/48 GiB pins, PLE I/O, and whether his build carried the then-default rank-7 tail skip (it would, if he did not set the env; his post does not say). A 0.1.52-tag build with k8v4 + the overclock is the controlled follow-up if the question is worth closing.

**Qwen4 engram (E0 IQ4_NL vs E1 Q8_0):**

| | E0 | E1 |
|---|---:|---:|
| Agentic tool-call items | 3/3 | 3/3 |
| Executable code | 2/2 | 2/2 |
| Reasoning | 1/2 (one genuine instruction-following miss, no final-answer line; the other apparent miss was the fixture's own wrong expected value, the model answered correctly) | same pattern |
| Planted facts, 116K doc | 6/6 | 6/6 |
| Planted facts, 234K doc | 6/6 | 6/6 |
| Answer text | token-identical to E1 on all 12 | (same) |
| 116K cold prefill | 61.0 s (1,907 t/s) | 61.6 s (1,892 t/s) |
| Short generation | ~90 t/s | ~98 t/s |

The question this answers: **retrieval precision.** IQ4_NL and Q8_0 produce the same answers and the same speeds here, so the community anecdotes that lower engram precision hurts are not supported by this node's measurements for factual retention, and the Q8 table is a drop-in (no prefill cost: the larger table is still file-backed and the prefill is the transformer's, not the table's). The question it does **not** answer: whether Q8 improves coding, reasoning, tool-calling or general agentic quality (the workload class the anecdotes concern); one run per fixture is a screen, not a battery. Next: the full agentic fixture battery with both tables, all else fixed.

## Failures, negative findings, operational lessons

- **The 0.1.76 serve double-forks.** Killing the serve process orphans the engine and its ~11 GB of VRAM; the first E1 run OOM'd on that residue. Rule adopted: any engine transition verifies `nvidia-smi` is actually free and kills by verified command line, not by pattern. This belongs in the node's watchdog and service-transition procedures.
- **0.1.76 keeps an intra-process token-level KV cache across conversations.** A 234K document sharing ~100K of prefix with an earlier conversation in the same process read only the delta (134K tokens, 1,494 t/s); a fresh process pays the full cold prefill. No disk persistence was found. This shapes the 512K/1M admission-test design (a "1M conversation" on a long-lived serve is not the same physical object as a 1M cold prefill).
- 0.1.76 on sm_86 turns on 19 speed switches by default, including non-bit-for-bit ones; cross-machine "same engine" comparisons must declare this.
- A transient SSH kex-reset episode on the node (self-recovered within a minute, host healthy throughout) was noted once and is open for recurrence.
- The 12-09 fixture battery's data directories on the build machine were found empty; the overnight subset was reconstructed with the exact prompts persisted. The box-side copies were checked before treating the original 90 as lost.

## What this report does and does not establish

- It establishes the 0.1.62 advantage **under exact routing, stock clocks, single consumer, 32/48 GiB pin, this node's pack and profile**. It does not establish it for concurrent consumers, other pins, other cards, or with the default skip on (where it is larger, at a small output cost).
- It establishes the buffered-vs-direct reversal **for the tested 0.1.45 configuration at 96 GB**.
- It does not close the 59.45 question. It narrows it (prior ruled out as the cause of that figure) and lists what is left.
- It does not make a quality verdict on engram quantization. It makes a retrieval verdict (null) and a compatibility verdict (Q8 boots).
- The 1M-context residency prediction on the Qwen4 card remains a prediction.

## Next (the node's standing program, in order)

1. The Qwen4 agentic-quality battery: IQ4_NL vs Q8_0 on the full fixture set (tool-calling, coding, reasoning, long-horizon), both artifacts local, no downloads.
2. Acquire the ISTA-DASLab Qwen4 GSQ-RCO IQ3_XXS transformer pack (~15.5 GB; the node has ~55 GB headroom after this) and run it with the Q8 engram.
3. The 0.1.63+ regression ladder on this node (0.1.64/0.1.66/0.1.73) with exact routing: the upstream Ampere and low-VRAM regressions (#6799, #8598) are unverified here, and the L3-prefetch ablation only exists from 0.1.63.
4. llama.cpp with PR #33963 (MoE expert cache in the compute graph, merged 2026-12-09) as the modern-engine screening build.
5. The QFN IQ3_S battery (83.6 GB pack, already on the node) on the 0.1.62 configuration, and the 512K/1M Qwen4 admission test designed around the intra-process KV finding.

## Reproducibility

Engines: the three pinned sources above, standard CUDA build (no installer; the node's package manager builds from the pinned archive; ELF sha256s recorded in the private evidence store). Configuration: the flag list in Setup is the complete per-arm command line; the only environment variables are those named (auto-update off, prefill CPU share off, the two routing variables). Fixtures: the hA document family from the 11-18/11-19 campaigns (sha256 in the evidence store); the engram artifacts are the two named GGUF tables. Raw engine logs, per-cell JSON, driver logs, and build records are in the private evidence store; the sanitized per-cell numbers are in the tables above.

## Related

- [2026-12-13: the 96 GB upgrade and the Qwen4 deployment](2026-12-13-bd775i-96gb-qwen4-deployment.md) (the machine, the power model, the production Qwen4)
- [2026-11-19: the 48 GB prefill root-cause series](2026-11-19-bd775i-strata-prefill-root-cause.md) (the 96 GB plan this executes; the O_DIRECT workaround now reversed)
- [2026-11-22: Strata 0.1.45 promoted to production](2026-11-22-bd775i-strata-0.1.45-cutover-final.md) (the historical control, including its exact-routing H-ablation)
- [Qwen3.8-Flash-Next card](../models/qwen3.8-flash-next.md) · [Qwen4-35B-A3B card](../models/qwen4-35b-a3b.md) · [BD775i hardware profile](../docs/hardware/bd775i.md)

## Corrections (2026-12-14, same day; the statements above stand as written, these replace their conclusions)

1. **The 48 GB historical comparison above was misattributed, and the corrected comparison does not show a RAM benefit for solo decode.** The sentence "the 32 GiB pin did 21.7 t/s at 128K and 10-13 at 200K" mixed two arms of two reports: the 21.7 is 0.1.41 at the 32 GiB pin (the 2026-11-20 solo report), and the 10-13 is that report's **24 GiB pin** arm (the two-conversation production profile), not the 32 GiB one. At 32 GiB pin, 0.1.41 did 21.6 at 200K (11-20) and 22.7 (11-21 re-run): there was no 200K cliff at the 32 GiB pin on this node. The engine-matched comparison is therefore: **0.1.45 @48 GB** (the 2026-11-21 three-way: 29.1 at 128K, 27.9 at 200K; 1024-out cells, three balanced orderings, O_DIRECT file tier, fresh engine process per cell) versus **0.1.45 @96 GB** (this campaign: 25.8/26.7 at 128K, 24.3 at 200K; 512-out, two reps, buffered I/O, fresh process per arm). At the same engine the 96 GB node is 9-13% *lower*, not higher. The protocols differ (output length 1024 vs 512, ordering scheme, I/O mode, day-level variance of the kind the 11-21 report itself records; the only measured I/O effect is ~6% in favor of buffered, the wrong direction for this delta), so this is not yet a regression either. The established gain in this cluster is the **engine upgrade** (0.1.45 to 0.1.62, +41% at 128K), not the RAM. What the 96 GB upgrade does establish is headroom: larger pins and page-cache complements fit without memory pressure in most cells (see correction 4), and it unlocks concurrency and higher-quantization work (the two-session contract and the IQ3_S/ISTA work are pending). A protocol-matched 0.1.45 re-run at 96 GB (the 11-21 cell protocol, both I/O modes) is queued to settle the comparison.
2. **Headline numbers must separate exact routing from the tail-skip lever.** "Up to 48.7 at 4K" in the results table is the explicit rank-7 skip measurement from the verification window; the best **exact-routing** 4K on 0.1.62 is 46.4. The 44.5 at 128K in that table is likewise the default-skip run. The exact-routing 128K values on 0.1.62, in full: 38.3 (32 GiB pin, run 1), 33.9 (32 GiB pin, repeat), 42.0 (48 GiB pin, one rep) - the 48 GiB arm, which was dropped from the published table, is the fastest of the three. Exact routing remains the quality-first reference; the skip variants are a separate lever with a documented output cost and an unmeasured agentic-quality cost.
3. **The run-to-run spread is wider than "±5%".** The three exact-routing 0.1.62 measurements at 128K are 38.3 / 33.9 / 36.8: about 13% peak to peak. The per-cell values above are the actual range; no smoothing is applied.
4. **"Resources were never the constraint" is withdrawn in that generality.** Per-arm memory PSI (10 s full, peak, from the campaign records): 0.1.45 arms 0.0-0.2%; 0.1.55 6.2-9.7%; 0.1.62 15.8% (32 GiB arm; RAM minimum 21.9 GB free) and 21.7% (48 GiB arm; 40.9 GB free). The pressure concentrates in 0.1.62's 128K cells (its resident footprint is the largest), so that engine's 128K numbers may sit near the edge of a memory-pressure effect; a per-cell re-run with PSI sampled per cell is queued before the 0.1.62 numbers are treated as its ceiling.
5. **The pin comparison is partly confounded, as flagged, and the raw data is more even than the table implied.** "32 GiB is sufficient" mixed the 48 GiB arm's overnight runs with the 32 GiB default-skip verification runs. The raw data, all exact routing: 32 GiB pin 128K 38.3/33.9 versus 48 GiB pin 128K 42.0 (one rep, single day). That is no evidence of a pin penalty at 96 GB, but with 1-2 reps per cell and the PSI difference above, it is a hint, not a conclusion; the clean pin test is the protocol-matched re-run of correction 1. The two-session contract (the original 200K+128K) remains the real pin question and is still outstanding.
