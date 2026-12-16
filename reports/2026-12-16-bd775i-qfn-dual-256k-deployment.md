# 2026-12-16 — BD775i 96 GB: QFN (Qwen3.8-Flash-Next) deployed as a selectable dual-native-262144 profile

One-day deployment campaign on the [BD775i node](../docs/hardware/bd775i.md) (96 GB DDR5-5200 dual channel, RTX 3060 12 GB, engine Strata 0.1.62, IQ3_XXS 75.8 GB pack, all existing assets, no downloads). Purpose: an optimized QFN setup as the everyday comparison model against the 27B — the node's 96 GB RAM finally used the way it was bought. Six stages (memory envelope, placement ladder, dual-native-256K, concurrent tuning, IQ3_S catch-up, qualification) completed in ~3.5 h with a six-hour margin against the hard stop. Production (Qwen4-35B-A3B, the boot default) never left its baseline and was re-verified at close; the two QFN profiles below are now selectable through the node's mux.

## 1. Memory envelope (IQ3_XXS, 0.1.62, 96 GB)

Full expert arena (`--resident-budget-gib 40`, pinned 39.15 GiB, all 2,653 lend slots RAM-resident) with the 26.8 GiB PLE table RAM-resident by the engine's own residency policy. Post-load ledger: RSS 93 GiB (39.5 anonymous / 49.7 file-backed), MemAvailable 36-43 GiB, memory PSI some-avg60 1.8-3.7% depending on configuration. Placement ladder (all exact routing, int8 KV, MTP): pin 32 (the 48 GB-era compromise) 22 GiB headroom, 1,177 t/s prefill; pin 35: 19.1 GiB, 1,031-1,170; **pin 40 (full arena): 43.4 GiB headroom, 1,177-1,204 t/s prefill, 67-72 t/s decode — the winner**, fastest and with the most headroom. An explicit PLE-RAM variant was skipped with engine-log proof (the residency policy already chose it; the config resolves identically). Expert-cache hit rate 48.6% (short) rising to 70-80% at 32K+ decode; the page cache absorbed 44-100% of decode NVMe reads. Verdict: at 96 GB the 32 GiB pin is no longer a compromise to defend; the full arena is the placement.

## 2. Dual native-262144 (batch 2, pin 40, no YaRN)

Progressive ladder to the native limit, both conversations independent (distinct identifiers, different documents, per-cell correctness markers; streamed responses verified end to end, reasoning included): 12.7K / 24.8K / 48.3K / 53.5K / 94.8K / 119.3K / 147.9K / 106.5K / **250.6K / 246.6K — no abort, no preemption** at any step. Operation modes measured: alternating requests; simultaneous generation (fair 36-39 t/s split, each stream unharmed); one stream generating while the other takes a long prefill (14.75 t/s, no drop below the single-stream floor); follow-up turns with prefix reuse (250K-class prefix re-read in 878 ms). Transient memory PSI some-avg10 ~30-37% during the 250K prefill + generation overlap, settling below 5%; post-window MemAvailable 30-39 GiB.

**Correction to two earlier findings.** The 2026-12-14 p7 "200K chat-prompt abort" was a client timeout on the slow 0.1.45 path (the engine had completed the prefill). The 2026-12-15 extension measured a 200K single-prompt abort on 0.1.62 in its batch-1 geometry; that abort does not reproduce here on 0.1.62 **batch 2**, where 250.6K/246.6K-token dual conversations pass with headroom against the native 262,144 (the 0.1.76 arms of that campaign aborted regardless). The previously bracketed "24.7K-200K abort boundary on the 12 GB card" is therefore not a geometry limit of this card as deployed: it holds for the batch-1/single-prompt shape and does not hold for the batch-2 dual profile.

One measured limit in the dual regime: a 250K-class conversation parks as a ~3.3 GiB snapshot in the conversation cache; the old 8,192 MiB cache held two such parks at the limit and evicted one (observed as a 264 s full re-read on the evicted session's follow-up). The registered dual profile ships `--conversation-cache-mib 12288`, which holds two 250K parks plus a 119K-class third with margin.

## 3. Concurrent performance (winning configuration)

| variant | simultaneous decode | follow-up (prefix reuse) | prefill | verdict |
|---|---|---|---|---|
| baseline (batch 2) | 36.2 / 36.9 t/s | 78 / 83 t/s | 24.0 / 12.8 / 46.9 s | reference |
| `--batch-mtp` | **47.8 / 48.2 (+31%)** | **160.7 / 107.2 (+30-80%)** | unchanged | **kept** |
| `--kv k8v4` | 40.0 / 38.5 | 97.3 / 98.0 | 24.6 / 13.0 / 48.0 | no gain over int8; KV ~10% smaller — rejected |
| `--kv-grow` | 38.1 / 38.9 | 84.4 / 117.0 | 24.1 / 12.8 / 45.3 | no clear gain at long context — rejected |

All effective runtime settings were verified from engine logs and process arguments, not from the config files. `--batch-mtp` costs ~100 MiB plus 2×50 MiB drafter state plus ~1.6 GiB of slot-session VRAM; on this 12 GB card the engine's own under-VRAM warning fired at 508 MiB free, so both registered profiles carry `--vram-reserve-mib 704` (the engine's recommendation). Exact routing was retained throughout: no MoE skip, no rank-7 tail-skip, no approximation machinery.

## 4. IQ3_S catch-up

At its full 46.05 GiB pin the previously pathological quant is healthy: 60-68 t/s decode, 1,155-1,163 t/s prefill, memory PSI ~0. The 2026-12-14 progressive decay (14.2 → 3.45 t/s across reps, 42.9% PSI) is thus settled as an artifact of 0.1.45 plus over-commit at the 32 GiB pin, not the inherent cost of the quant. Small comparison subset (four frozen agentic tasks, same box/day/harness): IQ3_XXS finished 3/4 (and was faster in every comparable finished cell); IQ3_S 2/4 (one arm hit a harness path-joining exception on the model's own output; the long-horizon task exhausted the tool-call budget in both quants). **IQ3_XXS is the registered quant**; IQ3_S is qualified and staged on the node as a measured alternative. Promoting it to the canonical row would require a mux-canonical change in the node's NixOS-owned unit — a later decision, not done here.

## 5. What is registered

Both profiles selectable through the node's mux (load is a 202-ack background switch, ~80-110 s cold; chat to an inactive row is a 503 by design; rollback to the boot default Qwen4 row verified end to end in both directions, ~50 s; the original profile files are kept as dated backups):

| profile | shape |
|---|---|
| `…-iq3xxs-solo` (port 8081) | IQ3_XXS, 0.1.62, pin 40, batch 1, ctx 208,896, int8 KV (20,480 resident), MTP spec 4, `--vram-reserve-mib 704` |
| `…-iq3xxs-dual` (port 8082) | IQ3_XXS, 0.1.62, pin 40, batch 2 + `--batch-mtp`, ctx **262,144 native** (no YaRN), int8 KV (20,480 resident), `--conversation-cache-mib 12288`, `--vram-reserve-mib 704` |

**Operating notes found while wiring this up (they apply to every strata unit on this node):** each unit is a 0.1.76 control server that owns the `strata --serve` engine as a child process; the model row reads as loaded only while the child is alive, and the child auto-respawns on the next chat request (at cold-load cost). Killing the engine process with a pattern match orphans the control server and leaves the row reading "unloaded" — stop units with the service manager only. And Qwen3.8 thinks: a `max_tokens` cap under ~100 can be fully consumed by reasoning, leaving an empty content field — smoke checks against it need a larger cap or must accept reasoning-only output.

## Limitations and open items

- IQ3_XXS is the registered quant on a small (4-task) comparison subset, not a full tournament; the dual 256K cells were measured at one run per step (no disagreement replication — the agentic extension's replication wave is the queued adjudicator for that class of claim).
- The 250K-class conversation cache park fits two at 12288 MiB; a third long conversation in the same window evicts.
- `--batch-mtp` leaves the card at ~508 MiB free (mitigated by the 704 MiB reserve); a bigger card or a KV change would relax this.
- IQ3_S remains a staged alternative; the mux-canonical switch is an NixOS-owned change.
- The 0.1.62 vs 0.1.64 build-matched re-run (nix 2.34.8 on the node breaks cmake-era nixpkgs builds; 0.1.64 is hand-built) is still queued before any further engine promotion.

Campaign mechanics: every window was a bounded systemd job with a verified watchdog; production was down in total ~40 min across two self-diagnosed harness incidents (a re-typed sha constant and a pkill-based restore trap), every second accounted for; the pre-existing 12-14/12-15 watchdog-arm-verification rule held and no unattended stall occurred.
