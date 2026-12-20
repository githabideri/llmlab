# BD775i Qwen4: dual-concurrency production shape (batch 2), 2026-12-20

> **Update (2026-12-20, forensics closeout):** the "~24 GiB shared (pool + cache)" memory figure in this report is resolved by [2026-12-20-bd775i-qwen4-kv-allocation-forensics](2026-12-20-bd775i-qwen4-kv-allocation-forensics.md): it is the **resident** pages of two private 10.31 GiB per-slot KV arenas plus the 12 GiB page-locked expert complement (driver-VMM `/dev/zero` mappings - resident, a different quantity from the mapped totals, 32.6 GiB at window time; 43.6 GiB by evening as the arenas grow), not a shared pool. The dual-decode measurements (7.7 s overlap, 53.0/64.4 t/s) stand; the forensics report adds two larger-prompt concurrent runs showing prefill serialization and the decode-under-prefill degradation, and records the owner's correction that 1M is the model's **official native context** (the 262K in the engine's warning is its metadata fallback; no YaRN).

One afternoon's work, scoped by the owner: make the BD775i (96 GiB, RTX 3060 12 GB) Qwen4
deployment genuinely two-session for 24/7 multi-conversation use, without another campaign.
Engine 0.1.84, UD-IQ4_XS + IQ4_NL engram, 1M INT8 KV, 20480-token hot window, the 40 GiB
conversation cache from the same day's earlier window (8 slots, 8 GiB min-free, no SSD spill).
The one config change: `--batch 1` → `--batch 2` (two carved 1M slot sessions), MTP left off
(see below for why it stays off).

## What was measured

**Truly concurrent generation.** Two independent sessions generated at the same time
(probe: 400-token limit, 34-token essay prompt each, second started 4 s after the first):
7.7 s of overlapping streaming with both streams at their solo rates (A: 396 chunks in
8.5 s, B: 396 in 9.8 s; the engine's own log: 172 tokens @ 53.0 t/s and 170 @ 64.4 t/s for
the two streams). This is batched decode, not queued requests: a queue would have shown
one stream frozen while the other ran, or both at half rate.

**MTP under dual concurrency.** With `--mtp` on in the batch-2 shape, the draft was
accepted 115/143 (80.4%) and 112/142 (78.9%) across the two streams, and per-stream
generation ran 63.8 / 72.3 t/s (+12 to 19% over the no-MTP dual). But the cost showed up
in prefill: the same 142K-token prompt took 510.5 s and 592.7 s (≈ 250 t/s) with MTP
against 93-97 s without. **MTP is left off in this shape**: the brief's own rule was to
keep it only if it improves practical serving, and a 6× prefill regression for a 12-19%
decode gain fails that test. (On batch 1 the same engine made MTP a prefill *gain*
(964 vs 833 t/s at 1M) - the interaction is specific to batch mode, where adaptive
expert prefetch is disabled; see below.)

**Prefill under batch 2, no MTP.** Once the expert tier is warm, 142K prefills ran at
1466 / 1528 / 1496 t/s (97 / 93 / 95 s) - only marginally below the batch-1 range
(1600-2100 t/s at 128K). The first cold prefill after an engine start is slower
(249 s and 225 s, ≈ 570 t/s): it pays the expert-tier warming cost. For a 24/7 engine
that rarely restarts, the warm number is the operative one (128K ≈ 95 s, 256K ≈ 3 min,
full 1M ≈ 12-13 min extrapolated).

**Memory.** At load: VRAM 11187/12288 MiB (the two slot sessions take 3.57 GiB from what
the expert cache would hold; the MTP variant adds 252 MiB). RAM 65/92 GiB used with
~44 GiB shared (the 2M-cell pool's ~24 GiB region plus touched conversation-cache
memory), 26 GiB available (admission floor 8 GiB), memory PSI full 0.00, no swap
in or out. Each 1M slot carves ~10.3 GiB pinned RAM; two slots fit with headroom, which
is why the brief's 2×512K fallback was not needed - the 1M session capability is
retained. The engine prints a warning that a fully loaded machine could not keep 8 GiB
free at full 1M saturation; the protection the owner asked for (min-free floor, no
spilling) refuses to park into that corner rather than evict or swap.

**Parked conversations and restoration.** Re-sending a held conversation is the
in-process prefix cache hitting: a 142K conversation re-sent to the same engine answered
in 2.0 s. Recall after the window's requests verified; note this model thinks before
answering, so very small token budgets (24-60) can be consumed by reasoning alone and
return an empty visible answer - a client budget issue, not a serving failure.

## Engine findings (0.1.84, batch mode)

1. `--batch` hard-disables the adaptive expert prefetch (`STRATA_ADAPT_FETCH`); an
   explicit env value is ignored while `--batch` is set (the engine logs "not used in
   this run (--batch)"). Warm-tier prefill still lands within ~10% of batch-1 rates.
2. MTP drafting works under dual concurrency (80% acceptance) but multiplies prefill
   cost ~6× in this shape - the engine does not pipeline the draft against the batched
   prefill the way it does for a single sequence.
3. The control server is stateless per request; "parked conversation" semantics come
   from the engine's caches (in-process prefix cache plus the conversation-cache
   budget), so a "return" is measured as a prefix re-hit, not a session resumption.

## Window and rollback

Downtime was 13:02-14:23 (81 min), over the 15-25 min target: three client-side test
script crashes and the MTP environment investigation consumed the budget; the engine
itself loaded in 25-35 s every time. Production now runs the batch-2/no-MTP shape;
rollback is the previous config file (batch 1 + MTP, kept at
`qwen4-serve-8095.json.bak-1220b1` in the engine directory) or the 0.1.76 install, both
verified paths from the same day.
