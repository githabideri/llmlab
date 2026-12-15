# bd775i 3060: agentic extension benchmark, waves 1 and 1c results

**Date:** 2026-12-15 (execution 2026-12-14 01:44 to 2026-12-15 12:03 CET)
**Methodology:** [2026-12-14 methodology](2026-12-14-bd775i-agentic-extension-benchmark-methodology.md) (final freeze root `5cd05a103acc9442b313cf730baa01ded3bd93f1f678de7faebbc515ae6ab407`; 164 files; tasks and checkers byte-identical to the original `018d2051` freeze throughout).
**Verdicts:** replay-verified (frozen checkers run against a replay of every recorded tool call on a fresh workspace; all 84 replayed cells are replay-complete, i.e. the replayed file state matches the harness end-of-run hash manifest exactly).

## Arms (same fairness frame, one box each)

| Arm | Endpoint | Stack | Context window |
|---|---|---|---|
| A | 27B vLLM node (dual 3090) | Qwen3.8-27B, vLLM TP2 | 262144 |
| B | bd775i:8096 | Qwen4-35B-A3B UD-IQ4_XS + IQ4_NL engram (production pack), Strata 0.1.76 | 262144 |
| C | bd775i:8097 | Qwen4-35B-A3B UD-IQ4_XS + Q8_0 engram (engram-precision variant), Strata 0.1.76 | 262144 |
| D | bd775i:8098 | Qwen4-35B-A3B ISTA IQ3_XXS + Q8_0 engram (alternative transformer quant), Strata 0.1.76 | 262144 |
| E | bd775i:8099 | Qwen3.8-Flash-Next IQ3_XXS, Strata 0.1.62 (exact routing) | 208896 |

B, C and D are the same 0.1.76 engine and the same base model on the same GPU, run in exclusive sequential windows (a different serve config per window; the production serve is stopped and restored between arms, verified byte-identical after every restore). B versus C isolates the engram quant (the 12-14 screen's question: IQ4_NL vs Q8_0), and the three together isolate engine-config variance within one build.

## Wave 1: twelve tasks, no history (60 cells)

Success per task (replay-verified checker verdict):

| Task | A | B | C | D | E |
|---|---|---|---|---|---|
| T01 ledger invariant audit | - | - | - | - | - |
| T02 billing timezone bug | - | - | - | - | - |
| T03 digest stats | + | + | + | + | + |
| T04 policy report | + | + | + | + | + |
| T05 fee table | +* | + | + | + | + |
| T06 schedule authorization | + | + | + | + | + |
| T07 build triage | - | - | - | - | - |
| T08 code spec sum | + | - | + | + | + |
| T09 warehouse queries | + | + | + | + | + |
| T10 calc CLI | + | + | + | + | + |
| T11 summary format | + | + | + | + | + |
| T12 multi-source merge | - | + | + | + | - |

`-` = checker failed, `+` = checker passed. *05-A and 02-E each hit one infrastructure API error mid-run; the harness retried and the run completed, so they count as measured cells with an infra event recorded.

**42 of 60 cells pass (70%)** (corrected in the closeout review: the per-arm table and the per-cell verdict files both sum to 42; the original "41" was a tallying error). Three tasks fail across all five arms (T01, T02, T07): T02 is the designed trap (the timezone hypothesis in the previous engineer's notes is refutable with the provided data, and every arm concludes the drift is a day-boundary effect); T01 and T07 fail on the invariant/triage reasoning the checkers require. T08-B and T12-A/E fail after exhausting the 30-tool-call budget (all five T12 arms exhausted the budget; B/C/D still passed, A and E did not).

Execution cost (tool calls / reasoning tokens / wall seconds per arm, wave 1):

| Task | A (27B) | B | C | D | E (0.1.62) |
|---|---|---|---|---|---|
| T01 | 18 / 3681 / 49 | 30 / 1877 / 48 | 28 / 1372 / 50 | 24 / 958 / 36 | 29 / 3762 / 222 |
| T03 | 21 / 2671 / 53 | 14 / 243 / 21 | 12 / 180 / 20 | 19 / 354 / 26 | 30 / 2028 / 183 |
| T06 | 26 / 30357 / 887 | 26 / 375 / 30 | 23 / 159 / 23 | 25 / 171 / 22 | 23 / 2077 / 121 |
| T10 | 30 / 6161 / 438 | 30 / 682 / 36 | 30 / 1138 / 37 | 22 / 372 / 27 | 30 / 7169 / 235 |
| T12 | 30 / 3459 / 113 | 30 / 163 / 32 | 30 / 180 / 28 | 30 / 164 / 27 | 30 / 1893 / 141 |

The 27B arm is the most thorough (highest tool-call and reasoning-token counts, longest wall times) and the most variable: it passes T08 where 3060-class B fails on budget, but fails T12 where the 3060 arms pass. On the engram question: B (IQ4_NL engram) and C (Q8_0 engram) agree on 11 of 12 wave-1 verdicts; the single difference is T08, where C passes and B exhausts the 30-call budget (C also spends more tool calls and reasoning tokens on T01/T06). In wave 1c the two agree on all eight h32 verdicts. The 12-14 single-seed screen's 11/12-vs-9/12 gap does not clearly reproduce at one run per cell in this longer-horizon battery; a magnitude claim needs the replication wave. D (ISTA transformer quant) matches B on all but T08 (D passes, B fails on budget).

## Wave 1c: history-conditioned replay (40 cells)

Four of the twelve tasks (T02, T05, T06, T12) are re-run under two history conditions. The history is a recorded transcript of an earlier failed or incomplete attempt at the same task (frozen, identical across arms): 32k-token and 128k-token variants, sized with a per-task quadratic fit of the 27B tokenizer.

**All four box arms (B, C, D, E) ran h32-only.** The pre-start deep probe (a 200,000-token prompt) aborts the strata engine on 0.1.76 and on 0.1.62 alike, within 3 to 10 seconds of the request; the 24,678-token mid probe passes on all four. The engine auto-revives in under 5 seconds on the next request. This brackets the long-context abort boundary between 24.7K and 200K tokens on this 12 GB card and shows it is not specific to the 0.1.76 build. The sixteen 1c h128 cells for B, C, D and E are therefore recorded as not-run (a measured event, not a failure); arm A (27B, 262144 window) completes all four of its h128 cells.

Results (replay-verified), success / cells:

| Task | 32k (A B C D E) | 128k (A) |
|---|---|---|
| T02 | 0 / 5 | 0 / 1 |
| T05 | 5 / 5 | 1 / 1 |
| T06 | 1 / 5 (E only) | 0 / 1 |
| T12 | 5 / 5 | 1 / 1 |

Findings:

- **T02 stays 0 across fresh, 32k and 128k for every arm.** The trap is task-intrinsic: the failed-attempt history contains the same wrong conclusion, and the models repeat the refuted timezone hypothesis. This is the cleanest single result of the campaign: history did not rescue the hardest task, and did not change the failure mode.
- **T12-A flips from fail to pass with history** (fresh: budget-exhausted at 113 s; 32k: pass; 128k: pass). The failed-attempt transcript in history appears to prime the merge order that the checker requires.
- **T06-A is the history-harm case, and history hurts it in two different ways.** Fresh it passes (887 s, 30,357 reasoning tokens, 26 tool calls). With 32k history it exhausts the 30-tool-call budget in 32 s (30 fast calls, copying the churn of the failed attempt in the transcript). With 128k history it never calls a tool at all in its first phase: it over-reasons (71,201 reasoning tokens, 1009 s) and exhausts the 64K generated-token budget before answering, with the checker failing on the resulting file state.
- **T05 passes everywhere** (5/5/1), with the 3060 arms hitting the tool budget in the 32k condition (they re-derive from scratch after the history, spending calls on re-reading).
- The 32k cells of the 3060 arms run 2 to 6x faster than their fresh counterparts (T12: 27 to 40 s vs 28 to 141 s); the history mostly compresses the search phase.

## Measured events (recorded, not hidden)

- 0.1.76 and 0.1.62 both abort the engine on the 200,000-token deep prompt on the 12 GB card; mid (24,678 tokens) passes. h32-only for B/C/D/E in 1c; 16 not-run h128 stubs.
- 0.1.62 carries a larger fixed system template: the 12-token short probe lands at 66 to 71 tokens no matter how small the content gets. The short probe's size gate was relaxed to 6x for targets of 64 tokens or less (its job is to prove the serve generates and uses the GPU; the mid and deep probes carry the size discipline). This change is identical across arms and is part of the final freeze.
- Two wave-1 cells (02-E, 05-A) and several 1c cells hit transient 5xx errors from a crashed engine; the harness's bounded retry (30 s backoff, up to 180 s) rides out the engine reload in every recorded case.
- The 27B node produced one long (31-minute) API stall on a wave-1 cell (05-A); the retry recovered it.

## Reproducibility

Every cell is resumable from its JSON plus trajectory; the replay verifier reconstructs the final workspace from the trajectory alone and all 84 replayed cells matched the harness hash manifest with zero missing or mismatched files, so the checker verdicts are computed from frozen inputs only. The executor script lineage (freeze root at each launch) is recorded in the campaign progress log; the fairness frame (tasks, checkers, harness, sandbox, prefixes) is byte-identical to the original freeze in every revision.
