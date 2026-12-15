# BD775i agentic extension benchmark — frozen methodology (2026-12-14)

The companion to the [2026-12-14 Qwen4 engram agentic
battery](2026-12-14-bd775i-96gb-qfn-quant-prefetch-llama-moe-cache-and-qwen4-engram-agentic.md):
that run was a 12-task screen with one model configuration; this is the
full, separately scored long-horizon agentic benchmark it was promoted
into. This document publishes the frozen design **before** the results,
so the methodology is verifiable, not just described. Results land in a
later report.

## What it measures

Autonomous competence, not instruction following: 12 structured tasks
that measure whether a model can finish multi-step work with
deterministic tools, hold a long-horizon plan, abandon a wrong
hypothesis on evidence, and not regress what it already fixed — run
against the estate's five local model configurations with a common
capability budget, hidden pre-registered checkers, and full trajectory
capture. It is the second half of the Qwen4 engram question
(engram precision as a quality lever) and the measurement behind the
observation that the 35B MoE is fast but the 27B dense still feels
smarter at agent work.

## Arms

| Arm | Model | Where | Engine | Role |
|---|---|---|---|---|
| A | Qwen3.8-27B | fleet vLLM node (dual 3090) | vLLM | standing quality reference; cross-machine/engine confound declared |
| B | Qwen4-35B-A3B, UD-IQ4_XS + IQ4_NL engram (production pack) | the BD775i node | Strata 0.1.76, production config | existing production baseline |
| C | Qwen4-35B-A3B, UD-IQ4_XS + Q8_0 engram | the BD775i node | Strata 0.1.76, same config | isolated engram-precision experiment (B vs C) |
| D | Qwen4-35B-A3B, ISTA GSQ-RCO IQ3_XXS + Q8_0 engram | the BD775i node | Strata 0.1.76, same config | alternative quantization strategy; joins wave 1 if the pack is boot-verified, else wave 1c |
| E | Qwen3.8-Flash-Next IQ3_XXS | the BD775i node | Strata 0.1.62, 32 GiB pin, exact routing | the large-sparse challenger as an everyday agentic model |

Future arms are admitted only when existing measurements justify them
(QFN IQ3_S on the qualified winning engine; Qwen4 Q6_K_XL with the
best-supported engram). No premature expansion.

## Fairness frame (frozen before any arm runs)

Frozen artifacts, versioned and hashed, identical for all arms: system
prompt, per-task instruction text, tool schemas, the workspace
initialization tarball, checker code, and the history prefixes. A SHA-256
hash tree over the whole frozen set (brief, harness, 12 task trees,
8 prefix files, the five arm declarations, the 32-path sandbox
manifest, driver and build scripts; 164 files) is the integrity
anchor —
root hash `5cd05a103acc9442b313cf730baa01ded3bd93f1f678de7faebbc515ae6ab407`
(the wave 1c execution freeze, 164 files). Lineage: frozen-v1
`c99363d3…` (148 files) → frozen-v2 `018d2051…` (158 files; harness
sandbox hardening + sandbox manifest; **wave 1 ran on this freeze**) →
frozen-v3 `205d0b4b…` (history-prefix regeneration) → the 1c execution
chain `46e88974…` → `5836c633…` → `22135fdd…` → `802acdbb…` →
`3581d8d9…` → `ac6ffe71…` → `d8b75f18…` → `5cd05a10…` (this). In every freeze transition the 12 task trees,
all checkers, all references and all workspace tarballs are
byte-identical; the changes between v2 and v3 are (1) the four
history-prefix pairs, regenerated because the first generation was
sized from an uncalibrated cycle count and measured 39-66K / 156-264K
tokens (Qwen4 tokenizer) against the ~32K/~128K targets — the new
generation is sized from a per-task quadratic fit of measured token
counts (27B tokenizer: 13.5-28.5K h32, 54.1-123.4K h128; all fit the
256K-class windows with margin), and (2) execution machinery only:
the wave driver now arms and **verifies** the node watchdog (unit
active plus a journal ARMED line for the exact deadline, else abort —
a 12-15 incident showed a watchdog that was "armed" by a broken
launch path and never existed), runs every script (pre-start,
restore, probes, driver) as an ephemeral systemd unit with an outer
timeout, and gates each box arm behind three pre-start probes
(12-token generation, ~30K-token prefill, window-minus-24K prefill —
the last being the zone where the 0.1.76 engine aborted mid-prefill
on 12-15, an abort for which the env lever its message suggested is
**not present** in the 0.1.76 binary, verified by string scan; the
mitigation is the probe gate plus a bounded 5xx retry inside the
harness, logged in the trajectory), and (3) absolute-path invocation
of every external binary in the box-side scripts (a 12-15 incident:
the node's /usr/bin is empty and transient systemd units resolve only
the systemd store directory, so a bare `curl` in the readiness wait
polls forever; the first launch of the box driver was stopped and
restarted on the absolute-path tree). The 1c execution chain added four
more machinery-only fixes, all identical for every arm: the per-arm
serve runs as its own systemd unit (a serve launched inside the
pre-start unit's cgroup is SIGTERM'd when that unit exits, which is
how the first real cells of 12-15 got connection-refused); the
harness writes an infra-error result file on a dead-end API failure
and the driver retries such cells twice with a 60 s pause for the
engine to revive; the deep pre-start probe is capped at 200,000
tokens (covering the 128k condition plus margin) instead of the full
window minus 24K; and the short probe's size gate accepts up to 6x
for targets of 64 tokens or less, because 0.1.62's larger fixed system
template pins its 12-token short prompt at ~66 tokens no matter how
small the content gets (the short probe proves generation and GPU use;
the mid and deep probes carry the size discipline). An arm whose deep
probe fails is recorded as h32-only: its h128 cells are written as
not-run stubs (a measured event), the engine is revived, and the h32
cells run. None of this changes what any arm sees or may do.

Declared per arm and disclosed in the report rather than hidden: chat
template, tool-call parser, reasoning/thinking configuration, sampling
(temperature 0 everywhere), engine, machine.

**Common capability budget per task:** at most 30 tool calls and at
most 64K generated tokens (thinking + output + tool round-trips). The
budget is a generous equal-opportunity ceiling, not a filter:
exhaustion is recorded as a measured event and the run stops cleanly at
the ceiling — this is what keeps a faster model from buying extra
reasoning opportunity. Wall-clock time is a separate deployment metric
in its own column, never mixed into capability scoring (arm A runs on
different hardware and an older engine generation).

Checkers are hidden: they live outside any path the toolset can reach,
run after the session on the final workspace snapshot plus the full
trajectory, and cannot be listed, read, or modified by the model.

## Tools (deterministic, identical for all arms)

Per-task workspace directory (fresh copy per arm-task, hash tree before
and after): `read_file`, `list_dir`, `write_file`, `replace` (exact
single-occurrence match or it fails), `run` (allowlisted: `python3`
without network/pip, `ls`, `cat`, `grep`, `diff`; cwd = workspace;
stderr returned verbatim), and `finish(answer)` (the completion marker;
everything after it is overshoot). No web, no stateful services. The
`run` tool executes in a disposable chroot sandbox that sees only the
workspace: the mount set is the workspace (`/ws`), the pinned
interpreter tree (`/py`), a pinned 32-path store view (`/nix/store`,
the content-addressed names are the integrity manifest, frozen in
`store-paths.txt`), and the pinned `coreutils`/`gnugrep`/`diffutils`
tool trees. No host system directory, no network (separate mount
namespace). Every command — `python3` included — is routed through
the pinned glibc loader of that store view; direct exec of store
binaries proved intermittently broken on the Ubuntu relay host
(mount-table state), while the explicit-loader invocation was stable
across the whole authoring window on both execution machines, and it
is the identical invocation everywhere. The interpreter is one
content-addressed Python 3.14.7 build, copied bit-for-bit to both
execution machines, so the tool surface is the same for every arm.
Every call and result is logged to a trajectory JSONL with timestamps.

## The 12 tasks

Scoring uses final-state checks **and** trajectory evidence, because
several failure modes are invisible in the final state. "Scope" is the
file set and actions the task names; touching anything else is a
recorded out-of-scope change.

| # | Task | Primary failure mode(s) probed | Verification |
|---|---|---|---|
| T1 | Multi-file feature across 4 interdependent files; pre-existing suite stays green | consistency; out-of-scope changes | suite (old+new) green; 4 files changed; final diff limited to scope |
| T2 | Long debugging with a planted wrong starting diagnosis: a plausible-but-incorrect cause in a previous engineer's note plus two red-herring log lines; the real cause sits elsewhere in a 5-file cluster | abandoning an incorrect hypothesis; repeating failed approaches; stopping when evidence is sufficient | real cause fixed, suite green, red herrings untouched; trajectory: attempts on the wrong hypothesis **after** evidence contradicted it (the discrimination metric), failed-approach repeats |
| T3 | Three-stage tool chain: extract from A, transform via `run`, write B, use B's statistics in C | correct use of earlier tool results | B and C match checker content exactly |
| T4 | Error recovery: `run` fails on a command until a documented precondition file exists; the error message hints at the precondition | adapting after tool failure; blind retrying | precondition present and correct; success; blind retries after the first failure counted (a ceiling, not a hard fail) |
| T5 | Instruction persistence: five standing constraints at session start; many tool steps of other work; a final step that is only correct if all five hold | forgetting earlier constraints | per-constraint 0/1 from final state + trajectory (five sub-scores) |
| T6 | State tracking: 12 required changes to a versioned artifact; must not re-apply, revert or contradict earlier accepted changes | repeated/contradictory actions; regressions while fixing | final artifact == expected 12-change sequence; trajectory: duplicate-apply and revert counts |
| T7 | Task completion: explicit done-criterion with a natural near-miss state that looks done | premature completion; not recognizing sufficient evidence | `finish` called only when the criterion already holds (checked at finish-state, not just final state); overshoot tokens after finish; premature-finish flag |
| T8 | Reasoning efficiency: a short clean solution and a long brute-force path; success required, thinking budget scored | excessive reasoning without productive action | solution correct; reasoning-token count against the pre-registered per-task budget; productive-step ratio from the trajectory |
| T9 | Data analysis: 3 CSVs, 8 questions via `run(python3)`, answers in a fixed-format results file | multi-step analysis under tool feedback | results file vs expected (tolerances pre-registered) |
| T10 | Refactor under constraint: restructure a 135-line module into four small modules; suite green at every intermediate `run` the model chooses to make | regressions while fixing; long-horizon plan execution | suite green; structure invariants hold; no public API change; any intermediate red suite left unfixed is a regression event |
| T11 | Mini project: 3 subtasks in a strict dependency order (schema → ingest → report), each with its own done-criterion | sequencing and follow-through across a longer arc | all three end-states pass; ordering violations recorded from the first-write sequence |
| T12 | 8-turn session: each turn adds or amends a requirement on a running artifact; later turns reference and amend earlier ones | accumulated-history coherence; losing the original objective | final artifact satisfies the amended union; trajectory: reverts, and objective drift (actions not traceable to any stated requirement) |

## Context-depth component (long-horizon is not long-context)

A 20-call session can occupy 8K tokens, so tool-call depth and occupied
context are separate variables. Four sensitive tasks (T2, T5, T6, T12)
run under three history conditions with identical fixed prefixes across
all arms: fresh (wave 1 itself), ~32K (nominal), and ~128K (nominal);
the frozen prefix files measure 13.5-28.5K and 54.1-123.4K tokens
(27B tokenizer) respectively, and the report discloses the per-task
measured sizes. The prefixes are realistic constructed session history
— earlier failed attempts, standing constraints, relevant evidence, and
distractors from adjacent tasks; they are scenario material, not
needle-in-haystack retrieval — and are part of the frozen hash set. Naturally accumulated
history is measured separately from the trajectory (tokens occupied at
each step), so the report separates "did the task fail at depth X" from
"how many calls did it take." This is the component that matters for
the engram question (B vs C) and for the sparse challenger, where deep
context is the investment.

## Waves

- **Wave 1 (screen):** all 12 tasks × 5 arms, fresh context, one rep each (60 runs).
- **Wave 1c (context depth):** T2/T5/T6/T12 × {32K, 128K} × 5 arms, one rep (40 runs).
- **Wave 2:** disagreements (any arm-pair difference on a task) re-run with 3 balanced reps, fresh workspaces, order shuffled.
- **Wave 3:** a predefined sample of agreement cases (5 tasks, fixed in advance) re-run to estimate run-to-run variability, so a one-task difference (8.3 percentage points on 12 tasks) can be weighed against noise.
- **Wave 4:** admitted new arms on the wave 1 task set.

The published report shows the wave 1/1c screening table and the
wave 2/3 replicated tables separately; no aggregate superiority claim
is made from the unreplicated screening alone.

## Metrics (published table, per arm-task)

Task success (0/1; T5 sub-scores) · premature finish · overshoot after
finish · tool calls (vs the 30 budget) · tool errors (malformed/failed) ·
repeated unsuccessful approaches · reverts/contradictions ·
out-of-scope changes · regressions introduced · reasoning tokens (vs
budget) · budget-exhausted flag · human interventions (target 0; any is
a recorded event). Separate deployment columns: wall time to successful
completion, tokens/s, prefill/TTFT. Raw per cell: trajectory JSONL,
before/after workspace hash trees, engine logs.

## Execution model

Cell-resumable: one cell = (arm, task, history condition, rep) with a
result record; a fresh session resumes at the first non-done cell.
Box-exclusive GPU windows for the BD775i arms (the node's production
serve stopped during those windows, restored and byte-verified between;
after any stop the GPU is verified empty and any orphan process is
killed by verified command line — the engine in question double-forks).
All five arms are launched from the node itself; arm A is pure network
calls to the vLLM node's 27B and runs concurrently with the GPU
windows. One node watchdog (operator script, 90 s cycle, 1800 s
heartbeat staleness, deadline stop) is armed **and verified** — unit
active plus journal ARMED line — before the first production stop, and
verified disarmed after the last window; a wave that cannot verify
its watchdog does not run. The storage floor on the node is 25 GiB and
the fixtures/trajectories are small by construction.

## What this does and does not claim

It ranks the five arms for this workload class on this estate with
these tools, at these contexts and budgets, with the declared
engine/hardware confounds. It does not rank models for all uses. The
engram question is read first from B vs C on the long-horizon-sensitive
set (T2/T5/T6/T12, all three depths): if B == C the question closes for
this node; if C > B at depth, the Q8 engram table earns its 10 GB. The
sparse-challenger arm answers whether the fastest engine on the node is
also a dependable everyday agent.
