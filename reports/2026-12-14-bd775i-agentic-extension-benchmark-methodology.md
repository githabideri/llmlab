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
manifest, driver and build scripts; 158 files) is the integrity
anchor —
root hash `9df7cf9acb906a82f8962c5bd39ff94b4b0fbc8a89b000867dd5741be2923ce7`
(version frozen-v2, the pre-run final freeze). Earlier draft freezes
(148, 157 and 157 files) were superseded before the first run;
frozen-v2 differs from the preceding 157-file freeze only in the
harness (sandbox hardening) and the added sandbox manifest — every
fixture, checker, reference, prefix, arm file and workspace tarball
is byte-identical between them, and the golden self-check (reference
solutions through the real checkers) passes against the final tree.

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
all arms: fresh (wave 1 itself), ~32K, and ~128K accumulated context.
The prefixes are realistic constructed session history — earlier failed
attempts, standing constraints, relevant evidence, and distractors from
adjacent tasks; they are scenario material, not needle-in-haystack
retrieval — and are part of the frozen hash set. Naturally accumulated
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
Arm A runs concurrently from a separate machine on the vLLM node. A
per-window watchdog arms each window; the storage floor on the node is
25 GiB and the fixtures/trajectories are small by construction.

## What this does and does not claim

It ranks the five arms for this workload class on this estate with
these tools, at these contexts and budgets, with the declared
engine/hardware confounds. It does not rank models for all uses. The
engram question is read first from B vs C on the long-horizon-sensitive
set (T2/T5/T6/T12, all three depths): if B == C the question closes for
this node; if C > B at depth, the Q8 engram table earns its 10 GB. The
sparse-challenger arm answers whether the fastest engine on the node is
also a dependable everyday agent.
