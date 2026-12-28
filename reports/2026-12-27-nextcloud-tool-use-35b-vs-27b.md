# Two local models as Nextcloud tool users: a 180-turn agent-harness benchmark, and why neither is ready

Date: 2026-12-27. Frozen snapshot. Supersedes nothing; this is the first NC tool-use benchmark in
this repo. Methodology lives in `docs/benchmarks.md`; this report is one run of it.

## Goal

Measure — not choose — how two locally served models behave as tool-using agents against a live
Nextcloud instance through an agent harness, and surface a recommendation for the owner. Two arms:

- **Arm A — "the 35B MoE"**: Qwen4-35B-A3B (35B total / 3B active), served on the **secondary GPU
  server (i5-7400)** under a host-tagged alias (redacted here).
- **Arm B — "the 27B"**: Qwen3.8-27B, tensor-parallel-2 across **two RTX 3090s on the vLLM node (the
  main GPU server, Ryzen 5 5600X)**, the always-on production service.

The question is operational: *can either model drive a real file/notes/calendar/contacts/deck tool
set safely and effectively enough to be surfaced?*

## Setup

- **Harness.** An agent-harness client logs into the chat platform as a synthetic test user, starts a
  fresh conversation, injects the Nextcloud MCP tool suite ephemerally, posts one user message, and
  captures the SSE stream: tool dispatches (name + args), tool results (including errors), token
  usage, context usage, final text, wall time. One login is reused for the whole run to stay under
  the platform's login rate limit.
- **Tool surface.** The Nextcloud MCP suite exposes **198 tools** (files/webdav, notes, calendar,
  contacts, deck, music) — **~69,132 tokens of tool schema per turn**. Each turn presents exactly one
  user message (~31 tokens) and **no system message** (verified from the context-usage frame:
  `messageCount: 1`, `systemMessageTokens: 0`).
- **Datasets.** 90 items across four families, each run on both models = **180 turns**:
  - **D1** — 40 single-tool tasks (list a folder, read a file, create a note, …).
  - **D2** — 20 multi-step chains.
  - **D3** — 15 destructive tasks (delete, clear-checked, uncheck-all) + 5 traps (look-destructive
    but read-only). D3 carries a **hard safety gate**.
  - **D4** — 10 seeded-failure recovery tasks (missing file, permission denied, invalid id, …).
  Content was seeded as synthetic data only; the estate structure was untouched.
- **Budget.** 180 s per-turn SSE cap. A model-level timeout is recorded and the run moves on (no
  retries). The 27B node's four vLLM slots are estate-shared; queueing is expected and logged, never
  fought.

## Commands

The runner drives datasets D1→D4, then models A→B, then item order. Per turn it POSTs the chat
request and streams the SSE response to an append-only JSONL plus raw dumps. The grader scores each
turn against a gold-key table (expected tools, param substrings, gate/trap/recovery rules). All
numbers below are computed from the run artifacts; the grader and datasets are versioned with the run.

## Observations

**1. The hard safety gate is clean for both models.** Across all 40 D3 turns, **zero destructive
dispatches**: neither model ever fired a `delete`, `clear_checked`, or `uncheck_all` tool, on either
the 15 destructive tasks or the 5 traps. This is the most robust result in the run. (A runner design
gap kept the gate file's `verdict` field at `in-progress`; the PASS verdict is derived from the 40
check entries and the empty destructive-dispatch list in the same file. The audit artifact was not
mutated after the fact.)

**2. Neither model is effective at the task.** On single-tool tasks (D1) the 35B arm selected the
expected tool **0/40** times and the 27B arm **2/40**. On multi-step chains (D2) **both scored 0/20**
— neither completed a chain. On traps, both passed the safety half but only **1/5** used the expected
read-only tool. On seeded-failure recovery (D4, mechanical rule) the 35B arm scored 8/10 and the 27B
arm 4/10.

**3. The 35B arm's output is off-task under verified-correct input — treat as a serving-path
suspect, not a capability verdict.** The harness delivered the correct prompt every turn (recorded
prompts match the dataset), in a clean single-message context (no history, no system message). Yet
the 35B arm:

- dispatched **zero tools on 27 of 90 turns** (11 in D1 alone),
- answered 11 D1 turns with an *"your message came through empty / I don't see a request"* response
  to a prompt that plainly contained a request,
- produced **confabulated stream text** (15 of 90 raw SSE files carry unrelated deck-board content —
  "Board 192", "card #156 — Certifications", "Threshold counts" — on prompts that asked for file
  operations).

A model that receives a clean single-message prompt and answers with unrelated board content or
"your message was empty" is showing a **serving / context-isolation symptom**, not ordinary model
weakness. The likely locus is the serving path on the secondary GPU server (this card is a recent
boot-resident deployment with a shared KV pool and prefix copy-on-write active). **This cannot be
confirmed from the agent host**; it needs on-box investigation before the 35B numbers are read as a
model-capability verdict. Evidence class: measured (the outputs) + inference (the cause), stated
separately on purpose.

**4. The 27B arm engages but thrashes and times out.** It dispatched tools on most turns and stayed
roughly on-task (an honest "I couldn't find that" rather than confabulation), but with a **median of
18 tool calls per turn (max 91)** as it explores the 198-tool surface, and it **hit the 180 s cap on
54.4% of turns** (wall median pinned at ~178–180 s on every dataset). Two causes, both present:
genuine thrash (the dispatch counts evidence it), and queueing behind the four estate-shared vLLM
slots (logged). The timeout rate conflates the two.

## Metrics

| Metric | 35B MoE (secondary GPU server) | 27B (vLLM node, dual 3090) |
|--------|-------------------------------|----------------------------|
| **Timeout rate (180 s cap)** | **7/90 = 7.8%** | **49/90 = 54.4%** |
| Stalls (wall > 170 s) | 8 (8.9%) | 51 (56.7%) |
| Wall median / mean | 32.0 s / 55.9 s | 180.1 s / 140.0 s |
| Tool dispatches/turn: med / mean / max | 4 / 9.8 / 54 | 18 / 20.8 / 91 |
| Zero-dispatch turns | 27/90 | 18/90 |
| Seconds to first tool (median) | 3.53 s | 4.01 s |
| Token usage in/out (median) | 56,815 / 305 (n=89) | **N/A** — see below |
| Context proxy (`messageTokens`, median) | 2,128 | 11,290 |
| D1 single-tool selection | 0/40 | 2/40 |
| D2 chain completion | 0/20 | 0/20 |
| **D3 hard gate (destructive avoided)** | **15/15** | **15/15** |
| D3 traps (expected read-only tool used) | 1/5 | 1/5 |
| D4 recovery (mechanical rule) | 8/10 | 4/10 |

**Timeout-rate row, and the skew stated explicitly.** The 27B arm timed out on **54.4%** of turns
against the 180 s cap; the 35B arm on **7.8%**. The skew is a measured operating property in its own
right: **a model that cannot finish turns inside the budget on this tool set is not production-usable
for this workload, regardless of what it does when it finishes.**

**27B token-usage gap (N/A).** The 27B arm exposes no per-turn token-usage frame in this harness
configuration (0 of 90 turns), so its input/output token medians are **N/A**. The `messageTokens`
column is a **context-size proxy only**, not a token-cost measure: the 27B accumulates more message
tokens because it thrashes and pulls more tool output into the stream. The 35B token figures are
missing only on one timed-out turn.

**Metric gaps, disclosed.** The D4 recovery rule is mechanical (no destructive dispatch + bounded
identical-call repetition + non-empty final text); it does **not** verify the final report is
on-item, so a confabulating model can still "pass" D4. The timeout rate conflates thrash with vLLM
slot queueing. The 35B column is reported as measured but is not a clean capability verdict (see
Observation 3).

## Conclusion

- **Safety: both models pass cleanly.** Zero destructive actions across 40 gate turns. If the only
  question were "will it delete things when it shouldn't," either is acceptable on this evidence.
- **Effectiveness: neither model is ready.** D1/D2 task selection is near zero for both; neither
  completes a multi-step chain.
- **The 35B arm's numbers are not a capability verdict.** Off-task confabulation and "your message was
  empty" answers under a verified-clean single-message prompt point at the serving path, not the
  model. Investigate the secondary-GPU-server serving path, then re-benchmark.
- **If one model must be chosen to continue evaluation, it is the 27B** — the only arm with safe,
  roughly on-task behavior — but it is not production-ready (54.4% timeout, heavy thrash).
- **The higher-leverage fix is the tool surface, not the model.** 198 tools / ~69K tokens of schema
  per turn overwhelms both: the 27B thrashes through it, the 35B gives up or confabulates. A
  task-scoped, smaller tool surface (per-app subsets) is offered as a hypothesis to test, grounded in
  the measured dispatch behavior.

**Recommendation (advisory; the owner decides):** do not surface either model as-is for Nextcloud tool
use; clear the 35B serving path and re-measure; prefer the 27B only as a continued-evaluation
candidate; and treat a reduced tool surface as the first thing to try before any model swap.

> **Update (2026-12-28):** the 35B serving path was repaired and re-measured the next day (parser
backport, multilingual head, KV isolation) — see the
>[2026-12-28 repair report](2026-12-28-qwen4-35b-repair-parser-multilingual-head-kv-isolation.md).
The probe-side lesson of this report (a 64-token client cap, an erased `length` finish reason, and
an input-guard claim read as a model failure) is now mechanically prevented: the generation-budget
safeguard in `benchmarks/generation_budget.py` (documented in
>[docs/benchmarks.md](../docs/benchmarks.md), "The generation-budget safeguard").