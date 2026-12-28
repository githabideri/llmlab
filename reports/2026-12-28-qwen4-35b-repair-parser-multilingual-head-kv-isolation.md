# Qwen4-35B-A3B repair: the tool-call parser backport, the multilingual head, and the shared-KV question (both nodes)

Date: 2026-12-28. One session, owner-driven scope from a written brief: *resolve the current
Qwen4 multilingual quality and tool-calling problems with minimal disruption* — explicitly a
targeted maintenance task, not a benchmarking campaign. Confirmed root causes, the exact
before/after state, and the isolation study's verdict are below; the two deferred investigations
(§6 of the brief) are recorded as follow-ups, not done here.

## Goal

Three symptoms from the [2026-12-27 Nextcloud tool-use benchmark](2026-12-27-nextcloud-tool-use-35b-vs-27b.md)
and from daily use: (1) tool calls written inside the model's reasoning stream were dropped, so
agent sessions died with the work still on the table; (2) the model bled foreign script/words
into non-Latin output in owner reports from daily use (German and Croatian were named; the A/B
measured here reproduces the Croatian and Turkish leaks — the German baseline in this session was
already clean, so no German improvement is claimed); (3) the 12-27 benchmark's 35B arm
answered clean single-message prompts with "your message came through empty" and unrelated
content, which the 12-27 report flagged as a *serving-path suspect on the secondary GPU server*
(its shared KV pool + prefix copy-on-write were the standing suspects).

Constraints from the brief, all kept: retain the UD-IQ4_XS transformer and the IQ4_NL engram,
MTP off, existing context capacities, no indiscriminate Strata upgrade (closest suitable release,
not newest), one variable at a time, every change reversible, the original head kept for rollback.

## Setup

Both Qwen4 nodes, pinned to the **v0.2.34 bundle (Strata q4-lite 0.1.84 + Control 0.1.84)** since
2026-12-20 (BD775i node) and 2026-12-19 (secondary GPU server); the two engines are hash-identical
copies. Before: Control 0.1.84 (v0.2.34, the pre-12-18 cut), the original model output head,
production KV configuration on each node (BD775i: pool env vars present but inert — the 12-20
[forensics](2026-12-20-bd775i-qwen4-kv-allocation-forensics.md); secondary server: 524,288-cell
shared INT8 pool + prefix CoW active, `kv-resident 0`). After: the same engines, plus the two
additions below. No engine, model, quant, window, MTP, or port changed on either node.

## Part 1 — tool-call parsing (the 12-27 deaths)

**Root cause (confirmed, replayed):** both 12-27 deaths were a Strata parser limitation in the
*control* layer (the engine never sees them), fixed upstream in commit `6a134bcc2f` (2026-12-18,
first shipped in v0.2.35 / Control 0.1.85; see issue
[#10174](https://github.com/Niko1221/Strata/issues/10174), PR
[#10195](https://github.com/Niko1221/Strata/pull/10195)): a tool call written *inline* in the
reasoning stream — right after a prose sentence, or a pair of calls with no written marker — is
recovered as a real tool call when the call's function opener follows outside code, with the old
safety gates (declared tool, complete closing tags, only whitespace or further calls after,
natural stop). Our v0.2.34/0.1.84 bundle (cut before 12-18) lacks it and also lacks the
follow-up `18c528b4f2` (#10203, a call with no parameter-closers is read).

**Method:** rather than a full upgrade (the brief's escalation ladder's last rung), we took the
**minimal backport**: the eleven Qwen4 parser hunks from v0.2.35 into the deployed 0.1.84 control
layer (the unrelated NemoChonk hunks in the same diff excluded), plus the three upstream test
files. Verified before deployment, offline, with the original declared tools, `recover=True`,
streaming and non-streaming, and stream widths of 1, 2, 7 and all-at-once:

- **Positives (the failures):** both 12-27 death outputs replay through the new parser and come
  out as the exact tool calls the model wrote (death 1: 100/100 across widths; death 2: two
  complete calls recovered at every width ≥ 7, 100/100 at width 10).
- **Negatives (the brief's warning):** the brief pointed at a subsequent upstream report of
  *false-positive dispatches* with this patch, so the negative battery was the gate. Ten
  documented negative cases (calls mentioned in prose, illustrative quoted calls, malformed
  calls, undeclared tools, including the corpus-recorded "mention-midsentence-declared" case and
  the known-miss bare-opener) — **zero unintended dispatches across all 40 rows × 5 widths
  (200 parses)**, on the new parser. The new parser is strictly more capable: it also recovered
  the "written marker" rescue form the old 0.1.84 missed.
- **Upstream regression suites:** 91/91 pass on the deployed 0.1.84 control interpreter —
  per-suite counts: tool corpus 4, bare-reasoning-calls 9, inline-reasoning-calls 26,
  think-end-quotes 17, reasoning-rescue 22, tool-opener-misspelt 13 (recounted on 2026-12-28;
  the per-suite breakdown first published in this report was wrong and is replaced here).
- **Residual (documented, not fixed here):** the inline recovery depends on stream-chunk width
  — the second death's calls recover at widths ≥ 7 (100/100 at width 10) but not at widths 1–6,
  a narrow-streaming corner, not the production path. One spurious dispatch was also observed in
  a later 52K-shape run (a marker-only question fired a tool the prose did not invoke) — the
  documented known-miss bare-opener false-positive class of `recover=True` parsers.
- **Live:** both nodes restarted with the backport; a live smoke (positive dispatch, agent
  continuation on the tool result, negative prose-only) passed on each.

**Rollback:** each node keeps its original `frontend.py` (`.orig` copy in the control tree);
restoring it and restarting the unit returns the previous parser in one step. The backport file
is md5-identical on both nodes, so a single artifact covers both.

## Part 2 — the multilingual head (LPFchan v3.2, baked with the saki mechanism)

**Provenance:** the adapter is [`LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA`](https://huggingface.co/LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA)
v3.2 (rank-37, ~17.7 MiB, GGUF; it modifies **only** the model's output head): 36 language-group
detectors plus a shared pan-Latin/English rank, ridge-regressed to penalize foreign-character
emission per group (strongest: Han scripts −4.8 logit units; 36 groups at −3.6), with no training.
The baking mechanism is [`saki-suzuka/Qwen4-35B-A3B-langfix`](https://huggingface.co/saki-suzuka/Qwen4-35B-A3B-langfix)'s
`bake_lora.py`: `W' = W + (alpha/r)·B·A` on `output.weight`, written out as a Q8_0 GGUF head
for Strata's `--native-head-gguf`. All three published SHA-256 checksums of the adapter verified
on download (adapter, baked reference head, manifest).

**Bake (reproducible):** from our exact production trunk (`trunk40-UD-IQ4_XS.gguf`, whose
`output.weight` is Q6_K) with the 0.1.84 tooling (one-line import-path adaptation to our tree;
the script's mechanism unchanged):

```bash
python3 scripts/bake_lora.py \
  --lora qwen4-35b-a3b-multilingual-fix.gguf \
  --model .../prepared/UD-IQ4_XS/trunk40-UD-IQ4_XS.gguf \
  --out head-multilingual-v32.gguf
```

Result: one tensor (`output.weight`, 248,320×2,048), Q8_0, file total 540,358,304 bytes
(515.3 MiB: 540,344,320-byte tensor + 13,984-byte GGUF header), sha256
`ae36cf24c18335a0cbd01726e0e4fb8519bfbb8fb0894541fd3c7fe5f1c70ac2`. Delta audit: max element
0.0521 (the Han tier: −4.8125 × detector scale), ~224k rows at the −3.6 tier, ~19k at the −4.8 —
matching the published design. Because the trunk quant is identical on both nodes, **one head
file serves both**. Engine load: 0.3 s (BD775i log: "experimental native Q8_0 head,
540,344,320 bytes"); the model id on both endpoints is unchanged. The original trunk (with its
original head) stays on disk untouched — rollback is removing one flag from each node's serve
config and restarting.

**A/B (BD775i, identical sampling T=1.0/top_p=0.95, fresh sessions, two runs, 10 prompts ×
800 tokens, before/after the head):**

| Prompt | stock head (2 runs) | head (2 runs) |
|---|---|---|
| Croatian, code answer | **2 Han characters** / 0; **2 English-only words** / 0 | 0 / 0 |
| Croatian, 8-sentence prose | 0 / 0 | 0 / 0 |
| Turkish, prose | **3 Han characters** / 0 | 0 / 0 |
| German, conversational / technical / extended prose | 0 / 0 | 0 / 0 (one residual English word in one extended run — the published design's documented 11.9% residual class) |
| English instruction following | 0 / 0 | 0 / 0 |
| Chinese control (write in Chinese) | fluent, 108/155 Han, 0 kana | fluent, 149/155 Han, 0 kana — **no over-damping** |
| Japanese probe | normal kana + 1–2 kanji | normal kana + 2–3 kanji |
| Agentic: dispatch a tool, then answer from its result | 2/2 exact args | 2/2 exact args — **tool dispatch untouched** |

**Live (secondary GPU server):** same three probes (Turkish, Chinese, tool dispatch) clean.

## Part 3 — the shared-KV question (secondary GPU server)

The 12-27 report's "serving-path suspect" was this node's 524,288-cell shared KV pool with prefix
copy-on-write (the one node where those are *active*; the gate is `serve && batch ≥ 2 &&
kv_resident ≤ 0`, and this node passes it, `kv-resident 0`). The brief asked for a small,
isolated reproduction across three KV configurations, sequential and concurrent sessions,
direct and through the node's mux, checking for marker contamination, incorrect message
reconstruction, stale state, and unexpected stream content — and for the smallest config change
that eliminates any reproduced corruption, with its operational cost.

**Design:** a synthetic shared corpus (~3K tokens, a 198-item service manual) shared by three
conversations, each carrying a unique random marker and vault code planted in its context; then
sequential requests, repeats (prefix reuse), interleaved order, two concurrent, and
stream vs non-stream, direct on the engine port and through the node's mux. A second battery at
the **12-27 failure shape**: 198 synthetic tools (~52K tokens of schema) shared by two
conversations, short marker questions, a repeat, and a tool-dispatch request. Three
configurations, changed via a one-file service drop-in (reversible, unit untouched):
**A** production (pool on, prefix CoW on; run three times), **B** (pool on, CoW off),
**C** (no pool, private per-slot arenas; run three times). 143 recorded rows total (3K battery:
A 57, B 21, C 57 = 135; 52K battery: A 4, C 4 = 8).

**Findings (measured):**

1. **No cross-conversation contamination reproduced.** Zero marker/fact leaks in all 143 rows,
   every configuration, both context shapes, direct and via the mux, sequential and concurrent.
   The 12-27 "unrelated board content in a file-ops answer" did not recur in any arm — so it
   stays a hypothesis, not a confirmed pool defect.
2. **"Your message came through empty" did reproduce — in every configuration.** 10–25% of the
   3K-shape rows in A (13/57), B (4/21) and C (9/57) alike: the model, given a long shared context
   followed by a very short question, occasionally answers as if the question were empty. It is
   independent of all three tested KV configurations (C has no pool at all, B has CoW off), so
   the serving path cannot be blamed — but its precise root cause is **not established** in this
   session: across the 12-27/12-28 probes the class appears at 1, 2, 3 and 4 concurrency, in
   sequential shapes, and in both context shapes, at 10–25% with the small 64-token budgets
   (12-27: 4/12 at 4-concurrent, 2/18 at 3-concurrent, 1/2 at ≤2 — the broken items finished at
   the 64-token generation cap: reasoning exhausted the budget, a "cap-death" shape, not
   preemption) and 0/8 in this session's 52K battery. At a realistic 1024-token budget and up to
   four concurrent (Part 4 below): 0/10.
3. **Prefix reuse is the in-process checkpoint pool, and it works with or without the shared
   pool.** A 52K shared prefix re-sent in 0.8 s (A) and 2.6 s (C); the engine logs "took 1
   checkpoint ready from the pool" in both. Disabling the shared pool therefore has a **
   measurable but small** cost here (3× on that 52K prefix re-send, ~1.8 s absolute), and per
   finding 4 it is also the more VRAM-hungry option — so the pool stays on.
4. **The pool is the more VRAM-efficient provider here.** At load, the engine's own census
   reports 683 MiB of CUDA0 VRAM free with the pool and 439 MiB without — the per-slot private
   arenas reserve more.
5. **Tool dispatch under the 52K schema works in both configurations** (with the Part-1 parser
   fix in place): the requested tool was dispatched with exact arguments in A and C. One spurious
   dispatch occurred in C (a marker-only question fired a tool that the prose did not invoke) —
   a single event, in the documented "known-miss bare-function-opener" false-positive class the
   upstream corpus records for `recover=True` parsers, not a KV artifact.

**Verdict:** the shared pool is **not implicated** in any reproduced corruption; keeping the
production configuration (A) is the recommended state — it is also the cheaper one in VRAM. The
On the 12-27 35B numbers: they are the **operational performance of the previous (pre-repair)
deployment**, not a clean capability verdict of the repaired model — re-running the 12-27
battery against the repaired endpoint is outside this session's scope, and the 35B's weakness on
the 198-tool / 69K-schema surface (D1: 0/40, versus 2/40 for the 27B arm) is not expected to
change from the parser, head or KV work done here. The off-task symptoms are independent of the
serving-path configurations tested (finding 2), so they remain unrooted model-level behavior,
not a confirmed serving-path defect.
The brief's guardrail is honored as a standing limitation: during this study the endpoint was
dedicated to single-user delegated agent work by the owner's ruling, and no cross-conversation
leak appeared in any configuration; that non-reproduction is recorded here as the limitation,
not as a proof of absence.

## Part 4 — concurrency re-verification (secondary GPU server)

The session notes carried a **≤2-concurrent-session operational cap** for this endpoint,
inherited from the 12-27 probe round: 64-token single-shot completions degraded at
4-concurrent (4/12: three empty, one truncated) but not at 2 (0/4), and the 12-27 night
probe showed 2/18 broken at 3-concurrent — both items finishing at the 64-token
generation cap (reasoning exhausted the budget: "cap death", not preemption). The
planning track (ChatGPT) challenged the attribution: the 12-19 deployment had validated
4 concurrent sessions (128+64+32+16K contexts on the 524,288-cell pool) as clean; the
12-27 degradation also appears at 1–2-concurrent, at 3-concurrent and in sequential
shapes, at a stochastic 10–25% rate; and no component of the stack (engine, mux, hub,
client) carries a session-count parameter — "2" was an operational instruction, not a
configuration. This part re-tests concurrency itself, with a realistic budget.

**Design:** four runs at 1, 2, 3, 4 simultaneous conversations (10 conversations total,
all fresh). Each conversation: a ~330-token shared preamble (identical across
conversations), a unique random marker, a deterministic arithmetic question,
`max_tokens 1024`, streamed through the production path (the mux). Aggregate context was
kept deliberately far below the pool: ~400 prompt tokens per conversation; the mux
admission log shows ~1,396 tokens reserved per admission, so 4 concurrent ≈ 5,584
reserved tokens ≈ 1.1% of the 524,288-cell pool. Per-conversation checks: the stream
terminated (finish reason `stop`), the content is non-empty, the marker is echoed
verbatim, and the answer is correct.

**Result (measured):** **10/10 clean** — every marker echoed, every answer correct, every
stream finished `stop`, zero empty, zero truncations, zero errors, at every concurrency
level including four. Durations 2.3–5.2 s, first byte 1.7–4.2 s.

**Actual simultaneity (verified, not assumed):** the mux admission log records all 10
requests admitted (1/2/3/4 per run; no 503s, no queueing past the window), and the
engine's own batch log for the 4-concurrent run shows "captured the batch window over
slots 0,1,2,3" with an average of 3.58 concurrent rows over 59 windows — a true 4-way
decode on the 4-slot engine, not four serially served requests.

**Resolution:** the ≤2-session operational cap is **lifted**. Four concurrent (the
engine's batch maximum) is the validated ceiling for this endpoint, and the standing
admission mechanism is unchanged: the mux's pool-capacity admission (a 503 with numbers
when the pool is full) is the guard, not a session count. Four concurrent does not mean
four unrestricted 393K contexts — the admission check is on aggregate pool occupancy,
and that behavior is what this test exercised at small occupancy. The 12-27
"4-concurrent degradation" stands as what the measurement says: a real degradation of
the 64-token single-shot probe shape (reasoning exhausting a small generation budget),
at a stochastic rate that does not depend on load (it appears at every tested
concurrency), and not reproduced at a realistic budget. It is not evidence of a
4-session serving-path defect.

## Memory and throughput observations

The head is 540,358,304 bytes (515.3 MiB) per node (Q8_0; it replaces the trunk's original
417,177,600-byte / 397.9 MiB Q6_K output tensor at load — a net increase of 123,166,720 bytes,
117.5 MiB of weight memory) and loads in 0.3 s; no new throughput benchmarks
were run (the brief's proportionality rule): the head is a single-tensor swap that does not
change the decode path, and the 12-19/12-20 measured tables stand. The P3 study's only
throughput signal is the prefix-reuse row above.

## Production configuration (after) and remaining limitations

- **Both nodes:** Strata q4-lite 0.1.84 + Control 0.1.84 (unchanged), UD-IQ4_XS trunk, IQ4_NL
  engram (retained per the brief — the 12-14 Q8_0-engram "win" did not reproduce in the 12-15
  extended run, so IQ4_NL stays), MTP off, windows unchanged (1M / 393,216).
- **New on both:** the backported parser (`frontend.py`, 11 hunks, original kept) and
  `--native-head-gguf <515 MiB head>` (original trunk untouched). Rollback of either is a
  one-step file restore + unit restart per node.
- **Concurrency (secondary GPU server):** the ≤2-session operational cap from the 12-27/
  12-28 session notes is lifted (Part 4); 4 concurrent — the engine's batch maximum — is
  the validated ceiling. The admission guard is the mux's pool-capacity 503; no
  session-count limit exists in any configuration.
- **Known residual (documented, not fixed here):** (a) the stochastic "empty message" behavior
  at long-context + very-short-question shapes — model-level, unrooted; (b) the 35B remains
  weak on a 198-tool / ~69K-token schema surface (12-27); the brief's own higher-leverage fix
  there is a task-scoped smaller tool surface; (c) the head's internal metadata string says
  "v3.1" while the file's SHA-256 matches the v3.2 listing (content is v3.2; cosmetic lag);
  (d) the 12-15 Q8_0 engram artifact was lost in the 12-20 node redeploy — re-quantizing it from
  the base model is a small job for any future engram experiment.
- **Deferred investigations (brief §6, a later research campaign, not blocking the LibreChat
  rollout):** A — an on-demand *abliterated* Qwen4 (the SC117 variant's adapter touches internal
  tensors, not just the head, so the head-override mechanism cannot carry it; evaluate native
  Strata LoRA support, a premerged trunk reusing the existing engram/vision artifacts, and mux
  integration for on-demand use); B — Gemma 4 26B-A4B against the same representative workloads
  (German/Croatian quality, coding, tool-call reliability, subagent suitability for the 27B
  orchestrator, resource profile).

## Corrections (2026-12-28, same day)

The report was published in an earlier version on 2026-12-28 (both remotes); a follow-up
review by the planning track found inaccuracies, corrected in this revision:

1. The P3 row count is **143, not 134** (3K battery 135 + 52K battery 8).
2. The P1 per-suite test breakdown was recounted on the deployed interpreter:
   4/9/26/17/22/13 = 91. The breakdown first published summed to 92 and did not match
   the 91/91 headline; the total was right, the breakdown was not.
3. The head is 540,358,304 bytes = **515.3 MiB**; the delta over the replaced
   417,177,600-byte (397.9 MiB) Q6_K output tensor is 123,166,720 bytes = 117.5 MiB.
   The earlier "540 MiB / +123 MiB" phrasing mixed decimal and binary units.
4. The 12-27 D1 row was **0/40 (35B) vs 2/40 (27B)**, not 0/40 for both.
5. The 0.8 s vs 2.6 s difference on the 52K prefix re-send **is** measurable and is now
   stated as such (the pool is kept for that and the VRAM reasons of finding 4).
6. The 12-27 35B numbers are re-framed as the **operational performance of the previous
   (pre-repair) deployment**, not a clean capability verdict of the repaired model.
7. German is no longer claimed as improved: this session's A/B found the German
   baseline already clean; the measured leaks were Croatian and Turkish.
8. The parser's residual small-chunk recovery limitation (widths 1–6) and the one
   spurious dispatch in the 52K study are now recorded explicitly.
9. **Part 4** (concurrency re-verification) was added; it lifts the ≤2-session
   operational cap, with the pool-aware admission mechanism preserved unchanged.
