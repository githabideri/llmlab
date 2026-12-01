# Inkling 2 Mini on a 12 GB card, follow-up: the full optimization campaign and the deployment decision

Date: 2026-12-01 (work 2026-11-29 evening -> 12-01 morning). Machine:
`bd775i` (see `docs/hardware/bd775i.md`). Gated follow-up to the
[2026-11-29 campaign report](2026-11-29-inkling-2-mini-strata-campaign.md)
(its Addendum 2 already corrected the DFlash2 section).

**The objective was amended before this campaign ran (Amendment A-1,
owner-directed, recorded in the private campaign record):** the old success
gate ("at least 20% of the QFN 27B at 128K/200K") was removed for this box.
The 27B the 11-29 report compared against was measured on *this same box*
(the 11-20/11-21 serve-shape evaluations); the owner's actual 27B daily
driver runs on the dual3060 box, a different machine with a different
serving stack. Both are contextual references only. The amended objective
is self-contained: the best achievable configuration for this 12 GB card,
with agentic quality as the primary axis, practical at 50-256K context,
the best engine across performance/quality/vision/parking/reliability, and
useful in its own right. Desirable targets (not gates): 40-60 t/s at
8-32K, 30-40 at 50-64K, 20-30 at 128K, 15-20 at 192K, 10-15 at 256K decode.

**Headline:**

- The surviving configuration — **PolyStrata `42e489d1` + ISTA IQ3_S,
  q8_0 KV on GPU, 262144 window, 2 slots, thinking at the `medium` effort
  word, no drafter** — meets or exceeds every desirable target from 8K to
  256K (decode 52.3 down to 18.3 t/s; no prefill cliff at the window edge;
  cache-hit re-read of a full 256K prompt in under 65 ms) and **passed the
  standing 6-hour adoption gate** (0 errors, 54/54 canaries, zero drift,
  flat memory).
- It is the **quality winner** of the engine A/B: 9/12 agentic corpus tasks
  vs 7/12 for the stock engine, with the fork's bounded thinking budget
  turning the model's signature long-task runaway into a clean timeout
  instead of an unbounded one.
- **Adopted as the 8094 console serve** on 2026-12-01 (shape and rollback
  in the deployment section). The stock engine remains the vision option
  (the PolyStrata build has no vision path).
- Three findings reframe the 11-29 picture: the "unexplained second DFlash2
  gate" was a slot-0-only drafting path, not a depth condition (Addendum
  2); the stock engine's flat ~145 t/s prefill was a dead tensor-core path
  (TG=1) that 0.1.71 fixes 3.0-3.9x; and the PolyStrata engine reuses its
  prefix cache across requests, which the 11-29 recollection said it did
  not. Corrections are collected in the last section.

## 1. Residency ground truth and the matched A/B (wave 1)

Both engines hold **all 3072 routed experts in VRAM** at 32K-128K on this
card (the engine's own residency line: `hyb=0`, no host experts); native
spills only in 8-slot 256K configurations (2549/523 split) and the 8094
serve shape (2259/813). So the 11-29 "cold expert traffic over PCIe"
attribution does not apply to the 32K-128K cells — the expert tier is not
the gap. What the matched A/B (same quant, same window, expert residency
held equal) measured: native decode 1.48-2.66x slower, prefill 4.9-6.7x
slower, with a flat depth curve. The open variable in that A/B was KV
placement, which wave 2 measured: **PolyStrata keeps 100% of the active KV
on the GPU with no host arena at all; the native 8-slot 128K serve ran
115,968 of 131,072 KV tokens on the host** (8-22% in VRAM). Attribution
refined accordingly (section 9): the gap is the KV data path and attention
implementation, not expert streaming; direction confirmed, engine-maturity
vs design difference left open by the evidence.

## 2. Quantization matrix (wave 2A)

Five quants (ISTA IQ3_S, ISTA IQ3_XXS, ISTA Q2_K_XL, Unsloth
UD-Q2_K_XL, native-only SQ-10) across both engines at 8K-256K: **no OOM
anywhere up to a 256K window**, on either engine. Spilling is
arena-size driven (slots x window), not window driven: a 256K window with
one slot never spills experts. Two laws:

- **The binding law of the native engine (C19):** at 128K occupancy,
  decode speed is a function of how much of the KV the engine manages to
  place in VRAM, and it is monotone (26,112 KV-VRAM tokens -> 7.6 t/s;
  23,040 -> 7.4; 9,472 -> 6.4; 6,912 -> 6.1, in exact order); at 8K, where
  the whole KV fits on the card, all quants converge to ~52 t/s.
- **SQ-10 is a prefill accelerator, not a decode one:** 706 t/s at 32K
  (3-4x the GGUF-native quants), decode unchanged.

PolyStrata 128K decode (the corrected table after the lane's cyclic label
shift was found and all 31 cells rebuilt from the raw JSONL): UD-Q2_K_XL
29.0, Q2_K_XL 27.2/26.8, IQ3_XXS 26.7/26.1 — the quants are within ~3 t/s
of each other, so quant selection is a quality question, not a speed one.
The Unsloth file is the smallest on disk (9.14 GB) yet the most demanding
in VRAM (11,597 MiB, 330 experts spilled) — for this layout, a smaller
file does not buy headroom.

## 3. DFlash2: the named gate and the economics (wave 2B)

Addendum 2 to the 11-29 report already carried the correction (the arms
were forced; the "second gate" is the slot-0-only path in
`dspark_spec_step_greedy`, which the 8-slot serve bypasses by rotating
requests over slots 1-7). The complete measured gate inventory:

| Gate | Condition | Disables drafting |
|---|---|---|
| residency veto | drafter + codebooks do not fit at load | never hit here (331/526 MiB fit) |
| plain-step rule | hybrid-resident card, unforced, from 2,048 tokens | all unforced drafting on this card — the real killer |
| #7388 host-codebook ctx cost | host codebooks only, ~24,775 tokens; **not** disabled by FORCE | deep host-codebook drafting |
| spec-adapt governor | wrapper default `--draft-adapt`; gain < 0.93 -> 40 plain steps, re-probe | self-sustaining park from ~64K (1-slot) |
| **slot-0 path** | `slot != 0 || dspark_slot_ != 0` early return in the greedy step | all drafting except the request that sits in slot 0 — the 11-29 "second gate" |

Forced 1-slot economics (the only mode where no gate interferes):
**-1.9 / -0.5 / +3.0 / +2.2 / 0 / -0.6 / -0.3 t/s** at 8/20/32/50/64/96/
128K — DFlash2 earns its keep only in the 32-50K band (~+10%), is a wash
below 20K, and is dead above ~64K. In 8-slot serve there is no lever at
all. Verdict: drafting stays off in the final config; the 551 MB sidecar
is parked. A minimal upstream repro is in the private campaign record.

## 4. Quality: the 17-task agentic corpus (wave 2C)

Twelve text tasks (91 assertions) + five vision tasks (36), staged
fixtures, assertions withheld from the model, the runner grades. Actual
model outcomes (698 raw files):

**Engine A/B (IQ3_S, temp 0, 3 trials on the five important tasks):**
PolyStrata **9/12 tasks** vs native **7/12** (run-level 15/4/3 vs 13/9).
Decisive deltas: the doc-drift audit and the recall-under-load task pass
on the fork and fail on native (one native run thought 24 tokens on the
recall task — it answered without checking). The defining failure is a
long multi-tool navigation task that **runs away into thinking on both
engines** — a model property (all four quants run away), not an engine or
quant artifact: the fork's ~95K internal thinking budget bounds it into a
reliable 900 s timeout; the stock engine has no cap and one trial
produced 52,632 thinking + 58,617 answer tokens and 60 tool calls before
answering 0/1. Shared model failures: scope creep (the model reports 11
changed files where 9 are correct) and the structured-JSON task at the
default budget (6/7 on both engines).

**Per-quant (PolyStrata):** IQ3_S 8/12 tasks; UD-Q2_K_XL 9/12 raw but
**not a safe substitute** (it turns the JSON task into a missing-file
write and develops a new arithmetic-task runaway that IQ3_S passes
cleanly); Q2_K_XL and IQ3_XXS 6/12. **Q2 as a class is out** as a
daily-driver quant; IQ3_S stays. This closes the 11-29's explicitly
shallow 8-prompt gate with a deeper one that separates the quants.

**Retention:** 12/12 planted needles recalled in order at 44.7K / 89.4K /
134.1K occupied, **both engines**, fresh 262144-window starts (cached=0
verified per cell) — no long-context loss at any depth tested. The
"92/92/84" figure that circulated in the campaign brief is not in the
11-29 report; its provenance is left as an open question rather than
re-derived.

**Thinking budgets:** the knob is the `reasoning_effort` word
(off=0.0, 256/minimal=0.1, 512/low=0.2, 1024/medium=0.7, 2048/high=0.9,
4096/xhigh=0.99); the serve's internal budget is constant at ~91-97K and
tracks free context — the word scales how much of it the model spends.
`off` breaks agentic work (a multi-step task times out; the JSON task
loses its file); minimal/low/medium stay under ~860 thinking tokens per
cell; high flips the JSON task to a full pass; xhigh enters the runaway
regime (35-40K thinking, cancelled at the call timeout). Recommended
default: **medium**, high for structured output, never off for agentic
sessions.

**Vision (native engine only — the PolyStrata build has no vision path):**
4/5 tasks, **25/25 assertions** (nvtop tables, a vLLM saturation read, two
scene descriptions), ~10 s/image on the CPU ViT. The one failure is a
serve-side budget cliff, not perception: the reply was cut at 354
completion tokens against a 4096 request, replaced by the engine's canned
"[No answer: the model used all of the reply's token limit while
thinking...]" — a serve-internal reply budget the API `max_tokens` does
not override on this engine; the thinking-off diagnostic of the same task
scores 10/10. Forwardable upstream (section 12).

## 5. 0.1.71: the stock engine's prefill gap is a named, fixable bug (F1)

The 11-29 campaign's flat 145-154 t/s native prefill line was **not**
engine immaturity at the algorithmic level: the pin already carried the
RCO tensor-core kernels (gated on sm>=8, M>=256 — sm_86 qualifies), but
with TG=1 each weight block was decoded once per token group, i.e. 16
redundant decodes per 128-token chunk, which cancelled the TC gain.
0.1.71's TG=8 (decode the block once per 8 token groups) moves native
prefill to **569 / 566 / 509 / 399 t/s at 8/32/64/128K — 3.0-3.9x**; the
128-slot burst read alone does not move it (126 t/s flat); decode is
identical across all arms (it stays on the weight-streaming path).
Upstream issue material: backport TG=8 to the 0.1.70 pin.

## 6. The final ladder, 8K-256K (F2)

Surviving config (PolyStrata 42e489d1 + IQ3_S, q8_0, 262144 window, 2
slots, thinking medium, temp 0), 12 depths x 3 reps + a 3-needle retention
probe at every depth:

| Occupied | Prefill t/s | Decode t/s | Amended target | |
|---|---|---|---|---|
| 8K | 1067 | 52.3 | 40-60 | met |
| 16K | 1045 | 49.3 | 40-60 | met |
| 24K | 1000 | 46.7 | 40-60 | met |
| 32K | 949 | 44.2 | 40-60 | met |
| 48K | 878 | 39.8 | 30-40 | met |
| 64K | 817 | 37.0 | 30-40 | met |
| 96K | 731 | 28.2 | (interpolated ~25) | met |
| 128K | 651 | 24.3 | 20-30 | met |
| 160K | 595 | 21.1 | (interpolated ~17) | met |
| 192K | 544 | 19.9 | 15-20 | met |
| 224K | 501 | 19.1 | (interpolated ~12) | exceeded |
| 256K | 463 | 18.3 | 10-15 | exceeded |

Prefill decays smoothly (no cliff at the window edge); the decode line has
a second bend between 64K and 96K (37 -> 28 t/s) — the KV-growing effect
from section 2's law. **Protocol correction to the 11-29 recollection:**
this engine reuses its prefix cache across requests — reps 2/3 come back
with the prompt cached and a 30-64 ms TTFT, so the full 256K prompt
re-reads in under 65 ms; the 11-29 note that it did not is retracted for
this engine/config (the native engine's bench-vs-serve note of 11-29
stands as measured there). The retention probe passes (all codes, in
order) at all twelve depths.

## 7. Parking: it works at the 30-minute scale and decays at the multi-hour scale (F4, F6)

- 30-minute idle: a parked conversation up to ~24K restores at **99.93-
  99.99% cache reuse** (matching the 11-29 single-slot numbers),
  including under a 200K-neighbor in the other slot and for a real 120-
  turn corpus transcript.
- 3- and 6-hour idle: the same conversations restore at **0%** — a
  time-based expiry in the engine's in-process arena; the content is
  never lost, only the speed. The 6-hour endpoint re-prefilled in **23 s**
  with full correctness.
- Per-slot arenas: 200K + 24K coexist without eviction; 256K + anything
  evicts. Parking does not survive an engine restart (no slot-save on the
  parallel config).

**Practical form for the owner:** switching between consoles is
re-prefill-free within roughly 30-60 minutes of idleness (the property the
box was bought for, preserved); after a few hours the cost is one
re-prefill (~22 s at 24K, 5-7 min at 200K+), never a lost conversation.

## 8. Concurrency: the engine serializes; 2 slots is the shape (F5)

All slot settings (1/2/4/8) start on this card with the PolyStrata engine
(KV arena 604 MiB/slot; the native 8-slot host-arena config was the one
that had trouble — engine-specific, not a box fact), but **the engine
executes one request at a time regardless of slot count**: 1, 2, 4 or 8
slots measure identical throughput at 16K corpus depth. Four concurrent
users queue FIFO at ~28-30 s each (the fourth user's first token at
~1.9-2.3 min) with flat per-token tails and no failures. The final shape
is **2 slots**, chosen on resident-arena capacity (the parking
requirement: two live conversations, both retained at the 30-minute
scale), not on measured throughput, because there is none to gain.

## 9. Bottleneck attribution on the final config (F3)

Decode is **GDDR6-bandwidth-bound** with an attention/KV add-on that grows
with depth; in the final (PolyStrata) config **PCIe and host DDR are off
the path entirely** (its KV lives on the GPU). The stock engine's
bottleneck, by contrast, is its KV data path (host-resident KV at depth)
plus the redundant-weight-decode prefill bug of section 5. The binding
practical limit for the adopted shape is the **12 GB VRAM itself**:
2 x 262144 q8_0 arenas + ~8.9 GB of weights leaves no headroom for a
third deep conversation — the F4/F5 batteries measure where that wall
sits. Consequence for upgrades: the standing "second 48 GiB SO-DIMM"
recommendation (single -> dual channel, ~41.6 -> ~83 GB/s) moves the
*stock* engine's decode and any host-KV or 27B-on-this-box shape; it does
not move the adopted config, whose wall is the card's VRAM. A 24 GB card
is the upgrade that matters for this model family here.

## 10. The 6-hour soak: the standing adoption gate (F6)

6.00 h of agent-shaped traffic on the final config (488 corpus-shaped
requests at 8/32/64K with 150-250-word answers, thinking medium, a
3-needle canary every 10th request, and a needle conversation parked in
the other slot for the whole window): **0 crashes, 0 request errors,
54/54 canaries, decode drift +0.0% first-half vs second-half at all
depths, VRAM slope +1 MiB/h** (flat), parked conversation intact at the
end. **PASS.**

## 11. Energy (F7)

nvidia-smi package power, 10 s sampler across all phases (the 11-29
campaign's 1 Hz power daemon was broken partway; these numbers are fresh):
idle 12.1 W; the card sits at its **170 W cap** in both prefill and
decode, so per-token energy is set by throughput: prefill 130-160 Wh per
1M tokens, decode 3.3-5.8 Wh per 1K tokens by depth (18.3 t/s at 256K
costs roughly 5x the 8K rate per 1K tokens, on a flat power draw).

## 12. Forwardable upstream

1. **The DFlash2 slot-0-only path** (`dspark_spec_step_greedy` early
   return in `engine/src/inkling2/cuda/ink_cuda_backend.cu`): the drafter
   is allocated per slot but only slot 0 ever drafts, so in multi-slot
   serve it is off for nearly all requests. Minimal repro: 8-slot serve,
   five sequential new-conversation 64-token requests, `STRATA_INK_DFLASH2_DEBUG=1`.
2. **TG=8 backport to the 0.1.70 pin:** 3.0-3.9x prefill on sm_86, decode
   untouched (commit `93e5e393` on 0.1.71).
3. **The serve-internal reply budget:** a completion can be cut with the
   canned "[No answer: the model used all of the reply's token limit
   while thinking...]" well below the requested `max_tokens` (354 vs 4096
   measured) — the API field does not override the internal budget on
   this engine.
4. **The spec-adapt governor** (`--draft-adapt`, the wrapper default)
   parks the drafter after 40 plain steps and re-probes; once it parks it
   stays parked (self-re-firing). Worth a documented knob or an
   exit-the-park condition.
5. **The plain-step rule** (`kDraftPlainCtxHybrid = 2048`) silently kills
   all unforced drafting on hybrid-resident cards from 2K tokens; it
   deserves a log line, since "drafting: on, zero drafts" is otherwise
   indistinguishable from a broken drafter.

## Deployment decision (C17, made by the coordinator under Amendment A-1)

**Adopted:** the 8094 console serve on bd775i now runs the surviving
configuration — PolyStrata `42e489d1`, ISTA IQ3_S (k8v4 weights, q8_0 KV,
no KV offload, no drafter), window 262144, **2 slots**, `reasoning_effort`
default **medium**, temperature 0, listening on all interfaces (the
existing firewall rule stands). Restored at campaign close 2026-12-01;
the pre-campaign config snapshot is kept on the box as the one-command
rollback. Rationale: it is the only configuration that passes all three
axes of the amended objective at once — quality (9/12 corpus, the better
failure shape on the runaway task), the speed targets (all amended bands
met, section 6), and reliability (6-hour soak pass, parking with bounded
and honest decay). The stock engine stays installed as the **vision
option** (section 4) and as the host of the TG=8 prefill improvement when
it reaches a pin.

## Corrections to the 2026-11-29 report (append, never rewrite)

1. **Residency framing.** The 11-29 statements that the native gap comes
   from "cold expert traffic" and that "both paths PCIe-stream host
   experts" were measured in 8-slot 256K configurations. At 32K-128K both
   engines hold all 3072 experts in VRAM (`hyb=0`); the native gap at
   those depths is real but attributed to the KV data path and attention
   implementation (open between engine maturity and design difference),
   not expert streaming.
2. **Machine attribution.** The 27B the 11-29 verdict compared against
   ("QFN", "the 27B daily driver") was measured on **this same box** (the
   11-20/11-21 serve-shape evaluations). The owner's 27B daily driver
   runs on the dual3060 box (P2 unified-KV profile, a different machine
   and stack). Under Amendment A-1 both are contextual references; the
   "cannot replace" verdict is superseded by the self-contained objective
   and its result (this report).
3. **"No reuse across reps."** Retracted for the PolyStrata engine in the
   262144/2-slot configuration: it reuses its prefix cache across
   requests (reps 2/3 are cache hits, 30-64 ms re-reads, section 6).
4. **Partially-cached 11-29 PolyStrata rows.** The 11-29 64K/128K
   PolyStrata rows were partially prefix-cached (22,528/58,567 and
   53,248/117,099 tokens); the engine's `prompt_per_second` field measures
   the fresh portion, so the 11-29 vs this report's comparison stays
   apples-to-apples, but raw wall times on those rows include the cache.
5. **Parking scope.** The 11-29 "parked session keeps 99.9%+ of its KV,
   near-instant resume" was measured at the 30-minute scale and on the
   native engine's host arena. At the multi-hour scale the cache decays
   to 0% (time-based expiry; section 7) and resume costs a re-prefill; in
   the adopted configuration the parked KV lives on the GPU, not in a
   host arena. Content was never at risk in either shape.
6. **DFlash2 "unforced" label.** Already corrected in Addendum 2 of the
   11-29 report itself (the arms ran with FORCE=1); the economics and the
   slot-0 path are section 3 of this report.
7. **"92/92/84" retention figure.** Not in the 11-29 report; it
   circulated in the campaign brief of unknown provenance. The measured
   retention record is section 4 (12/12 at 44.7K/89.4K/134.1K, both
   engines) and section 6 (all 12 depths).

## Open items for the owner

- The **DFlash2 sidecar** (551 MB, parked): keep or delete — drafting is
  off in the final config and the economics say it stays off on this card.
- The **second 48 GiB SO-DIMM**: still the cheap upgrade *for the stock
  engine and 27B-on-this-box shapes*; for the adopted PolyStrata config
  the binding limit is the 12 GB VRAM, so a 24 GB card (or the dual-3090
  box for this model family) is the upgrade that matters.
- The 11-29 "natural home is the dual-3090 box" campaign: out of scope
  for this campaign by owner ruling; the TG=8 finding (section 5) is the
  data point it would start from on the stock engine.

## Reproducibility

- Engine pins: native strata-inkling `4560d037` (v0.2.23/0.1.70, Nix
  build from the pinned codeload tarball, ~3 min; the 0.1.71 arm is
  upstream `8db8753`, built the same way, store path and nix expression
  recorded in the private campaign record), PolyStrata `42e489d1` (Nix
  build of the source tree), and one diagnostic-only build of the native
  pin (245-line patch, all additions gated behind `STRATA_INK_DFLASH2_DEBUG=1`
  / `STRATA_INK_DFLASH2_IGNORE_GATE=1`, no behavior change when unset).
  Pinned-commit supply chain throughout, per `docs/strata.md`.
- Model artifacts as in the 11-29 report (SHA-256 recorded on the box);
  the DFlash2 sidecar's hash matches the published value.
- All runs: temperature 0 (sampling pinned — the 0.2.22+ default is the
  model card's 1.0), thinking state named per phase, the canonical
  lighthouse filler with its SHA-256 recorded per row, 3-needle retention
  probes (codes planted at 50/75/95%), fresh engine starts per
  configuration (one engine at a time on the card; ports verified free
  between runs).
- Raw data: the private campaign record holds the full corpus, the
  runner, all phase JSONL (including the `cached` columns that make the
  prefix-cache finding auditable), per-phase serve/driver/engine logs,
  the sampler files, and the claim table with every verdict marked
  measured; the lane work ran on bd775i's campaign workspace.

## Addendum 2 (2026-12-01, post-campaign): the adopted 8094 serve carries vision

This addendum corrects a statement in this report made at campaign close,
when the local build simply had not been built with the vision path. It
is a build/wiring correction, not a new capability claim: the pinned
PolyStrata commit `42e489d1` always shipped the capability.

**What the report said.** Section 4 ("Vision (native engine only — the
PolyStrata build has no vision path)") and the deployment section ("The
stock engine remains the vision option") both stated that the PolyStrata
build had no vision path. That was true of *our* build: the Nix
derivation built only the `strata-poly` language engine target, and the
serve config carried no `vision` section. The source tree at `42e489d1`
does ship a CPU vision encoder: `terminal/tools/vision` (Strata's own
Qwen vision tower, self-contained, no ggml or llama.cpp), the `vision`
config section of `terminal/serve/server.py`, and the GENI picture
protocol in `engine/src/poly/main.cpp` (the poly engine reads pictures
whenever a request carries them; there is no `--vision` engine flag).
The docs of that tree say the same (`docs/models/inkling.md`: pictures
go through Unsloth's `mmproj-F16.gguf`, read on the CPU or the card).

**What changed on the box (all on `bd775i`).**

- The CPU encoder was built natively from the same pinned-commit tarball
  as the engine (Nix, `STRATA_VISION_CUDA=OFF`, target `strata-vision`):
  store path
  `/nix/store/ag0aayf795fzz1q4vrk9rcnyb7wznhzc-polystrata-vision-42e489d1/bin/strata-vision`.
  It creates no CUDA context (verified: nvidia-smi unchanged across a
  standalone encode; the tower runs on 8 CPU threads).
- The projector `mmproj-F16.gguf` (unsloth/Inkling-2-Mini-GGUF,
  639348160 bytes, sha256
  `3bff75ffeb2d6e0371ba7bd42e30d26a7d98aea681fa44b03b5a20891cfa2c5f`) was
  added beside the model on the box. It is distinct from the native
  engine's `Inkling-2-Mini-Vision.strata` bundle; the two formats are
  not interchangeable.
- The 8094 serve config gained the `vision` section
  (`{exe, mmproj, model, gpu: false, threads: 8, max_tokens: 1024}`);
  the pre-change config is kept as the one-command rollback. The
  encoder is spawned on the first picture and stops itself after 120 s
  without one, so an idle serve keeps its previous shape (no extra
  process, no VRAM).

**Measured (details in the private campaign record, lane V1).**

- The five-catalog vision task: **5/5 tasks, 36/36 assertions** under the
  production shape (thinking on) — versus the native engine's 4/5 tasks,
  25/25, where the fifth task died on the serve's reply-budget cliff
  (section 4). The cliff does not reproduce on the poly engine.
- Encoding: ~0.6 s per image on the CPU tower (cold start adds ~0.5 s),
  versus ~10 s/image on the native CPU ViT; encoder peak ~900 MiB RAM;
  no measurable VRAM added.
- Eight additional probes (multi-image, same-conversation follow-ups,
  image at 32K/128K context, a 20-minute park with an image, prefix-cache
  behavior with and without images, text around images) all pass; the
  prefix cache includes image tokens and a different image invalidates
  from the image position. The one honest weakness: a generated
  screenshot with 12 px monospace text — two of three planted values
  read correctly, one hallucinated.
- **Text regression: none.** The 8K/64K/128K ladder and the 128K
  3-needle retention probe re-run before and after the wiring are
  identical within noise (decode 53.4/38.9/27.9 t/s before,
  52.6/38.8/28.0 after; retention 3/3 both times; the cached-token
  columns match to the token).

**Resulting state.** The adopted 8094 serve on `bd775i` now carries
vision (`/v1/models` reports `["text","image"]`); everything else about
the adopted configuration is unchanged. The stock engine is no longer
needed on this box as "the vision option", though it stays installed.
