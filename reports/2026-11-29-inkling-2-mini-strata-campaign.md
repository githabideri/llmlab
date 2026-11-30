# Inkling 2 Mini on a 12 GB card: the Strata engine optimization campaign

Date: 2026-11-29 (work 2026-11-27 → 11-29). Machine: `bd775i` (see
`docs/hardware/bd775i.md`). A 3-day campaign to answer one question: can
**Inkling 2 Mini** (Thinking Machines' 26.4B looped-MoE, 3.4B active, 1M native
context) become a daily-driver *agent* model on a 12 GB single-channel-DDR5 box,
and what is actually costing the native Strata engine its decode speed there?

**Headline results:**

- The native engine (strata-inkling **0.1.70**, pin `4560d037`) loses to
  PolyStrata (`42e489d1`) by **41% decode at 32K and 64% at 128K**, and by 85%
  on prefill at 32K. The PolyStrata baseline from the earlier three-way
  report reproduced within ~2% — the regression is real and is in the native
  engine's current build, not in our setup.
- **DFlash2 drafting is not a lever on a 12 GB card.** Three arms
  (off / host codebooks / GPU codebooks), otherwise byte-identical: drafts only
  appear at ~8K context and are *slower* than no drafting there; at ≥20K every
  arm drafts zero. The upstream #7388 story (GPU-codebook fix, +70% at ~35K
  occupied) does not transfer to a 12 GB hybrid-residency card.
- The #6710 bench-vs-serve divergence **does not reproduce in 0.1.70**
  (bench is marginally *slower* than serve at both depths) — the two execution
  paths have converged.
- Both **Q2_K_XL quants** (ISTA and Unsloth) pass the 8-prompt quality battery
  identically to the IQ3_S control (8/8 each, tool calls included) — on this
  shallow battery, weight precision down to Q2 is quality-neutral.

The honest verdict: on this card, Inkling 2 Mini is not a replacement for the
27B daily driver at deep context. Its home is 24 GB+ cards (where the
upstream GPU-codebook numbers hold) or a short-context/vision/parking role.
Details and the reproducible matrix below.

## Setup

**Hardware** (public profile in `docs/hardware/bd775i.md`): RTX 3060 12 GB
(GA106, sm_86, PCIe 4.0 x16), Ryzen 7 7745HX, **1×48 GiB DDR5-5200
single-channel** (≈41.6 GB/s — the box's binding constraint), 512 GB NVMe,
NixOS 26.11.

**Engine pins** (pinned-commit supply chain, vendor-tarball Nix builds, no
`curl | bash`):

| Engine | Pin | Build |
|---|---|---|
| native strata-inkling | `4560d037` (= tag v0.2.23, strata-inkling 0.1.70) | Nix build from the GitHub codeload tarball, ~3 min |
| PolyStrata (strata-poly) | `42e489d1` | Nix build of the source tree (GGUF-only engine) |

**Model artifacts** (all on the box, SHA-256 recorded; the DFlash2 sidecar's
hash matches the value published by the repo owners):

| Artifact | Size | SHA-256 (first 16) |
|---|---|---|
| ISTA `Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf` | 11.43 GB | (recorded on box) |
| ISTA `Inkling-2-Mini-GSQ-RCO-IQ3_XXS.gguf` | 10.61 GB | verified byte-identical to HF |
| ISTA `Inkling-2-Mini-GSQ-RCO-Q2_K_XL.gguf` | 9.79 GB | `df264db473adf616` |
| Unsloth `Inkling-2-Mini-UD-Q2_K_XL.gguf` | 9.14 GB | `b42841608ea380dd` |
| `Inkling-2-Mini-DFlash2-mix.safetensors` (pre-quantized Q8/SF4 sidecar) | 551,600,700 B | `cf7dbb08560dfd99` |

**Config** (identical shape across all arms; the only variables named in each
table): native serve with `--kv k8v4 --kv-offload on --parallel 8
--max-context 262144`, 127.0.0.1:8093; PolyStrata with `--kv q8_0` (the
strata-poly Inkling 2 KV options are fp16/fp8/q8_0 — there is no k8v4 there),
131072 context. Sampling pinned `temperature 0` everywhere (upstream changed
the no-sampling default to the model card's temperature 1.0 in 0.2.22+;
unpinned runs would not be comparable). Thinking: *off* for all speed runs,
*on* for the quality battery.

**Method.** Depth ladder: filler prompt to the target occupied context, 64
decoded tokens, one request per cell, thinking off, temp 0. Wall times include
first-touch page faults on the host KV arena (the arena is mapped, not
pre-faulted; a ~3.2 GiB arena costs ~2-4 min of faults on first use — the
engine's own numbers, not the wall, are the comparison). The quality battery
is the 8-prompt set used in the earlier three-way report (arithmetic, code,
one real tool-call spec, two trivia, a refactor, primes, one more trivia),
512-token cap, thinking on.

## 1. Baselines: PolyStrata vs native 0.1.70 (IQ3_S)

| Occupied | Poly prefill | Poly decode | Native prefill | Native decode |
|---|---|---|---|---|
| 32K | 989.9 t/s | 43.9 t/s | 153.5 t/s | 25.7 t/s |
| 64K | 767.1 t/s | 38.0 t/s | 149.1 t/s | 17.5 t/s |
| 128K | 557.6 t/s | 28.3 t/s | 139.7 t/s | 10.3 t/s |

The PolyStrata column reproduces the original three-way numbers (44.5 / 37.4 /
27.7) within ~2%, so the native column is a true regression measurement, not
an artifact. Two separate gaps: **prefill** (native is 6-7x slower on long
prompts — the RCO GGUF prefill path in 0.1.70 does not match strata-poly's)
and **decode** (41% at 32K, widening to 64% at 128K as the host-KV + cold
expert traffic grows with depth).

A live real-world anchor from the same engine while it served a pi-web
console: at **~50K occupied** a thinking response ran at **13.1 t/s** (thinking
phase, 4096-token budget) and **9.6 t/s** (answering phase) — i.e. a 4096-token
thinking budget can take up to ~5 minutes before the answer starts. That
thinking-budget amplifier, more than the raw t/s, is what made the model feel
unusable for agent work.

## 2. DFlash2: three arms, one negative verdict

DFlash2 is the standard (only, on CUDA in this pin) drafter for Inkling 2 Mini.
It loads from a 551 MB pre-quantized sidecar; on cards under 24 GiB the
*selector codebooks* (206 MiB) default to pinned **host** memory, and the
engine's own cost model (`df2_ctx_cost`, ≈2.2e-5 plain-steps per context token
beyond 2K, plain step at ≥0.5 ≈ 24,775 tokens) then disables drafting at depth
— upstream issue **#7388**: a 24 GB 3090 with the all-experts-in-VRAM SQ-20 pack
lost all drafting past ~24.8K occupied (the issue's own boundary check: 21,715
tokens → 99.7 t/s with 168/157 drafts; 26,083 → 73.4 with none) and gained it
back with the one-line env — 69.4 → 118.2 t/s, 1,223/1,043 drafts accepted
(85%). The measurement protocol is a 35,794-token fill prompt; the table rows
labeled "128K/256K" are `--max-context` window sizes, and both behave
identically (the window is not the trigger, the occupied length is).

What we found on the 12 GB card (all arms: IQ3_S, k8v4, kv-offload on,
thinking off, temp 0, 64-token decodes; env verified present in the engine
process's `/proc/<pid>/environ`):

| Occupied | off (no drafter) | host codebooks | gpu codebooks |
|---|---|---|---|
| 8K | **39.4** | 37.7 (40 offered / 30 accepted) | 34.5 (67 / 34) |
| 32K | 24.5 | 24.3 (0 drafts) | 24.8 (0) |
| 50K | 19.3 | 20.7 (0) | 20.7 (0) |
| 128K | 10.4 | 10.4 (0) | 10.4 (0) |

Three findings:

1. **The #7388 mechanism works as documented** — the env reaches the engine,
   the drafter builds, and host codebooks do kill drafts past ~25K.
2. **The GPU-codebook fix does not rescue the 12 GB card.** With
   `CODEBOOK=gpu` (≈628 MiB VRAM, fits with ~1 GiB headroom, no residency
   veto) drafts are *still* zero from ~20K up. The depth gate that fires is
   **not** the 24,775-token host-cost model — a second, unexplained gate
   exists in 0.1.70. We log this as an open question for upstream rather
   than guess; it does not change the practical verdict.
3. **Even where drafts fire (≤8K) they lose.** Verify rows on a 12 GB
   hybrid-residency card cost more than the accepted drafts earn: every
   drafting arm is slower than the no-drafting arm at every depth.

Practical rule: on cards under 24 GB, leave DFlash2 off. On 24 GB+ cards the
upstream numbers (and the `=gpu` env) are the path to follow.

## 3. #6710: bench-vs-serve — the divergence is gone

Issue #6710 (0.1.65/0.1.66, T4 and 4060) reported the engine-direct `--bench`
path ~9x faster than `--serve` at deep context (the serve path was computing
host-resident experts on the CPU). Both paths in our pin share the
`dec_pcie_share` / `stream_all_pcie` hybrid machinery, so we ran the A/B
directly (same pin, IQ3_S, k8v4, kv-offload on, no drafter in either path —
the bench auto-detects a sidecar next to the model and rejects the old-layout
DSpark GGUF, so it ran drafter-free like the serve arms):

| Occupied | bench decode | serve decode |
|---|---|---|
| 32K | 20.0 t/s | 24.5–25.7 t/s |
| 128K | 9.2 t/s | 10.4 t/s |

The bench path is marginally *slower*, not 9x faster — the reported divergence
does not reproduce in 0.1.70 (forwardable as a data point to the open issue:
cannot reproduce, RTX 3060 sm_86, both paths PCIe-stream host experts). The
binding bottleneck at depth is the memory system (host KV arena + cold
experts over PCIe), shared by both paths — consistent with the box's
single-channel 41.6 GB/s being the wall.

## 4. Q2 quants: quality gates

Both Q2_K_XL quants against the IQ3_S control, same engine, same config,
sidecar parked so no drafter was present in any arm, thinking on, temp 0:

| Battery cell | IQ3_S (control) | ISTA Q2_K_XL | Unsloth UD-Q2_K_XL |
|---|---|---|---|
| arith (17·23+5) | 396 | 396 | 396 |
| champion() | correct | correct | correct |
| tool call (get_weather) | called, exact args | called, exact args | called, exact args |
| desert (N Chile) | Atacama | Atacama | Atacama |
| mirage | correct | correct | correct |
| one-line refactor | 45 | 45 | 45 |
| primes <30 | complete list | complete list | complete list |
| 1947 capital | New Delhi | New Delhi | New Delhi |

**8/8 across all three** — Q2 is quality-neutral on this battery, including
tool calling. Caveat, stated plainly: this battery is shallow (short context,
single turn, no multi-step agentic work). A deeper agentic corpus (past
llmlab/pi-web tasks, worktree-based, per-task metrics) is the outstanding
quality evidence before declaring Q2 a daily-driver candidate, and the
deeper-depth behavior of Q2 (where KV and expert pressure bite) was not part
of this gate.

## 5. What this box can and cannot do with Inkling 2 Mini

- **Cannot** replace the 27B daily driver at 50K-256K context: 3-6x slower per
  token than the QFN at deep depths, with the thinking-budget amplifier
  (§1) on top.
- **Can** do: short-context chat (≈40-67 t/s at ≤8K), vision (CPU ViT
  auto-downgrade, ~10 s/image, verified end-to-end in the prior phase), and
  **parking** — a parked 50K-256K session keeps 99.9%+ of its KV in the host
  arena, so switching pi-web consoles back is a near-instant resume (the
  no-re-prefill property the box was bought for).
- **Cheapest upgrade** (standing recommendation, unchanged): a second 48 GiB
  SO-DIMM → ~83 GB/s dual-channel. It moves the whole decode curve up; the
  prefill gap vs PolyStrata will remain either way.

The natural home for Inkling 2 Mini is the dual-3090 box (24 GB per card:
experts mostly resident, KV in VRAM, DFlash2 with `CODEBOOK=gpu` at full
strength — the #7388 numbers hold there). That campaign is the next one.

## Reproducibility

- Engine pins: Strata `4560d037` (v0.2.23 / 0.1.70), PolyStrata `42e489d1`;
  both built from pinned codeload tarballs via Nix (`docs/strata.md` flow).
- The ladder/battery scripts (stdlib-only Python, one HTTP client each) ran
  from the box's campaign workspace; the depth ladder posts filler prompts to
  `/v1/chat/completions` with `chat_template_kwargs: {enable_thinking: false}`
  and `temperature: 0`, records `timings.prompt_per_second`,
  `timings.predicted_per_second` and `timings.draft_n/draft_n_accepted` per
  cell as JSONL. Raw JSONL + logs live on the box
  (`/var/lib/inkling-campaign/results/`, private repo sidecars for the
  session record).
- The DFlash2 arms differ only in env: host = default on <24 GiB cards; gpu =
  `STRATA_INK_DFLASH2_CODEBOOK=gpu`; both with the sidecar placed next to the
  model (the pin's 2026-11-26 default-drafter decision makes the sidecar
  auto-selected — park it to get "off").
- Upstream issues referenced: Niko1221/Strata #7388 (DFlash2 host-codebook
  kill at depth; still open as of 2026-11-29, and *not* fixed in the 10 commits
  past our pin — the env workaround is the only path), #6710 (bench-vs-serve;
  open, no linked fix upstream; not reproducible in our pin, §3), #7034 (the
  256K "KV boundary" wedge — decomposed upstream into the CPU vision encoder,
  a fatal-error shutdown, and the drafting-auto mis-resolve; no KV-boundary
  bug demonstrated), simplexai-labs/PolyStrata #256 (cache-bias; closed and
  folded into `COMMUNITY_BENCHMARKS.md`; our pin is the repo's HEAD, so there
  is no upgrade to chase there), plus the r/LocalLLM "modified Maya engine"
  thread — see the addendum below.
- Not measured here: wall energy per phase (the 1 Hz power daemon was broken
  partway through the campaign); treat any future energy numbers as a fresh
  measurement.

## Addendum (2026-11-29, same day): upstream research lane findings

A parallel read-only research lane worked the five upstream leads while this
campaign ran; its verified-in-tree findings that sharpen the above:

- **0.1.71 is ten commits past our pin and fixes none of our problems.**
  The DFlash2 codebook line is byte-identical on main. What *is* new: a
  ≥128-tokens-per-slot burst read for batched serve prefill (`e473dc98`), an
  auto K/V placement rework for >16 slots on <30 GiB cards (`ca536f2b` — the
  multi-slot case, not our single-user shape), and RCO tensor-core prefill
  kernels that decode each weight block once per 8-token group
  (`STRATA_INK_IQ_TG`, `93e5e393`) — the one 0.1.71 lever worth testing on a
  24 GB+ card before blaming the model.
- **The Maya thread's build is private.** Author (Reddit u/powerrangersspd)
  published no code, fork, or PR; the promised writeup never arrived. Two of
  its five optimizations are close to our maya-ik2 pin (`27daec5e`): the
  4-bit Walsh-Hadamard KV kernel *already exists in the tree*
  (`kv_q4.cu` + parity tests) but is not wired to `IK2_KV`, which accepts
  only fp8/f16 — a candidate future lane on the Maya engine, quality-gated
  like the q8_0-KV runs. The loop-scan-resistant expert eviction the author
  claims is already shipped in another form (`evict_scan()` in
  `ik2_main.cu`). All the thread's numbers stay UNVERIFIED (one account, no
  artifacts).
- **PolyStrata scale correction for anyone re-reading #256:** the
  reporter's `--cache-bias 0.2` was a pre-sigmoid scale from a private build
  and maps to about **0.05** on the official flag's scale; the k8v4 KV in
  that thread does not exist in official strata-poly (fp16/fp8/q8_0 only —
  which is why the baseline here used q8_0). The official flag re-ranks
  expert *selection* by current VRAM residency while the mixing weights stay
  the router's own, so it is quality-affecting by design and was left off,
  per its own help text ("the answers move").
- **Naming the drafter explicitly is required in this pin** at the serve
  layer: the auto-resolver's supported families are qwen/gyro/unsloth
  (`drafting.py:497`), so an Inkling model under `"drafting": "auto"` gets no
  drafter at all — the same silent-off pattern as #7034's third item. The
  engine-side sidecar auto-detection (§2) is a different, lower layer; both
  must line up.

## Addendum 2 (2026-11-29, evening): the DFlash2 arms were forced, and the "second depth gate" is named

Two corrections to §2, both established by the follow-up campaign's
diagnostic lane (a separate build of the same pin with per-step decision
logging; its 8-slot replicas reproduced the §2 table cell-for-cell,
including the 40/30 and 67/34 draft counts).

1. **The host- and gpu-codebook arms ran with `STRATA_INK_DFLASH2_FORCE=1`**
   (set by the harness script that launched them), not unforced. The
   "unforced" characterization in §2 was a mislabel of that script. The
   off arm was drafter-free as stated. This matters because an *unforced*
   DFlash2 on this card does not draft at all from 2,048 tokens (the
   hybrid-residency plain-step rule) — the 8K drafting seen in the two
   drafter arms was force-bypassing exactly that rule.
2. **The "second, unexplained depth gate" (zero drafts at ≥20K in both
   drafter arms) is not a depth condition.** The DFlash2 greedy draft step
   in this pin (`dspark_spec_step_greedy`, `engine/src/inkling2/cuda/
   ink_cuda_backend.cu`) only executes for a request sitting in **slot 0**
   (`slot != 0 || dspark_slot_ != 0` early return), while the serve wrapper
   rotates sequential new-conversation requests over all eight slots. In
   the §2 runs the 8K cell happened to land on slot 0 and drafted; the
   32K/50K/128K cells landed on slots 1-3 and decoded plain for their whole
   lives, in both codebook arms, at every depth. The drafter was allocated
   per slot (8 copies) but only one was ever used.
3. The complete gate inventory (all measured, all named in the follow-up
   report): residency veto at load (never hit here), the plain-step rule
   (the real killer of unforced drafting on a hybrid card), the #7388
   host-codebook context-cost gate at ~24,775 tokens (real; not disabled by
   FORCE), and the spec-adapt governor (`--draft-adapt`, the wrapper
   default), which parks the drafter after 40 plain steps and re-probes —
   self-sustaining once drafting stops earning (from ~64K up in 1-slot
   mode).
4. Refined verdict: on this 12 GB card, DFlash2 is at best a **small
   1-slot lever** (+2 to +3 t/s, roughly +10%, in the 32K-50K band; a wash
   below 20K; parked by the governor above ~64K) and **no lever at all in
   8-slot serve** (unforced: plain-step rule; forced: slot-0 path). §2's
   "no lever" conclusion holds for the 8-slot deployment mode; the reason
   is now known instead of unexplained.
5. Two operational traps for anyone running DFlash2 on this pin: the serve
   wrapper does **not** pass the config file's `env` field into the engine
   child (export the `STRATA_*` variables in the launching shell), and the
   config must name `"drafting": "dflash2"` explicitly or the wrapper's
   probe-based default turns the drafter off.

The follow-up report (the 2026-11-30 bd775i optimization campaign) carries
the forced-draft economics table and an upstream-ready minimal repro.
