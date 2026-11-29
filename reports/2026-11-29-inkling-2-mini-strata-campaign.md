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
— upstream issue **#7388** (a 3090 24 GB run measured 69.4 → 118.2 t/s, +70%,
at ~35.8K occupied with `STRATA_INK_DFLASH2_CODEBOOK=gpu`; the fix is a
one-line env in our pin).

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
  kill at depth; env fix in-pin), #6710 (bench-vs-serve; not reproducible in
  0.1.70), #7034 (the 256K "KV boundary" wedge — decomposed upstream into the
  CPU vision encoder, a fatal-error shutdown, and the drafting-auto
  mis-resolve; no KV-boundary bug demonstrated), simplexai-labs/PolyStrata
  #256 (cache-bias; opt-in in both pins, answers move, off by default — left
  off during this campaign per its quality caveat).
- Not measured here: wall energy per phase (the 1 Hz power daemon was broken
  partway through the campaign); treat any future energy numbers as a fresh
  measurement.
