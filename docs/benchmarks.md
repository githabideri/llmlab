# Benchmarks

How we benchmark. This page keeps the **durable method** — flags and comparison discipline. Specific numbers are point-in-time snapshots and live in [reports/](../reports/README.md). The design companion for agent-run campaigns (what to prove, in what order, which gates mean what, and the unattended-execution rules) is [agents/campaign-designer](../agents/campaign-designer/SKILL.md). Multi-night GPU campaigns now run on the [campaign platform](../benchmarks/README.md): one frozen bundle, a qualification matrix built from the 2026-09 failure history, and a documented-negative gate that turns a predicted negative result into a success path instead of a 2 a.m. review.

## Context sweep (`llama-bench`)

The standard sweep measures prefill and generation across growing context. Keep the flag set stable between runs so results are comparable (`-fa`, `-ctk/-ctv`, `-ts`, `-ncmoe`, `-b/-ub`).

Illustrative run (Qwen3-Coder-Next REAP-40B A3B Q2_K_XL, dual 3060, `-fa 1 -ctk q8_0 -ctv q4_0 -ncmoe 0 -ts 14/10 -b 128 -ub 64`):

| Prefill context | tok/s |
|---:|---:|
| 32k | 180.82 |
| 64k | 175.98 |
| 96k | 171.39 |
| 128k | 166.92 |

Generation (tg256) ~20.72 tok/s.

## Methodology (comparison discipline)

Comparison quality depends more on discipline than on raw throughput. Keep benchmark flags stable and use `llama-bench` for both prefill and generation. For chat-level comparisons, keep the prompt set fixed and compare the same three dimensions every time: total runtime, token volume, and effective tok/s. Do not mix profile classes or runtime families into one aggregate claim without explicit labels.

### The cache trap: every request needs a fresh nonce (2026-08)

Both serving stacks silently cache repeated prompts, which turns a "cold" benchmark into a warm one:

- **vLLM** has automatic prefix caching — a repeated fixture hits the KV cache and prefills at 10×+ the true cold rate (a "13K tok/s prefill" row in the 2026-08-30 campaign was a cache hit, not a regime).
- **llama.cpp** `--cache-prompt` does the same for repeated `/completion` prompts ("60× faster prefill" warm rows).

Rule: prepend a **unique nonce** to every prompt that must count as cold; repeat a fixture only when measuring warm behavior deliberately. Report cold and warm as separate rows — never average them.

### Decode rate under speculative decoding: usage tokens, not chunks (2026-08)

With MTP/DFlash, each streamed chunk carries multiple accepted tokens, so "tokens per chunk × chunks/sec" overstates the rate 3–5×. Compute decode t/s = **exact `completion_tokens` from the `/usage` chunk ÷ wall time from first token to end**. For llama.cpp, prefer the server's slot `print_timing` lines (it reports generation tokens directly); the server log's `draft acceptance` line is the MTP acceptance evidence.

### Report MTP acceptance with every decode rate (2026-11-08)

The draft-acceptance rate is the **dominant variable** in speculative-decode throughput, and it is a property of the *text*, not the engine. Measured on the same Qwen3.8-27B/vLLM engine: **~95 %** acceptance on a repeated-paragraph, temperature-0 benchmark text (the repo's standard lighthouse fixture) vs **~53 %** on stochastic auto-tool agent replay (per-position 69/49/36 %). That single difference is the whole gap between the "148–168 t/s" campaign rows and the ~60–90 t/s live-fleet experience — the two are regimes, not a regression. Rules: (1) every tgen row with MTP/DFlash on carries its measured acceptance (vLLM: `spec_decode_num_draft_tokens` / `spec_decode_num_accepted_tokens` deltas on `/metrics`; llama.cpp: the log's `draft acceptance`); (2) never port a temperature-0 low-entropy rate to a stochastic agent workload (and vice versa) without re-measuring; (3) a low-entropy fixture is a ceiling for *predictable* text, label it as such. Related trap from the same audit: the dual-3090 launcher had silently omitted `draft_sample_method=probabilistic` (greedy drafts under a stochastic target) — a one-line flag worth +11–14 %; when auditing an existing deployment, diff its launcher flags against the recipe's, don't trust the docs.

### Proving GPU residency: PCIe counters, not timing (2026-08)

"The model fits in VRAM" is a bus claim — a streaming model decodes at a plausible steady rate too. Capture `nvidia-smi dmon -d 1 -s pumt` (columns include `rxpci`/`txpci` in MB/s; on some driver/LXC builds `-t`/`-T` per-line timestamps are absent, so write `REQ-START <epoch> <tag>` / `REQ-END …` markers to a side file and align rows by 1-second index). During decode: **~0–25 MB/s RX ⇒ resident; ≥1 GB/s ⇒ streaming from host RAM**. Always run the non-resident control (e.g. `--n-cpu-moe`) on the same card/model for the contrast. A weak PCIe link is usually *not* the LLM bottleneck — dual-GPU prefill on consumer cards is compute-bound (SM ~100%, PCIe well under link cap).

### GPU identity and topology discipline (2026-09)

**Never identify GPUs by CUDA ordinal alone.** CUDA's default device order (`FASTEST_FIRST`) can silently map a run to the wrong physical card — in the 2026-09 Qwen4Exp campaign it did: four non-3-GPU cells (one smoke, three topology) ran on the wrong hardware and were invalidated and re-run after postload VRAM exposed it. For every multi-GPU campaign:

- Record per device: **UUID, PCI bus ID, model name, CUDA ordinal, negotiated link width** (lspci under load, not idle).
- Run with `CUDA_DEVICE_ORDER=PCI_BUS_ID` and address devices by bus ID end-to-end (manifest, runner, reports).
- Note that negotiated width can differ from the slot's maximum (x8 in an x16 slot); that's a topology fact, not a fault.

### Result-record schema (2026-09)

Compact vocabulary for campaign reports, so cross-campaign comparison stays sane (documented convention, not code):

```
Campaign provenance
- model + quant + SHA256
- backend + exact commit/build
- CUDA/driver
- GPU UUID + PCI bus ID + active link width (per device)

Placement
- fitter or manual
- split mode / split ratios / ngl
- per-device model/KV/compute allocation
- free VRAM after load + minimum during request

Performance
- prompt tokens / completion tokens
- pp/s · tg/s · TTFT · total latency

Data movement
- PCIe RX/TX MB/token · SSD KB/token (where relevant) · host RSS · swap activity

Efficiency
- GPU-only Wh/1K tokens · wall energy when a meter exists

Cache state
- cold / warm / prefix-cache hit · whether OS page cache was controlled
```

### First requests are not steady state (2026-08)

After server-up, send a tiny warmup request before the measured window (cudagraph capture, Triton JIT, FlashInfer plan build). A first long request can show a one-off JIT dip (seen on the 3090 vLLM node: 17.8 t/s first, 73 steady) — never quote it as the regime number. vLLM's `/health` returns **HTTP 200 with an empty body** (llama.cpp returns `{"status":"ok"}`) — match the status code, not the body.

> Results are hardware-specific — comparative guidance, not universal constants.

### Workload integrity: evidence that the work happened, not how fast it did (2026-09-15)

A wall-time floor is a **proxy** for proof that the declared workload happened, and a proxy only works in the layer where it actually holds. The LMCache campaign produced two counterexamples in one dataset: a **return leg is fast by construction** (a cached 40 K prefix in 1.5 s — that speed *is* the signal), so any cell-level or even per-kind time floor kills the measurement the campaign exists to make; and a "**60 K filler**" row at 1.7 s (~35 K tok/s, physically impossible) was a request that was **never sent** — which the wall floor did *not* catch, because the same cell also contained rows that passed.

The invariant was never "60 K takes more than 30 s". It was "**the 60 K request really contains ~60 K tokens and reached the server.**" Gates encode that with a three-class architecture:

1. **Integrity (hard → `INVALID`)** — the per-request **work contract**: `declared_prompt_tokens ≈ client_encoded_tokens ≈ server_observed_prompt_tokens` (tolerance `max(32, 1%)` to absorb BOS/chat-template drift), plus the request seen in server-side evidence, the expected decode count, and persisted artifacts. This is the only class that answers "did the declared work happen", and it is **hardware-speed-independent** — a 40 K store finishing in 2 s on future hardware is *valid*, not implausible.
2. **Mechanism (experiment-specific → `EXPECTED_NEGATIVE` / `NOT_ESTABLISHED` / `INVALID` per the spec)** — the mechanism under study must be shown to have *participated*: pool allocated, lookups occurred, retrieved chunks, APC-hit tokens, eviction counts.
3. **Plausibility (soft → `REVIEW_REQUIRED`, never auto-INVALID)** — absurd wall times, throughput several orders beyond a reference population, zero GPU utilization. Anomaly *flags*, not verdicts — and never applied to return legs, where an extreme outlier may be the phenomenon itself.

Every critical quantity carries **provenance** (`{value, source}`: client-tokenizer, vllm-usage, server-log, client-monotonic) so the runner evaluates facts rather than treating one client JSON as the oracle. A request's **kind** (`first_touch`, `cached_return`, `pressure`, …) selects *which evidence is required* — not which time constants apply. Brand-new hardware with no baseline is a non-problem: the engine's own token accounting validates the workload, and the wall time is free to be whatever physics produced.

## The generation-budget safeguard (2026-12-27)

The 35B-A3B MoE tool-use check of 2026-12-27 ([report](../reports/2026-12-27-nextcloud-tool-use-35b-vs-27b.md)) failed for reasons the model had nothing to do with: the probe sent `max_tokens: 64`, the engine stopped the response at the cap (a `length` finish reason), a **trailing usage-only SSE event with empty choices erased that finish reason** in the client, the truncated response then tripped a server-side input guard ("your message was empty"), and the session that ran the probe read the whole chain as a model defect. A cap is a **property of the probe, not of the measured system** — and the tooling had no way to say so, because the fact that would say so (the finish reason) was gone and the budget was written down nowhere.

The safeguard is one module, `benchmarks/generation_budget.py` — the **single source of truth**; the campaign spec validator, the campaign client, the probe CLI, and the verdict engine all call it, none re-implements it.

**The purpose enum.** Every probe declares what its answer is allowed to look like:

| Purpose | Meaning | Budget policy |
|---|---|---|
| `throughput` | the budget *is* the workload (sustained decode of N tokens) | budget is a workload parameter; no floor |
| `timing` | the measurement is latency (TTFT, prefix profile) | budget irrelevant; no floor |
| `short-answer` | the answer is known to be short (a code, a small JSON value — canaries, recall markers) | no floor; a miss of the budget is a *finding* (the answer did not fit), recorded as such |
| `semantic` | the answer's content answers the question and may be long | floor **4096** tokens |
| `reasoning` | chain-of-thought tasks; the chain may be long | floor **4096** tokens (absolute minimum 16, even overridden) |

Campaign cells without an explicit `purpose` field derive one from the client mode (`tgen`/`conc`/`qos` → throughput, `prefix`/`warmup` → timing, `canary`/`recall` → short-answer), so existing specs stay valid.

**Pre-flight (before any request is sent).** Two rules, both enforced:

1. A floored purpose below the floor is rejected **without a documented override** (a `budget_override: {"reason": "..."}` in the spec cell, or `--budget-override-reason` on the CLI; a bare boolean or empty reason does not count). This is the exact 12-27 shape, caught at freeze instead of after the cap.
2. The sent budget (the client's `--ntok`) must **equal the declared decode** in the cell's `requests` — a probe that silently carries a different budget than the workload it claims is the incident's second half.

The campaign enforces both in `spec.validate()` at `prepare` (the pre-freeze hook); the probe CLI enforces them before the HTTP request.

**Post-flight (the outcome taxonomy).** Every probe record ends in one of:

```
COMPLETED            terminated within budget (stop / tool-call)
BUDGET_EXHAUSTED     the declared budget was reached — INCONCLUSIVE: the answer
                     is truncated, so the question is unanswered. Not a model
                     failure, not a pass.
EXPLICIT_EMPTY       the server claimed the input was empty (an input-guard
                     event; nothing was generated) — the 12-27 surface
STREAM_INTERRUPTED   the connection died mid-stream (no terminal event)
STREAM_INCOMPLETE    the stream closed cleanly but never emitted a finish reason
MALFORMED_SSE        unparseable frames and no usable terminal state
SERVER_ERROR / TRANSPORT_ERROR   infrastructure, not the model
UNKNOWN              unrecognized shape — surfaced, never silent
```

The decision order is load-bearing: transport/server > malformed > no-terminal > **explicit-empty** > **budget** > completion. The budget check runs **before any reading of the response content** — a truncated answer must never be graded on what it says (that is the 12-27 misattribution). The explicit-empty check runs before the budget one because the guard's claim is a complete message *about the input*, not generated content.

**The verdict.** In the campaign platform a budget-hit on a floored purpose is the client-declared class `BUDGET_EXHAUSTED`, which the verdict engine maps to its own **cell verdict** (not `HARNESS_FAILURE` — our code did not crash — not `INVALID` — the measurement was sound; the question is simply unanswered). It is decided before the plausibility gates, so no gate can mask it, and a campaign containing one ends `review-required`. A spec that declared the budget boundary as the question gets `EXPECTED_NEGATIVE` instead (the documented-negative rule) — the cap then *is* the measurement. For non-floored purposes a budget-hit stays a recorded fact in the record and the normal gates decide the cell, exactly as before.

**The finish-reason fix.** The shared SSE parser (`parse_sse_stream`) keeps the **first non-null** finish reason across trailing usage-only events, and usage-only events move neither the decode clock nor the ITL sample list (they are bookkeeping, not tokens). `bench-vllm`'s selftest includes the 12-27 shape as a regression case (terminal choice → usage-only event → `[DONE]`; finish reason preserved, usage captured, no spurious ITL sample).

**The probe CLI.** Ad-hoc validation goes through `benchmarks/clients/bench-probe.py` — one request, one JSONL evidence record, a purpose-scoped budget, distinct exit codes so a reader of the exit code can never read a budget-hit as a pass:

```
python3 benchmarks/clients/bench-probe.py \
    --server http://<gpu-server>:8124 --model <model-id> \
    --prompt-file probe.txt --purpose semantic [--budget 4096] \
    [--api-key-file KEYFILE] [--out probe.jsonl]

exit  0  COMPLETED
       1  EXPLICIT_EMPTY (inconclusive about the model)
       2  pre-flight rejection (no request was sent)
       3  BUDGET_EXHAUSTED (inconclusive — the answer is truncated)
       4  TRANSPORT / SERVER / MALFORMED / INTERRUPTED / INCOMPLETE (infra)
       5  UNKNOWN
```

**Coverage boundary.** The safeguard covers every request made **through** the module — the campaign path and the probe CLI. An arbitrary script that bypasses llmlab (a hand-rolled curl, a one-off agent script) cannot inherit it; the 12-27 incident was exactly such a script, which is why the ad-hoc entry point above exists and is the standard for probe work in this repo.

## Execution lanes: chop and paved (2026-09-16)

A measurement question on live hardware is reached by one of two lanes. The lane is a *process* choice, not a different engine — paved is this platform; chop is a brief-driven mode that deliberately does not use it.

- **Chop lane** — the agent gets (near-)free hand to *make the setup work*: fix configs, retry, re-derive flags, iterate until the mechanism demonstrably runs. What it must have: **hard outer boundaries** (declared in the brief: which files may change, which containers/services are off-limits, no host-level changes, no evidence deletion), an **append-only decisions log** (every change with before/after, plus the proof artifacts), and a **stop rule** (touching a boundary or an unknown that requires crossing one → stop and write why). The artifact is a *working state + the log* — no verdict, no freeze.
- **Paved lane** — this platform, as documented above: freeze, qualify, window, watchdog, per-cell verdicts, declared repair policy. The agent repairs only what the spec's `repair_policy.allowed` declares (mechanical classes); everything science-adjacent is an owner decision.

**Transition rule:** when the mechanism under study is *unproven* on the target stack (a new connector, a new engine version, a first-of-kind feature), chop first — discovery is cheap and fast outside any window, and the failure surface (e.g. engine-arg validation walls) is only visible at boot. Once the mechanism demonstrably works, **the working state is the input to a paved freeze**: re-freeze around the chop lane's output and measure. Paved never starts a question whose mechanism it cannot even boot; chop never claims a number.

The in-run *repair lane* (bounded repairs of the frozen implementation) is a third, orthogonal concept: it is a sub-path *inside* paved runs, named after what it repairs, and must not be confused with the execution lanes above.

## Where the snapshots live

| Snapshot | Report |
|----------|--------|
| LMCache 0.5.0 RAM tier on the dual-3090 27B (hard negative: HMA) | [2026-09-15](../reports/2026-09-15-lmcache-ram-tier-vllm-dual3090.md) |
| gpt-oss-20b on single 3060 | [2026-02-03](../reports/2026-02-03-gpt-oss-20b.md) |
| Nemotron profile (fixed 5-task set) | [2026-02-12 ABC](../reports/2026-02-12-nemotron-abc-executive-summary.md) |
| ik_llama.cpp vs llama.cpp | [2026-02-12](../reports/2026-02-12-ik-llama-cpp-vs-main-preliminary.md) |
| BeeLlama DFlash (Qwen3.6-27B) | [2026-06-19 cutover](../reports/2026-06-19-beellama-dflash-cutover.md) |
| Qwen3.6-35B-A3B dual 3060 (full config matrix, ~45 runs) | [2026-08-27](../reports/2026-08-27-qwen3.6-35b-a3b-dual-3060-optimization.md) |
| llama.cpp `-ub` tuning (single 3060, MoE+MTP) | [2026-08-28](../reports/2026-08-28-llama-cpp-ubatch-moe-single-gpu.md) |
| 35B on one 12 GB 3060 (residency proof) + 27B on the 3060 pair (ctx/concurrency/wall power) | [2026-08-30](../reports/2026-08-30-dual-3060-35b-squeeze-27b-node.md) |
