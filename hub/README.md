# LLM Hub — inference fleet monitoring & control

A single-file, stdlib-only Python service for monitoring and controlling a
mixed llama.cpp / vLLM inference fleet. It provides a web UI, a JSON API for
agents, and a Prometheus-compatible `/metrics` endpoint.

## Architecture

```text
              browser / agents
                    |
                    v
  +--------------------------------+
  |             LLM Hub            |   web UI + JSON API + /metrics
  +------+----------+----------+---+
         |          |          |
         v          v          v
   llama.cpp      vLLM     gpu-sidecars
   router(s)      server   (nvidia-smi -> JSON, one per GPU host)

   inference clients talk directly to the llama.cpp / vLLM servers —
   the hub is not in the request path
```

The hub is outside the inference request path. Clients talk directly to the
inference servers; if the hub goes down, inference continues and only
monitoring and control are unavailable. Model load/unload commands are
proxied through the hub on demand — the same native router API a client
could call directly.

![LLM Hub showing two inference nodes: per-GPU utilization/VRAM/temperature/power rows, model load state, and live generation and prompt-processing throughput.](screenshots/llm-hub-overview-crop.png)

## Quick start

```sh
mkdir -p hubrun && cd hubrun
cp ../config.example.json config.json && $EDITOR config.json   # your servers + port
head -c 32 /dev/urandom | od -An -tx1 | tr -d " \n" > token && chmod 600 token
python3 ../llm-hub.py
# or with the env overrides:  LLM_HUB_CONFIG=… LLM_HUB_TOKEN=… LLM_HUB_UI=… LLM_HUB_STATE=…
```

Then open `http://localhost:8443/` and paste the token into the unlock form.
For GPU telemetry, run `gpu-sidecar.py` on each GPU host first.
For the systemd layout, see [Deploy](#deploy).

## What it shows

Per server, on a 2 s tick — **one poll thread per server, in parallel**
(the tick period is the slowest live server, never the fleet sum: the
sequential design stretched to ~29 s once three machines were dead, each
costing full fetch timeouts per tick, and that gap killed the vLLM 1-min
pp window, which self-clears after 15 s; offline servers are probed at
most once every 15 s on their own clock, in parallel with the live ones):

- **llama.cpp routers**: generation throughput (t/s) and
  prompt-processing throughput (pp/s), speculative-decoding (MTP), and — on strata cards — a live **ctx** cell (deepest prompt in flight or among the last few completed requests, from the engine's JSON dashboard; the llama-side counterpart of the kv cell)
  acceptance, prompt-cache hit rate (5-min window), in-flight and deferred
  requests, busy decode slots, and model load state.
- **vLLM**: generation throughput, the **kv** pool-occupancy cell (any occupancy; tokens + pool + peaks on hover) and **real** prompt-processing throughput
  (prefix-cache hits excluded), rolling p50/p95/p99 percentiles for TTFT,
  **per-request** TPOT, token-weighted ITL, E2E and queue time, per-request
  prefill/decode phase stats (avg times + real prefill/decode speeds over
  the window), queue and KV-cache state, prefix-cache hit rate, preemptions,
  engine state, and finish reasons.
- **GPU telemetry**: per-card utilization, VRAM, temperature, and power,
  from the per-host sidecar.

Model rows are collapsible: the collapsed row carries a compact grid of the
key rates and load signals (t/s, pp/s, ttft, tpot, req, kv, cache — each with
its own label) plus a warning-chip line for the things that need attention
(length-limited responses, preemptions, deferred requests, stalled counters);
expanding shows the full diagnostics block. Node state is
summarized as `offline`, `idle`, `active`, `busy`, or `degraded`; detailed
diagnostics remain collapsed until needed.

### The picker card (2026-11-20, v2: active-only + panel)

The card's default view shows the **active profile in full** (description,
rates, sparkline, diagnostics, load/unload) and nothing else — a card with
nothing loaded shows its whole roster instead, because an idle card has no
active profile to hide it for. The **"switch model"** button in the card head
opens the **panel**: every model loadable on the card, one compact *picker*
line each (quant · ctx · last measured facts · tested-matrix relation to the
active profile), full row on click. Selection is gated by the tested matrix
(the llm-hub skill's doctrine, `references/pretest-protocol.md`):
`coexists (measured)` rows are loadable alongside the active one, `exclusive`
rows replace it (with the measured reason), and `untested` rows are
disabled with an explicit "untested — not selectable" state — never a
silent absence. A server-level `capacity` config block (measured VRAM
totals per model plus the measured pool) renders the **measured-load bar**
above the roster (green/orange/red; loaded models without a measured total
mark the bar *partial* rather than guessing); cards without measured totals
hide the bar. Two per-model hint fields feed the picker: `identity`,
`quant`, `measured` (UI-facing facts; the prose `desc` remains the
agent-facing string on `GET /api/models` and the fallback for unmigrated
rows) and `matrix` (row-id → tested relation to that row).

A switch in flight (a mux-owned profile change: the upstream reports its
`status` as `switching`, surfaced verbatim as `status_raw` on every model
row) renders as a live progress line — the mux's phase and elapsed seconds
(`stopping … 42 s` → `loading … 96 s`; a mux that reports a `switch`
object in its `/v1/models` document supplies the phase, otherwise the UI
counts elapsed time from first observation) with the button disabled;
the 202-ack + state-polling contract is unchanged. One UI subtlety worth
knowing: the grid skips re-rendering while the cursor sits on it (a hover
protection), and the panel state is not part of the render's structural
signature — toggling the panel therefore forces the next render explicitly,
or the click would appear dead until the mouse moved off the card.

The 30-minute sparkline has three independently scaled lanes — tok/s, pp/s,
gpu % (each lane labels its own 0–max scale). The pp lane shows the
**phase-clock prefill speed** on both engine families: llama.cpp as a
continuous child-clock rate while prefills run; vLLM as the last *completed*
prefill's speed held for 2 min (its computed-token counter is flat during a
chunked prefill, so there is no honest in-flight rate — the live-prefill
timer cell covers that interval). Lane and row cell therefore show the same
number. (An earlier revision fed the vLLM lane from a 1-min work-rate
window; a 9 s prefill at 700 t/s diluted to ~100/s over 60 s, which read
"off" against the 700 in the cell — the owner's catch.) TTFT p95 is kept in
the ring data and the hover tooltip (vLLM) rather than a lane: it is a
5-min-window percentile sampled every 2 s, so it is step-flat on a 30-min
axis and reads better as an on-demand exact value.

### State derivation

States are derived per model (node state is the worst across its models):

- `offline` — no successful answer for ~30 s (time-based, so it is
  independent of the tick period); model rows show last-known state
  flagged `stale`. Offline servers sink to the bottom of the board
  (online-first stable sort in `/api/servers`; config order inside each
  group), so a dead machine can't push the live ones off-screen.
- `idle` — not loaded, stale, or no activity (the common state).
- `active` — requests in flight or recent generation.
- `busy` — requests waiting, deferred requests, or KV cache ≥ 75 %
  (≥ 90 % shows a pressure chip — pressure alone is not impairment).
- `degraded` — a *consequence*, not a level: a preemption in the window
  (the scheduler evicted a request), a stalled engine (GPU busy but
  counters frozen), a failed `/metrics` parse on a loaded model, or a
  queue building against KV ≥ 90 %.

Deliberately **not** health signals: responses that hit their max-tokens
limit (an application outcome — shown as a neutral chip, never a state
change) and KV occupancy by itself (a 94 %-full pool on one legitimate
long context, with no queue and no preemptions, is `busy`, not
`degraded`). The 2026-09-30 semantics fix removed the old
`kv ≥ 90 % → degraded` and `any length-limited response → degraded`
rules, which turned normal long-context and capped responses into
red cards.

### Metric semantics

- **Throughput rates** (generation and prompt-processing) come from counter
  deltas. On llama.cpp both rates are measured against the child process's
  own clocks (`Δtokens_predicted / Δtokens_predicted_seconds` for
  generation, `Δprompt_tokens / Δprompt_seconds` for prefill), so they are
  physically bounded and immune to poll-gap artifacts — a big prefill that
  lands inside one poll interval divides by its real processing time, not
  by the poll gap. `prompt_tokens_total` EXCLUDES cached tokens on every
  source the hub trusts (the engine's own metrics; mux-synthesized bodies
  are held to the same contract), so prompt-cache hits cannot inflate pp/s;
  the cached share is tracked separately (`prompt_tokens_cached_total`,
  feeding the 5-min cache-hit gauge). vLLM counters are process-lifetime
  cumulative **and advance in lumps** (one jump per finished prefill —
  probed on the 0.28.0 dual-3090 build: flat through a 28 s chunked
  prefill, then the full count at first token), so the hub no longer
  derives a short wall-clock rate from them (see the vLLM `pp/s` bullet).
- Rates decay to "no data" 30 s after the counter **last moved** — idle is
  shown as no value, not as a stale number. This applies to the llama.cpp
  rates and the vLLM generation rate. (The vLLM 1-min work-rate gauge has
  no decay: its window is the semantics.)
- A counter **decrease** (child restart / model reload) re-baselines
  instead of producing a spike.
- **vLLM percentiles** are interpolated from the engine's native histogram
  buckets over a rolling window (default 300 s) — bucket deltas, not
  process-lifetime cumulative values. Resolution is bounded by the engine's
  bucket edges. llama.cpp has no equivalent latency histograms; that is a
  vLLM-only capability.
- **`tpot` (vLLM) is the per-request metric** `request_time_per_output_token_seconds`
  (decode time ÷ tokens-1, the canonical SLO number). It is a *per-request*
  average and **grows with batch size** — under a big decode batch it can
  legitimately exceed the aggregate t/s divided by the batch. The
  token-weighted inter-token histogram is available as `itl` (and in the
  diagnostics table) when you want the per-token view. Both come from the
  engine; the hub does not estimate them.
- **vLLM `pp/s` is prefill *execution speed*, not arrival rate.** The
  headline figure is `prefill_speed` =
  `Δ(request_prefill_kv_computed_tokens) / Δ(request_prefill_time_seconds)`
  over the completed requests in the trailing 5-min window: the engine's
  own per-request phase clocks, cached/transferred prompt tokens excluded,
  independent of the arrival pattern — the number that is comparable to a
  controlled prefill benchmark (and, being an aggregate ratio over
  completed requests, it may sit below the wall-clock rate of a single
  request when the window mixes requests of different sizes). It carries a
  sample count and an *age* tag once the window's last prefill *measurement*
  is more than a minute old (the phase histograms are sampled at request
  completion, not at TTFT — probe 2026-09-30), so a stale figure never
  masquerades as current.
  The old version of this cell divided a 2 s delta of the computed-prompt
  counter by the 2 s poll gap; with lump arrivals that read a 28 s / 33K
  prefill as ~5,000 t/s — a measurement artifact, not a speed (the same
  bug class the llama.cpp branch fixed against its own child clock in
  2026-09-19). No short wall-rate of that counter is computed anymore.
- **vLLM prompt *work*** (the operational split, in diagnostics as
  `prompt work [5m]`): `prompt_tokens_total` counts each request's *full*
  prompt length — prefix-cache hits included — so on a cache-hot fleet it
  differs from actual GPU work by an order of magnitude (observed: 1.18M
  requested vs 16.7K computed, 98.6 % cache-served). The hub keeps the
  four prompt-source quantities separate: total requested, computed
  (`prompt_tokens_by_source{source="local_compute"}`, falling back to
  `prefix_cache_queries − prefix_cache_hits`), local cache-served, and
  external KV transfer (`external_kv_transfer` — LMCache/disaggregated
  serving; zero on the current build, modelled for when it isn't). Only
  *computed* may feed a rate.
- **vLLM spec decoding (MTP).** The engine's official counters
  (`spec_decode_num_{drafts,draft_tokens,accepted_tokens}_total`, plus
  per-draft-position) are reduced over the window — **ratios of window
  deltas, not lifetime ratios**: acceptance = accepted/draft tokens, mean
  acceptance length = `1 + accepted/drafts` (the `+1` is the bonus token
  vLLM documents), and per-draft-position acceptance. The card's
  `mtp [5m]` row answers "is k=N still worth it" — a position accepting
  near 0 % pays verification cost for nothing. Prometheus:
  `hub_model_spec_acceptance`, `hub_model_spec_accept_length`.
- **Request shape.** `request_prompt_tokens` / `request_generation_tokens`
  (the engine's per-request histograms) give the window's mean input and
  output length of completed requests — the context that makes the
  latency numbers interpretable (a TTFT p95 jump means different things at
  4K vs 45K average input). Card: `req shape [5m]`; Prometheus:
  `hub_model_prompt_tokens_mean`, `hub_model_generation_tokens_mean`.
- **Engine-restart re-baselining (full).** A decrease of the computed
  counter with the *same* model ID means the vLLM process restarted: every
  engine-derived rolling state (5-min window, 1-min ring, live-prefill
  detection, phase age) is a different counter world then and is cleared
  and re-baselined on the restart sample — exactly as on a mux engine
  switch. Refusing the single negative delta alone is not enough (the
  pre-restart phase sums would otherwise sit as window baselines for
  minutes).
- **Prometheus metadata.** The `/metrics` exposition declares `# HELP` / `# TYPE`
  for every series it can emit (static header); the counter-ness of
  `hub_model_prompt_tokens_computed_total` is part of the contract, not an
  accident of the `_total` suffix.
- **`hub_model_prompt_tokens_computed_total`** (Prometheus) is that
  computed counter, re-baselined to a monotonic series (an engine restart
  or mux engine switch is a counter *reset* in the Prometheus sense);
  consumers pick their own window:
  `rate(hub_model_prompt_tokens_computed_total[1m])`. The hub also exports
  a 1-minute average as
  `hub_model_prompt_compute_throughput_tokens_per_second` — work per
  wall-clock second, a load figure, **not** a speed; the 1-min window
  exists precisely because the counter's arrivals are lumps.
- **Live in-flight prefill.** While a request is in the prefill phase
  (requests running but neither the generation counter nor the TTFT
  histogram advanced on the last poll) the card shows an honest timer,
  `prefill Ns…`, plus the live kv/req cells. No rate is shown for it: this
  vLLM build exposes no token counter during a chunked prefill (probed
  2026-09-30), so any in-flight number would be invented. Under concurrent
  load the detector may be masked by other requests' decode; that is
  accepted over a false number.
- **Per-request phase stats** (`prefill` / `decode` / `pfkv` histograms,
  sampled when a request *finishes*) feed two window aggregates:
  `prefill_speed` (the headline, above) and `decode_speed` = generated
  tokens ÷ decode seconds. These are the honest per-phase speeds for the
  window, independent of the request-arrival pattern. Note the per-request
  histograms only move when requests *complete* — a long in-flight request
  contributes its phase stats late (and its prefill time includes
  queue-to-first-token as the engine measures it).
- **KV usage** (`kv`) is the engine's block-pool gauge: blocks in use
  *including those held by the prefix cache*, divided by the pool. The pool
  is sized for several concurrent max-context requests, so low percent
  values are normal for one conversation — it is a headroom gauge, not a
  "is it busy" gauge.
- **Cache hit rate** is the token-weighted prefix-cache hit rate over the
  window (hits ÷ queries), not a per-request count.
- Unknown values are `null` in the API and **omitted** in `/metrics` (not
  `NaN`, which would poison PromQL aggregates; not `0`, which must mean
  "measured, zero").

## API

| Endpoint | Auth | Purpose |
|----------|------|---------|
| `GET /api/servers` | token/cookie | full fleet JSON (UI + agents) |
| `GET /api/models` | token/cookie | flat model list with server attribution (agents) |
| `GET /api/vision/route` | token/cookie | advisor: best vision endpoint for an upcoming multimodal request (read-only) |
| `GET /api/ctx/<server>` | token/cookie | context & cache telemetry for a server's engine (read-only; every reading carries an authoritative / stale / unavailable `data_quality` class) |
| `POST /api/ctx/<server>` | token/cookie | `{op: register|delete, logical_id, …}` — session registry for the context cache (audited) |
| `GET /api/gpuown/<server>` | token/cookie | GPU-ownership monitor for a box (read-only; verdict consistent / mismatch / clean / unknown) |
| `GET /api/ctx-view` | public | read-only context / shared-KV-pool view (see below): per-server logical pool demand against configured capacity (a reservation that can exceed the pool under prefix CoW; physical occupancy is reported as unavailable), the per-slot held, the preset roster and the data-quality class. Served without a token (like `/metrics`); the per-session mapping stays on `GET /api/ctx/<server>` (token) |
| `POST /api/models/load` | token/cookie | `{server, model}` → fires upstream `POST /models/load`; waits 2 s for a verdict (reports the 200/4xx as-is) and otherwise answers 202 `accepted` — the action runs upstream, state polling is authoritative |
| `POST /api/models/unload` | token/cookie | same, unload |
| `POST /auth` | Bearer master token | exchange token for 7-day session cookie |
| `GET /auth` | token/cookie | convenience: is my session valid? |
| `GET /metrics` | public | Prometheus exposition format (topology-level data) |
| `GET /health` | public | liveness + poller freshness |

The JSON API is the agent interface: one call returns every server, its
models, GPU state and the rolling metrics, so an orchestrating agent can
decide "which node is free for a 100K-context job" without scraping each
backend. Example:

```console
$ curl -H "Authorization: Bearer $TOKEN" http://hub:8443/api/models
{
  "ts": 1788710630.6,
  "models": [
    {"id": "some-35b.gguf", "loaded": false, "tgen": null, "tpp": null,
     "spec_accept": null, "ctx": 262144, "stale": false, "cache_hit": null,
     "n_proc": null, "n_deferred": null, "busy_slots": null,
     "server": "router-a", "server_online": true},
    {"id": "some-27b", "loaded": true, "tgen": 29.7, "tpp": 102.4,
     "spec_accept": 0.57, "ctx": 102400, "stale": false,
     "n_proc": 1, "n_deferred": 0, "busy_slots": 1,
     "server": "router-a", "server_online": true}
  ]
}
```

(Fields trimmed for readability; vLLM entries additionally carry
`latency`, `finish`, `kv_used`, `preempt_*`, `sleep`.)

### Vision advisor (`GET /api/vision/route`)

A **read-only advisor** for consumers about to send an OpenAI-compatible
multimodal (image) request: it answers from the hub's asynchronously polled
state (typical response well under a second) which node to send it to, and
**nothing more** — it never loads/unloads models, never proxies the request,
and never sees the image or prompt payload. The consumer sends the request
directly to `choice.url` (e.g. `POST {url}/v1/chat/completions`) and keeps a
static emergency fallback of its own for when the hub is unreachable.

The motivation is the failure mode of a static primary/fallback pair on a
`--models-max 1` router: the preferred model can be evicted, and the fallback
on the same node can be pinned by a single long-context request — so "the
configured vision node" can be unavailable for days while every probe still
times out. The design report with the measurements, the two-class capacity
model and the rejected alternatives: [reports/2026-09-07-llm-hub-adaptive-vision-routing.md](../reports/2026-09-07-llm-hub-adaptive-vision-routing.md).

Query parameters (all optional): `images`, `max_width`, `max_height` — accepted
in the contract; Phase 1 scoring is request-shape-independent.

```console
$ curl -H "Authorization: Bearer $TOKEN" "http://hub:8443/api/vision/route?images=1"
{
  "ok": true,
  "policy_version": 1,
  "choice": {
    "server": "router-a", "model": "some-35b.gguf", "url": "http://<gpu-server>:8081",
    "api": "openai-chat", "kind": "llama.cpp", "capacity": "immediate",
    "score": 0.9, "state_age_ms": 2100
  },
  "reason": "lowest configured vision tier among eligible candidates; execution capacity free",
  "reason_codes": ["loaded", "image_capable", "immediate_capacity", "preferred_tier"],
  "alternates": [
    {"server": "router-b", "model": "some-35b", "url": "http://<gpu-server-2>:8080",
     "api": "openai-chat", "kind": "llama.cpp", "capacity": "queued", "score": 0.8,
     "state_age_ms": 2100}
  ],
  "rejected": [
    {"name": "router-a/some-27b", "code": "not_loaded",
     "detail": "model not currently resident in the backend"}
  ]
}
```

Semantics:

- **Hard filters first** (in order): server online → state fresh (not older
  than `vision.stale_after_s`) → model loaded → image-capable → not disabled
  in the policy. Each rejection is reported with its code in `rejected`.
- **Two capacity classes**: any **IMMEDIATE** candidate (a request would not
  join a queue) outranks any **QUEUED** one (all slots busy / requests
  deferred). This ordering exists because a queued single-slot model is the
  outage mode, not a slow-but-working one.
- **Within a class**: configured tier (lower = preferred; encode measured
  vision speed, not host identity), then GPU contention, then in-flight load.
- **Honest degradation**: if only queued candidates exist, the best one is
  returned with `reason_codes: [..., "queued", "only_queued_available"]` so
  the consumer can warn the user about expected wait; if none exist, `ok:
  false` with the reject codes. `state_age_ms` tells the consumer how fresh
  the decision is.
- **Vision capability** comes from the backend's `/v1/models`
  `architecture.input_modalities` (llama.cpp). Absent metadata: a llama.cpp
  model is treated as capable (older builds under-reported — see
  [the 27B card](../models/legacy/qwen3.8-27b-uncensored-dual3060.md)), while a vLLM
  model is treated as *not* capable (its `/v1/models` exposes no modalities
  at all) until opted in via `vision: {"image_capable": true}`. A per-model
  `vision: {"image_capable": false}` excludes a model that reports image
  input, and `vision: {"enabled": false}` removes it from routing entirely.
- **Security note**: the endpoint is token-protected (like the other control
  plane), returns only server names, model ids, URLs and metrics — never
  request payloads — and the hub stays outside the inference data path, so a
  hub outage degrades routing to the consumer's static fallback instead of
  breaking inference.

Exposed to Prometheus as `hub_vision_route_available`,
`hub_vision_candidate_eligible`, `hub_vision_candidate_reject_code`,
`hub_vision_candidate_selected`, `hub_vision_choice_score`,
`hub_vision_state_age_seconds` and `hub_vision_routes_total` (the last
incremented per advisor call, per chosen endpoint).

### Residency authority for auxiliary consumers (2026-12-18, proposed)

An operational incident showed that the advisor path is safe but the
consumer-side **static emergency fallback** is not: on a `--models-max 1`
router, a fallback request naming a non-resident (even vision-capable) model
is a destructive load command, and it evicted the model a 110K-token agent
session was using. The proposed hardening: auxiliary consumers (vision
description, embeddings, summarization) get a **server-enforced resident-only
admission contract at the mux** (admit if resident, structured rejection
otherwise, never implicitly load, reservation held for the request's
lifetime), a three-state capability model (supported / unsupported / unknown,
only supported eligible), and scoped credentials separate from the
administrative token. Ordinary agent sessions keep their existing switching
policy. Full design, incident analysis and acceptance criteria:
[design/auxiliary-inference-residency.md](design/auxiliary-inference-residency.md).
Status: **proposed**; the only deployed change so far is a retargeted consumer
fallback (a config mitigation, not enforcement).

### Context & cache telemetry (`/api/ctx`) and GPU ownership (`/api/gpuown`) — 2026-12-19 restoration

Two read-only telemetry modules, both opt-in per server, both restored into
the hub source on 2026-12-19 (they previously lived as post-deploy patches on
the deployment box and were silently lost by the next clean deploy; the
`/health` module map below is the mechanical guard against that recurring).

**Context & cache telemetry** (`ctx_telemetry` in config, `hub/ctx.py`) makes
the *logical* state of a Strata engine's shared-KV pool visible: per-slot
held tokens (reservations), running / queued / waiting, the parked
conversation-cache (slots, bytes), and phase-aware stall detection (a wedge
is a first-class measured state, with the 2026-11-17 8-hour wedged-prefill
incident as the design driver). Two source modes: `mux-json` (default) rides
on the hub's existing `/metrics` poll of the mux — zero additional network
access; `direct` polls the engine's native endpoints (kept for engines the
hub does not front with a dashboard).

The module enforces two honesty rules: **reservations are not occupancy**
(prefix copy-on-write lets the sum of per-slot held tokens exceed the
physical pool, so held tokens are reported under that name and no physical
KV-utilization ratio is derived from them — vLLM's real pool occupancy stays
the hub's own `hub_model_kv_*` series), and **missing data is never
substituted with zero** (a stale reading keeps its last value with an age and
is *suppressed* as a gauge while stale, exactly like the hub's GPU series).
Every reading is classed authoritative / stale / unavailable and those
classes are exposed both in the API `data_quality` block and in the
`hub_ctx_source_ok` / `hub_ctx_source_age_s` gauges.

The `GET /api/ctx/<server>` response shape is backward-compatible with the
pre-11-17 consumers: `data_quality.slots.class == "authoritative"` with a
non-empty `slots` list is the contract a campaign gate script keys on.

**GPU ownership monitor** (`gpu_ownership` in config, `hub/gpuown.py`) answers
one question per box, on a 60 s bounded-ssh clock: *who is resident on the
GPUs, and is it what we expect?* Expected means the configured production
unit's processes (matched by **cgroup membership**, not just the MainPID —
a serving engine's GPU worker is usually a child of the unit's main
process) or an explicitly armed campaign window (a marker file). Verdicts:
`consistent`, `mismatch` (an unexpected process holds VRAM, or the production
unit is active with no GPU process — a first-class alert appended to the
event stream with PID, cgroup, start time, VRAM and the mux's loaded models),
`clean`, and `unknown` (source silent — the last good state is kept and the
staleness is exposed, never reported as a fresh clean). Per the owner decision
that follows the 2026-11-18 incident (an on-demand worker held a box's GPUs
for ~9 hours, invisible to the hub, inside a 13-hour outage), the module is
**detect / alert / record only**: it never kills, restarts or otherwise
touches inference.

Both modules are built in `load_config()` only for servers that opt in, are
fed by the existing per-server poll thread, and are failure-contained: a
module bug degrades to a Prometheus comment line and a `/health` `ok: 0`, it
cannot take the fleet poller or `/metrics` down.

**The `/health` module map** (the anti-silent-loss gate). `GET /health`
now carries a `modules` object: `ctx` and `gpuown`, each mapping server name
to `{ok, …}`. The deploy pipeline asserts that every server that *declares*
`ctx_telemetry` / `gpu_ownership` in config appears in that map with `ok: 1`
within the module's own freshness window after a restart. A hub update that
drops a module's construction therefore fails the deploy gate instead of
disappearing quietly.

Prometheus: `hub_ctx_source_ok`, `hub_ctx_source_age_s`, `hub_ctx_pool_cells`,
`hub_ctx_slot_held_tokens{slot=}`, `hub_ctx_slot_state{slot=,state=}`,
`hub_ctx_slot_no_progress_s`, `hub_ctx_slot_stall_suspicion`, `hub_ctx_running`,
`hub_ctx_queued`, `hub_ctx_waiting`, `hub_ctx_parked_slots`, `hub_ctx_parked_bytes`,
`hub_ctx_session{session=,residency=}`; and `hub_gpuown_mismatch{name=}`,
`hub_gpuown_staleness_seconds{name=}`, `hub_gpuown_verdict{name=,verdict=}`.

### Context / shared-KV-pool view (`GET /api/ctx-view`) — 2026-12-19 Phase 1

`hub/ctx_view.py` is a pure computation layer over the ctx `api()` output that
answers the questions a person working in a long session asks while the box
shares one KV pool across its slots: how much logical KV is reserved across the
pool, how much each live slot holds, and (with the pure helpers) which
context-window preset fits a conversation.

The four review rules (2026-12-19) are enforced by construction and covered by
`test_ctx_view.py`:

- **logical demand, not physical occupancy.** A slot's *held tokens* is a
  **logical reservation**: under prefix copy-on-write several slots share the
  same physical pages, so the sum over slots can **exceed** the physical pool
  (measured: 680,000 held in a 524,288-cell pool). The view reports that sum as
  a *logical demand* and, against the configured capacity, a *logical demand
  ratio* that may go above 100%. **Physical occupancy is not available** from
  this engine (it does not report how many pool cells are in use), so it is
  reported as `null` — never a derived percentage. No ctx series carries the
  word "utilization" (guarded in `test_module_restore.py`).
- **configured vs measured.** The pool capacity (`pool_cells`) is *configured*
  (the engine does not report it); the held totals are engine-*measured*.
  The two are never blended into an unlabelled figure.
- **stale / missing is never faked.** A stale source keeps the last good reading
  (flagged `stale`, never reset to zero) but yields no preset recommendation; a
  live slot with no held reading marks the aggregate *incomplete* and withholds
  the ratio rather than zero-padding; gone slots are excluded from every total.
- **slot reuse is never misattributed.** A session's *last-used* slot may have
  been released to another conversation; it is then reported *unattributed*,
  and the backend-held figure is labelled **supplementary** — the authoritative
  min-safe preset is computed client-side by the client from its own session
  accounting (Phase 2), using the pure `classify_preset` / `min_safe_preset`
  helpers.

**Scope of the public endpoint.** Like `/metrics`, `GET /api/ctx-view` is served
without the token, and the hub is internet-facing (via the proxy), so it
exposes only the **pool aggregate and the per-slot held** (a slot is just
`0..N`, no identity) plus the data-quality class and the preset roster. The
per-session mapping — even as a non-reversible short id plus a user-chosen
label — is **not** in this response: it lives on `GET /api/ctx/<server>`
(token/cookie-protected, which returns the full ctx `api()` unchanged, so the
campaign gate keeps reading `data_quality.slots.class` + `slots`). A thin
renderer lives at `GET /ui/ctx-view.html`.

Config (per `ctx_telemetry`): `ctx_presets` (list of window sizes in tokens;
default the 64K..384K roster) and `reserve_tokens` (default 16384, pi's
compaction `reserveTokens`).

Prometheus additions: `hub_ctx_pool_held_tokens{server}` (the logical demand —
sum of per-slot held across live slots, may exceed the pool) and
`hub_ctx_pool_logical_demand_pct{server}` (demand / configured capacity, in
percent, may exceed 100; emitted only while fresh and every live slot complete).
The `hub_ctx_session` label is a non-reversible short id (never the raw
logical_id / fingerprint), and direct-mode snapshot file names (which encode a
session id) are never exported — only an opaque total + count. Every `hub_ctx_*`
series carries its own `# HELP` / `# TYPE` in the block.

### Auth model

- **Agents/CLI**: master Bearer token (one file, `chmod 600`).
- **Browser**: exchanges the master token once via `POST /auth` for an
  HMAC-signed `HttpOnly` session cookie (7 days). The UI shell is
  public; data requires auth. The page itself never contains the token.
- **Missing token fails boot.** The token file is required unless
  `LLM_HUB_ALLOW_NO_AUTH=1` is set — an unauthenticated hub is a deliberate
  dev choice, not an accident, and warns loudly on startup. `/metrics` and
  `/health` stay public either way (see below).

## Security

- **Treat the hub token as an administrative credential.** Authenticated
  callers can trigger model load/unload on configured nodes (proxied to the
  router's native API and appended to `audit.log`). Run the hub on a
  trusted network or behind your existing access-control layer; it is not
  designed for direct Internet exposure.
- The session cookie is HMAC-signed with the master token: anyone who
  obtains the token file can mint valid cookies. Rotate by replacing the
  token file and restarting. The cookie is `HttpOnly; SameSite=Lax`; set
  `LLM_HUB_COOKIE_SECURE=1` when the hub sits behind an HTTPS reverse proxy
  (off by default so plain-HTTP local testing works).
- No separate CSRF token is used. The browser session cookie is
  `SameSite=Lax`, which prevents it from being sent with ordinary cross-site
  POST requests. The hub is still intended for trusted-network deployment
  rather than direct Internet exposure.
- `/metrics` and `/health` are public by design — topology-level data
  (names, rates, GPU counters), no prompts or payloads. If that's too much
  for your network, put the hub behind an auth proxy.

## Config

`/etc/llm-hub/config.json` (see `config.example.json`):

```json
{
  "port": 8443,
  "servers": [
    {"name": "…", "kind": "llama-router", "url": "http://host:8081",
     "sidecar": "http://host:9421", "description": "…"},
    {"name": "…", "kind": "vllm", "url": "http://host:8080",
     "sidecar": "http://host:9421", "description": "…"},
    {"name": "…", "kind": "vllm-mux", "url": "http://host:8080",
     "sidecar": "http://host:9421", "description": "…",
     "models": {"model-a": {"ctx": 262144, "desc": "…"},
               "model-b": {"ctx": 150000, "desc": "…"}}},
    {"name": "…", "kind": "gpu-only", "sidecar": "http://host:9421",
     "description": "GPU telemetry only"}
  ]
}
```

`kind` is `"llama-router"` (a llama.cpp server exposing the OpenAI-style
`/v1/models` catalog + per-model `/metrics?model=`), `"vllm"`, `"vllm-mux"`,
or `"gpu-only"` (no inference API; online state comes from the sidecar).
`vllm-mux` is a mux front (e.g. vllm-mux) in front of several vLLM engines
that cannot be resident together: the hub reads the mux's synthesized
`/v1/models` for the per-model **loaded/idle** state and one-click
**load/unload** (the mux 202-acks the switch and runs it in the background,
the state poller shows the result), and attributes the mux's `/metrics`
forward — the active engine's native vLLM counters — to the loaded model.
`sidecar` is the per-host `gpu-sidecar` URL (default assumption: same host
as the server). A `gpu_sidecars` list of `{server, url}` entries may also be
used; it overrides the per-server keys.

Validation at boot (all errors listed, exit 1): every entry needs a
unique `name` (names are API selectors and metric labels), `kind` must be
one of the values above, non-gpu-only entries need a `url`, and
each `gpu_sidecars` entry needs a `url` and a `server` that exists in
`servers`.

Per-model hints are supported via a `models` object on a server entry:

```json
{"name": "…", "kind": "llama-router", "url": "…",
 "models": {"some-model": {"ctx": 262144, "desc": "notes"}}}
```

`ctx` is otherwise taken from the router's `--ctx-size` launch args when
available. The same object accepts the **picker-card** fields (optional; see
"the picker card" above): `identity` (the model name/size line), `quant`,
`measured` (a short string of last-measured facts) and `matrix`
(`{"<row-id>": "<tested relation to that row>"}`). Servers may carry a
`site` string (API-facing; the UI never renders it — see the picker-card
note) and a `capacity` block for the measured-load bar:
`{"total_mib": <measured pool>, "measured_mib": {"<row-id>": <measured VRAM
total>}, "note": "..."}` — present only where the pre-test windows measured
the totals; the bar is hidden on servers without one, never estimated.
Model rows additionally expose `status_raw` in the API: the upstream
`status.value` verbatim (`loaded`, `unloaded`, `idle`, or a mux's
`switching`), and `/api/servers` carries the mux's optional in-flight
`switch` object (`from` / `to` / `phase` / `t0`) while a profile switch runs.


### Environment overrides (testing)

| Var | Default |
|-----|---------|
| `LLM_HUB_CONFIG` | `/etc/llm-hub/config.json` |
| `LLM_HUB_TOKEN` | `/etc/llm-hub/token` |
| `LLM_HUB_STATE` | `/var/lib/llm-hub` |
| `LLM_HUB_UI` | `/opt/llm-hub/ui` |
| `LLM_HUB_LAT_WINDOW` | `300` (percentile window seconds) |
| `LLM_HUB_COOKIE_SECURE` | off (`1`/`true` adds `Secure` to the session cookie) |
| `LLM_HUB_ALLOW_NO_AUTH` | off (`1`/`true` boots without a token file; default fails boot) |

## Deploy

```sh
# hub host
mkdir -p /opt/llm-hub/ui /etc/llm-hub /var/lib/llm-hub
install llm-hub.py /opt/llm-hub/
install ui/index.html /opt/llm-hub/ui/
install config.json /etc/llm-hub/
install -m 600 token /etc/llm-hub/token
systemctl enable --now llm-hub

# each GPU host
install gpu-sidecar.py /opt/llm-hub/
systemctl enable --now gpu-sidecar
```

The hub is unprivileged; put TLS in front (reverse proxy) if you expose it.

### LXC hosts (systemd images)

Debian/Ubuntu LXC images ship rsyslog **in addition to** systemd-journald, and the
`rsyslogd` AppArmor profile predates systemd's socket layout: it permits `/dev/log`
but not `/run/systemd/journal/dev-log` (where `/dev/log` now points). Every journal
message rsyslog forwards is DENIED and lands in the **host's** kernel log as an
AppArmor audit record — a flood of tens/minute that keeps flushing the host's dmesg
ring, masking real events. Stopping rsyslog is not enough: AppArmor profiles are
inherited across fork/exec, so a child (observed: `systemd-journald`) can keep the
`rsyslogd` profile — only a full stop/start clears it.

Run [provision-lxc.sh](provision-lxc.sh) once in each LXC host —
`pct exec <vmid> -- /path/to/provision-lxc.sh` — then stop+start the container.
Journald stays as the single logger (`/dev/log` already points at the journal
socket, so all syslog(3) callers keep working); the script also sets
`Storage=persistent` with a 100 M cap. Verify afterwards: `aa-status` inside the
CT lists no `rsyslogd` profile and the host journal shows no new
`apparmor="DENIED"` records.

## Prometheus export

`/metrics` emits `hub_*` gauges: server online state, per-GPU
utilization/memory/temperature/power, per-model generation throughput
(`hub_model_tokens_per_second` — engine-dependent clock: llama.cpp is
tokens/decode-phase-seconds (a true execution speed), vLLM is
Δtokens/wall-clock (aggregate service throughput; this build has no
decode-phase clock), backend
parser-compat flags (`hub_vllm_metrics_ok`, `hub_llama_metrics_ok`), vLLM
latency percentiles (seconds:
`hub_model_{ttft,tpot,itl,e2e,queue}_{p50,p95,p99}_seconds`,
where `tpot` is the *per-request* metric and `itl` the token-weighted one),
per-request phase aggregates (`hub_model_prefill_{p50,p95}_seconds`,
`hub_model_decode_{p50,p95}_seconds` — quantiles, renamed from the
misleading `*_avg_seconds` in 2026-09-30,
`hub_model_prefill_computed_tokens_window`,
`hub_model_prefill_speed_tokens_per_second`,
`hub_model_decode_speed_tokens_per_second`), request counts, KV usage, cache
hit rates, preemptions, and engine sleep state.

Prompt work is exported as **two different quantities that must not be
conflated** (the 2026-09-30 semantics fix):

- `hub_model_prompt_tokens_computed_total` (vLLM; **counter**, monotonic
  per engine lifetime) — the engine's computed (non-cached) prompt tokens.
  `rate(…[1m])` is the operational work rate.
- `hub_model_prompt_compute_throughput_tokens_per_second` (vLLM; gauge,
  1-min window) — computed work per wall-clock second. A load figure.
- `hub_model_prompt_tokens_per_second` (llama.cpp only; gauge) — the
  child-clock computed-prompt rate. A performance figure (tokens per
  engine-prefill-second).

The old single `hub_model_prompt_tokens_per_second` for both engines is
gone: for vLLM it was a 2 s wall-rate of a lumpy counter (the fake
5–7K t/s), and it papered over the performance-vs-throughput distinction.
`hub_model_prefill_speed_tokens_per_second` remains the vLLM performance
figure and now pairs with `hub_model_prefill_speed_age_seconds` (when the
last completed request contributed a prefill measurement — the histograms
are sampled at request completion, not TTFT) and `hub_model_prefill_in_flight`
(1 = a request is in the prefill phase now; no in-flight rate exists on
this build). The exposition also declares `# HELP`/`# TYPE` for every
series (the counter-ness of the `_total` is part of the contract —
including `hub_model_preemptions_total`, an engine-lifetime counter).

The prompt-work diagnostic also sanity-checks vLLM's accounting invariant
(computed + local-cache + external-KV == requested) and flags drift
instead of displaying an impossible partition; request-shape means divide
by each histogram's own request count (they normally agree; parallel
sampling can diverge).

Unknown values are omitted rather than exported as `NaN` (which would poison
`avg()`/`sum()` in PromQL); a measured zero is exported as `0`.
This is the stable scrape surface for a Grafana stack — a separate concern;
the hub does not require Prometheus.

## State

In-memory: a 30-minute sparkline ring (one tuple per 2 s poll: t, aggregate
tok/s, max GPU %, ttft p95 ms, and the pp lane — llama.cpp child-clock rate
or, for vLLM, the 1-min prompt-compute throughput) and 5-minute rolling
windows per server, plus a periodic `snapshot.json` in the state dir
(restored on boot so the UI isn't blank after a hub restart). No historical
storage — for long-term trends, scrape `/metrics`.

Snapshot shapes change with code versions. `restore()` therefore normalises
restored model dicts (`kind` re-derived from the server's kind, `desc`
re-fetched from the current config hint — desc is config-owned metadata, so
a snapshot must not pin a stale one) rather than trusting the stored shape: a v1-era snapshot that
lacked `kind` on the vLLM entry once made `setdefault` keep the stale
dict forever, which silently sent the Prometheus export down the llama.cpp
branch and hid the whole vLLM series family (`hub_model_kv_*`, preemptions,
request counts) from Prometheus. Never "fix" a snapshot by deleting it —
normalisation on restore is the permanent fix.

A snapshot is a **counter store, not a roster source of truth**: models it
restores that are no longer in the upstream catalog *and* the config hints
are pruned on the first poll after restore (the vllm-mux poller has always
applied this rule; router cards since the 2026-10-09 prune, so an ID folded
away at an identity boundary in front of a card cannot linger as a ghost
idle row). If the ID reappears later, the rate math re-baselines on the
counter decrease.

## Compatibility

Currently tested with:

- llama.cpp server builds tested in September 2026 (per-model
  `/metrics?model=`, OpenAI-style `/v1/models` catalog)
- vLLM 0.27.x
- NVIDIA GPUs via `nvidia-smi` (any architecture; older "Pascal"-era
  cards that report power as `[N/A]` are tolerated)

Metric names do change upstream, so newer backend versions may require
parser updates. The `*_metrics_ok` gauges exist exactly for that: they are
`1` when the backend is reachable **and** the core counters the hub's rate
math depends on were found, `0` when the backend answered but the parser
reads nothing (a counter-name mismatch), and omitted for unloaded models
(the backend endpoint simply wasn't queried):

- `hub_vllm_metrics_ok` — `generation_tokens_total` present
- `hub_llama_metrics_ok` — `tokens_predicted_total` and
  `prompt_tokens_total` present

An idle backend still reads `1`; a measured zero is a `0` on the
throughput gauges, never on these.

## Known limitations

- **History is in-memory and short-lived**: 30-min sparklines and 5-min
  rolling windows; a hub restart loses history except the last snapshot.
  No long-term storage — scrape `/metrics` for trends.
- **No alerting** — state is shown, not notified.
- vLLM latency percentiles need at least one observation inside the rolling
  window; with no recent requests they show `—` (no stale values).
- vLLM is treated as one logical model per server; multi-model vLLM
  deployments are not distinguished.
- llama.cpp has no latency histograms, so TTFT/TPOT percentiles are a
  vLLM-only feature.
- The UI is a single page with a full 2 s refresh — built for a few dozen
  nodes, not hundreds.
- Polling is a single shared loop: a stalled backend (4 s fetch timeout)
  delays the other servers by up to one fetch per configured model per
  cycle.
- No TLS of its own; `/metrics` and `/health` are unauthenticated
  (topology-level data only).
- It is a monitoring/control layer for your own fleet, not a
  Prometheus/Grafana replacement.

## Screenshots

![LLM Hub fleet overview: one card per server with GPU utilization, model state, throughput, and 30-minute activity sparklines.](screenshots/llm-hub-fleet.png)

<details>
<summary>Diagnostics view (expanded model row)</summary>

![Expanded vLLM diagnostics: latency percentiles (TTFT/TPOT/E2E/queue, p50/p95/p99), finish reasons, preemptions, and cache hit rate.](screenshots/llm-hub-diagnostics.png)

</details>

<details>
<summary>Mobile layout</summary>

![LLM Hub on a narrow mobile viewport: single-column card layout.](screenshots/llm-hub-mobile.png)

</details>

Server names and descriptions in the screenshots are redacted.

## Files

| File | Purpose |
|------|---------|
| `llm-hub.py` | the hub (poller + HTTP API + vision advisor + Prometheus export + UI server) |
| `vision_routing.py` | the vision-routing policy (pure module: eligibility, capacity classes, ordering) |
| `test_vision_routing.py` | unit tests for the vision policy (stdlib `unittest`, no network) |
| `ctx.py` | context & cache telemetry module (read-only; mux-json / direct source modes) |
| `gpuown.py` | GPU-ownership monitor (read-only, detect/alert/record only) |
| `test_gpuown.py` | unit tests for the ownership monitor (fake bounded-ssh, stdlib `unittest`) |
| `test_module_restore.py` | regression guard: config-declared telemetry modules must build and surface in `/health` + `/metrics` (the anti-silent-loss gate) |
| `design/auxiliary-inference-residency.md` | ADR-style design: resident-only admission for auxiliary consumers (proposed, 2026-12-18) |
| `gpu-sidecar.py` | per-GPU-host `nvidia-smi` → JSON sidecar (the hub polls it) |
| `ui/index.html` | the web UI (single file, no build step, no framework) |
| `config.example.json` | config template |
| `llm-hub.service` | systemd unit for the hub |
| `gpu-sidecar.service` | systemd unit for the sidecar |
| `screenshots/` | UI screenshots (redacted) |

No dependencies beyond CPython stdlib. No Docker, no JS framework, no
database. One process per role.
