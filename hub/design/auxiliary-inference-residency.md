# Capability-aware auxiliary inference: separating routing from lifecycle authority in a resource-constrained LLM fleet

**Date:** 2026-12-18
**Category:** Infrastructure (design, ADR-style)
**Status:** Proposed. The advisor it builds on is implemented (`hub/vision_routing.py`, `GET /api/vision/route`); the resident-only admission contract, the credential split and the phase-aware stall classification are **not implemented**. One consumer-side mitigation is deployed (see §8).
**Supersedes/extends:** [reports/2026-09-07-llm-hub-adaptive-vision-routing.md](../../reports/2026-09-07-llm-hub-adaptive-vision-routing.md) (the advisor architecture stands; this document hardens its consumer-side exception).

**TL;DR** An auxiliary vision request with a stale static fallback name caused a load/evict ping-pong on an exclusive-card router, displacing a 110K-token agent session. The lesson generalizes: **auxiliary inference consumers may select existing resources, but may not initiate model residency changes.** Advisory routing (the hub) and lifecycle enforcement (the mux) are separate responsibilities; the no-switch guarantee must be enforced at the point where an inference request can mutate residency, and must hold in every fallback, retry and error path.

## 1. The setup

An agent harness (a web UI hosting multiple concurrent agent sessions) runs against a small fleet of local inference servers:

- **Main GPU server** (Ryzen 5 5600X, 2× RTX 3090): the primary production service, normally online, serving a vision-capable 27B model through vLLM with tensor parallelism across both cards and a 262K context window.
- **Secondary GPU server** (2× RTX 3060): several models behind a mux on one endpoint. The models are VRAM-exclusive: requesting a non-resident model can cause the mux to evict the resident model before loading the requested one. The default resident model is a vision-capable dual-3060 27B build (multimodal projector on CPU); the roster also includes a vision-capable 35B MoE and a text-only 125B MoE.
- **LLM Hub**: the fleet registry and observability board. Its existing read-only vision advisor (`GET /api/vision/route`) recommends a currently usable vision endpoint from polled residency, capability, capacity and freshness information, returning alternatives and reason codes. The advisor does not proxy inference or perform lifecycle operations. The hub separately exposes administrative lifecycle endpoints. The September design retained a static emergency fallback in consumers when the hub was unreachable.
- **Vision helper**: an extension in the agent harness that sends attached images for description when a session's selected model is text-only and injects the resulting description into the session. It historically relied on a configured primary model and fallback list.

## 2. The incident

The main GPU server was powered off for the night. The vision helper's static fallback named the vision-capable 35B on the secondary server. The 35B was not resident; the resident model was the dual-3060 27B, which a concurrent long-running agent session (approximately 110K tokens of context) was using.

Each vision attempt produced the following sequence:

1. The primary server was unreachable.
2. The fallback request reached the mux naming the non-resident 35B. The mux evicted the 27B and loaded the 35B (approximately 60 seconds). The auxiliary request failed amid the switching churn, with proxy errors.
3. The long-running session's next request named the 27B. The mux evicted the 35B and reloaded the 27B (approximately 30 seconds).
4. Subsequent vision attempts repeated the cycle, producing load/evict oscillation every two to three minutes, proxy errors and degraded health indications on the fleet board.

The fallback was genuinely vision-capable. The failure was displacement, not modality. A static model name may remain valid as an identity while becoming invalid as a route to an already-resident resource. On exclusive inference hardware, such a routing error can become a disruptive lifecycle operation.

Eviction removes resident engine state, including in-memory inference caches. It can interrupt active requests and force expensive context recomputation on subsequent requests. It does not necessarily destroy conversation history held by the harness or independently persisted engine state.

Two aggravating findings emerged from the same window:

- **Idle-loaded models were misclassified as stalled.** Both the hub's stall badge and the mux watchdog fired on a healthy-but-idle model. The watchdog attempted a restart, which the lifecycle API rejected.
- **The fallback path bypassed the advisor's residency restriction.** The September architecture correctly made the hub an advisor rather than an inference proxy, but the consumer's emergency fallback retained implicit switching behavior. The incident exposed this exception.

## 3. Decision and scope

**Auxiliary inference consumers may select existing resources, but must not initiate model residency changes.**

Vision description is the motivating workload, but the same boundary applies to auxiliary embeddings, summarization, model-based OCR and title generation. These workloads must not cause another workload's model to be loaded, unloaded or switched, whether directly or indirectly through an inference request naming a non-resident model.

This proposal is a hardening of the existing advisor architecture, not a new inference gateway or a fleet-wide scheduling redesign.

**In scope:** auxiliary route selection, request admission, fallback behavior, credentials, retry behavior and the minimum lifecycle synchronization necessary to enforce the boundary.

**Out of scope:** abolishing implicit model switching for ordinary agent sessions, changing their model-selection semantics, session migration, automatic desired-state reconciliation, or implementing a general-purpose fleet scheduler. Ordinary agent requests retain their existing switching policy. They must, however, respect in-flight auxiliary request reservations under the existing lifecycle mechanism. Explicit operator and authorized scheduler operations remain separate from auxiliary inference.

The principal invariant is **zero auxiliary-initiated model loads, unloads or switches, including all error, timeout, cancellation, fallback and retry paths.**

## 4. Selection is advisory; the mux enforces residency

The hub's state is an asynchronously polled snapshot. Even a fresh response cannot guarantee that the selected model remains resident when the helper submits its request. Another request may initiate a switch between route selection and admission.

The enforcement boundary therefore belongs at the inference mux, not in the helper or the hub.

### Resident-only request contract

An auxiliary inference request must use a server-enforced resident-only policy. An illustrative request option is `X-Model-Load-Policy: resident-only`; this is not an existing feature or a finalized API contract.

The authoritative restriction should be bound to a dedicated inference endpoint or an auxiliary inference credential which cannot authorize implicit switching. An optional header may express the same policy, but it must not be its sole enforcement mechanism. An older endpoint that ignores the header, or a proxy that strips it, must not silently restore switching authority. Auxiliary consumers must use only endpoints verified to enforce the restriction; otherwise they fail closed.

The mux validates residency and admits the request atomically under the same lifecycle synchronization used for model switching:

- Requested model resident and ready, no incompatible transition in progress: admit under a reservation.
- Requested model not resident: reject with a structured error, for example HTTP 409 with `model_not_resident`.
- Lifecycle transition in progress: reject or return a bounded, explicitly indicated retry condition without initiating another switch.
- Required policy unsupported or unverifiable: do not submit or admit the auxiliary request.

The admission check and creation of the in-flight reservation must be one synchronized operation. The reservation protects the admitted request for its server-side lifetime, including streaming, and is released on completion, failure or confirmed cancellation. A disconnected client must not prematurely release the reservation if engine work is still running. Request deadlines and cancellation handling bound the cost of the reservation.

Ordinary inference requests that would require an incompatible switch while a reservation is held must wait or receive a structured retryable rejection under the lifecycle policy. An authorized operator may explicitly force a switch and cancel affected work; that remains a deliberate lifecycle action, not auxiliary behavior.

The reservation is request-scoped. It does not grant the helper a persistent residency lease or prevent ordinary authorized lifecycle changes once its request has ended.

## 5. Capability-aware route selection

The helper should consume the existing `GET /api/vision/route` advisor rather than implementing a second fleet picker. The hub filters candidates for eligibility before applying capacity and preference ordering.

A candidate must be online, have sufficiently fresh state, be resident and ready, be enabled by fleet policy, and have a confirmed compatible input modality. This does not bypass the fleet's existing pre-test gate for valid model combinations.

Capability is a three-state property:

| State | Meaning | Eligible for vision routing |
|---|---|---|
| Supported | Image input confirmed by reliable engine metadata or a validated operator override | Yes, if other filters pass |
| Unsupported | Confirmed text-only | No |
| Unknown | Metadata missing, stale or unreliable | No |

The existing advisor has compatibility behavior for older llama.cpp builds with incomplete modality metadata. The public vLLM branch relies on explicit configuration overrides rather than equivalent live modality metadata. The default should be changed from permissive inference of capability to unknown. A validated, operator-defined override may resolve known metadata defects; its provenance and applicability to the tested deployment profile should be explicit. A stable model ID is not by itself proof that a replacement engine or configuration retains the same capability.

Among eligible models, the existing capacity-aware ordering should remain: prefer immediately usable capacity, then configured tiers and contention-aware ranking. Unknown capacity must not be represented as guaranteed spare capacity. This is a ranking optimization, not the safety boundary.

### Fallback and retry behavior

1. Obtain a route from the hub.
2. Submit the auxiliary request through a verified resident-only inference path.
3. On a residency conflict, refresh the route or try another eligible alternate through the same enforced policy, with bounded retries and a total request deadline.
4. If the hub is unreachable, use a configured emergency fallback only if it is independently verified to enforce resident-only admission and the required modality. Otherwise return unavailable or unknown. Never degrade to an unrestricted mux request.

The helper must not request load/unload, remove the resident-only restriction, or retry a non-resident model through a different, unrestricted path. No retry loop should create automatic switching or unbounded load on the fleet.

### Unavailable vision

Report failure to the initiating session instead of silently omitting the image or forcing a model load. For example, when the registry confirms that no eligible vision model is resident:

> Vision currently unavailable. No eligible vision model is resident. No model switch was performed.

If enabling vision would require evicting another model and this is reliably known, explain that consequence and direct the operator to the existing hub controls. If state is unknown, say so rather than asserting that no model is resident.

Do not queue images in the background by default. Delayed context injection, retention, expiry and session ownership introduce unnecessary complexity. An explicit retry is sufficient.

Availability reporting should derive from the existing advisor (`ok`, alternatives and reason codes; the existing `hub_vision_route_available` metric), not a duplicate picker. If the response is extended, distinguish `available`, `queued`, `unavailable` and `unknown`. Advisory availability is not a reservation or an admission guarantee.

## 6. Authority and resource limits

| Actor | Route discovery | Inference behavior | Lifecycle authority |
|---|---|---|---|
| Auxiliary consumer | Read-only advisor | Resident-only, bounded requests | None |
| Ordinary agent session | Existing behavior | Existing switching policy; respects active reservations | Unchanged by this proposal |
| Operator | Existing hub controls | Not constrained by auxiliary policy | Existing explicit load/unload/switch controls |
| Authorized fleet scheduler (if introduced) | Fleet state and policy | As explicitly configured | Separate, explicitly delegated policy; not part of this proposal |

The hub remains outside the inference data path. Auxiliary consumers receive a narrowly scoped routing credential and a server-enforced resident-only inference identity or endpoint. Neither may authorize administrative load/unload operations. Administrative credentials are separate. A read-only hub credential alone is insufficient if the inference path still permits implicit switching.

Idle does not mean disposable: a model can retain valuable cache state between inference turns, while agents execute tools or wait for further work. Assisted switching remains an operator or future explicitly authorized scheduler concern, not a helper feature. Any such scheduler would require separate design, tested model combinations, session ownership or leases and anti-oscillation controls.

Resident-only inference still consumes compute and KV capacity. Apply bounded output length, concurrency, request lifetime and priority where supported. The no-switch invariant is a residency protection guarantee, not a promise of zero interference with other workloads.

## 7. Related work: phase-aware stall classification

Stall detection is a separate work package. GPU activity is neither necessary nor sufficient: an engine can be deadlocked with zero utilization, and a healthy long prefill or multimodal encode can keep decode counters flat while the GPU is busy.

| Requests | Evidence | Classification |
|---|---|---|
| None | Counters unchanged | Healthy idle |
| Active | Prefill or image encoding progressing | Prefilling / encoding |
| Active | Generation progressing | Decoding |
| Pending | Scheduler wait, no admitted execution | Queued |
| Active | No expected progress for a phase-specific timeout | Suspected stall |
| Active | Persistent lack of progress, corroborated by diagnostics | Inference stall |
| Unknown | Required telemetry missing or stale | Unknown |

Progress evidence must be interpreted according to the engine and execution phase, including metrics that update only at phase completion. Reset observation windows at restarts, model switches and transitions from idle to active. Do not equate missing request metrics with zero requests.

Distinguish a **telemetry stall** (counters or collection broken) from an **inference stall** (work genuinely not progressing). Frozen counters alone must never trigger a restart. Corroboration, lifecycle authorization, active-work protection and recovery cooldowns are prerequisites for any automated recovery. Unknown or stale telemetry cannot authorize a recovery action. The vision helper does not participate in watchdog recovery.

## 8. Implementation order

| Priority | Work package | Deliverable |
|---|---|---|
| P0 — resource safety | Mux resident-only policy, atomic admission and request reservations; fail-closed helper fallback and bounded retries | Enforce the zero-switch invariant end to end before enabling mux fallback |
| P1 — routing correctness | Advisor integration, strict capability and freshness handling, availability reporting | Use existing routing infrastructure; remove permissive unknown-capability behavior |
| P1 — authority hardening | Scope routing and inference credentials; isolate administrative credentials | Ensure auxiliary requests cannot reach lifecycle controls or unrestricted inference paths (the inference-side restriction is a P0 prerequisite) |
| Separate operational work | Stall classification and watchdog recovery safeguards; auxiliary workload prioritization | Avoid false recovery actions and bound resource interference |

An immediate mitigation while P0 is being implemented is to remove unrestricted mux fallbacks from auxiliary consumers. An endpoint should not be re-enabled merely because the advisor selects it correctly.

Mechanism status as of this document's date:

| Mechanism | Status |
|---|---|
| Incorrect fallback target (a stale model name) | Corrected in the deployed consumer config |
| Destructive fallback capability (any fallback request can still trigger a switch) | **Still present** |
| Atomic resident-only admission at the mux | Proposed (P0) |
| Scoped routing/inference vs administrative credentials | Proposed (P1) |

If resource protection takes priority over auxiliary availability, temporarily disabling the unrestricted mux fallback is the safer option than a retargeted one.

## 9. Acceptance criteria

Extend the existing vision routing unit tests and add helper/mux integration tests. Unit tests of advisor selection alone cannot establish the lifecycle invariant.

- [ ] Main server offline; secondary resident and confirmed vision-capable model is selected and serves the auxiliary request.
- [ ] Only a text-only model is resident; the helper reports unavailable without requesting a load.
- [ ] Missing or unreliable modality metadata without a validated override is classified as unknown and excluded.
- [ ] Stale or unknown residency is not represented as a confirmed route.
- [ ] Residency changes between route selection and inference submission; the mux rejects rather than switches.
- [ ] A switch is requested after an auxiliary request is admitted; ordinary switching respects its in-flight reservation.
- [ ] Concurrent auxiliary requests during a model switch cannot start another switch.
- [ ] Completion, failure, timeout and confirmed cancellation release reservations without leaking them or releasing them while engine work remains active.
- [ ] Hub unreachable; fallback is resident-only and independently verified, or the helper fails closed.
- [ ] Legacy mux ignores the illustrative header, or a proxy strips it; the server-enforced restriction still holds, or the route is rejected as unsupported.
- [ ] Retries and alternate routing remain bounded and cannot escalate lifecycle authority.
- [ ] Auxiliary credentials cannot call administrative lifecycle endpoints or use a switching-capable inference path.
- [ ] Ordinary agent switching continues under its existing policy outside protected request lifetimes; an authorized operator can still deliberately force a lifecycle action.
- [ ] Idle-loaded models never trigger watchdog recovery; healthy long prefill or encoding does not produce false inference-stall recovery.
- [ ] A corroborated inference deadlock can be detected even with zero GPU utilization; missing telemetry or a telemetry-only stall cannot authorize recovery.

Verify the principal invariant against actual load/unload/switch operations and lifecycle audit events, not just HTTP response codes. In concurrency tests, unrelated lifecycle operations must remain distinguishable from actions attributable to auxiliary requests.

## 10. Conclusion

The December incident does not invalidate the September advisor architecture. It demonstrates that advisory routing and lifecycle authority are different responsibilities and that a read-only selection policy must be enforced at the point where inference requests can mutate residency.

On resource-constrained hardware, model residency is a valuable resource: eviction can interrupt work, lose warm inference state and impose expensive recomputation on unrelated sessions. Auxiliary convenience features should not be able to impose that cost through a fallback, retry or stale routing decision.

The hub advises. The mux enforces resident-only admission for auxiliary consumers. Ordinary agent switching remains under its existing policy, and deliberate lifecycle changes remain separate. If the auxiliary capability is unavailable, the correct default is honest degradation, not an implicit model switch.

---

Verification level of this document's claims: the incident sequence is from
server-side logs of the affected router (eviction/load timestamps, proxy
errors, watchdog entries) measured 2026-12-18; the existing advisor,
capability-filtering and metric claims are from the `hub/` source in this
repository; the resident-only admission contract, the credential split and
the stall classification are **design proposals, not implemented or tested
behavior**. A separate open question, deliberately out of scope here: an
ordinary agent session's retry colliding with its own in-flight request on a
shared KV pool (same evening, different mechanism; it needs its own design
pass).
