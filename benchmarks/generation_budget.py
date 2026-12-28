"""generation_budget.py — the generation-budget safeguard (2026-12-27 incident).

Incident (public: reports/2026-12-27-nextcloud-tool-use-35b-vs-27b.md): a
tool-use probe of a 35B MoE model was given a 64-token budget. The engine
stopped the response at the budget (the stream's terminal choice carried a
"length" finish reason); a trailing usage-only event then erased the finish
reason in the client, the truncated response tripped a server-side
"your message was empty" input guard, and the session that ran the probe
read the BUDGET EXHAUSTION as a model failure. The budget was a property
of the client, not of the measured system — and nothing in the tooling
told the reader that, because the finish reason was gone and the budget
was not recorded anywhere.

This module is the SINGLE SOURCE OF TRUTH for the safeguard:

  * PURPOSES          — what a probe's answer is allowed to look like
  * validate_budget   — the PRE-FLIGHT policy (called before any request is
                        sent, by bench-probe.py and by campaign spec
                        validation in spec.py)
  * classify_outcome  — the POST-FLIGHT outcome taxonomy; BUDGET_EXHAUSTED
                        is a first-class outcome, distinct from transport
                        errors, server failures, malformed streams, the
                        explicit-empty claim, and normal completion
  * parse_sse_stream  — the shared OpenAI-compatible SSE parser that
                        preserves the terminal finish reason across
                        trailing usage-only events (the shape that made
                        the 12-27 finish reason unattributable)

Users (do not re-implement any of the above anywhere else):
  clients/bench-probe.py   standalone single-request probe (the CLI)
  clients/bench-vllm.py    campaign client (declares BUDGET_EXHAUSTED on
                           budget-hits for semantic/reasoning cells)
  spec.py                  pre-freeze budget validation of campaign cells
  verdict.py               BUDGET_EXHAUSTED cell verdict + campaign final

Coverage boundary (stated, not a promise): the safeguard covers every
request that goes THROUGH this module. An arbitrary script that bypasses
llmlab (a hand-rolled curl, a one-off agent script) cannot inherit it;
the 12-27 incident was exactly such a script, which is why the probe CLI
and the campaign path both go through here.
"""
import json

VERSION = "1.0.0"   # the version a probe record carries in its evidence

# ---------------------------------------------------------------------------
# the purpose enum — what the probe's answer is allowed to look like
# ---------------------------------------------------------------------------

# throughput: the budget IS the workload (sustained decode of N tokens).
#           Hitting the budget is the design, not a finding.
# timing:     the measured quantity is latency (TTFT / prefix profile);
#           the decode budget is irrelevant to the measurement.
# short-answer: the expected answer is known to be short (a code, a word,
#           a small structured value). A small budget is intentional; if
#           the answer does not fit, that is the finding (and the record
#           still carries the budget fact, never silently).
# semantic:   the answer's CONTENT answers the question and may be long
#           (a multi-sentence answer, a tool-call sequence). A truncated
#           answer does not answer the question: the probe is inconclusive.
# reasoning:  a reasoning/chain-of-thought task. The chain may be long;
#           the default and floor are the same as semantic.
PURPOSES = ("throughput", "timing", "short-answer", "semantic", "reasoning")

# the floor for the purposes where truncation destroys the question.
SEMANTIC_MIN_BUDGET = 4096

# purposes subject to the floor (validate_budget rejects a smaller budget
# for these without an explicit documented override)
FLOORED_PURPOSES = ("semantic", "reasoning")

# default budget per purpose (used when the caller does not pass one)
DEFAULT_BUDGETS = {
    "throughput": 1024,
    "timing": 256,
    "short-answer": 512,
    "semantic": SEMANTIC_MIN_BUDGET,
    "reasoning": SEMANTIC_MIN_BUDGET,
}

# how a campaign client MODE maps to a purpose when the spec cell does not
# declare one explicitly (existing dogfood specs stay valid: canary/recall
# answers are a short code or a small JSON array by construction)
MODE_DEFAULT_PURPOSE = {
    "warmup": "timing",
    "tgen": "throughput",
    "conc": "throughput",
    "qos": "throughput",
    "prefix": "timing",
    "canary": "short-answer",
    "recall": "short-answer",
}


def purpose_for(mode=None, declared=None):
    """Declared purpose wins; otherwise derive from the client mode.

    Unknown or absent mode with no declaration: None (no policy applies —
    the campaign spec validator is where an undeclared purpose in a
    scientific cell gets flagged, not here).
    """
    if declared:
        if declared not in PURPOSES:
            raise ValueError("unknown purpose %r (known: %s)"
                             % (declared, ", ".join(PURPOSES)))
        return declared
    if mode:
        return MODE_DEFAULT_PURPOSE.get(mode)
    return None


# ---------------------------------------------------------------------------
# pre-flight: the budget policy
# ---------------------------------------------------------------------------

def validate_budget(purpose, budget_tokens, override=None):
    """Check a requested generation budget against the policy.

    Returns (ok, problems, resolved_budget) — `problems` is a list of
    human-readable strings (empty when ok); `resolved_budget` is the
    budget that should actually be sent (the explicit one, or the
    purpose default when the caller passed None).

    The only blocking rule: a FLOORED purpose (semantic/reasoning) with
    a budget below SEMANTIC_MIN_BUDGET and no documented override.
    `override` must be a dict with a non-empty "reason" (it is recorded
    verbatim in the evidence; a bare boolean or an empty reason does not
    count — an undocumented exception is the 12-27 shape).
    Everything else (small budgets for throughput/timing/short-answer)
    is legal: for those purposes the budget is a workload parameter.
    """
    problems = []
    if purpose not in PURPOSES:
        return False, ["unknown purpose %r (known: %s)"
                       % (purpose, ", ".join(PURPOSES))], None
    if budget_tokens is None:
        budget_tokens = DEFAULT_BUDGETS[purpose]
    if not isinstance(budget_tokens, int) or isinstance(budget_tokens, bool) \
            or budget_tokens <= 0:
        return False, ["budget must be a positive integer (got %r)"
                       % (budget_tokens,)], None
    if purpose in FLOORED_PURPOSES and budget_tokens < SEMANTIC_MIN_BUDGET:
        ok_ov = isinstance(override, dict) and str(override.get("reason", "")).strip()
        if not ok_ov:
            problems.append(
                "budget %d < %d for purpose '%s' without a documented override "
                "(the 2026-12-27 shape: a %d-token cap on a semantic probe was "
                "misread as a model failure). Give a purpose-appropriate budget, "
                "or pass an override with a non-empty reason that names why the "
                "short answer is expected." % (budget_tokens, SEMANTIC_MIN_BUDGET,
                                               purpose, budget_tokens))
        elif budget_tokens < 16:
            problems.append("budget %d is below the 16-token floor even for an "
                            "overridden semantic probe (a response that short "
                            "cannot carry a finish reason's meaning)" % budget_tokens)
    return (not problems), problems, (budget_tokens if not problems else None)


# ---------------------------------------------------------------------------
# post-flight: the outcome taxonomy
# ---------------------------------------------------------------------------

OUTCOMES = (
    "COMPLETED",          # terminated within budget, normal stop/tool-call
    "BUDGET_EXHAUSTED",   # the declared generation budget was reached
    "EXPLICIT_EMPTY",     # the server claimed the input was empty (input guard,
                          # the response never generated — 12-27 surface)
    "STREAM_INTERRUPTED", # the connection died mid-stream (no terminal event)
    "STREAM_INCOMPLETE",  # the stream closed cleanly but never emitted a
                          # finish reason (no terminal event at all)
    "MALFORMED_SSE",      # unparseable stream frames and no usable terminal
    "SERVER_ERROR",       # the server answered with an error status
    "TRANSPORT_ERROR",    # connection failed / reset / timeout (client side)
    "UNKNOWN",            # unrecognized shape — surfaced, never silent
)

# the input-guard phrasings the estate's serve layers have actually used
# (matched case-insensitively; only on SHORT content, so a real answer that
# quotes the phrase is not misclassified)
EXPLICIT_EMPTY_MARKERS = (
    "your message was empty",
    "your message is empty",
    "message is empty",
    "empty message",
    "no message provided",
    "the message is empty",
)
EXPLICIT_EMPTY_MAX_CHARS = 500

# finish reasons that are a legitimate terminal state for a tool-use probe
# (the 12-27 probe was validating tool-call completion)
TOOL_FINISH_REASONS = ("tool_calls", "function_call")


def is_explicit_empty(text):
    """Did the server claim the input was empty (and not generate)?"""
    if not text or len(text) > EXPLICIT_EMPTY_MAX_CHARS:
        return False
    t = text.lower()
    return any(m in t for m in EXPLICIT_EMPTY_MARKERS)


def classify_outcome(record, budget_tokens):
    """Classify one probe's terminal state. Returns (outcome, detail).

    `record` is the dict built by the SSE consumer (see parse_sse_stream /
    stream_chat): it carries finish_reason, completion_tokens (usage),
    completion_tokens_streamed, text, tool_calls, stream_terminated,
    http_status, error, malformed.

    Decision order is the contract — and it is load-bearing:
      transport/server errors > malformed > no terminal event >
      explicit-empty claim > BUDGET_EXHAUSTED > normal completion.
    The budget check runs BEFORE any reading of the response content, because
    a truncated answer must never be graded on its content (the 12-27
    misattribution). The explicit-empty check runs before the budget one:
    the guard's claim is a complete server message about the input (nothing
    was generated) — a truncated answer is not a guard claim, and a guard
    claim that happened to hit the budget is still an input-guard event, not
    a model finding.
    """
    err = record.get("error")
    if err == "transport":
        return "TRANSPORT_ERROR", record.get("error_detail") or "connection failed"
    if err == "server":
        return "SERVER_ERROR", "HTTP %s" % record.get("http_status")
    if record.get("malformed") and not record.get("finish_reason"):
        return "MALFORMED_SSE", "%d unparseable frame(s), no terminal event" \
            % record["malformed"]
    fr = record.get("finish_reason")
    if fr is None:
        if record.get("stream_terminated"):
            return "STREAM_INCOMPLETE", "stream closed without a finish reason"
        return "STREAM_INTERRUPTED", "connection ended without a terminal event"
    ct = record.get("completion_tokens")
    if ct is None:
        ct = record.get("completion_tokens_streamed")
    if is_explicit_empty(record.get("text")):
        return "EXPLICIT_EMPTY", ("the server claimed the input was empty: "
                                  "%r (nothing was generated; inconclusive "
                                  "about the model)" % (record.get("text", "")[:120],))
    hit_budget = (fr == "length") or (ct is not None and budget_tokens is not None
                                      and ct >= budget_tokens)
    if hit_budget:
        return "BUDGET_EXHAUSTED", ("finish_reason=%r, observed %s / budget %s "
                                    "tokens (the budget is a client property, "
                                    "not a model finding)"
                                    % (fr, ct, budget_tokens))
    if fr == "stop":
        return "COMPLETED", "terminated within budget (finish_reason=stop)"
    if fr in TOOL_FINISH_REASONS:
        return "COMPLETED", ("tool-call terminal state (finish_reason=%r, %d "
                             "tool call(s))"
                             % (fr, len(record.get("tool_calls") or [])))
    return "UNKNOWN", "unrecognized terminal shape (finish_reason=%r)" % fr


# ---------------------------------------------------------------------------
# the shared SSE parse (the 12-27 finish-reason fix)
# ---------------------------------------------------------------------------

def parse_sse_stream(lines):
    """Parse an OpenAI-compatible SSE stream.

    `lines` is an iterable of decoded lines ("data: ..." frames, possibly
    interleaved with comments/blank lines). Pure: no sockets, no clocks —
    the regression tests feed it canned fixtures.

    Returns a dict with:
      events       number of data events seen
      malformed    number of data events that were not JSON
      done         True when a [DONE] sentinel was seen
      usage        the usage object (from whichever event carried one —
                   usually a trailing usage-only event)
      finish_reason  the FIRST non-null finish reason: the terminal state
                   of the response. Later events (notably the usage-only
                   event with empty choices that several engines send
                   after the terminal choice) must NOT erase it — that
                   erasure is what made the 12-27 length-cap
                   unattributable.
      finish_event_index  index of the event that carried the terminal
                   finish reason (None if none)
      trailing_after_finish  events received after the terminal event
                   (usage-only bookkeeping; they are evidence, not new
                   tokens)
      text         concatenated content/text of token-carrying events
      token_events number of events carrying token content
      tool_calls   merged tool-call arguments (chat dialect)
    """
    out = {"events": 0, "malformed": 0, "done": False, "usage": None,
           "finish_reason": None, "finish_event_index": None,
           "trailing_after_finish": 0, "text": "", "token_events": 0,
           "tool_calls": []}
    for raw in lines:
        line = raw.decode() if isinstance(raw, (bytes, bytearray)) else raw
        line = line.strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            out["done"] = True
            continue
        out["events"] += 1
        try:
            ev = json.loads(data)
        except ValueError:
            out["malformed"] += 1
            continue
        if not isinstance(ev, dict):
            out["malformed"] += 1
            continue
        if ev.get("usage"):
            out["usage"] = ev["usage"]
        chs = ev.get("choices") or []
        if not chs:
            # a usage-only (or otherwise choice-less) event: bookkeeping,
            # never a new token, never a finish-state change
            if out["finish_event_index"] is not None:
                out["trailing_after_finish"] += 1
            continue
        ch = chs[0]
        t = ch.get("text") or (ch.get("delta") or {}).get("content") or ""
        if t:
            out["text"] += t
            out["token_events"] += 1
        for tc in ch.get("delta", {}).get("tool_calls") or []:
            out["tool_calls"].append(tc)
        fr = ch.get("finish_reason")
        if fr is not None and out["finish_reason"] is None:
            out["finish_reason"] = fr
            out["finish_event_index"] = out["events"] - 1
        elif out["finish_event_index"] is not None:
            out["trailing_after_finish"] += 1
    return out


def finish_reason_from(event):
    """Extract a finish reason from one parsed SSE event, tolerating both
    the chat dialect (choices[].delta) and the completions dialect
    (choices[].text). Returns None when the event is choice-less
    (usage-only) — callers must preserve the terminal reason they already
    have instead of overwriting it with None."""
    chs = (last_event or {}).get("choices") or []
    if not chs or not isinstance(chs[0], dict):
        return None
    return chs[0].get("finish_reason")
