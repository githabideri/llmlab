#!/usr/bin/env python3
"""bench-probe.py — the guarded single-request inference probe.

The standard entry point for AD-HOC model validation: "does this endpoint
answer this question correctly", tool-call checks, tool-dispatch checks,
multilingual spot checks. It is the successor of the hand-rolled probe
scripts that preceded the 2026-12-27 misattribution (a 64-token cap on a
tool-use probe read as a model failure). Every request it sends goes
through benchmarks/generation_budget.py — the single source of truth for
the budget policy and the outcome taxonomy. This script carries no budget
policy of its own.

    python3 benchmarks/clients/bench-probe.py \
        --server http://<gpu-server>:<port> --model <model-id> \
        --prompt-file probe.txt --purpose semantic \
        [--budget 4096] [--override-reason "..."] \
        [--api-key KEY | --api-key-file FILE] \
        [--out probe.jsonl] [--timeout 1800]

Pre-flight (BEFORE any request is sent):
  * the budget is resolved (explicit --budget, else the purpose default)
  * validate_budget() runs: a floored purpose (semantic/reasoning) below
    4096 tokens is rejected without a documented --override-reason.
  * a rejection sends NO request, writes a REJECTED record to the JSONL
    file, and exits 2.

Post-flight (the record is written either way):
  * the terminal finish reason is preserved across trailing usage-only
    SSE events (parse_sse_stream)
  * classify_outcome() assigns the record its outcome
  * one JSONL line is appended to --out: the declared and observed
    completion tokens, the preserved finish reason, the stream
    termination state, the purpose, any override, the outcome, and the
    response text (truncated to 4 KB in the record; full text is not
    evidence)

Exit codes (a reader of the exit code can never read this as a pass
unless it is a pass):
  0  COMPLETED           terminated within budget (stop / tool-call)
  1  EXPLICIT_EMPTY      the server claimed the input was empty; nothing
                         was generated (the 12-27 surface) — the probe is
                         inconclusive about the model
  2  pre-flight rejection (budget policy); no request was sent
  3  BUDGET_EXHAUSTED    the declared budget was reached; the answer is
                         truncated and the probe is INCONCLUSIVE — not a
                         model failure, not a pass
  4  TRANSPORT_ERROR / SERVER_ERROR / MALFORMED_SSE / STREAM_INTERRUPTED
                         / STREAM_INCOMPLETE — infrastructure inconclusive
  5  UNKNOWN             unrecognized terminal shape — surfaced, never silent

Coverage boundary: this safeguard covers requests made THROUGH this CLI
(or the campaign path, which uses the same module). An arbitrary script
that bypasses llmlab does not inherit it.
"""
import argparse
import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from benchmarks import generation_budget as gb  # noqa: E402

EXIT = {
    "COMPLETED": 0,
    "EXPLICIT_EMPTY": 1,
    "BUDGET_EXHAUSTED": 3,
    "TRANSPORT_ERROR": 4,
    "SERVER_ERROR": 4,
    "MALFORMED_SSE": 4,
    "STREAM_INTERRUPTED": 4,
    "STREAM_INCOMPLETE": 4,
    "UNKNOWN": 5,
}


def _read_prompt(a):
    if a.prompt_file:
        return open(a.prompt_file, "r", encoding="utf-8").read()
    if a.prompt:
        return a.prompt
    print("error: one of --prompt / --prompt-file is required", file=sys.stderr)
    sys.exit(2)


def _api_key(a):
    if a.api_key:
        return a.api_key
    if a.api_key_file:
        return open(a.api_key_file).read().strip()
    return None


def _send(a, prompt, budget, purpose, override):
    """One streaming request. Returns the record dict (never raises:
    transport/server failures become record fields)."""
    rec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "tool": "bench-probe/" + gb.VERSION,
           "endpoint": a.server.rstrip("/"),
           "model": a.model,
           "purpose": purpose,
           "budget_tokens": budget,
           "override": override,
           "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
           "prompt_chars": len(prompt),
           "prompt_tokens": None,
           "completion_tokens": None,
           "completion_tokens_streamed": None,
           "finish_reason": None,
           "stream_terminated": False,
           "http_status": None,
           "malformed": 0,
           "tool_calls": None,
           "text": None,
           "error": None,
           "error_detail": None}
    payload = {"model": a.model,
               "messages": ([{"role": "system", "content": a.system}] if a.system
                            else []) + [{"role": "user", "content": prompt}],
               "max_tokens": budget,
               "temperature": a.temperature,
               "stream": True,
               "stream_options": {"include_usage": True}}
    req = urllib.request.Request(a.server.rstrip("/") + "/v1/chat/completions",
                                 data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    key = _api_key(a)
    if key:
        req.add_header("Authorization", "Bearer " + key)
    try:
        resp = urllib.request.urlopen(req, timeout=a.timeout)
    except urllib.error.HTTPError as e:
        rec["error"] = "server"
        rec["http_status"] = e.code
        rec["error_detail"] = (e.read() or b"")[:400].decode(errors="replace")
        return rec
    except Exception as e:
        rec["error"] = "transport"
        rec["error_detail"] = "%s: %s" % (type(e).__name__, e)
        return rec
    lines = []
    try:
        with resp:
            for raw in resp:
                lines.append(raw)
    except Exception as e:
        # a mid-stream socket death: the lines read so far are evidence
        rec["error"] = "transport"
        rec["error_detail"] = "mid-stream: %s: %s" % (type(e).__name__, e)
    p = gb.parse_sse_stream(lines)
    rec.update({
        "finish_reason": p["finish_reason"],
        "stream_terminated": p["done"],
        "malformed": p["malformed"],
        "http_status": resp.status,
        "text": p["text"][:4096],
        "text_truncated": len(p["text"]) > 4096,
        "tool_calls": (p["tool_calls"] or None),
        "completion_tokens_streamed": p["token_events"],
        "trailing_events_after_finish": p["trailing_after_finish"],
    })
    if p["usage"]:
        rec["prompt_tokens"] = p["usage"].get("prompt_tokens")
        rec["completion_tokens"] = p["usage"].get("completion_tokens")
    rec["prompt_chars"] = len(prompt)
    return rec


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--server", required=True, help="endpoint base, e.g. http://127.0.0.1:8124")
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompt", help="the prompt text")
    ap.add_argument("--prompt-file", help="read the prompt from a file (mutually exclusive with --prompt)")
    ap.add_argument("--purpose", default="semantic", choices=list(gb.PURPOSES),
                    help="what the answer is allowed to look like (default: semantic; "
                         "see generation_budget.py for the enum)")
    ap.add_argument("--budget", type=int, default=None,
                    help="max_tokens to send (default: the purpose default — "
                         "4096 for semantic/reasoning)")
    ap.add_argument("--override-reason", dest="override_reason", default=None,
                    help="documented reason for a below-floor budget on a floored "
                         "purpose (recorded verbatim in the evidence)")
    ap.add_argument("--api-key", default=None)
    ap.add_argument("--api-key-file", default=None, help="read the API key from a file")
    ap.add_argument("--system", default=None, help="optional system message")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--timeout", type=int, default=1800)
    ap.add_argument("--out", default=None, help="JSONL evidence file (append)")
    a = ap.parse_args()

    prompt = _read_prompt(a)
    override = {"reason": a.override_reason} if a.override_reason else None

    # --- pre-flight: the budget policy (BEFORE any request) ---
    ok, problems, budget = gb.validate_budget(a.purpose, a.budget, override)
    if not ok:
        for p in problems:
            print("BUDGET POLICY (pre-flight, no request sent):", p, file=sys.stderr)
        rec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               "tool": "bench-probe/" + gb.VERSION, "endpoint": a.server,
               "model": a.model, "purpose": a.purpose,
               "budget_tokens": a.budget, "override": override,
               "outcome": "REJECTED", "detail": "; ".join(problems)}
        if a.out:
            with open(a.out, "a") as f:
                f.write(json.dumps(rec) + "\n")
        sys.exit(EXIT_REJECTED := 2)

    # --- the request ---
    rec = _send(a, prompt, budget, a.purpose, override)
    outcome, detail = gb.classify_outcome(rec, budget)
    rec["outcome"] = outcome
    rec["detail"] = detail

    if a.out:
        with open(a.out, "a") as f:
            f.write(json.dumps(rec) + "\n")
    print(json.dumps({"outcome": outcome, "detail": detail,
                      "budget": rec["budget_tokens"],
                      "observed": rec["completion_tokens"]
                      or rec["completion_tokens_streamed"],
                      "finish_reason": rec["finish_reason"],
                      "stream_terminated": rec["stream_terminated"]}))
    sys.exit(EXIT[outcome])


if __name__ == "__main__":
    main()
