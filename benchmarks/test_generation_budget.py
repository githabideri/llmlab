#!/usr/bin/env python3
"""Offline regression tests for benchmarks/generation_budget.py.

No sockets, no GPU, no clock: canned SSE byte fixtures fed straight into
parse_sse_stream / classify_outcome / validate_budget. The suite exists
because 2026-12-27 showed that a missing finish reason is not a rare
edge case — several engines send it as a normal trailing event. Run:

    python3 benchmarks/test_generation_budget.py

or via scripts/verify-research.sh.
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from benchmarks import generation_budget as gb  # noqa: E402


def lines(*frames):
    return [f"data: {f}\n" for f in frames]


class ParseTests(unittest.TestCase):

    def test_terminal_stop_survives_trailing_usage_only(self):
        """The 12-27 shape: a terminal choice with a finish reason, then a
        usage-only event with empty choices, then [DONE]. The finish reason
        must survive; the usage must come from the trailing event."""
        p = gb.parse_sse_stream(lines(
            '{"choices":[{"delta":{"content":"a"},"index":0}]}',
            '{"choices":[{"delta":{"content":"b"},"index":0}]}',
            '{"choices":[{"delta":{"content":"c"},"index":0,"finish_reason":"stop"}]}',
            '{"choices":[],"usage":{"prompt_tokens":10,"completion_tokens":3}}',
            '[DONE]'))
        self.assertEqual(p["finish_reason"], "stop")
        self.assertTrue(p["done"])
        self.assertEqual(p["usage"]["completion_tokens"], 3)
        self.assertEqual(p["token_events"], 3)
        self.assertEqual(p["trailing_after_finish"], 1)
        self.assertEqual(p["text"], "abc")

    def test_length_finish_survives_trailing_usage_only(self):
        """The 12-27 response as an event shape: capped at the budget,
        terminal 'length', trailing usage-only. Old client code ended with
        finish_reason None here; the shared parse must not."""
        p = gb.parse_sse_stream(lines(
            '{"choices":[{"text":"tok"}]}',
            '{"choices":[{"text":"tok","finish_reason":"length"}]}',
            '{"choices":[],"usage":{"prompt_tokens":75000,"completion_tokens":64}}',
            '[DONE]'))
        self.assertEqual(p["finish_reason"], "length")
        self.assertTrue(p["done"])
        self.assertEqual(p["usage"]["completion_tokens"], 64)

    def test_malformed_frames_counted(self):
        p = gb.parse_sse_stream(lines(
            '{"choices":[{"text":"a"}]}',
            '<<<corrupt-frame',
            '[1,2,3]',  # valid JSON but not an event object
            '[DONE]'))
        self.assertEqual(p["malformed"], 2)
        self.assertEqual(p["finish_reason"], None)
        outcome, _ = gb.classify_outcome(
            {"finish_reason": p["finish_reason"], "malformed": p["malformed"],
             "stream_terminated": p["done"]}, 4096)
        self.assertEqual(outcome, "MALFORMED_SSE")

    def test_completions_dialect(self):
        p = gb.parse_sse_stream(lines(
            '{"choices":[{"text":"x","index":0}]}',
            '{"choices":[{"text":"y","index":0,"finish_reason":"stop"}],'
            '"usage":{"completion_tokens":2}}',
            '[DONE]'))
        self.assertEqual(p["text"], "xy")
        self.assertEqual(p["finish_reason"], "stop")

    def test_no_terminal_no_done_is_interrupted(self):
        p = gb.parse_sse_stream(lines(
            '{"choices":[{"text":"a"}]}'))
        outcome, _ = gb.classify_outcome(
            {"finish_reason": p["finish_reason"], "stream_terminated": p["done"]},
            4096)
        self.assertEqual(outcome, "STREAM_INTERRUPTED")

    def test_no_terminal_with_done_is_incomplete(self):
        p = gb.parse_sse_stream(lines(
            '{"choices":[{"text":"a"}]}', '[DONE]'))
        outcome, _ = gb.classify_outcome(
            {"finish_reason": p["finish_reason"], "stream_terminated": p["done"]},
            4096)
        self.assertEqual(outcome, "STREAM_INCOMPLETE")


class ClassifyTests(unittest.TestCase):

    def test_length_at_budget_is_budget_exhausted(self):
        outcome, detail = gb.classify_outcome(
            {"finish_reason": "length", "completion_tokens": 4096,
             "text": "...", "stream_terminated": True}, 4096)
        self.assertEqual(outcome, "BUDGET_EXHAUSTED")
        self.assertIn("4096", detail)
        self.assertIn("client property", detail)

    def test_stop_with_count_equal_budget_is_budget_exhausted(self):
        """Some engines send 'stop' even at the cap; the count is the fact."""
        outcome, _ = gb.classify_outcome(
            {"finish_reason": "stop", "completion_tokens": 4096,
             "text": "answer", "stream_terminated": True}, 4096)
        self.assertEqual(outcome, "BUDGET_EXHAUSTED")

    def test_stop_under_budget_is_completed(self):
        outcome, _ = gb.classify_outcome(
            {"finish_reason": "stop", "completion_tokens": 120,
             "text": "answer", "stream_terminated": True}, 4096)
        self.assertEqual(outcome, "COMPLETED")

    def test_explicit_empty_precedes_budget(self):
        """The 12-27 surface: the guard's claim arrives with the count at
        the budget. The claim is about the input; it is not a generated
        answer and it is not a budget finding."""
        outcome, detail = gb.classify_outcome(
            {"finish_reason": "stop", "completion_tokens": 64,
             "text": "Your message was empty. Please try again with a real message.",
             "stream_terminated": True}, 64)
        self.assertEqual(outcome, "EXPLICIT_EMPTY")
        self.assertIn("input was empty", detail)

    def test_marker_inside_long_text_is_not_explicit_empty(self):
        outcome, _ = gb.classify_outcome(
            {"finish_reason": "stop", "completion_tokens": 600,
             "text": ("x" * 600) + " your message was empty",
             "stream_terminated": True}, 4096)
        self.assertNotEqual(outcome, "EXPLICIT_EMPTY")
        self.assertEqual(outcome, "COMPLETED")

    def test_tool_calls_is_completed(self):
        outcome, detail = gb.classify_outcome(
            {"finish_reason": "tool_calls", "completion_tokens": 200,
             "tool_calls": [{"index": 0, "function": {"name": "search",
                                                      "arguments": "{"}}],
             "stream_terminated": True}, 4096)
        self.assertEqual(outcome, "COMPLETED")
        self.assertIn("tool-call", detail)

    def test_transport_and_server_errors(self):
        outcome, _ = gb.classify_outcome(
            {"error": "transport", "error_detail": "reset"}, 4096)
        self.assertEqual(outcome, "TRANSPORT_ERROR")
        outcome, _ = gb.classify_outcome(
            {"error": "server", "http_status": 503}, 4096)
        self.assertEqual(outcome, "SERVER_ERROR")

    def test_unknown_finish_is_unknown(self):
        outcome, _ = gb.classify_outcome(
            {"finish_reason": "content_filter", "completion_tokens": 10,
             "stream_terminated": True}, 4096)
        self.assertEqual(outcome, "UNKNOWN")

    def test_stream_count_fallback_counts(self):
        """No usage in the stream: the streamed event count stands in, and a
        cap still reads as a budget-hit, not a completion."""
        outcome, _ = gb.classify_outcome(
            {"finish_reason": "length", "completion_tokens": None,
             "completion_tokens_streamed": 64, "text": "t" * 64,
             "stream_terminated": True}, 64)
        self.assertEqual(outcome, "BUDGET_EXHAUSTED")


class ValidateTests(unittest.TestCase):

    def test_floor_rejects_small_semantic_budget(self):
        ok, problems, budget = gb.validate_budget("semantic", 64)
        self.assertFalse(ok)
        self.assertIsNone(budget)
        self.assertTrue(any("64 < 4096" in p for p in problems))

    def test_floor_applies_to_reasoning_too(self):
        ok, _, _ = gb.validate_budget("reasoning", 1024)
        self.assertFalse(ok)

    def test_documented_override_passes(self):
        ok, problems, budget = gb.validate_budget(
            "semantic", 64, {"reason": "the answer is a 5-char canary code"})
        self.assertTrue(ok, problems)
        self.assertEqual(budget, 64)

    def test_override_needs_a_reason(self):
        ok, _, _ = gb.validate_budget("semantic", 64, {"reason": "  "})
        self.assertFalse(ok)
        ok, _, _ = gb.validate_budget("semantic", 64, True)
        self.assertFalse(ok)
        ok, _, _ = gb.validate_budget("semantic", 64, None)
        self.assertFalse(ok)

    def test_floor_absolute_floor_sixteen(self):
        ok, problems, _ = gb.validate_budget("semantic", 8, {"reason": "why"})
        self.assertFalse(ok)
        self.assertTrue(any("16-token" in p for p in problems))

    def test_non_floored_purposes_accept_small_budgets(self):
        for purpose in ("throughput", "timing", "short-answer"):
            ok, problems, budget = gb.validate_budget(purpose, 64)
            self.assertTrue(ok, (purpose, problems))
            self.assertEqual(budget, 64)

    def test_none_budget_resolves_to_purpose_default(self):
        ok, _, budget = gb.validate_budget("semantic", None)
        self.assertTrue(ok)
        self.assertEqual(budget, 4096)
        ok, _, budget = gb.validate_budget("throughput", None)
        self.assertEqual(budget, 1024)

    def test_invalid_budget_values(self):
        for bad in (0, -5, "128", 1.5):
            ok, _, _ = gb.validate_budget("throughput", bad)
            self.assertFalse(ok)

    def test_unknown_purpose_rejected(self):
        ok, _, _ = gb.validate_budget("creative", 4096)
        self.assertFalse(ok)

    def test_purpose_for(self):
        self.assertEqual(gb.purpose_for("tgen"), "throughput")
        self.assertEqual(gb.purpose_for("canary"), "short-answer")
        self.assertEqual(gb.purpose_for("prefix"), "timing")
        self.assertEqual(gb.purpose_for("tgen", "reasoning"), "reasoning")
        # declared=None means "not declared": the mode default applies
        self.assertEqual(gb.purpose_for("tgen", None), "throughput")
        self.assertIsNone(gb.purpose_for(None))
        with self.assertRaises(ValueError):
            gb.purpose_for("tgen", "vibes")


if __name__ == "__main__":
    unittest.main(verbosity=2)
