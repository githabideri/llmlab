#!/usr/bin/env python3
"""Tests for the read-only context / shared-KV-pool VIEW (hub/ctx_view.py) and
the review corrections in hub/ctx.py, the Phase 1 of the 2026-12-19 pi-web
context work.

Four regression classes, exactly the ones the 2026-12-19 code review demanded
be guarded before Phase 2:

  1. prefix sharing   — the per-slot held is a LOGICAL reservation; the sum
     across slots can EXCEED the physical pool (measured 679,203 in a
     524,288-cell pool). The view must report it as a logical demand that may
     go above 100%, and must NOT present physical occupancy (there is no
     authoritative counter) as a derived percentage.
  2. slot reassignment — a session's *last-used* slot may have been released
     and handed to another conversation; it must then be reported
     unattributed, never attributed with another conversation's held.
  3. stale data       — a stale/missing source keeps the last good reading
     (never zero-padded, never faked) but must NOT yield a preset
     recommendation; a live slot with no held reading flags the aggregate
     incomplete and withholds the ratio.
  4. identifier disclosure — the unauthenticated /metrics must not carry a
     raw session logical_id or a snapshot file name (which encodes the id);
     only a non-reversible short id and an opaque total.

Plus the pure Phase-2 helpers (classify_preset / min_safe_preset are correct
token arithmetic a CLIENT calls with its OWN context length), the
configured-vs-measured labelling, and the wiring regressions (the module is
imported, the /api/ctx-view route is served, CtxTelemetry keeps a prom_block).

Run: python3 hub/test_ctx_view.py   (stdlib unittest)
"""
import importlib.util
import json
import os
import tempfile
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("llm_hub", os.path.join(HERE, "llm-hub.py"))
hub = importlib.util.module_from_spec(spec)
os.environ["LLM_HUB_CONFIG"] = "/nonexistent-config.json"
os.environ["LLM_HUB_STATE"] = tempfile.mkdtemp()
os.environ["LLM_HUB_TOKEN"] = "/nonexistent-token"
os.environ["LLM_HUB_ALLOW_NO_AUTH"] = "1"
spec.loader.exec_module(hub)
cv = hub.ctxviewmod
ctx = hub.ctxmod


def _api(slots, sessions=(), pool_cells=None, qclass="authoritative",
         src="mux-json", ts=1000.0):
    """A ctx.CtxTelemetry.api()-shaped dict, for the pure view tests."""
    cfg = {}
    if pool_cells is not None:
        cfg["pool_cells"] = pool_cells
    return {
        "server": "t", "ts": ts, "source": src, "config": cfg,
        "data_quality": {"slots": {"class": qclass}},
        "slots": list(slots), "sessions": list(sessions),
    }


class _S:
    """Stand-in for a hub Server object (a fresh engine dashboard)."""
    def __init__(self, obj, ts):
        self.last_engine_dash = {"obj": obj, "ts": ts}


def _fresh_ctx(name="leak", pool_cells=524288, slots=None, sessions=()):
    """Drive a real CtxTelemetry to a fresh (authoritative) state so its
    prom_block emits value series. ``slots`` = dashboard slot dicts;
    ``sessions`` = (logical_id, label, slot) tuples registered + reconciled."""
    cfg = {"name": name,
           "ctx_telemetry": {"source": "mux-json", "pool_cells": pool_cells}}
    c = ctx.CtxTelemetry(cfg, state_dir=tempfile.mkdtemp())
    now = time.time()
    sl = slots if slots is not None else [
        {"slot": 0, "state": "idle", "held_tokens": 100}]
    c.tick(now, _S({"live": {"state": "idle", "slots": sl}}, now))
    for lid, label, slot in sessions:
        c.register_session(lid, label=label, slot=slot)
    c._update_sessions(now)
    return c, now


# ---------------------------------------------------------------------------
# 1) PURE HELPERS — the Phase 2 client calls these with ITS OWN context length.
# ---------------------------------------------------------------------------
class TestPureHelpers(unittest.TestCase):
    def test_klabel(self):
        self.assertEqual(cv.klabel(131072), "128K")
        self.assertEqual(cv.klabel(81920), "80K")
        self.assertEqual(cv.klabel(95000), "95000")  # non-multiple stays raw
        self.assertIsNone(cv.klabel(None))

    def test_classify_preset(self):
        # window < held -> too small
        self.assertEqual(cv.classify_preset(65536, 90000, 16384), "too-small")
        # held <= window < held+reserve -> tight (fits, no reserve headroom)
        self.assertEqual(cv.classify_preset(95000, 90000, 16384), "tight")
        # window == held+reserve exactly -> safe
        self.assertEqual(cv.classify_preset(106384, 90000, 16384), "safe")
        # window > held+reserve -> safe
        self.assertEqual(cv.classify_preset(131072, 90000, 16384), "safe")
        # unknown held -> unknown
        self.assertEqual(cv.classify_preset(65536, None, 16384), "unknown")

    def test_min_safe_preset(self):
        P = list(cv.DEFAULT_PRESETS)
        self.assertEqual(cv.min_safe_preset(P, 90000, 16384), 131072)
        self.assertEqual(cv.min_safe_preset(P, 60000, 16384), 81920)
        # needs more than the largest preset -> None
        self.assertIsNone(cv.min_safe_preset(P, 400000, 16384))
        # unknown held -> no recommendation
        self.assertIsNone(cv.min_safe_preset(P, None, 16384))


# ---------------------------------------------------------------------------
# 2) POOL VIEW — prefix-CoW logical demand, completeness, no physical claim.
# ---------------------------------------------------------------------------
class TestPoolView(unittest.TestCase):
    def test_logical_demand_and_configured_capacity(self):
        a = _api([
            {"slot": "0", "held_tokens": 27000, "gone": False},
            {"slot": "1", "held_tokens": 150, "gone": False},
        ], pool_cells=524288)
        p = cv.pool_view(a)
        self.assertEqual(p["capacity"], 524288)
        self.assertIn("configured", p["capacity_basis"])
        self.assertIn("measured", p["held_basis"])
        self.assertEqual(p["held_tokens"], 27150)
        self.assertEqual(p["logical_demand_pct"],
                         round(100.0 * 27150 / 524288, 1))
        # physical occupancy is NOT derived: no authoritative counter exists.
        self.assertIsNone(p["physical_occupancy_pct"])

    def test_prefix_sharing_exceeds_pool(self):
        # 350000 + 330000 = 680000 > 524288: shared prefixes counted per slot.
        a = _api([
            {"slot": "0", "state": "idle", "processing": False,
             "held_tokens": 350000, "gone": False},
            {"slot": "1", "state": "idle", "processing": False,
             "held_tokens": 330000, "gone": False},
        ], pool_cells=524288)
        p = cv.pool_view(a)
        self.assertEqual(p["held_tokens"], 680000)
        self.assertGreater(p["logical_demand_pct"], 100)  # over-subscribed
        self.assertIsNone(p["physical_occupancy_pct"])    # never a physical %
        self.assertIn("reservation", p["held_basis"])
        self.assertIn("prefix", p["held_basis"].lower())

    def test_missing_held_flags_incomplete_not_zero(self):
        # one live slot with no held reading: the aggregate is the KNOWN sum,
        # flagged incomplete, ratio withheld — never zero-padded.
        a = _api([
            {"slot": "0", "held_tokens": 1000, "gone": False},
            {"slot": "1", "processing": True, "held_tokens": None,
             "gone": False},
        ], pool_cells=524288)
        p = cv.pool_view(a)
        self.assertFalse(p["held_complete"])
        self.assertEqual(p["held_tokens"], 1000)          # the known sum
        self.assertEqual(p["held_known_slots"], 1)
        self.assertEqual(p["held_live_slots"], 2)
        self.assertIsNone(p["logical_demand_pct"])        # withheld, not 0
        self.assertIn("not a zero", p["held_basis"])

    def test_zero_held_is_known_not_missing(self):
        # an idle slot that legitimately holds 0 is a reading, not missing.
        a = _api([
            {"slot": "0", "held_tokens": 0, "gone": False},
            {"slot": "1", "held_tokens": 5000, "gone": False},
        ], pool_cells=524288)
        p = cv.pool_view(a)
        self.assertTrue(p["held_complete"])
        self.assertEqual(p["held_tokens"], 5000)
        self.assertIsNotNone(p["logical_demand_pct"])

    def test_gone_slot_excluded_from_pool(self):
        a = _api([
            {"slot": "0", "held_tokens": 80000, "gone": False},
            {"slot": "1", "held_tokens": 12000, "gone": True},  # released
        ], pool_cells=524288)
        p = cv.pool_view(a)
        self.assertEqual(p["held_tokens"], 80000)  # only the live slot counts
        self.assertEqual(p["held_live_slots"], 1)

    def test_no_configured_capacity(self):
        # a server with no pool_cells configured (e.g. a vLLM-style engine with
        # no shared pool): capacity and demand are null, but the measured held
        # is still shown.
        a = _api([{"slot": "0", "held_tokens": 228868, "gone": False}])
        p = cv.pool_view(a)
        self.assertIsNone(p["capacity"])
        self.assertIsNone(p["logical_demand_pct"])
        self.assertEqual(p["held_tokens"], 228868)


# ---------------------------------------------------------------------------
# 3) SESSION VIEW — supplementary held, slot reassignment, no stale recommend.
# ---------------------------------------------------------------------------
class TestSessionView(unittest.TestCase):
    def test_slot_reassignment_is_unattributed(self):
        a = _api([
            {"slot": "0", "held_tokens": 80000, "gone": False},
            {"slot": "1", "held_tokens": 12000, "gone": True},
        ], pool_cells=524288, sessions=[
            {"logical_id": "sessGone", "label": "old", "last_slot": "1",
             "residency": "UNKNOWN"},
            {"logical_id": "sessLive", "label": "cur", "last_slot": "0",
             "residency": "GPU (authoritative: slot active)"},
        ])
        v = cv.ctx_view(a)
        by = {s["id"]: s for s in v["sessions"]}
        gone = by[cv.short_id("sessGone")]
        live = by[cv.short_id("sessLive")]
        self.assertIsNone(gone["held_tokens"])            # no attribution
        self.assertTrue(gone["attribution"].startswith("unattributed"))
        self.assertEqual(live["held_tokens"], 80000)
        self.assertEqual(live["attribution"], "live-slot")

    def test_stale_source_no_recommendation(self):
        # last good reading kept, but a stale source yields no min-safe and no
        # "safe" preset status — a stale held is not evidence of safety.
        a = _api([
            {"slot": "0", "held_tokens": 40000, "gone": False},
        ], pool_cells=524288, qclass="stale", sessions=[
            {"logical_id": "sessA", "label": "my long session", "last_slot": "0",
             "residency": "RAM?"},
        ])
        v = cv.ctx_view(a)
        self.assertFalse(v["fresh"])
        self.assertEqual(v["data_quality"], "stale")
        se = v["sessions"][0]
        self.assertEqual(se["held_tokens"], 40000)        # last reading kept
        self.assertNotIn("min_safe_preset", se)          # no backend recommend
        self.assertNotIn("status_by_preset", se)         # no safe/tight chips

    def test_held_is_supplementary_not_authoritative(self):
        a = _api([{"slot": "0", "held_tokens": 40000, "gone": False}],
                 pool_cells=524288, sessions=[
            {"logical_id": "sessA", "label": "s", "last_slot": "0",
             "residency": "GPU"}])
        se = cv.ctx_view(a)["sessions"][0]
        self.assertIn("supplementary", se["held_basis"])
        self.assertIn("authoritative", se["held_basis"])  # points to Pi

    def test_public_view_has_no_session_block(self):
        # the unauthenticated endpoint uses include_sessions=False.
        a = _api([{"slot": "0", "held_tokens": 40000, "gone": False}],
                 pool_cells=524288, sessions=[
            {"logical_id": "sessA", "label": "s", "last_slot": "0",
             "residency": "GPU"}])
        v = cv.ctx_view(a, include_sessions=False)
        self.assertNotIn("sessions", v)
        # and the full (token-side) view does include them
        self.assertIn("sessions", cv.ctx_view(a))


# ---------------------------------------------------------------------------
# 4) IDENTIFIER DISCLOSURE — /metrics must not leak raw ids / snapshot names.
# ---------------------------------------------------------------------------
class TestNoLeak(unittest.TestCase):
    def test_short_id_is_stable_and_not_the_raw_id(self):
        sid = "RAW-SESSION-SECRET-xyz"
        s = cv.short_id(sid)
        self.assertEqual(len(s), 8)
        self.assertEqual(s, cv.short_id(sid))     # stable
        self.assertNotEqual(s, sid)               # not reversible / not the id
        self.assertIsNone(cv.short_id(None))

    def test_prom_block_no_raw_session_id(self):
        c, now = _fresh_ctx(
            sessions=[("RAW-SESSION-SECRET-xyz", "long one", 0)])
        p = c.prom_block(now)
        self.assertNotIn("RAW-SESSION-SECRET-xyz", p)          # raw id absent
        self.assertIn(cv.short_id("RAW-SESSION-SECRET-xyz"), p)  # short id present
        self.assertIn('hub_ctx_session{server="leak",session="', p)

    def test_prom_block_no_snapshot_filename(self):
        c, now = _fresh_ctx()
        # direct mode names snapshot files by session id; ensure the raw name
        # never reaches /metrics (only an opaque total + count).
        c.snap_files = [
            {"file": "RAW-SESSION-SECRET-xyz.snap", "bytes": 500},
            {"file": "other-snap.dat", "bytes": 300},
        ]
        p = c.prom_block(now)
        self.assertNotIn("RAW-SESSION-SECRET-xyz", p)
        self.assertNotIn("other-snap.dat", p)
        self.assertIn("hub_ctx_snapshot_bytes_total{server=\"leak\"} 800", p)
        self.assertIn("hub_ctx_snapshots_count{server=\"leak\"} 2", p)

    def test_prom_block_has_help_and_type(self):
        c, now = _fresh_ctx()
        p = c.prom_block(now)
        self.assertIn("# HELP hub_ctx_pool_held_tokens", p)
        self.assertIn("# TYPE hub_ctx_pool_logical_demand_pct gauge", p)

    def test_no_utilization_anywhere_in_ctx_block(self):
        # the owner rule: a reservation must never be relabelled utilization.
        c, now = _fresh_ctx(
            slots=[{"slot": 0, "state": "idle", "held_tokens": 100},
                   {"slot": 1, "state": "idle", "held_tokens": 200}])
        for line in c.prom_block(now).splitlines():
            self.assertNotIn("utilization", line)

    def test_logical_demand_metric_not_occupancy(self):
        # the misleading name is gone; the corrected one is present when
        # complete + configured capacity exists.
        c, now = _fresh_ctx(
            pool_cells=524288,
            slots=[{"slot": 0, "state": "idle", "held_tokens": 100},
                   {"slot": 1, "state": "idle", "held_tokens": 200}])
        p = c.prom_block(now)
        self.assertNotIn("hub_ctx_pool_occupancy_pct", p)
        self.assertIn("hub_ctx_pool_logical_demand_pct", p)


# ---------------------------------------------------------------------------
# 5) WIRING REGRESSION — same guard style as test_module_restore.
# ---------------------------------------------------------------------------
class TestAstWiring(unittest.TestCase):
    def test_llmhub_imports_ctx_view(self):
        self.assertTrue(hasattr(hub, "ctxviewmod"))
        self.assertTrue(hasattr(hub.ctxviewmod, "ctx_view"))

    def test_ctx_view_served_in_do_get(self):
        import ast
        with open(os.path.join(HERE, "llm-hub.py")) as f:
            src = f.read()
        tree = ast.parse(src)
        got = False
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == "do_GET":
                seg = ast.get_source_segment(src, node) or ""
                got = '"/api/ctx-view"' in seg
        self.assertTrue(got, "/api/ctx-view must be handled in do_GET")

    def test_prom_block_method_exists(self):
        self.assertTrue(hasattr(ctx.CtxTelemetry, "prom_block"))


# ---------------------------------------------------------------------------
# 6) PROM INTEGRATION — a driven CtxTelemetry emits the corrected series.
# ---------------------------------------------------------------------------
class TestPromIntegration(unittest.TestCase):
    def test_metrics_pool_series(self):
        c, now = _fresh_ctx(
            name="boxX", pool_cells=524288,
            slots=[{"slot": 0, "state": "idle", "held_tokens": 100},
                   {"slot": 1, "state": "idle", "held_tokens": 200}])
        p = c.prom_block(now)
        self.assertIn('hub_ctx_pool_cells{server="boxX"} 524288', p)
        self.assertIn('hub_ctx_slot_held_tokens{server="boxX"', p)
        self.assertIn('hub_ctx_pool_held_tokens{server="boxX"} 300', p)
        # complete + configured -> logical demand ratio present
        self.assertIn('hub_ctx_pool_logical_demand_pct{server="boxX"}', p)

    def test_stale_suppresses_value_series(self):
        c, now = _fresh_ctx(
            name="boxY", pool_cells=524288,
            slots=[{"slot": 0, "state": "idle", "held_tokens": 100}])
        # advance the clock past STALE_AFTER -> value series must be suppressed
        p = c.prom_block(now + 300)
        self.assertNotIn("hub_ctx_pool_held_tokens{server=\"boxY\"}", p)
        self.assertNotIn("hub_ctx_pool_logical_demand_pct{server=\"boxY\"}", p)
        self.assertIn('hub_ctx_source_ok{server="boxY"} 0', p)


if __name__ == "__main__":
    unittest.main()
