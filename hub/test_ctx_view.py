#!/usr/bin/env python3
"""Tests for the read-only context / shared-KV-pool VIEW (hub/ctx_view.py),
the Phase 1 of the 2026-12-19 pi-web context work.

The view is pure computation over ctx.CtxTelemetry.api() output. The tests
cover the arithmetic (min-safe-preset, preset classification, pool occupancy),
the honesty rules (configured-vs-measured labelling; no raw fingerprints leak;
no "utilization" relabelling of reservations), and the wiring regression
(the /api/ctx-view route must stay in do_GET, like the module-restore guard
does for /health).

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


def _mux_api(servers):
    p = os.path.join(tempfile.mkdtemp(), "config.json")
    with open(p, "w") as f:
        json.dump({"port": 8499, "servers": servers}, f)
    hub.CONFIG_PATH = p
    hub.TOKEN_PATH = "/nonexistent-token"
    hub.load_config()


def _fresh_dash(held_by_slot):
    """A minimal fresh mux-json dashboard: one live slot per held value."""
    return {
        "obj": {"totals": {"output_tokens": 1, "prompt_tokens": 1, "reused": 0,
                           "prompt_ms": 1, "decode_ms": 1,
                           "drafts_offered": 0, "drafts_accepted": 0},
                "live": {"state": "idle", "parallel": 4, "running": 0,
                         "queued": 0, "waiting": 0,
                         "slots": [{"slot": i, "state": "idle",
                                    "held_tokens": h}
                                   for i, h in enumerate(held_by_slot)]},
                "conversation_cache": {"enabled": False}},
        "ts": time.time(),
    }


def _class_dash(name):
    class _S:
        last_engine_dash = None
    _S.name = name
    return _S()


class TestPresetArithmetic(unittest.TestCase):

    def test_klabel(self):
        self.assertEqual(cv.klabel(65536), "64K")
        self.assertEqual(cv.klabel(131072), "128K")
        self.assertEqual(cv.klabel(95000), "95000")
        self.assertIsNone(cv.klabel(None))

    def test_classify(self):
        # held=90000, reserve=16384 -> need 106384
        self.assertEqual(cv.classify_preset(65536, 90000, 16384), cv.P_SMALL)
        self.assertEqual(cv.classify_preset(95000, 90000, 16384), cv.P_TIGHT)
        self.assertEqual(cv.classify_preset(110000, 90000, 16384), cv.P_SAFE)
        self.assertEqual(cv.classify_preset(90000, 90000, 16384), cv.P_TIGHT)  # boundary
        self.assertIsNone(None)
        self.assertEqual(cv.classify_preset(128, None, 16384), cv.P_UNKNOWN)

    def test_min_safe(self):
        # 27000 + 16384 = 43384 -> smallest preset >= that is 64K (65536)
        self.assertEqual(cv.min_safe_preset(list(cv.DEFAULT_PRESETS), 27000, 16384), 65536)
        # 90000 + 16384 = 106384 -> 128K (131072)
        self.assertEqual(cv.min_safe_preset(list(cv.DEFAULT_PRESETS), 90000, 16384), 131072)
        # exceeds the largest preset -> None
        self.assertIsNone(cv.min_safe_preset(list(cv.DEFAULT_PRESETS), 400000, 16384))
        # unavailable held -> None
        self.assertIsNone(cv.min_safe_preset(list(cv.DEFAULT_PRESETS), None, 16384))

    def test_short_id(self):
        self.assertEqual(len(cv.short_id("sessA")), 8)
        self.assertEqual(cv.short_id("sessA"), cv.short_id("sessA"))
        self.assertNotEqual(cv.short_id("a"), cv.short_id("b"))
        self.assertIsNone(cv.short_id(None))


class TestPoolAndSessionView(unittest.TestCase):

    def _api(self):
        return {
            "server": "box", "ts": 1000.0, "source": "mux-json",
            "config": {"source": "mux-json", "pool_cells": 524288},
            "data_quality": {"slots": {"class": "authoritative"}},
            "slots": [
                {"slot": "0", "state": "idle", "held_tokens": 27000, "gone": False},
                {"slot": "1", "state": "idle", "held_tokens": 150, "gone": False},
                {"slot": "2", "state": "idle", "held_tokens": 90000, "gone": True},
            ],
            "sessions": [
                {"logical_id": "A", "label": "long", "last_slot": "0",
                 "residency": "GPU (x)", "fingerprint": "SECRET-DO-NOT-LEAK"},
                {"logical_id": "B", "label": None, "last_slot": None,
                 "residency": "UNKNOWN", "fingerprint": "SECRET-2"},
            ],
        }

    def test_pool_occupancy_is_configured_estimate(self):
        p = cv.pool_view(self._api())
        # only the two non-gone slots count as live held
        self.assertEqual(p["held_tokens"], 27150)
        self.assertEqual(p["capacity"], 524288)
        self.assertEqual(p["occupancy_pct"], round(100.0 * 27150 / 524288, 1))
        # honesty: capacity is CONFIGURED, held is MEASURED, occupancy is an
        # estimate against configured capacity
        self.assertEqual(p["capacity_basis"], "configured")
        self.assertEqual(p["held_basis"], "measured")
        self.assertEqual(p["occupancy_basis"], "configured-capacity estimate")
        self.assertEqual([s["gone"] for s in p["slots"]], [False, False, True])

    def test_pool_without_capacity(self):
        api = self._api()
        api["config"]["pool_cells"] = None
        p = cv.pool_view(api)
        self.assertIsNone(p["occupancy_pct"])
        self.assertEqual(p["held_tokens"], 27150)

    def test_session_min_safe_and_presets(self):
        v = cv.ctx_view(self._api(), list(cv.DEFAULT_PRESETS), cv.DEFAULT_RESERVE)
        a = [s for s in v["sessions"] if s["label"] == "long"][0]
        self.assertEqual(a["held_tokens"], 27000)
        self.assertEqual(a["min_safe_preset"], 65536)
        self.assertEqual(a["min_safe_preset_label"], "64K")
        self.assertEqual(a["presets"]["64K"], cv.P_SAFE)
        # B has no slot -> unknown everywhere
        b = [s for s in v["sessions"] if s["id"] == cv.short_id("B")][0]
        self.assertIsNone(b["held_tokens"])
        self.assertIsNone(b["min_safe_preset"])
        self.assertTrue(all(x == cv.P_UNKNOWN for x in b["presets"].values()))
        # ordered largest held first (None held sorts last, matching the
        # module's `-(held or 0)` key)
        helds = [s["held_tokens"] for s in v["sessions"]]
        self.assertEqual(helds, sorted(helds, key=lambda x: -(x or 0)))

    def test_no_fingerprint_leak(self):
        # the view is served unauthenticated; it must never carry the raw
        # session fingerprint or logical id (only a short hash).
        v = cv.ctx_view(self._api(), list(cv.DEFAULT_PRESETS), cv.DEFAULT_RESERVE)
        blob = json.dumps(v)
        self.assertNotIn("SECRET-DO-NOT-LEAK", blob)
        self.assertNotIn("SECRET-2", blob)
        self.assertNotIn('"A"', blob)   # raw logical id must not appear
        self.assertNotIn("fingerprint", blob)

    def test_quality_propagates(self):
        api = self._api()
        api["data_quality"] = {"slots": {"class": "stale", "age_s": 99}}
        v = cv.ctx_view(api)
        self.assertEqual(v["data_quality"], "stale")


class TestWiring(unittest.TestCase):

    def test_route_present_in_do_get(self):
        # regression guard: the route must stay in the GET dispatcher (the
        # ctx-view endpoint is the point the client / Grafana consume).
        import ast
        src = open(os.path.join(HERE, "llm-hub.py")).read()
        tree = ast.parse(src)
        got = False
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == "do_GET":
                seg = ast.get_source_segment(src, node) or ""
                got = '"/api/ctx-view"' in seg
        self.assertTrue(got, "/api/ctx-view must be handled in do_GET")

    def test_metrics_carries_pool_gauge(self):
        # after a fresh mux tick the pool aggregate series must be emitted
        _mux_api([
            {"name": "boxE", "kind": "llama-router", "url": "http://127.0.0.1:1",
             "ctx_telemetry": {"source": "mux-json", "pool_cells": 524288},
             "models": {}},
        ])
        s = _class_dash("boxE")
        s.last_engine_dash = _fresh_dash([100000, 20000, 0, 0])
        hub.CTX_TELE["boxE"].tick(time.time(), s)
        text = hub.prom_text()
        self.assertIn("hub_ctx_pool_held_tokens{server=\"boxE\"}", text)
        self.assertIn("hub_ctx_pool_occupancy_pct{server=\"boxE\"}", text)
        # and the honest-stale rule still holds: no ctx series says
        # "utilization" (reservations are never relabelled as physical KV use)
        for line in text.splitlines():
            if line.startswith("hub_ctx_"):
                self.assertNotIn("utilization", line)


if __name__ == "__main__":
    unittest.main(verbosity=2)
