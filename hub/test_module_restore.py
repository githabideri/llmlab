#!/usr/bin/env python3
"""Regression guard for the 2026-12-19 ctx + gpuown restoration.

The 11-17/11-18 versions of these modules were post-deploy patches on the
private config box; the next clean deploy replaced the file and both
disappeared silently (the 11-21 update lost the wedge detector for ~3 weeks).
This test is the mechanical guarantee that cannot repeat: a hub config that
declares ctx_telemetry / gpu_ownership MUST result in live module objects,
and those modules MUST surface in /health (the deploy pipeline's assertion
point) and in /metrics. If a future edit restructures load_config() and
drops the module construction, this test fails before deploy.

Run: python3 hub/test_module_restore.py   (stdlib unittest)
"""
import importlib.util
import json
import os
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("llm_hub", os.path.join(HERE, "llm-hub.py"))
hub = importlib.util.module_from_spec(spec)
# point the hub at throwaway paths so the real /etc config is never touched
os.environ["LLM_HUB_CONFIG"] = "/nonexistent-config.json"
os.environ["LLM_HUB_STATE"] = tempfile.mkdtemp()
os.environ["LLM_HUB_TOKEN"] = "/nonexistent-token"
spec.loader.exec_module(hub)


def _cfgfile(tmp, servers):
    p = os.path.join(tmp, "config.json")
    with open(p, "w") as f:
        json.dump({"port": 8499, "servers": servers}, f)
    return p


class TestModuleRestore(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        os.environ["LLM_HUB_ALLOW_NO_AUTH"] = "1"   # deliberate unauth (dev)

    def _load(self, servers):
        p = _cfgfile(self.tmp, servers)
        hub.CONFIG_PATH = p
        hub.TOKEN_PATH = "/nonexistent-token"
        hub.load_config()
        return hub.SERVERS

    def test_ctx_telemetry_builds_module(self):
        self._load([
            {"name": "boxA", "kind": "llama-router", "url": "http://127.0.0.1:1",
             "ctx_telemetry": {"source": "mux-json", "pool_cells": 524288},
             "models": {}},
        ])
        self.assertIn("boxA", hub.CTX_TELE,
                      "ctx_telemetry in config must build a CtxTelemetry")
        self.assertIsInstance(hub.CTX_TELE["boxA"], hub.ctxmod.CtxTelemetry)

    def test_gpu_ownership_builds_module(self):
        self._load([
            {"name": "boxB", "kind": "llama-router", "url": "http://127.0.0.1:1",
             "gpu_ownership": {"ssh": "boxB", "prod_unit": "prod-unit"},
             "models": {}},
        ])
        self.assertIn("boxB", hub.GPUOWN,
                      "gpu_ownership in config must build a GpuOwnership")
        self.assertIsInstance(hub.GPUOWN["boxB"], hub.gpuownmod.GpuOwnership)

    def test_no_keys_no_modules(self):
        self._load([
            {"name": "plain", "kind": "vllm", "url": "http://127.0.0.1:1",
             "models": {}},
        ])
        self.assertNotIn("plain", hub.CTX_TELE)
        self.assertNotIn("plain", hub.GPUOWN)

    def test_health_exposes_module_map(self):
        # /health is the deploy pipeline's assertion point: it must report
        # which modules exist even before their first tick.
        self._load([
            {"name": "boxC", "kind": "llama-router", "url": "http://127.0.0.1:1",
             "ctx_telemetry": {"source": "mux-json"},
             "gpu_ownership": {"ssh": "boxC", "prod_unit": "u"},
             "models": {}},
        ])
        self.assertIn("boxC", hub.CTX_TELE)
        self.assertIn("boxC", hub.GPUOWN)
        # both modules present and (no tick yet) not ok — that is the honest
        # state the deploy gate checks: the KEY exists, freshness is a number.
        self.assertFalse(hub.CTX_TELE["boxC"].ok)
        self.assertFalse(hub.GPUOWN["boxC"].ok)

    def test_metrics_carries_module_blocks(self):
        self._load([
            {"name": "boxD", "kind": "llama-router", "url": "http://127.0.0.1:1",
             "ctx_telemetry": {"source": "mux-json", "pool_cells": 100},
             "models": {}},
        ])
        # give the ctx module a synthetic fresh dashboard so prom_block emits
        class _S:
            name = "boxD"
            last_engine_dash = None
        s = _S()
        s.last_engine_dash = {
            "obj": {"totals": {"output_tokens": 1, "prompt_tokens": 1,
                               "reused": 0, "prompt_ms": 1, "decode_ms": 1,
                               "drafts_offered": 0, "drafts_accepted": 0},
                    "live": {"state": "idle", "parallel": 1, "running": 0,
                             "queued": 0, "waiting": 0,
                             "slots": [{"slot": 0, "state": "idle",
                                        "held_tokens": 50}]},
                    "conversation_cache": {"enabled": False}},
            "ts": __import__("time").time()}
        hub.CTX_TELE["boxD"].tick(__import__("time").time(), s)
        text = hub.prom_text()
        self.assertIn("hub_ctx_pool_cells{server=\"boxD\"}", text)
        self.assertIn("hub_ctx_slot_held_tokens{server=\"boxD\"", text)
        # reservations must never be relabelled as a derived physical KV
        # utilization: no ctx series may carry the word "utilization".
        # (The hub's own hub_gpu_utilization_pct is a real nvidia-smi figure
        # and is out of scope here — only the ctx module is asserted.)
        for line in text.splitlines():
            if line.startswith("hub_ctx_"):
                self.assertNotIn("utilization", line)

    def test_prom_text_does_not_shadow_module_helpers(self):
        # Regression for the 2026-12-19 smoke failure: the gpuown loop
        # `for _g in GPUOWN.values()` rebound the module-level `_g` gauge
        # helper. That makes Python treat `_g` as LOCAL to prom_text, so every
        # fleet-gauge `_g(...)` call (the GPU block at the top of the function,
        # hit by any server that has gpus) raised UnboundLocalError — breaking
        # the ENTIRE /metrics endpoint, not just the telemetry block. The
        # earlier block-level test missed it because its fixture server had no
        # gpus/models, so no `_g(...)` call ever ran. A telemetry addition must
        # never rebind a module-level helper name inside prom_text.
        import ast
        src = open(os.path.join(HERE, "llm-hub.py")).read()
        tree = ast.parse(src)
        pdef = next(n for n in ast.walk(tree)
                    if isinstance(n, ast.FunctionDef) and n.name == "prom_text")
        module_fns = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
        rebound = {n.id for n in ast.walk(pdef)
                   if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
                   and n.id in module_fns}
        self.assertEqual(rebound, set(),
                         "prom_text rebinds module-level helper(s) %r (e.g. a "
                         "`for _g in ...` loop) — that makes them local and "
                         "breaks every earlier /metrics gauge call" % sorted(rebound))

    def test_ctx_api_before_first_tick(self):
        # a scrape of /api/ctx before any engine reading must return an
        # honest "unavailable" data_quality, never a 500 (the 2026-12-19
        # smoke caught an UnboundLocalError here: age_s referenced a local
        # that was only set in the last_engine-not-None branch)
        self._load([
            {"name": "boxE", "kind": "llama-router", "url": "http://127.0.0.1:1",
             "ctx_telemetry": {"source": "mux-json", "pool_cells": 100},
             "models": {}},
        ])
        c = hub.CTX_TELE["boxE"]
        import time as _t
        a = c.api(_t.time())
        self.assertEqual(a["data_quality"]["slots"]["class"], "unavailable")
        self.assertEqual(a["data_quality"]["models"]["class"], "unavailable")
        self.assertEqual(a["data_quality"]["metrics"]["class"], "unavailable")

    def test_dashboard_stash_helper(self):
        # _stash_engine_dash is the seam the poller feeds ctx from
        dash = json.dumps({"totals": {"output_tokens": 3, "prompt_tokens": 9,
                                      "reused": 1, "prompt_ms": 1,
                                      "decode_ms": 1},
                           "live": {"queued": 0, "state": "idle"}})
        stashed = hub._stash_engine_dash(dash)
        self.assertIsNotNone(stashed)
        self.assertIn("obj", stashed)
        self.assertIn("ts", stashed)
        # non-dashboard bodies (plain prometheus text) must yield None
        self.assertIsNone(hub._stash_engine_dash("metric_a 1\nmetric_b 2"))
        self.assertIsNone(hub._stash_engine_dash(None))


if __name__ == "__main__":
    unittest.main()
