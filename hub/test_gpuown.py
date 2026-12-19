#!/usr/bin/env python3
"""Unit tests for gpuown.py — the GPU ownership monitor (detect / alert /
record only). Runs a fake bounded-ssh against canned nvidia-smi/systemctl
output and asserts the verdict state machine, event stream, staleness and
the Prometheus block.

Run: python3 hub/test_gpuown.py   (stdlib unittest)
"""
import importlib.util
import json
import os
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("gpuown", os.path.join(HERE, "gpuown.py"))
gpuown = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gpuown)


def _fake_ssh(responses):
    """factory: (ok, out) per call, consumed in order; repeats the last."""
    def fake(host, cmd, timeout=15):
        nonlocal responses
        if not responses:
            return False, "exhausted"
        if len(responses) == 1:
            return responses[0]
        return responses.pop(0)
    return fake


class TestGpuOwnership(unittest.TestCase):

    def setUp(self):
        self.state_dir = tempfile.mkdtemp()
        gpuown.STATE_DIR = self.state_dir
        gpuown.EVENTS = os.path.join(self.state_dir, "events.jsonl")
        self.cfg = {"name": "box", "models": {}, "gpu_ownership": {
            "ssh": "box", "prod_unit": "prod-unit",
            "mux_models_url": None, "armed_file": "/ARMED"}}
        self.m = gpuown.GpuOwnership(self.cfg, state_dir=self.state_dir)
        self.t = 1_000_000.0
        self._orig_ssh, self._orig_http = gpuown._bounded_ssh, gpuown._http_get_json

    def tearDown(self):
        gpuown._bounded_ssh, gpuown._http_get_json = self._orig_ssh, self._orig_http

    def _tick(self, *ssh_responses):
        gpuown._bounded_ssh = _fake_ssh(list(ssh_responses))
        self.m.tick(self.t)
        self.t += 61

    def _batch(self, pid_lines, prod, armed="none"):
        out = "12345, 8000\n"  # raw nvidia-smi csv line (ignored by parser)
        out += "\n".join(pid_lines)
        out += f"\nPROD {prod[0]} {prod[1]}"
        out += f"\nARMED {armed}"
        return True, out

    def test_consistent(self):
        self._tick(self._batch(["PID 42 | MODEL=--model /m.gguf | START=999999 | CG=0::"], (42, "active")),
                   (True, "0, 8000\n1, 7000"))
        s = self.m.api()
        self.assertEqual(s["verdict"], "consistent")
        self.assertEqual(s["procs"][0]["role"], "expected-production")

    def test_mismatch_unexpected_process(self):
        self._tick(self._batch(["PID 42 | MODEL=--model /m.gguf | START=999999 | CG=0::"], (42, "active")),
                   (True, "0, 8000"))   # first: consistent
        self._tick(self._batch(["PID 99 | MODEL=--model /rogue.gguf | START=1 | CG=0::"], (42, "active")),
                   (True, "0, 11000"))  # then: rogue process
        s = self.m.api()
        self.assertEqual(s["verdict"], "mismatch")
        self.assertEqual(s["procs"][0]["role"], "UNEXPECTED")
        with open(gpuown.EVENTS) as f:
            events = [json.loads(l) for l in f]
        kinds = [e["kind"] for e in events]
        self.assertIn("mismatch", kinds)
        self.assertIn("state-change", kinds)   # consistent -> mismatch

    def test_prod_active_no_process(self):
        self._tick(self._batch([], (42, "active")), (True, ""))
        self.assertEqual(self.m.api()["verdict"], "mismatch")

    def test_clean(self):
        self._tick(self._batch([], (0, "inactive")), (True, ""))
        self.assertEqual(self.m.api()["verdict"], "clean")

    def test_armed_window(self):
        self._tick(self._batch(["PID 99 | MODEL=--model /camp.gguf | START=1 | CG=0::"],
                               (42, "active"), armed="campaign X"),
                   (True, "0, 9000"))
        s = self.m.api()
        self.assertEqual(s["verdict"], "consistent")
        self.assertEqual(s["procs"][0]["role"], "expected-campaign-window")

    def test_child_process_in_prod_cgroup(self):
        # a Strata-style engine case: the GPU worker is a CHILD of the unit
        # MainPID (different pid), so a pid-only match false-alarms. The
        # cgroup is the honest ownership boundary: a process inside the
        # production unit's slice is production, whatever its pid.
        self._tick(self._batch(
            ["PID 999 | MODEL= | START=1 | CG=0::/system.slice/prod-unit.service"],
            (42, "active")), (True, "0, 8000"))
        s = self.m.api()
        self.assertEqual(s["verdict"], "consistent")
        self.assertEqual(s["procs"][0]["pid"], 999)
        self.assertEqual(s["procs"][0]["role"], "expected-production")

    def test_process_in_wrong_cgroup(self):
        # a process that is neither the MainPID nor in the prod unit's
        # cgroup is UNEXPECTED even while the prod unit is active
        self._tick(self._batch(
            ["PID 999 | MODEL=--model /rogue.gguf | START=1 | CG=0::/system.slice/rogue.service"],
            (42, "active")), (True, "0, 11000"))
        s = self.m.api()
        self.assertEqual(s["verdict"], "mismatch")
        self.assertEqual(s["procs"][0]["role"], "UNEXPECTED")

    def test_ssh_failure_goes_unknown_not_clean(self):
        self._tick(self._batch([], (0, "inactive")), (True, ""))   # first: clean
        # silence: after STALE_AFTER (180 s) the state is flagged stale but
        # keeps the last good verdict (never reported as fresh clean)
        for _ in range(4):     # 4 x 61 s = 244 s > 180 s
            self._tick((False, "timeout"), (False, "timeout"))
        s = self.m.api()
        self.assertTrue(s["stale"])
        self.assertEqual(s["verdict"], "clean")   # last good kept, flagged
        # past DEAD_AFTER (900 s) the verdict must drop to unknown
        gpuown._bounded_ssh = _fake_ssh([(False, "timeout")] * 40)
        self.m._last_tick = 0
        for _ in range(14):   # another 14 x 61 s
            self.m.tick(self.t)
            self.t += 61
        s = self.m.api()
        self.assertEqual(s["verdict"], "unknown")
        self.assertTrue(s["dead"])
        with open(gpuown.EVENTS) as f:
            events = [json.loads(l) for l in f]
        self.assertIn("source-unavailable", [e["kind"] for e in events])

    def test_prom_block(self):
        self._tick(self._batch(["PID 99 | MODEL= | START=1 | CG="], (42, "active")),
                   (True, "0, 11000"))
        p = self.m.prom_block(self.t)
        self.assertIn('hub_gpuown_mismatch{name="box"} 1', p)
        self.assertIn('hub_gpuown_verdict{name="box",verdict="mismatch"} 1', p)
        self.assertIn('hub_gpuown_staleness_seconds{name="box"} 61', p)   # one tick old

    def test_interval_throttle(self):
        calls = []
        def counting(host, cmd, timeout=15):
            calls.append(1)
            return (True, "0, 100")
        gpuown._bounded_ssh = counting
        self.m.tick(self.t)            # batch + vram = 2 ssh
        self.assertEqual(len(calls), 2)
        self.m.tick(self.t + 5)        # inside the 60 s interval: no ssh
        self.assertEqual(len(calls), 2)
        self.m.tick(self.t + 61)
        self.assertEqual(len(calls), 4)


if __name__ == "__main__":
    unittest.main()
