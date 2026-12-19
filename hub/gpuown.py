#!/usr/bin/env python3
# gpuown.py — GPU ownership monitor (detect / alert / record ONLY).
#
# Restored 2026-12-19 into the hub source. 2026-11-18 owner decision
# (post-incident, where an on-demand model worker spawned by a mux held a
# box's GPUs for ~9 hours, invisible to the hub, and was the dominant
# contributor to a 13-hour production outage): that class of event becomes
# a first-class, continuously measured state:
#
#   * who is resident on each GPU (PID, model from /proc/PID/cmdline,
#     start time, cgroup line, VRAM per GPU)
#   * what is expected right now: the configured production unit's PID
#     or an armed campaign window (a marker file, e.g. written by a
#     campaign runner before a window)
#
# Verdicts (one per tick):
#   consistent  — every GPU process is the expected production process or
#                 belongs to an armed window
#   mismatch    — an unexpected process holds VRAM (or the production unit
#                 is active but has no GPU process): FIRST-CLASS ALERT,
#                 written to the events file with PID, model, cgroup,
#                 start time, VRAM and the mux's loaded models
#   clean       — no GPU process and nothing expected
#   unknown     — the source did not answer; last good state kept,
#                 staleness exposed (never reported as clean)
#
# Hard rule (owner): no automatic kill, no restarts, no inference
# interaction of any kind. Enforcement during authorized test windows
# stays with the independent recovery supervisor. This module only reads
# (nvidia-smi, /proc, systemctl, a marker file, the mux /v1/models) and
# writes its own state files.
#
# Config (server entry in the hub config; opt-in per server):
#   "gpu_ownership": {
#     "ssh": "<ssh-alias>",              # the box (default: the server name)
#     "prod_unit": "<systemd-unit>",     # the expected production unit
#     "mux_models_url": "http://<mux>/v1/models",  # optional, informational
#     "armed_file": "/var/lib/llama-campaign/ARMED",  # optional marker
#     "expected_models": ["..."]         # optional; resident-model check
#   }
#
# Persistence: /var/lib/llm-hub/gpuown-<name>.json (latest state) and
# /var/lib/llm-hub/gpuown-events.jsonl (append-only event stream).

import json
import os
import subprocess
import time
import urllib.request

STATE_DIR = os.environ.get("LLM_HUB_STATE", "/var/lib/llm-hub")
INTERVAL = 60
STALE_AFTER = 180
DEAD_AFTER = 900
EVENTS = os.path.join(STATE_DIR, "gpuown-events.jsonl")

# One bounded ssh collects everything the verdict needs (batched: the round
# trip dominates, and a wedged box must cost at most one 15 s timeout).
SSH_BATCH = r"""
set -u
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null
pids=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | sort -u)
for p in $pids; do
  cmd=$(tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null | grep -o '\-\-model [^ ]*' | head -1)
  start=$(stat -c %Y /proc/$p 2>/dev/null)
  cg=$(head -1 /proc/$p/cgroup 2>/dev/null)
  echo "PID $p | MODEL=$cmd | START=$start | CG=$cg"
done
echo "PROD $(systemctl show -p MainPID --value __UNIT__ 2>/dev/null) $(systemctl is-active __UNIT__ 2>/dev/null)"
if [ -f __ARMED__ ]; then echo "ARMED $(head -c 120 __ARMED__ | tr '\n' ' ')"; else echo "ARMED none"; fi
"""


def _http_get_json(url, timeout=5):
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return r.status == 200, json.loads(r.read().decode("utf-8", "replace"))
    except Exception as e:
        return False, "%s: %s" % (type(e).__name__, e)


def _bounded_ssh(host, cmd, timeout=15):
    try:
        p = subprocess.run(
            ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8",
             "root@%s" % host, cmd],
            stdin=subprocess.DEVNULL, timeout=timeout,
            capture_output=True, text=True)
        return p.returncode == 0, (p.stdout or "")
    except Exception as e:
        return False, type(e).__name__


class GpuOwnership:
    def __init__(self, server_cfg, state_dir=STATE_DIR):
        self.name = server_cfg["name"]
        self.ct = server_cfg.get("gpu_ownership") or {}
        self.ssh_host = self.ct.get("ssh", self.name)
        self.prod_unit = self.ct.get("prod_unit")
        self.mux_models_url = self.ct.get("mux_models_url")
        self.armed_file = self.ct.get("armed_file",
                                      "/var/lib/llama-campaign/ARMED")
        self.expected_models = self.ct.get("expected_models") or []
        self.state_file = os.path.join(
            state_dir, "gpuown-%s.json" % self.name)
        self.state = {"verdict": "unknown", "since": None, "procs": [],
                      "prod": {}, "armed": None, "mux_models": None,
                      "ts": None, "err": None}
        self._last_tick = 0
        self._last_verdict = None
        self._load()

    def _load(self):
        try:
            d = json.load(open(self.state_file))
            self.state = d
            self._last_verdict = d.get("verdict")
        except Exception:
            pass

    def _save(self):
        try:
            with open(self.state_file, "w") as f:
                json.dump(self.state, f, indent=1)
        except Exception:
            pass

    def _event(self, kind, payload):
        try:
            os.makedirs(STATE_DIR, exist_ok=True)
            with open(EVENTS, "a") as f:
                f.write(json.dumps({"ts": int(time.time()),
                                    "name": self.name, "kind": kind,
                                    **payload}) + "\n")
        except Exception:
            pass

    @property
    def ok(self):
        """fresh: a good tick within STALE_AFTER; the /health gate uses this."""
        ts = self.state.get("ts")
        return bool(ts) and (time.time() - ts) < STALE_AFTER

    def tick(self, now=None):
        now = now or time.time()
        if now - self._last_tick < INTERVAL:
            return
        self._last_tick = now
        batch = SSH_BATCH.replace("__UNIT__", self.prod_unit or "none") \
                         .replace("__ARMED__", self.armed_file)
        ok, out = _bounded_ssh(self.ssh_host, batch)
        if not ok:
            self._set_unavailable("ssh: %s" % out.strip()[:120], now)
            return
        procs, prod, armed = [], {}, None
        for line in out.splitlines():
            if line.startswith("PID "):
                # "PID <p> | MODEL=... | START=... | CG=..." — any field may
                # be empty (a non-llama process has no --model), so parse
                # per-segment instead of assuming a value after every '='
                segs = [s.strip() for s in line[4:].split("|")[1:]]
                parts = {}
                for seg in segs:
                    k, _, v = seg.partition("=")
                    parts[k] = v
                pid = line.split()[1]
                try:
                    start = int(parts.get("START", 0) or 0)
                except ValueError:
                    start = 0
                procs.append({"pid": int(pid) if pid.isdigit() else None,
                              "model": parts.get("MODEL", ""),
                              "start": start,
                              "age_h": round((now - start) / 3600, 2)
                              if start else None,
                              "cgroup": parts.get("CG", "")[:120]})
            elif line.startswith("PROD "):
                bits = line.split()
                prod = {"pid": int(bits[1]) if len(bits) > 1 and bits[1].isdigit()
                        else None,
                        "active": bits[2] if len(bits) > 2 else "?"}
            elif line.startswith("ARMED "):
                armed = "none" if line.strip() == "ARMED none" else line[6:].strip()
        mux_models = None
        if self.mux_models_url:
            mok, mdata = _http_get_json(self.mux_models_url)
            if mok and isinstance(mdata, dict):
                data = mdata.get("data")
                if isinstance(data, list):
                    mux_models = [m.get("id") for m in data
                                  if isinstance(m, dict)]
                elif isinstance(mdata.get("models"), list):
                    mux_models = [m.get("name") for m in mdata["models"]]
        vok, vout = _bounded_ssh(self.ssh_host,
                                 "nvidia-smi --query-gpu=index,memory.used "
                                 "--format=csv,noheader,nounits")
        vram = []
        if vok:
            for line in vout.splitlines():
                b = line.split(",")
                if len(b) == 2 and b[0].strip().isdigit():
                    try:
                        vram.append({"gpu": int(b[0]),
                                     "used_mib": int(b[1].strip())})
                    except ValueError:
                        pass
        # ------------------------------------------------------------------
        # verdict
        # ------------------------------------------------------------------
        verdict, reasons = "consistent", []
        prod_pid = prod.get("pid") if prod.get("active") == "active" else None
        # The production unit's cgroup: systemd places EVERY process of a
        # unit (the MainPID plus any worker it re-execs) under
        # /system.slice/<unit>.service. A Strata engine's GPU worker is a
        # child of the MainPID, not the MainPID itself, so a MainPID-only
        # match false-alarms on a healthy production process. The cgroup is
        # the honest ownership boundary; the MainPID match is kept for the
        # plain single-process case.
        unit_cgroup = self.prod_unit or ""
        if unit_cgroup and not unit_cgroup.endswith(
                (".service", ".timer", ".scope", ".socket", ".slice",
                 ".path", ".target")):
            unit_cgroup += ".service"
        for p in procs:
            cg = p.get("cgroup", "")
            # cgroup v2 line: "0::/system.slice/production-unit.service"
            cgpath = cg.split("::", 1)[1] if "::" in cg else cg
            in_prod = bool(unit_cgroup) and (
                cgpath.endswith("/" + unit_cgroup)
                or ("/system.slice/" + unit_cgroup) in cgpath
                or unit_cgroup in cgpath)
            if p["pid"] == prod_pid or in_prod:
                p["role"] = "expected-production"
                continue
            if armed and armed != "none":
                p["role"] = "expected-campaign-window"
                continue
            p["role"] = "UNEXPECTED"
            verdict = "mismatch"
            reasons.append("pid %s (age %s h) holds VRAM; not the production "
                           "unit and no armed window"
                           % (p["pid"], p.get("age_h")))
            if self.expected_models and p.get("model") and not any(
                    e.lower() in p["model"].lower()
                    for e in self.expected_models):
                reasons.append("resident model %s not in expected %s"
                               % (p.get("model"), self.expected_models))
        if not procs:
            if prod.get("active") == "active":
                verdict = "mismatch"
                reasons.append("production unit active but no GPU process")
            else:
                verdict = "clean"
        if mux_models and verdict == "mismatch":
            reasons.append("mux loaded models: %s" % mux_models)
        since = self.state.get("since") \
            if self._last_verdict == verdict else now
        self.state = {"verdict": verdict, "since": since,
                      "procs": procs, "prod": prod, "armed": armed,
                      "mux_models": mux_models, "vram_mib": vram,
                      "reasons": reasons, "ts": now, "err": None}
        if self._last_verdict is not None and self._last_verdict != verdict:
            self._event("state-change",
                        {"from": self._last_verdict, "to": verdict,
                         "procs": procs, "reasons": reasons,
                         "armed": armed, "mux_models": mux_models})
        if verdict == "mismatch":
            self._event("mismatch", {"procs": procs, "reasons": reasons,
                                     "prod": prod, "mux_models": mux_models})
        self._last_verdict = verdict
        self._save()

    def _set_unavailable(self, err, now):
        self.state["ts"] = self.state.get("ts")
        last = self.state.get("ts") or now
        self.state["stale"] = (now - last) > STALE_AFTER
        self.state["dead"] = (now - last) > DEAD_AFTER
        self.state["err"] = err
        if self.state["dead"] and self._last_verdict != "unknown":
            self._event("source-unavailable", {"err": err,
                                               "age_s": int(now - last)})
            self._last_verdict = "unknown"
            self.state["verdict"] = "unknown"
        elif self.state["stale"] and self._last_verdict != "unknown" \
                and not self.state.get("_stale_flagged"):
            self.state["_stale_flagged"] = True
        elif not self.state["stale"]:
            self.state.pop("_stale_flagged", None)
        self._save()

    def api(self, now=None):
        return dict(self.state, server=self.name,
                    ts=now or time.time())

    def prom_block(self, now):
        v = self.state.get("verdict", "unknown")
        ts = self.state.get("ts")
        age = int(now - ts) if ts else -1
        l = 'name="%s"' % self.name
        return "\n".join([
            '# HELP hub_gpuown_mismatch 1 when an unexpected process holds this server\'s GPUs (or the production unit is active with no GPU process)',
            '# TYPE hub_gpuown_mismatch gauge',
            "hub_gpuown_mismatch{%s} %d" % (l, 1 if v == "mismatch" else 0),
            '# HELP hub_gpuown_staleness_seconds age of the last good gpuown tick (-1 = never ticked; the verdict is unknown, not clean)',
            '# TYPE hub_gpuown_staleness_seconds gauge',
            "hub_gpuown_staleness_seconds{%s} %d" % (l, age),
            "# HELP hub_gpuown_verdict consistent=1, mismatch=1, clean=1 (unknown = source unreachable)",
            "# TYPE hub_gpuown_verdict gauge",
            "hub_gpuown_verdict{%s,verdict=\"%s\"} 1" % (l, v),
        ])
