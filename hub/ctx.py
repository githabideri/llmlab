#!/usr/bin/env python3
# ctx.py — per-engine context & cache telemetry (read-only visibility).
#
# Restored 2026-12-19 into the hub source from the 2026-11-17 corrective
# mission (where it had lived as a post-deploy patch on the private config
# box and was silently lost by the next clean deploy). The 11-17 version
# was built for one llama.cpp engine (direct /slots polling + an SSH
# snapshot directory). That engine is a rollback profile now, and the
# current fleet's engines are Strata builds whose /metrics is a JSON
# dashboard the hub already polls through the mux — so the module now has
# two source modes and no data path of its own where one is not needed:
#
#   source: "mux-json"  (default)
#       Zero additional network access. The hub's existing /metrics poll
#       of the mux returns the engine's JSON dashboard for Strata engines;
#       the hub hands the already-fetched document to this module.
#
#   source: "direct"
#       The 11-17 behaviour, kept for engines the hub does not front with
#       a dashboard (plain llama.cpp with a native /slots endpoint, e.g.
#       a rollback profile re-enabled out of band): a bounded direct poll
#       of /v1/models, /slots, /metrics plus an optional bounded SSH for a
#       snapshot directory (disk tier of a RAM cache).
#
# Hard rules (owner decisions 2026-11-17 / 2026-12-19):
#   * read-only. The module only reads engine endpoints and its own state
#     files. It never proxies, saves, restores, evicts, loads or kills.
#   * honest numbers. Every reading carries a class:
#       authoritative — read this tick
#       stale         — last good value + age (value series are SUPPRESSED
#                       while stale, exactly like the hub's GPU series: a
#                       frozen number must never masquerade as current)
#       unavailable   — source silent too long; last value kept in the API
#                       detail but never emitted as a fresh gauge
#     Missing data is never substituted with zero.
#   * reservations are not occupancy. The per-slot "held tokens" a Strata
#     slot reports is a LOGICAL reservation (prefix copy-on-write lets
#     several slots share the physical pool pages), and the sum over
#     slots can exceed the physical pool capacity. The module therefore
#     emits held tokens under that name only; it does not derive any
#     "physical KV utilization" ratio from them. vLLM's physical pool
#     occupancy is the hub's own hub_model_kv_* series and stays so.
#
# Config (server entry in the hub config; opt-in per server):
#   "ctx_telemetry": {
#     "source": "mux-json",              # or "direct"
#     "pool_cells": 524288,              # optional; CONFIGURED shared-KV
#                                        # capacity (tokens/cells) for
#                                        # display; the engine does not
#                                        # report it, so it is labelled as
#                                        # configured, never measured
#     "direct_url": "http://<engine>",   # direct mode: the engine itself
#     "snapshot_dir": "/var/lib/llama-slots",  # direct mode, optional:
#     "ssh": "<ssh-alias>",              #   disk-tier listing via bounded ssh
#     "kv_type": "q4_0/q4_0",            # display metadata, optional
#     "cache_ram_mib": 8192,             # display metadata, optional
#     "slots_cap": 245000                # display metadata, optional
#   }
#
# Persistence: /var/lib/llm-hub/ctx-<name>.json (and ctx-sessions-<name>.json
# for the session registry) survive hub restarts; the tick self-heals.

import hashlib
import json
import os
import subprocess
import time
import urllib.request
import urllib.error


def _short_id(value):
    """Non-reversible 8-hex id (first 8 of sha256). Used for Prometheus labels
    so a raw session logical_id / fingerprint never appears in the
    unauthenticated /metrics exposition. Mirrors ctx_view.short_id (kept
    local so this module stays import-self-contained)."""
    if value is None:
        return "unknown"
    return hashlib.sha256(str(value).encode()).hexdigest()[:8]


# Exposition contract (TYPE + HELP) for every hub_ctx_* series this module
# emits, so the /metrics block is self-documenting. The key correction from the
# 2026-12-19 review: the per-slot held and the pool aggregate are a LOGICAL
# reservation (prefix CoW), not a physical occupancy; physical occupancy is not
# available from this engine. No raw session id or snapshot file name appears in
# any label (the endpoint is unauthenticated).
_CTX_META = {
    "hub_ctx_source_ok": ("gauge", "1 = the ctx source returned a reading this tick."),
    "hub_ctx_source_age_s": ("gauge", "Seconds since the last engine reading (negative = never)."),
    "hub_ctx_pool_cells": ("gauge", "CONFIGURED shared-KV pool capacity in tokens/cells; the engine does not report it, so this is a configured value, not a measurement."),
    "hub_ctx_slot_held_tokens": ("gauge", "Per-slot LOGICAL held reservation (prefix CoW): a point-in-time snapshot of the context a slot's conversation has reserved. A running slot's live context is held + generated; the in-flight part is not in this number."),
    "hub_ctx_slot_state": ("gauge", "1 = slot present in this reading, labelled by state."),
    "hub_ctx_slot_no_progress_s": ("gauge", "Seconds of silence in the slot's progress counter for its current phase."),
    "hub_ctx_slot_stall_suspicion": ("gauge", "1 = phase silence exceeded the size-aware threshold (a wedged prefill/decode); a detector flag, not a rate."),
    "hub_ctx_slot_tokens": ("gauge", "direct mode only: native /slots progress counters (processed/total/cache)."),
    "hub_ctx_running": ("gauge", "Requests currently running in the engine."),
    "hub_ctx_parallel": ("gauge", "Engine parallelism."),
    "hub_ctx_queued": ("gauge", "Requests queued, not yet started."),
    "hub_ctx_waiting": ("gauge", "Requests waiting on a slot."),
    "hub_ctx_parked_slots": ("gauge", "Conversation-cache slots parked (evicted to RAM, not the pool)."),
    "hub_ctx_parked_bytes": ("gauge", "Bytes held by parked conversation-cache slots."),
    "hub_ctx_pool_held_tokens": ("gauge", "LOGICAL DEMAND: sum of per-slot held across live slots. Under prefix copy-on-write this can EXCEED the configured pool (shared pages counted per slot); it is not a physical occupancy. Summed only over slots that report a held reading (a missing held is not a zero)."),
    "hub_ctx_pool_logical_demand_pct": ("gauge", "logical demand / configured pool, in percent; may exceed 100 under prefix sharing. Emitted only while the source is fresh and every live slot is complete. NOT a physical occupancy."),
    "hub_ctx_engine_counter": ("gauge", "Engine lifetime counters (per name)."),
    "hub_ctx_engine_counter_delta": ("gauge", "Engine counter growth since the last poll."),
    "hub_ctx_snapshot_bytes_total": ("gauge", "direct mode: total bytes in the snapshot directory. File names carry session ids and are NOT exported, only this opaque total."),
    "hub_ctx_snapshots_count": ("gauge", "direct mode: number of snapshot files."),
    "hub_ctx_session": ("gauge", "1 = a registered session, labelled by a NON-REVERSIBLE short id (never the raw logical_id/fingerprint) plus a residency word."),
}

STATE_DIR = os.environ.get("LLM_HUB_STATE", "/var/lib/llm-hub")

STALE_AFTER = 60          # a source older than this is "stale"
DEAD_AFTER = 300          # older than this is "unavailable" (last value kept)
SNAP_INTERVAL = 60        # direct mode: snapshot-dir re-poll period
DIRECT_INTERVAL = 20      # direct mode: endpoint re-poll period (the hub
                          # tick rides on its own 2 s loop; this keeps a
                          # direct engine from being hammered)
STALL_PREFILL_S = 120     # phase-aware stall thresholds, size-aware on
                          # large prefills (a healthy 167K cold prefill
                          # advances every poll; the threshold never sits
                          # below the measured duration of the largest
                          # healthy prefill on a class of box)
STALL_DECODE_S = 30       # decode shows progress every poll; silence = wedge
STALL_IDLE_S = 0          # idle slots: no stall concept


def _http_get_json(url, timeout=5):
    """(ok, data_or_err). Never raises, never waits longer than timeout."""
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return r.status == 200, json.loads(r.read().decode("utf-8", "replace"))
    except urllib.error.HTTPError as e:
        return e.status == 200, f"HTTP {e.code}"
    except Exception as e:
        return False, f"{type(e).__name__}: {e}"


def _http_get_text(url, timeout=5):
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return r.status == 200, r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return e.status == 200, f"HTTP {e.code}"
    except Exception as e:
        return False, f"{type(e).__name__}: {e}"


def _bounded_ssh(host, cmd, timeout=15):
    """(ok, stdout). Bounded, batch-mode; a failure is a data point, not a crash."""
    try:
        p = subprocess.run(
            ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8",
             f"root@{host}", cmd],
            stdin=subprocess.DEVNULL, timeout=timeout,
            capture_output=True, text=True)
        return p.returncode == 0, (p.stdout or "")
    except subprocess.TimeoutExpired:
        return False, "timeout"
    except Exception as e:
        return False, f"{type(e).__name__}"


def _is_dashboard(obj):
    """True when a JSON body is an engine metrics dashboard (Strata serve)."""
    if not isinstance(obj, dict):
        return False
    t = obj.get("totals")
    return isinstance(t, dict) and t.get("output_tokens") is not None \
        and isinstance(obj.get("live"), dict)


class CtxTelemetry:
    def __init__(self, server_cfg, state_dir=STATE_DIR):
        self.name = server_cfg["name"]
        self.ct = server_cfg.get("ctx_telemetry") or {}
        self.source = self.ct.get("source", "mux-json")
        self.direct = self.ct.get("direct_url")
        self.sidecar_url = server_cfg.get("sidecar")
        self.snap_dir = self.ct.get("snapshot_dir")
        self.ssh_host = self.ct.get("ssh")
        self.kv_type = self.ct.get("kv_type")
        self.cache_ram_mib = self.ct.get("cache_ram_mib")
        self.slots_cap = self.ct.get("slots_cap")
        self.pool_cells = self.ct.get("pool_cells")
        self.cfg_models = server_cfg.get("models", {})
        # every prom/health-visible field is initialised up front so a scrape
        # before the first tick emits an honest "unavailable", never an
        # AttributeError (the poller must never crash on a pre-tick read)
        self.src_class = "unavailable"
        self.src_age = 0
        self.state_file = os.path.join(
            state_dir, f"ctx-{self.name}.json")
        self.sessions_file = os.path.join(
            state_dir, f"ctx-sessions-{self.name}.json")

        self.last_engine = None        # last good engine/dashboard reading
        self.last_snap = None
        self.last_sidecar = None
        self.last_err = {}
        self.counters = {}             # direct mode: engine /metrics counters
        self.slot_hist = {}            # slot -> progress/stall state
        self.sessions = {}             # logical_id -> registry entry
        self.live_summary = None       # mux-json: last raw live/conv-cache
        self.snap_files = None
        self._last_direct_tick = 0
        self._last_snap_tick = 0
        self._last_sidecar_tick = 0
        self._load_state()
        self._load_sessions()

    # -- persistence ---------------------------------------------------------
    def _load_state(self):
        try:
            with open(self.state_file) as f:
                d = json.load(f)
            self.slot_hist = d.get("slot_hist", {})
            self.counters = d.get("counters", {})
            self.last_engine = d.get("last_engine")
            self.last_snap = d.get("last_snap")
            self.live_summary = d.get("live_summary")
        except Exception:
            pass

    def _save_state(self):
        try:
            os.makedirs(STATE_DIR, exist_ok=True)
            with open(self.state_file, "w") as f:
                json.dump({
                    "slot_hist": self.slot_hist,
                    "counters": self.counters,
                    "last_engine": self.last_engine,
                    "last_snap": self.last_snap,
                    "live_summary": self.live_summary,
                }, f)
        except Exception:
            pass

    def _load_sessions(self):
        try:
            with open(self.sessions_file) as f:
                self.sessions = json.load(f)
        except Exception:
            self.sessions = {}

    def _save_sessions(self):
        try:
            with open(self.sessions_file, "w") as f:
                json.dump(self.sessions, f, indent=1)
        except Exception:
            pass

    # -- tick (called by the hub poller, every hub tick) ---------------------
    def tick(self, now, server=None):
        if self.source == "mux-json":
            if server is not None and getattr(server, "last_engine_dash", None):
                d = server.last_engine_dash
                if now - (d.get("ts") or 0) <= 10:      # a fresh document
                    self._ingest_dashboard(d["obj"], now)
            self._age_check(now)
        else:  # direct
            if self.direct and now - self._last_direct_tick >= DIRECT_INTERVAL:
                self._last_direct_tick = now
                self._poll_direct(now)
            if self.ssh_host and self.snap_dir \
                    and now - self._last_snap_tick >= SNAP_INTERVAL:
                self._last_snap_tick = now
                self._poll_snapshots(now)
            if self.sidecar_url \
                    and now - self._last_sidecar_tick >= DIRECT_INTERVAL:
                self._last_sidecar_tick = now
                ok, d = _http_get_json(self.sidecar_url)
                if ok and isinstance(d, dict):
                    self.last_sidecar = {"gpus": d.get("gpus", []),
                                         "ts": now, "class": "authoritative"}
                elif self.last_sidecar and now - self.last_sidecar["ts"] < DEAD_AFTER:
                    self.last_sidecar["class"] = "stale"
                else:
                    self.last_sidecar = {"gpus": [], "class": "unavailable",
                                         "error": str(d)}
            self._age_check(now)
        self._update_sessions(now)
        self._save_state()

    # -- source freshness ------------------------------------------------------
    def _age_check(self, now):
        """Re-classify the last good reading as authoritative/stale/unavailable."""
        if self.last_engine is None:
            return
        age = now - self.last_engine
        self.src_class = (
            "authoritative" if age < 10 else
            "stale" if age < DEAD_AFTER else "unavailable")
        self.src_age = int(age)
        if self.src_class == "stale" and not self.last_err.get("dashboard"):
            self.last_err["dashboard"] = "source not answering"

    @property
    def ok(self):
        # source-mode independent: authoritative = a reading fetched within
        # the freshness bound. _age_check keeps self.src_class in step for
        # the data_quality display; this derives straight from last_engine
        # so a direct-mode server (whose _age_check path differs) cannot
        # leave the flag unset.
        return self.last_engine is not None and (time.time() - self.last_engine) < 10

    def _quality(self, name, ok, data, now):
        """class of a direct source reading: authoritative / stale / unavailable."""
        if ok:
            return {"class": "authoritative", "ts": now}
        if self.last_engine and now - self.last_engine < DEAD_AFTER:
            return {"class": "stale", "ts": self.last_engine,
                    "age_s": int(now - self.last_engine), "error": str(data)}
        return {"class": "unavailable", "ts": None, "error": str(data)}

    # -- mux-json ingestion ----------------------------------------------------
    def _ingest_dashboard(self, obj, now):
        self.last_engine = now
        self.last_err = {}
        live = obj.get("live") or {}
        cc = obj.get("conversation_cache") or {}
        self.live_summary = {
            "state": live.get("state"),
            "parallel": live.get("parallel"),
            "running": live.get("running"),
            "queued": live.get("queued"),
            "waiting": live.get("waiting"),
            "outside_slots": live.get("outside_slots"),
            "prompt_total": live.get("prompt_tokens"),
            "prompt_read": live.get("prompt_read"),
            "conv_parked": cc.get("parked") if cc.get("enabled") else 0,
            "conv_bytes": cc.get("bytes") if cc.get("enabled") else 0,
            "conv_slots": cc.get("slots") if cc.get("enabled") else 0,
        }
        for sl in live.get("slots") or []:
            sid = str(sl.get("slot"))
            state = sl.get("state") or "idle"
            h = self.slot_hist.get(sid) or {}
            if state == "idle":
                # idle slot: held_tokens is the logical reservation (cached
                # prefixes included); no progress concept
                h = {"task": sid, "phase": "idle", "processing": False,
                     "held": sl.get("held_tokens") or 0, "prompt_total": None,
                     "prompt_read": None, "generated": None,
                     "no_progress_s": 0, "stall": False, "ts": now}
            else:
                phase = "prefill" if state == "reading" else "decode"
                total = sl.get("prompt_tokens")
                # progress: the engine puts the in-flight request's counters
                # on the top-level live object. 0.1.84 exposes prompt_read
                # (prefill) and generated (decode); 0.1.62 exposed neither
                # while reading, only elapsed_s — so progress may be absent.
                if phase == "prefill":
                    prog = live.get("prompt_read")
                else:
                    prog = live.get("generated")
                if h.get("phase") != phase:
                    # new task on this slot: reset the progress baseline
                    h = {"task": sid, "phase": phase, "processing": True,
                         "held": sl.get("held_tokens"),
                         "prompt_total": total,
                         "prompt_read": prog if phase == "prefill" else None,
                         "generated": prog if phase == "decode" else None,
                         "elapsed": sl.get("elapsed_s"),
                         "no_progress_s": 0, "stall": False, "ts": now,
                         "prog_seen": prog is not None,
                         "stall_basis": None}
                else:
                    prev = h.get("prompt_read") if phase == "prefill" \
                        else h.get("generated")
                    if prog is not None:
                        h["prog_seen"] = True
                        if prog == prev:
                            h["no_progress_s"] = \
                                int(now - (h.get("ts") or now))
                        else:   # advanced: restart the silence clock
                            h["no_progress_s"] = 0
                            h["ts"] = now
                    elif h.get("prog_seen") is False:
                        # no numeric progress field exists on this engine:
                        # the fallback is an expected-duration bound (see
                        # stall below); elapsed_s grows while wedged, so it
                        # is a clock, not a progress source
                        h["no_progress_s"] = \
                            int(now - (h.get("ts") or now))
                h.update({"prompt_read": prog if phase == "prefill"
                          else h.get("prompt_read"),
                          "generated": prog if phase == "decode"
                          else h.get("generated"),
                          "elapsed": sl.get("elapsed_s") or h.get("elapsed"),
                          "slot_state": state})
                # stall: size-aware. With a progress counter the threshold
                # is the silence bound (a healthy 167K cold prefill advanced
                # every poll, ~315 t/s, 531 s measured); without one it is
                # an EXPECTED-DURATION bound at a conservative floor rate
                # (100 t/s + 120 s grace) — slower to fire, but the 11-17
                # incident (8h42m of a wedged prefill) is caught either way.
                if phase == "prefill":
                    if h.get("prog_seen"):
                        thr = max(STALL_PREFILL_S, int((total or 0) / 200) + 60)
                        basis = "progress-silence"
                    else:
                        thr = max(STALL_PREFILL_S, int((total or 0) / 100) + 120)
                        basis = "expected-duration (estimated: no progress"
                        " counter on this engine)"
                elif phase == "decode":
                    thr = STALL_DECODE_S if h.get("prog_seen") else 0
                    basis = "progress-silence"
                else:
                    thr = 0
                    basis = None
                h["stall_threshold_s"] = thr
                h["stall_basis"] = basis
                h["stall"] = bool(thr and h.get("no_progress_s", 0) >= thr)
            self.slot_hist[sid] = h
        for sid in list(self.slot_hist):
            if sid not in {str(s.get("slot")) for s in live.get("slots") or []}:
                h = self.slot_hist[sid]
                h["gone_ts"] = h.get("gone_ts", now)
                if now - h["gone_ts"] > 600:
                    del self.slot_hist[sid]
            else:
                self.slot_hist[sid].pop("gone_ts", None)

    # -- direct ingestion (11-17 behaviour, kept for rollback engines) --------
    def _poll_direct(self, now):
        ok_m, m = _http_get_json(f"{self.direct}/v1/models")
        self.src_models = self._quality("models", ok_m, m, now)
        ok_s, s = _http_get_json(f"{self.direct}/slots")
        self.src_slots = self._quality("slots", ok_s, s, now)
        ok_mt, mt = _http_get_text(f"{self.direct}/metrics")
        self.src_metrics = self._quality("metrics", ok_mt, mt, now)
        if ok_m or ok_s or ok_mt:
            self.last_engine = now
        self.last_err = {k: v.get("error") for k, v in
                         (("models", getattr(self, "src_models", None)),
                          ("slots", getattr(self, "src_slots", None)),
                          ("metrics", getattr(self, "src_metrics", None)))
                         if v and v.get("error")}
        if ok_s and isinstance(s, list):
            self._ingest_slots(s, now)
        if ok_mt and isinstance(mt, str):
            self._ingest_metrics(mt)

    def _ingest_slots(self, slots, now):
        seen = set()
        for sl in slots:
            sid = str(sl.get("id"))
            seen.add(sid)
            processing = bool(sl.get("is_processing"))
            total = sl.get("n_prompt_tokens", 0)
            processed = sl.get("n_prompt_tokens_processed", 0)
            cache = sl.get("n_prompt_tokens_cache", 0)
            h = self.slot_hist.get(sid) or {}
            if h.get("task") != sl.get("id_task"):
                h = {"task": sl.get("id_task"), "processed": processed,
                     "total": total, "cache": cache, "ts": now,
                     "phase": "prefill", "stall": False,
                     "no_progress_s": 0}
            else:
                advanced = (processed != h.get("processed")
                            or total != h.get("total"))
                if processing and not advanced:
                    h["no_progress_s"] = int(now - h.get("ts", now))
                elif advanced:
                    h["no_progress_s"] = 0
                    h["ts"] = now
            h.update({"processed": processed, "total": total, "cache": cache,
                     "processing": processing,
                     "phase": ("decode" if (processing and processed >= total)
                               else ("prefill" if processing else "idle"))})
            if h["phase"] == "prefill":
                thr = max(STALL_PREFILL_S, int(total / 200) + 60)
            elif h["phase"] == "decode":
                thr = STALL_DECODE_S
            else:
                thr = STALL_IDLE_S
            h["stall"] = bool(processing and thr and h["no_progress_s"] >= thr)
            h["stall_threshold_s"] = thr
            h["stall_basis"] = "progress-silence"
            self.slot_hist[sid] = h
        for sid in list(self.slot_hist):
            if sid not in seen:
                h = self.slot_hist[sid]
                h["gone_ts"] = h.get("gone_ts", now)
                if now - h["gone_ts"] > 600:
                    del self.slot_hist[sid]

    def _ingest_metrics(self, text):
        c = {}
        for line in text.splitlines():
            if line.startswith("#") or not line.strip():
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            if parts[0] in ("llamacpp:prompt_tokens_cached_total",
                            "llamacpp:prompt_tokens_total",
                            "llamacpp:completion_tokens_total"):
                try:
                    c[parts[0]] = float(parts[1])
                except ValueError:
                    pass
        for k, v in c.items():
            prev = (self.counters.get(k) or {}).get("v")
            self.counters[k] = {"v": v, "prev": prev,
                                "ts": time.time(),
                                "delta": (v - prev) if prev is not None else 0}

    def _poll_snapshots(self, now):
        ok, out = _bounded_ssh(
            self.ssh_host,
            f'ls -l {self.snap_dir}/*.bin 2>/dev/null | '
            'awk "{print \\$5, \\$9}" ; echo ---; '
            f'df -B1 {self.snap_dir} 2>/dev/null | tail -1')
        snaps = []
        if ok:
            free = None
            after_sep = False
            for line in out.splitlines():
                if line.startswith("---"):
                    after_sep = True
                    continue
                if after_sep:
                    parts = line.split()
                    if len(parts) >= 4:
                        try:
                            free = int(parts[3])
                        except ValueError:
                            pass
                    continue
                parts = line.split()
                if len(parts) >= 2:
                    try:
                        snaps.append({"file": os.path.basename(parts[-1]),
                                      "bytes": int(parts[0]),
                                      "class": "authoritative", "ts": now})
                    except ValueError:
                        pass
            self.last_snap = now
            self.snap_free_bytes = free
            self.snap_files = snaps
        else:
            if self.last_snap and now - self.last_snap < DEAD_AFTER:
                for s in self.snap_files or []:
                    s["class"] = "stale"
                    s["age_s"] = int(now - self.last_snap)
                self.last_err["snapshots"] = out
            else:
                self.snap_files = []
                self.last_err["snapshots"] = out

    # -- session registry (client-registered logical identities) --------------
    def register_session(self, logical_id, label=None, fingerprint=None,
                         slot=None, ts=None):
        e = self.sessions.get(logical_id) or {
            "first_seen": ts or time.time(), "notes": ""}
        e.update({"last_seen": ts or time.time(),
                  "label": label or e.get("label", ""),
                  "fingerprint": fingerprint or e.get("fingerprint"),
                  "last_slot": slot if slot is not None else e.get("last_slot")})
        self.sessions[logical_id] = e
        self._save_sessions()
        return e

    def delete_session(self, logical_id):
        e = self.sessions.pop(logical_id, None)
        self._save_sessions()
        return e is not None

    def _update_sessions(self, now):
        for lid, e in self.sessions.items():
            sid = e.get("last_slot")
            h = self.slot_hist.get(str(sid)) if sid is not None else None
            if h and not h.get("gone_ts"):
                if h.get("processing"):
                    e["residency"] = "GPU (authoritative: slot active)"
                elif h.get("held") or h.get("total"):
                    e["residency"] = ("RAM? (estimated: slot idle, tokens "
                                      "present; engine does not expose the "
                                      "RAM cache)")
                else:
                    e["residency"] = "UNKNOWN"
            else:
                snap_hit = any(s.get("file", "").startswith(lid)
                               for s in self.snap_files or [])
                e["residency"] = ("DISK (authoritative: snapshot file "
                                  "present)" if snap_hit else
                                  "UNKNOWN (no live slot, no snapshot)")
            e["last_check"] = now

    # -- API (GET /api/ctx/<server>) ------------------------------------------
    def api(self, now):
        if self.source == "mux-json":
            dq = {}
            if self.last_engine is None:
                cls = "unavailable"
                age = None
            else:
                age = now - self.last_engine
                cls = ("authoritative" if age < 10 else
                       "stale" if age < DEAD_AFTER else "unavailable")
            entry = {"class": cls}
            if cls != "authoritative" and age is not None:
                entry["age_s"] = int(age)
            # slots/models/metrics derive from the single dashboard source
            dq.update({"slots": dict(entry), "models": dict(entry),
                       "metrics": dict(entry),
                       "snapshots": {"class": "unavailable",
                                     "note": "not configured for this source"}})
        else:
            dq = {}
            for src in ("models", "slots", "metrics"):
                q = getattr(self, "src_" + src, None)
                if q is None:
                    if self.last_engine and now - self.last_engine < STALE_AFTER:
                        q = {"class": "stale (no reading yet)",
                             "age_s": int(now - self.last_engine)}
                    else:
                        q = {"class": "unavailable"}
                dq[src] = q
            snaps = getattr(self, "snap_files", None)
            if snaps and self.last_snap and now - self.last_snap < STALE_AFTER:
                dq["snapshots"] = {"class": "authoritative",
                                   "free_bytes": getattr(self, "snap_free_bytes", None)}
            elif self.last_snap and now - self.last_snap < DEAD_AFTER:
                dq["snapshots"] = {"class": "stale",
                                   "age_s": int(now - self.last_snap),
                                   "free_bytes": getattr(self, "snap_free_bytes", None),
                                   "error": self.last_err.get("snapshots")}
            else:
                dq["snapshots"] = {"class": "unavailable",
                                   "error": self.last_err.get("snapshots")}
        slots = []
        for sid, h in sorted(self.slot_hist.items(), key=lambda kv: str(kv[0])):
            slots.append({
                "slot": sid,
                "state": h.get("slot_state"),
                "phase": h.get("phase"),
                "processing": h.get("processing"),
                "held_tokens": h.get("held"),
                # in-flight generation growth (decode). ``held`` is a point-in-time
                # snapshot; a running slot's live context is held + generated.
                "generated": h.get("generated"),
                "prompt_total": h.get("prompt_total") if "prompt_total" in h else h.get("total"),
                "prompt_read": h.get("prompt_read") if "prompt_read" in h else h.get("processed"),
                "prompt_cache": h.get("cache"),
                "no_progress_s": h.get("no_progress_s", 0),
                "stall_threshold_s": h.get("stall_threshold_s"),
                "stall_suspicion": h.get("stall", False),
                "stall_basis": h.get("stall_basis"),
                "gone": bool(h.get("gone_ts")),
                "class": "authoritative",
            })
        return {
            "server": self.name,
            "ts": now,
            "source": self.source,
            "config": {
                "source": self.source,
                "pool_cells": self.pool_cells,
                "direct_url": self.direct,
                "kv_type": self.kv_type,
                "cache_ram_mib": self.cache_ram_mib,
                "slots_cap": self.slots_cap,
                "models": {mid: m.get("ctx")
                           for mid, m in self.cfg_models.items()},
            },
            "live": self.live_summary,
            "data_quality": dq,
            "counters": self.counters,
            "slots": slots,
            "snapshots": self.snap_files or [],
            "sessions": [dict(e, logical_id=k) for k, e in
                         sorted(self.sessions.items())],
            "last_err": self.last_err,
            "sidecar": getattr(self, "last_sidecar", None),
        }

    # -- Prometheus (appended to /metrics) ------------------------------------
    def prom_block(self, now):
        def lbl(name, **kw):
            return name + "{" + ",".join(f'{k}="{v}"' for k, v in kw.items()) + "}"

        L = []
        for _n, (_t, _h) in _CTX_META.items():
            L.append(f"# HELP {_n} {_h}")
            L.append(f"# TYPE {_n} {_t}")
        ok = self.last_engine is not None
        age = (now - self.last_engine) if ok else -1
        L.append(lbl("hub_ctx_source_ok", server=self.name) +
                 f" {1 if ok and age < 10 else 0}")
        L.append(lbl("hub_ctx_source_age_s", server=self.name) + f" {int(age)}")
        if self.pool_cells is not None:
            L.append(lbl("hub_ctx_pool_cells", server=self.name) +
                     f" {int(self.pool_cells)}")
        # value series are emitted only while the source is fresh (the hub's
        # honest-stale pattern: frozen values are suppressed, never repeated
        # as current); the ok/age pair above carries the failure state.
        if ok and age < 10:
            for sid, h in self.slot_hist.items():
                if h.get("gone_ts"):
                    continue
                if "held" in h:
                    L.append(lbl("hub_ctx_slot_held_tokens", server=self.name,
                                 slot=sid) + f" {int(h.get('held') or 0)}")
                L.append(lbl("hub_ctx_slot_state", server=self.name, slot=sid,
                             state=h.get("slot_state") or h.get("phase") or "idle") + " 1")
                L.append(lbl("hub_ctx_slot_no_progress_s", server=self.name,
                             slot=sid) + f" {int(h.get('no_progress_s') or 0)}")
                L.append(lbl("hub_ctx_slot_stall_suspicion", server=self.name,
                             slot=sid) + f" {1 if h.get('stall') else 0}")
                if "total" in h:   # direct mode: native /slots progress
                    for kind in ("processed", "total", "cache"):
                        L.append(lbl("hub_ctx_slot_tokens", server=self.name,
                                     slot=sid, kind=kind) +
                                 f" {int(h.get(kind) or 0)}")
            ls = self.live_summary
            if ls:
                L.append(lbl("hub_ctx_running", server=self.name) +
                         f" {int(ls.get('running') or 0)}")
                L.append(lbl("hub_ctx_parallel", server=self.name) +
                         f" {int(ls.get('parallel') or 0)}")
                L.append(lbl("hub_ctx_queued", server=self.name) +
                         f" {int(ls.get('queued') or 0)}")
                L.append(lbl("hub_ctx_waiting", server=self.name) +
                         f" {int(ls.get('waiting') or 0)}")
                L.append(lbl("hub_ctx_parked_slots", server=self.name) +
                         f" {int(ls.get('conv_parked') or 0)}")
                L.append(lbl("hub_ctx_parked_bytes", server=self.name) +
                         f" {int(ls.get('conv_bytes') or 0)}")
            # shared-KV-pool aggregate (2026-12-19 Phase 1, review-corrected).
            # The per-slot held is a LOGICAL reservation (prefix CoW), so the
            # sum across live slots is a logical DEMAND that can exceed the
            # physical pool; it is not a physical occupancy (the engine does
            # not report how many pool cells are in use). We sum only slots
            # that actually report a held reading (a missing held is not a
            # zero), and emit the demand ratio only when every live slot is
            # complete.
            live = [h for h in self.slot_hist.values() if not h.get("gone_ts")]
            live_held = sum(int(h["held"]) for h in live
                            if h.get("held") is not None)
            held_complete = all(h.get("held") is not None for h in live)
            L.append(lbl("hub_ctx_pool_held_tokens", server=self.name) +
                     f" {live_held}")
            if self.pool_cells and held_complete:
                L.append(lbl("hub_ctx_pool_logical_demand_pct", server=self.name) +
                         f" {round(100.0 * live_held / self.pool_cells, 1)}")
            for k, c in self.counters.items():
                L.append(lbl("hub_ctx_engine_counter", server=self.name,
                             counter=k) + f" {c['v']}")
                L.append(lbl("hub_ctx_engine_counter_delta", server=self.name,
                             counter=k) + f" {max(0, int(c.get('delta') or 0))}")
            # snapshot files are named by session id in direct mode, so the raw
            # file names are NOT exported (that would leak session ids into the
            # unauthenticated /metrics); only an opaque total + count.
            snap_bytes = sum(s.get("bytes") or 0 for s in self.snap_files or [])
            L.append(lbl("hub_ctx_snapshot_bytes_total", server=self.name) +
                     f" {snap_bytes}")
            L.append(lbl("hub_ctx_snapshots_count", server=self.name) +
                     f" {len(self.snap_files or [])}")
            for lid, e in self.sessions.items():
                # session label is a non-reversible short id, never the raw
                # logical_id / fingerprint (the /metrics endpoint is public).
                L.append(lbl("hub_ctx_session", server=self.name,
                             session=_short_id(lid),
                             residency=str(e.get("residency", "UNKNOWN")).split(" ")[0]) + " 1")
        return "\n".join(L)


# --------------------------------------------------------------------------
# self-test: synthetic dashboards + a canned fake llama.cpp engine.
# Run: python3 ctx.py --selftest        (stdlib only, any box)
# --------------------------------------------------------------------------

def _selftest():
    import threading, http.server, tempfile
    state = tempfile.mkdtemp()

    def dash(state_slots, live_extra=None, cc=None):
        live = {"state": "idle", "parallel": len(state_slots), "running": 0,
                "queued": 0, "waiting": 0, "outside_slots": 0,
                "prompt_tokens": None, "prompt_read": None,
                "generated": None, "slots": state_slots}
        live.update(live_extra or {})
        return {"engine": {"model": "m", "max_context": 393216},
                "totals": {"prompt_tokens": 1000, "reused": 900,
                           "output_tokens": 50, "prompt_ms": 10,
                           "decode_ms": 1, "drafts_offered": 0,
                           "drafts_accepted": 0},
                "live": live,
                "conversation_cache": cc or {"enabled": False, "slots": 4,
                                             "parked": 0, "bytes": 0},
                "requests": []}

    class S:   # stand-in for a hub Server object (ts = the hub tick time)
        def __init__(self, obj, ts=None):
            self.last_engine_dash = {"obj": obj, "ts": ts or time.time()} \
                if obj is not None else None

    ct = CtxTelemetry({"name": "selftest", "models": {},
                       "ctx_telemetry": {"source": "mux-json",
                                         "pool_cells": 524288}},
                      state_dir=state)
    now = time.time()

    ct.tick(now, S(dash([{"slot": 0, "state": "idle", "held_tokens": 123},
                         {"slot": 1, "state": "idle", "held_tokens": 27092}]), now))
    a = ct.api(now)
    assert a["data_quality"]["slots"]["class"] == "authoritative", a["data_quality"]
    assert a["data_quality"]["slots"]["class"] == "authoritative" and len(a["slots"]) == 2
    assert a["slots"][1]["held_tokens"] == 27092
    assert a["source"] == "mux-json"
    p = ct.prom_block(now)
    assert 'hub_ctx_slot_held_tokens{server="selftest",slot="1"} 27092' in p
    assert 'hub_ctx_pool_cells{server="selftest"} 524288' in p
    assert "utilization" not in p, "no utilization ratio may be derived from reservations"
    print("1. dashboard ingest (idle slots, held as reservation): OK")

    # prefill in flight: reading slot + live prompt progress
    ct.tick(now + 2, S(dash(
        [{"slot": 0, "state": "idle", "held_tokens": 123},
         {"slot": 1, "state": "reading", "prompt_tokens": 241582}],
        {"state": "reading", "prompt_tokens": 241582, "prompt_read": 40000,
         "generated": 0, "running": 1}), now + 2))
    a = ct.api(now + 2)
    h1 = [s for s in a["slots"] if s["slot"] == "1"][0]
    assert h1["phase"] == "prefill" and h1["prompt_read"] == 40000, h1
    print("2. prefill phase (reading + live progress): OK")

    # stall: progress frozen past the size-aware threshold (0.1.84 exposes
    # live.prompt_read, so this is the progress-silence path). 64K prefill
    # -> threshold max(120, 327+60) = 387 s; 200 ticks x 2 s = 400 s.
    t = now + 2
    for _ in range(200):
        t += 2
        ct.tick(t, S(dash(
            [{"slot": 0, "state": "idle", "held_tokens": 123},
             {"slot": 1, "state": "reading", "prompt_tokens": 65536}],
            {"state": "reading", "prompt_tokens": 65536, "prompt_read": 40000,
             "running": 1}), t))
    h1 = [s for s in ct.api(t)["slots"] if s["slot"] == "1"][0]
    assert h1["stall_suspicion"] is True and h1["no_progress_s"] >= 387, h1
    assert h1["stall_basis"] == "progress-silence", h1
    print("3. prefill stall detection (progress silence, size-aware): OK")

    # stall on an engine WITHOUT a progress counter (0.1.62 shape: the
    # reading slot has only prompt_tokens + elapsed_s, live.prompt_read is
    # null): the expected-duration bound must fire instead
    ct2b = CtxTelemetry({"name": "selftest-noprog", "models": {},
                         "ctx_telemetry": {"source": "mux-json"}},
                        state_dir=state)
    def dash_np(slots, live_extra=None):
        live = {"state": "reading", "parallel": len(slots), "running": 1,
                "queued": 0, "waiting": 0, "prompt_tokens": None,
                "prompt_read": None, "prompt_total": None, "generated": None,
                "slots": slots}
        live.update(live_extra or {})
        return {"totals": {"output_tokens": 0, "prompt_tokens": 0,
                           "reused": 0, "prompt_ms": 0, "decode_ms": 0},
                "live": live, "conversation_cache": {"enabled": False}}
    t = now
    ct2b.tick(t, S(dash_np([{"slot": 0, "state": "reading",
                             "prompt_tokens": 241582, "elapsed_s": 10}]), t))
    for _ in range(1300):   # 2600 s > bound 2415+120 = 2535 s
        t += 2
        ct2b.tick(t, S(dash_np([{"slot": 0, "state": "reading",
                                 "prompt_tokens": 241582,
                                 "elapsed_s": round((t - now) / 2, 1)}]), t))
    h0 = [s for s in ct2b.api(t)["slots"] if s["slot"] == "0"][0]
    assert h0["stall_suspicion"] is True, h0
    assert "estimated" in (h0["stall_basis"] or ""), h0
    print("4. prefill stall without progress counter (expected-duration, estimated): OK")

    # decode phase: generated advances -> no stall
    t += 2
    ct.tick(t, S(dash(
        [{"slot": 0, "state": "idle", "held_tokens": 123},
         {"slot": 1, "state": "generating", "generated": 40}],
        {"state": "generating", "generated": 40, "running": 1}), t))
    h1 = [s for s in ct.api(t)["slots"] if s["slot"] == "1"][0]
    assert h1["phase"] == "decode" and not h1["stall_suspicion"], h1
    print("5. decode phase: OK")

    # conversation cache parked bytes
    ct.tick(t + 2, S(dash(
        [{"slot": 0, "state": "idle", "held_tokens": 123},
         {"slot": 1, "state": "idle", "held_tokens": 153}],
        {}, {"enabled": True, "slots": 4, "parked": 3, "bytes": 4613979676}), t + 2))
    p = ct.prom_block(t + 2)
    assert 'hub_ctx_parked_slots{server="selftest"} 3' in p
    assert 'hub_ctx_parked_bytes{server="selftest"} 4613979676' in p
    print("6. parked conversation cache: OK")

    # source silence: stale -> value series suppressed, ok/age carry the state
    t2 = t + 2 + 30
    ct.tick(t2, S(None, t2))
    p = ct.prom_block(t2)
    assert 'hub_ctx_source_ok{server="selftest"} 0' in p
    assert not any(ln.startswith("hub_ctx_slot_held_tokens")
                   for ln in p.splitlines()), \
        "stale source must suppress value series, not repeat frozen numbers"
    a = ct.api(t2)
    assert a["data_quality"]["slots"]["class"] in ("stale", "unavailable")
    print("7. source silence -> stale, values suppressed: OK")

    # session registry
    ct.register_session("agent-conv-1", label="the long one", slot=0)
    ct._update_sessions(t2)
    assert "residency" in ct.sessions["agent-conv-1"]
    assert ct.delete_session("agent-conv-1")
    print("8. session registry: OK")

    # state persistence across restart
    ct3 = CtxTelemetry({"name": "selftest", "models": {},
                        "ctx_telemetry": {"source": "mux-json"}},
                       state_dir=state)
    assert ct3.slot_hist.get("1", {}).get("total", ct3.slot_hist.get("1", {}).get("prompt_total")) == 241582 \
        or "1" in ct3.slot_hist
    print("9. state survives restart: OK")

    # -- direct mode: fake llama.cpp engine -----------------------------------
    class FakeEngine(http.server.BaseHTTPRequestHandler):
        SLOT = {"n_prompt_tokens": 167169, "n_prompt_tokens_processed": 0,
                "n_prompt_tokens_cache": 42, "is_processing": True,
                "id_task": 7, "n_ctx": 131072, "id": 0}
        def do_GET(self):
            if self.path == "/slots":
                body, ctype = json.dumps([self.SLOT]).encode(), "application/json"
            elif self.path == "/v1/models":
                body, ctype = json.dumps({"data": [{"id": "m", "loaded": True}]}).encode(), "application/json"
            elif self.path == "/metrics":
                body = b"llamacpp:prompt_tokens_cached_total 123456\nllamacpp:completion_tokens_total 999\n"
                ctype = "text/plain"
            else:
                body, ctype = b"{}", "application/json"
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.end_headers()
            self.wfile.write(body)
        def log_message(self, *a):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 18124), FakeEngine)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    time.sleep(0.3)
    cd = CtxTelemetry({"name": "selftest-direct", "models": {},
                       "ctx_telemetry": {"source": "direct",
                                         "direct_url": "http://127.0.0.1:18124",
                                         "slots_cap": 245000}},
                      state_dir=state)
    t = time.time()
    cd._last_direct_tick = 0
    cd.tick(t)
    a = cd.api(t)
    assert a["data_quality"]["slots"]["class"] == "authoritative", a["data_quality"]
    assert a["slots"][0]["prompt_total"] == 167169
    assert a["slots"][0]["phase"] == "prefill"
    assert a["counters"]["llamacpp:prompt_tokens_cached_total"]["v"] == 123456
    print("10. direct mode (legacy /slots + counters): OK")

    # held tokens exceeding the pool: still just reservations, no ratio
    ct4 = CtxTelemetry({"name": "selftest-overflow", "models": {},
                        "ctx_telemetry": {"source": "mux-json",
                                          "pool_cells": 100}},
                       state_dir=state)
    t = time.time()
    ct4.tick(t, S(dash([{"slot": i, "state": "idle", "held_tokens": 80}
                        for i in range(4)]), t))   # 320 held vs 100 pool
    p = ct4.prom_block(t)
    assert 'hub_ctx_pool_cells{server="selftest-overflow"} 100' in p
    assert "hub_ctx_slot_held_tokens" in p
    assert "utilization" not in p
    print("11. held > pool: reservations only, no derived utilization: OK")

    srv.shutdown()
    srv.server_close()
    print("\nSELFTEST PASS (all 11)")


if __name__ == "__main__":
    import sys
    if "--selftest" in sys.argv:
        _selftest()
    else:
        print("usage: ctx.py --selftest")
