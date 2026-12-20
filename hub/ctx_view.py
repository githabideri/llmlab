"""Read-only context / shared-KV-pool VIEW over the ctx telemetry.

A pure computation layer on top of ``ctx.CtxTelemetry.api()`` output. It answers
the questions a person (or a thin web client) asks while working in a long
session on a box that shares one KV pool across its slots:

  * how much logical KV is reserved across the pool right now?
  * how much does each live slot hold?
  * which registered sessions map onto live slots, and how much do they hold?

The two hard honesty rules (the owner's telemetry doctrine) are enforced here by
construction, and a third design rule from the 2026-12-19 code review:

  1. **logical vs physical, never conflated.** Under Strata's prefix
     copy-on-write, each slot's ``held_tokens`` is a *logical reservation*:
     the context length that slot's conversation has reserved. Shared prefixes
     live in one physical place but are counted once per slot, so the SUM of
     held across slots can EXCEED the physical pool (measured: 679,203 held
     inside a 524,288-cell pool). That sum is therefore reported as a *logical
     demand*, and a ratio against the configured capacity is a *logical
     demand ratio* that can go above 100%. **Physical occupancy is not
     available** from this engine (it does not report how many pool cells are
     in use), so it is reported as ``null`` until an authoritative counter
     exists. We never present either figure as a measured physical utilisation.

  2. **configured vs measured.** The pool capacity (``pool_cells``) is a value
     an operator configures; the engine does not report it, so it is labelled
     ``configured``. The held totals come straight from the engine and are
     ``measured`` (as a logical reservation).

  3. **backend-held is supplementary, not authoritative.** A session's held
     tokens, read off the slot it *last used*, can be wrong in two ways: the
     slot may since have been released and handed to a different conversation
     (slot reuse), and the engine's held is a point-in-time snapshot that does
     not track live generation (the in-flight growth lives in ``generated``).
     The *authoritative* "which context-window preset do I need" answer is
     computed client-side from the conversation's own accounting and its
     compaction policy (the Phase 2 integration). The ``min_safe_preset`` and
     ``classify_preset`` helpers below are correct pure functions for that
     client-side use; this module deliberately does NOT emit a backend-derived
     min-safe as if it were authoritative.

  4. **stale / missing data is never faked.** A source that is not currently
     fresh is carried as the last good reading but flagged ``stale`` (never
     reset to zero); a live slot with no held reading yet is excluded from the
     aggregate and the aggregate is flagged incomplete rather than zero-padded;
     gone slots are excluded from every total and can never be attributed to a
     session.

No network, no inference side effects, no session mutation: this module only
reads the already-pollled ``api()`` dict. Safe to call from a request handler
or the poller.
"""

import hashlib

# --- defaults (overridable per server in the hub config) --------------------
# pi's compaction reserve (pi 1.0.0 DEFAULT_COMPACTION_SETTINGS.reserveTokens):
# the headroom a client sets aside so it can always still compact / generate.
DEFAULT_RESERVE = 16384
# The default approved context-window roster, in tokens: 64K..384K (80K/160K/
# 200K/300K are the intermediate stops; the rest are the classic power-of-two
# windows). Overridable per server via ctx_presets.
DEFAULT_PRESETS = (65536, 81920, 131072, 163840, 204800, 262144, 307200, 393216)

# preset classification labels (kept stable: the client + tests rely on them)
P_SAFE = "safe"        # window >= held + reserve
P_TIGHT = "tight"      # held <= window < held + reserve (fits, no reserve headroom)
P_SMALL = "too-small"  # window < held (current context already exceeds it)
P_UNKNOWN = "unknown"  # held unavailable (stale / missing)


def klabel(n):
    """65536 -> '64K'; 131072 -> '128K'. Non-multiples keep the raw count."""
    if n is None:
        return None
    n = int(n)
    if n % 1024 == 0:
        return "%dK" % (n // 1024)
    return str(n)


def short_id(value):
    """A short, stable, non-reversible identifier for a session (first 8 hex of
    sha256). Lets a client correlate a session without exposing the raw logical
    id / fingerprint, so the view can be served unauthenticated."""
    if value is None:
        return None
    return hashlib.sha256(str(value).encode()).hexdigest()[:8]


def classify_preset(window, held, reserve):
    """Classify one context-window size for a conversation holding ``held``
    tokens with a ``reserve`` headroom. Pure token arithmetic. Call it with the
    conversation's OWN effective context length (the client's accounting), not
    a backend slot figure. ``held`` of None -> unknown."""
    if held is None:
        return P_UNKNOWN
    if window < held:
        return P_SMALL
    if window < held + reserve:
        return P_TIGHT
    return P_SAFE


def min_safe_preset(presets, held, reserve):
    """Smallest preset that still holds ``held + reserve``; None if no preset
    does (or ``held`` is unavailable). A *recommendation* the client computes
    from its own context length — not a measurement of the pool."""
    if held is None:
        return None
    need = held + reserve
    fits = [p for p in presets if p >= need]
    return min(fits) if fits else None


def _quality(api):
    """The source-level data-quality class (authoritative / stale /
    unavailable). mux-json reports it under ``slots``; direct under each of
    models/slots/metrics (slots is the one the pool view depends on)."""
    dq = api.get("data_quality") or {}
    entry = dq.get("slots") or dq.get("metrics") or {}
    return entry.get("class", "unavailable")


def _live(slots):
    """Slots that are present in the current engine reading (not gone). A gone
    slot is one the engine has released; it is excluded from every aggregate
    and can never be attributed to a session."""
    return [s for s in (slots or []) if not s.get("gone")]


def pool_view(api):
    """The shared-KV-pool view for one server, from its ctx ``api()`` dict.

    Returns the logical demand (sum of per-slot held, a reservation that can
    exceed the pool under prefix CoW), the configured capacity, a logical
    demand ratio (may be > 100%), and physical occupancy as ``null``. Missing
    held on a live slot is flagged (aggregate incomplete, ratio withheld)
    rather than zero-padded.
    """
    cfg = api.get("config") or {}
    capacity = cfg.get("pool_cells")
    slots = api.get("slots") or []
    live = _live(slots)
    known = [s for s in live if s.get("held_tokens") is not None]
    held_complete = (len(known) == len(live))
    held_sum = sum(s.get("held_tokens") or 0 for s in known)

    # The demand ratio is only meaningful when the aggregate is complete and a
    # configured capacity exists; otherwise it is withheld (None), never
    # faked. It may exceed 100: that is the signature of active prefix sharing.
    demand = (round(100.0 * held_sum / capacity, 1)
              if (capacity and held_complete) else None)

    return {
        "capacity": capacity,
        "capacity_basis": ("configured (the engine does not report it)"
                           if capacity is not None else None),
        "held_tokens": held_sum,
        "held_complete": held_complete,
        "held_known_slots": len(known),
        "held_live_slots": len(live),
        "held_basis": ("measured: logical KV reservation (prefix CoW); sum over "
                       "live slots, may exceed the configured pool"
                       if held_complete else
                       "incomplete: %d of %d live slots have a held reading "
                       "(no held is not a zero)"
                       % (len(known), len(live))),
        "logical_demand_pct": demand,
        "logical_demand_basis": ("logical reservation vs configured capacity; "
                                 "exceeds 100% only under prefix sharing; not a "
                                 "physical occupancy"
                                 if demand is not None else None),
        "physical_occupancy_pct": None,
        "physical_occupancy_basis": ("unavailable: this engine does not report "
                                     "how many physical pool cells are in use"
                                     if capacity is not None else None),
        "slots": [{
            "slot": s.get("slot"),
            "held_tokens": s.get("held_tokens"),
            "state": s.get("state"),
            "phase": s.get("phase"),
            "processing": bool(s.get("processing")),
            # in-flight generation growth (decode); held is a snapshot, this
            # is the live part of a running slot's context
            "generated": s.get("generated"),
            "no_progress_s": s.get("no_progress_s", 0),
            "stall_suspicion": bool(s.get("stall_suspicion")),
            "gone": bool(s.get("gone")),
        } for s in slots],
    }


def session_view(api, presets=DEFAULT_PRESETS, reserve=DEFAULT_RESERVE):
    """Per-session context view for one server.

    Joins each *registered* session to the slot it last used. Per rule 3 the
    backend-held figure is **supplementary**: a session whose last slot has
    since been released (``gone``) is reported as unattributed (its slot may
    now serve another conversation), and we do NOT emit a backend-derived
    min-safe preset — the authoritative one is the client's (Phase 2).
    """
    # Only live (non-gone) slots can be attributed to a session.
    slot_by_id = {str(s.get("slot")): s for s in _live(api.get("slots"))}
    out = []
    for e in api.get("sessions") or []:
        sid = e.get("last_slot")
        slot = slot_by_id.get(str(sid)) if sid is not None else None
        held = slot.get("held_tokens") if slot else None
        out.append({
            "id": short_id(e.get("logical_id")),
            "label": e.get("label") or None,
            "held_tokens": held,
            "held_basis": ("backend slot, supplementary: the engine's held for "
                           "the session's last-used LIVE slot; a point-in-time "
                           "snapshot (in-flight growth is on the slot's "
                           "generated). Pi's own session accounting is "
                           "authoritative for the min-safe preset"
                           if held is not None else None),
            "attribution": ("live-slot" if slot else
                            "unattributed (slot released or never assigned)"),
            "residency": e.get("residency"),
            "reserve": reserve,
        })
    out.sort(key=lambda r: -(r["held_tokens"] or 0))
    return out


def ctx_view(api, presets=DEFAULT_PRESETS, reserve=DEFAULT_RESERVE,
             include_sessions=True):
    """The full context view for one server, from its ctx ``api()`` dict.
    Read-only; returns a JSON-serialisable dict.

    ``include_sessions=False`` drops the per-session list. That is what the
    UNAUTHENTICATED ``/api/ctx-view`` endpoint uses: the pool aggregate and
    per-slot held are safe to expose, but the per-session mapping (even as a
    non-reversible short id + a user-chosen label) belongs behind the token,
    on ``/api/ctx/<server>`` (the review's rule: aggregate telemetry is
    network-public, session-specific detail is protected). The per-session
    view is computed here so a Phase 2 client / the token endpoint can use it.
    """
    q = _quality(api)
    out = {
        "server": api.get("server"),
        "ts": api.get("ts"),
        "source": api.get("source"),
        "data_quality": q,
        "fresh": q == "authoritative",
        "reserve": reserve,
        "presets": [klabel(p) for p in sorted(presets)],
        "presets_tokens": sorted(presets),
        "pool": pool_view(api),
    }
    if include_sessions:
        out["sessions"] = session_view(api, presets, reserve)
    return out


# --- self-test ---------------------------------------------------------------
def _selftest():
    import json

    # 1) PREFIX SHARING: two live slots whose held sum EXCEEDS the pool.
    #    350000 + 330000 = 680000 > 524288 cells.
    api_shared = {
        "server": "selftest", "ts": 1000.0, "source": "mux-json",
        "config": {"source": "mux-json", "pool_cells": 524288},
        "data_quality": {"slots": {"class": "authoritative"}},
        "slots": [
            {"slot": "0", "state": "idle", "phase": "idle", "processing": False,
             "held_tokens": 350000, "generated": None, "gone": False},
            {"slot": "1", "state": "idle", "phase": "idle", "processing": False,
             "held_tokens": 330000, "generated": None, "gone": False},
        ],
        "sessions": [],
    }
    v = ctx_view(api_shared, list(DEFAULT_PRESETS), DEFAULT_RESERVE)
    assert v["pool"]["held_tokens"] == 680000
    assert v["pool"]["logical_demand_pct"] == round(100.0 * 680000 / 524288, 1)
    assert v["pool"]["logical_demand_pct"] > 100      # over-subscribed: CoW
    assert v["pool"]["physical_occupancy_pct"] is None  # never a physical claim
    assert "reservation" in v["pool"]["held_basis"]
    assert "not a" in v["pool"]["logical_demand_basis"] or "physical" in v["pool"]["logical_demand_basis"]

    # 2) MISSING HELD: one live slot has no held reading -> aggregate is
    #    flagged incomplete and the ratio is withheld (never zero-padded).
    api_missing = {
        "server": "selftest", "ts": 1000.0, "source": "mux-json",
        "config": {"pool_cells": 524288},
        "data_quality": {"slots": {"class": "authoritative"}},
        "slots": [
            {"slot": "0", "state": "idle", "processing": False,
             "held_tokens": 1000, "gone": False},
            {"slot": "1", "state": "reading", "processing": True,
             "held_tokens": None, "gone": False},
        ],
        "sessions": [],
    }
    p = pool_view(api_missing)
    assert p["held_complete"] is False
    assert p["held_tokens"] == 1000                 # the KNOWN sum, not 0-padded
    assert p["held_known_slots"] == 1 and p["held_live_slots"] == 2
    assert p["logical_demand_pct"] is None          # withheld while incomplete
    assert "no held is not a zero" in p["held_basis"]

    # 2b) a fully-known pool yields a ratio.
    api_ok = {
        "server": "selftest", "ts": 1000.0, "config": {"pool_cells": 524288},
        "data_quality": {"slots": {"class": "authoritative"}},
        "slots": [
            {"slot": "0", "held_tokens": 27000, "gone": False},
            {"slot": "1", "held_tokens": 150, "gone": False},
        ],
        "sessions": [],
    }
    p = pool_view(api_ok)
    assert p["held_complete"] is True
    assert p["held_tokens"] == 27150
    assert p["logical_demand_pct"] == round(100.0 * 27150 / 524288, 1)

    # 2c) an idle slot that legitimately holds 0 is KNOWN (0 != None) and is
    #     not treated as missing.
    api_zero = {
        "server": "selftest", "ts": 1000.0, "config": {"pool_cells": 524288},
        "data_quality": {"slots": {"class": "authoritative"}},
        "slots": [
            {"slot": "0", "held_tokens": 0, "gone": False},
            {"slot": "1", "held_tokens": 5000, "gone": False},
        ],
        "sessions": [],
    }
    p = pool_view(api_zero)
    assert p["held_complete"] is True               # 0 is a reading, not missing
    assert p["held_tokens"] == 5000

    # 3) STALE SOURCE: the last good reading is carried but flagged not-fresh;
    #    no recommendation is derivable from it.
    api_stale = {
        "server": "selftest", "ts": 1000.0, "source": "mux-json",
        "config": {"pool_cells": 524288},
        "data_quality": {"slots": {"class": "stale", "age_s": 90}},
        "slots": [
            {"slot": "0", "held_tokens": 40000, "gone": False},
        ],
        "sessions": [
            {"logical_id": "sessA", "label": "my long session",
             "last_slot": "0", "residency": "RAM?"},
        ],
    }
    v = ctx_view(api_stale, list(DEFAULT_PRESETS), DEFAULT_RESERVE)
    assert v["fresh"] is False and v["data_quality"] == "stale"
    se = v["sessions"][0]
    assert se["held_tokens"] == 40000              # last good reading kept
    assert "min_safe_preset" not in se             # no backend-derived recommend
    assert "authoritative" in se["held_basis"] or "supplementary" in se["held_basis"]

    # 4) SLOT REASSIGNMENT: the session's last slot is now GONE (released /
    #    handed to another conversation) -> unattributed, no held.
    api_reuse = {
        "server": "selftest", "ts": 1000.0, "config": {"pool_cells": 524288},
        "data_quality": {"slots": {"class": "authoritative"}},
        "slots": [
            {"slot": "0", "held_tokens": 80000, "gone": False},
            {"slot": "1", "held_tokens": 12000, "gone": True},   # released
        ],
        "sessions": [
            {"logical_id": "sessGone", "label": "old", "last_slot": "1",
             "residency": "UNKNOWN"},
            {"logical_id": "sessLive", "label": "cur", "last_slot": "0",
             "residency": "GPU (authoritative: slot active)"},
        ],
    }
    v = ctx_view(api_reuse, list(DEFAULT_PRESETS), DEFAULT_RESERVE)
    by_id = {s["id"]: s for s in v["sessions"]}
    gone = by_id[short_id("sessGone")]
    live = by_id[short_id("sessLive")]
    assert gone["held_tokens"] is None
    assert gone["attribution"].startswith("unattributed")
    assert live["held_tokens"] == 80000
    assert live["attribution"] == "live-slot"
    # gone slot excluded from the pool aggregate
    assert v["pool"]["held_tokens"] == 80000       # only the live slot counts

    # 5) PURE HELPERS (the client uses these with ITS OWN context length).
    assert classify_preset(65536, 90000, 16384) == P_SMALL   # 65536 < 90000
    assert classify_preset(95000, 90000, 16384) == P_TIGHT   # 90000<=95000<106384
    assert classify_preset(106384, 90000, 16384) == P_SAFE   # == held+reserve
    assert classify_preset(131072, 90000, 16384) == P_SAFE
    assert classify_preset(65536, None, 16384) == P_UNKNOWN
    assert min_safe_preset(list(DEFAULT_PRESETS), 90000, 16384) == 131072
    assert min_safe_preset(list(DEFAULT_PRESETS), 400000, 16384) is None
    assert min_safe_preset(list(DEFAULT_PRESETS), None, 16384) is None
    assert klabel(131072) == "128K" and klabel(95000) == "95000"

    # 6) IDENTIFIER HYGIENE: short_id is stable + non-obvious; never the raw id.
    assert len(short_id("x")) == 8 and short_id("x") == short_id("x")
    assert short_id("x") != "x" and short_id(None) is None

    # 7) JSON-serialisable (what the endpoint emits) + a no-raw-leak check.
    blob = json.dumps(v)
    assert "sessGone" not in blob and "sessLive" not in blob  # raw ids absent
    assert short_id("sessGone") in blob                        # short ids present

    print("ctx_view selftest ok: prefix-CoW over-subscription, incomplete-"
          "aggregate, stale, slot-reuse, identifier hygiene all covered")
    return True


if __name__ == "__main__":
    _selftest()
