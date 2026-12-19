"""Read-only context / shared-KV-pool VIEW over the ctx telemetry.

This is a pure computation layer on top of ``ctx.CtxTelemetry.api()`` output.
It answers the questions a person (or a thin web client) asks while working
in a long session on a box that shares one KV pool across its slots:

  * how full is the pool right now?            -> pool occupancy
  * how much context does each live session hold? -> per-session held tokens
  * which generation preset still fits this session? -> min-safe-preset
  * which presets are safe / tight / too small for it? -> per-preset status

Two honesty rules are enforced by construction (they come from the owner's
telemetry doctrine, see README.md and the 2026-12-19 module-restore work):

  1. **configured vs measured.** The pool capacity (``pool_cells``) is a
     *configured* value: the engine does not report it, so every figure that
     depends on it is labelled ``basis="configured"`` and treated as an
     estimate against configured capacity, never as a measured utilisation.
     The held-token totals, by contrast, come straight from the engine and
     are labelled ``basis="measured"``.

  2. **logical vs physical, never conflated.** A session's *held tokens* is
     the physical KV it actually occupies. A context *preset* is a logical
     window size (a reservation), not memory. ``min_safe_preset`` and the
     per-preset statuses are pure token arithmetic on those two quantities;
     they are never presented as a fraction of the pool.

No network, no inference side effects, no session mutation: this module only
reads the already-pollled ``api()`` dict. It is safe to import and call from
the poller loop or from a request handler.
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
P_UNKNOWN = "unknown"  # held tokens unavailable (stale/absent source)


def klabel(n):
    """65536 -> '64K'; 131072 -> '128K'. Non-multiples keep the raw count."""
    if n is None:
        return None
    n = int(n)
    if n % 1024 == 0:
        return "%dK" % (n // 1024)
    return str(n)


def short_id(value):
    """A short, stable, non-reversible identifier for a session (first 8 hex
    of sha256). Lets a client correlate a session without exposing the raw
    logical id / fingerprint, so the view can be served unauthenticated."""
    if value is None:
        return None
    return hashlib.sha256(str(value).encode()).hexdigest()[:8]


def classify_preset(window, held, reserve):
    """Classify one context-window size for a session holding ``held`` tokens
    with a ``reserve`` headroom. Pure token arithmetic; see module docstring
    for the logical-vs-physical distinction. ``held`` of None -> unknown."""
    if held is None:
        return P_UNKNOWN
    if window < held:
        return P_SMALL
    if window < held + reserve:
        return P_TIGHT
    return P_SAFE


def min_safe_preset(presets, held, reserve):
    """Smallest preset that still holds held + reserve; None if no preset
    does (or held is unavailable). This is the 'how big a window do I need'
    answer: a recommendation, not a measurement."""
    if held is None:
        return None
    need = held + reserve
    fits = [p for p in presets if p >= need]
    return min(fits) if fits else None


def _live_slots(slots):
    return [s for s in (slots or []) if not s.get("gone")]


def pool_view(api):
    """Pool occupancy for one server, from its ctx ``api()`` dict.

    Occupancy is held-tokens / configured-capacity. The capacity is a
    *configured* figure (the engine does not report it), so ``occupancy_pct``
    carries ``basis="configured"``; the held total is engine-measured.
    """
    cfg = api.get("config") or {}
    capacity = cfg.get("pool_cells")
    slots = api.get("slots") or []
    live = _live_slots(slots)
    held_total = sum(s.get("held_tokens") or 0 for s in live)
    occ = round(100.0 * held_total / capacity, 1) if capacity else None
    return {
        "capacity": capacity,
        "capacity_basis": "configured",
        "held_tokens": held_total,
        "held_basis": "measured",
        "occupancy_pct": occ,
        "occupancy_basis": ("configured-capacity estimate" if occ is not None
                            else None),
        "slots": [{
            "slot": s.get("slot"),
            "held_tokens": s.get("held_tokens"),
            "state": s.get("state"),
            "gone": bool(s.get("gone")),
        } for s in slots],
    }


def _quality(api):
    """Propagate the underlying source's data-quality class so a stale/unavailable
    feed is never displayed as fresh. mux-json reports it under slots."""
    dq = api.get("data_quality") or {}
    entry = dq.get("slots") or dq.get("metrics") or {}
    return entry.get("class", "unknown")


def session_view(api, presets=DEFAULT_PRESETS, reserve=DEFAULT_RESERVE):
    """Per-session context view for one server.

    Joins each registered session to the held tokens of the slot it last
    used (the ctx registry stores ``last_slot``; the held count lives on the
    slot). Returns a list ordered by held tokens (largest first) so the most
    demanding sessions are at the top.
    """
    slot_by_id = {}
    for s in api.get("slots") or []:
        slot_by_id[str(s.get("slot"))] = s
    out = []
    for e in api.get("sessions") or []:
        sid = e.get("last_slot")
        sh = slot_by_id.get(str(sid)) if sid is not None else None
        held = (sh.get("held_tokens") if sh else None)
        mv = min_safe_preset(presets, held, reserve)
        out.append({
            "id": short_id(e.get("logical_id")),
            "label": e.get("label") or None,
            "held_tokens": held,
            "held_basis": "measured" if held is not None else None,
            "residency": e.get("residency"),
            "reserve": reserve,
            "min_safe_preset": mv,
            "min_safe_preset_label": klabel(mv),
            "presets": {klabel(p): classify_preset(p, held, reserve)
                        for p in presets},
        })
    out.sort(key=lambda r: -(r["held_tokens"] or 0))
    return out


def ctx_view(api, presets=DEFAULT_PRESETS, reserve=DEFAULT_RESERVE):
    """The full context view for one server, from its ctx ``api()`` dict.
    Read-only; returns a JSON-serialisable dict."""
    return {
        "server": api.get("server"),
        "ts": api.get("ts"),
        "source": api.get("source"),
        "data_quality": _quality(api),
        "reserve": reserve,
        "presets": [klabel(p) for p in presets],
        "pool": pool_view(api),
        "sessions": session_view(api, presets, reserve),
    }


# --- self-test ---------------------------------------------------------------
def _selftest():
    import json
    # a synthetic mux-json style api() for a 512K (4x128K) shared pool, two
    # live slots (one hot, one near-empty), one gone slot, two sessions.
    api = {
        "server": "selftest",
        "ts": 1000.0,
        "source": "mux-json",
        "config": {"source": "mux-json", "pool_cells": 524288},
        "data_quality": {"slots": {"class": "authoritative"}},
        "slots": [
            {"slot": "0", "state": "idle", "held_tokens": 27000, "gone": False},
            {"slot": "1", "state": "idle", "held_tokens": 150, "gone": False},
            {"slot": "2", "state": "idle", "held_tokens": 90000, "gone": True},
        ],
        "sessions": [
            {"logical_id": "sessA", "label": "my long session",
             "last_slot": "0", "residency": "GPU (authoritative: slot active)"},
            {"logical_id": "sessB", "label": None, "last_slot": None,
             "residency": "UNKNOWN"},
        ],
    }

    view = ctx_view(api, list(DEFAULT_PRESETS), DEFAULT_RESERVE)

    # pool: live held = 27000 + 150 = 27150 (gone slot excluded)
    assert view["pool"]["held_tokens"] == 27150, view["pool"]
    assert view["pool"]["capacity"] == 524288
    assert view["pool"]["occupancy_pct"] == round(100.0 * 27150 / 524288, 1)
    assert view["pool"]["occupancy_basis"] == "configured-capacity estimate"
    # the gone slot is still listed but flagged
    assert [s["gone"] for s in view["pool"]["slots"]] == [False, False, True]

    # session A: held 27000 + reserve 16384 = 43384 -> min preset 64K (65536)
    a = [s for s in view["sessions"] if s["label"] == "my long session"][0]
    assert a["held_tokens"] == 27000
    assert a["min_safe_preset"] == 65536 and a["min_safe_preset_label"] == "64K"
    # 64K window (65536) vs 27000+16384=43384 -> safe; 160K..384K all safe
    assert a["presets"]["64K"] == P_SAFE
    assert a["presets"]["384K"] == P_SAFE
    # verify the too-small/tight/safe logic directly on a 90000-held session:
    # held=90000, held+reserve=106384
    assert classify_preset(65536, 90000, 16384) == P_SMALL   # 65536 < 90000
    assert classify_preset(95000, 90000, 16384) == P_TIGHT   # 90000<=95000<106384
    assert classify_preset(110000, 90000, 16384) == P_SAFE   # 110000>=106384
    assert classify_preset(131072, 90000, 16384) == P_SAFE   # 131072>=106384
    # min-safe for 90000 held + 16384 = 106384 -> smallest preset >= that = 128K
    assert min_safe_preset(list(DEFAULT_PRESETS), 90000, 16384) == 131072

    # session B: no slot -> held None -> everything unknown, no min preset
    b = [s for s in view["sessions"] if s["id"] == short_id("sessB")][0]
    assert b["held_tokens"] is None
    assert b["min_safe_preset"] is None
    assert all(v == P_UNKNOWN for v in b["presets"].values())

    # a session whose held+reserve exceeds every preset -> min preset None
    assert min_safe_preset(list(DEFAULT_PRESETS), 400000, 16384) is None

    # klabel + short_id
    assert klabel(131072) == "128K" and klabel(95000) == "95000"
    assert len(short_id("x")) == 8 and short_id("x") == short_id("x")
    assert short_id(None) is None

    # JSON-serialisable (what the endpoint emits)
    json.dumps(view)

    print("ctx_view selftest ok: %d presets, min-safe(sessA)=%s, pool occ=%s%%"
          % (len(view["presets"]), a["min_safe_preset_label"],
             view["pool"]["occupancy_pct"]))
    return True


if __name__ == "__main__":
    _selftest()
