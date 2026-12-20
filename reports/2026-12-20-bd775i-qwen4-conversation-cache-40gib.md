# BD775i Qwen4: 40 GiB conversation cache, and what the "shared KV pool" actually does

Date: 2026-12-20 (second window; the machine's 11:1x-12:0x). Follow-up to
[2026-12-20-bd775i-qwen4-0.1.84-upgrade-1m-pool-cow](2026-12-20-bd775i-qwen4-0.1.84-upgrade-1m-pool-cow.md),
which shipped the engine upgrade the same morning.

> **Update (2026-12-20, forensics closeout):** this report's "what the shared KV pool actually does" framing is superseded by [2026-12-20-bd775i-qwen4-kv-allocation-forensics](2026-12-20-bd775i-qwen4-kv-allocation-forensics.md): on this node the pool is not active at all (gated by `kv_resident > 0`; the arena would be a GPU-VRAM allocation that cannot fit the 12 GB card). The in-process prefix cache distinction made here is confirmed and extended. The conversation-cache mechanics and measurements are unaffected.

## Objective

Keep several long conversations warm at the same time on the 96 GB node
(its whole reason for existing), while keeping the native 1M window and the
single-user speed. Constraint from the owner: a bounded 45-minute maintenance
window, prompt restoration of inference afterwards, no reboot, no downloads,
no extended campaign.

## First, a correction: the pool is not what made the re-send fast

The morning report attributed the 85.5 s → 0.53 s re-send to the shared KV
pool / prefix CoW. That attribution was wrong, and the second-window test
disambiguated it. The 0.1.84 engine keeps an **in-process** cross-conversation
prefix cache (the 0.1.76-era intra-process KV cache, still present and active
with `--conversation-cache-mib 0` and all three `STRATA_*` env vars unset).
A no-pool engine run on the same box re-sent the same 128K conversation in
**68.1 s cold → 0.54 s warm, 130,690/130,694 tokens cached** — indistinguishable
from the pool-on run. The `STRATA_SHARED_KV_POOL/STRATA_SHARED_KV_CELLS/
STRATA_PREFIX_COW` variables do set a shared ~24 GiB memory region (visible
as `shared` in `free`), which is the *physical backing*, but on this
single-process node it produces no measurable user-visible difference; the
re-send speedup is the in-process cache either way. (Where the shared pool
*should* show is cross-process sharing, e.g. a sidecar vision process using
the same KV — that is the secondary GPU server's configuration shape; it was
not tested here.) The morning report carries a note pointing here.

## The campaign (40 GiB arm first)

Two arms were specified (32 GiB and 40 GiB, both 8 slots, 8 GiB minimum-free
admission, 1,024-token park floor, SSD spilling off). The selection rule
prefers 40 GiB if it holds, so the 40 GiB arm ran first and the 32 GiB arm
was skipped after it came back clean: less parking room for no measured
benefit. The 40 GiB figure is a ceiling, not a reservation — it reserves
nothing up front and grows with what is parked.

Effective engine line (captured from the process, not the config): production
shape plus `--conversation-cache-mib 40960 --conversation-cache-slots 8
--conversation-cache-min-free-mib 8192 --conversation-cache-min-tokens 1024
--conversation-spill-mib 0`, MTP-3, batch 1, 1M, int8 KV, 20K hot window.

Workload: a 256K conversation (planted fact), immediate continuation of the
same conversation, three independent 256K conversations alternated, a 512K
conversation added (which parks the others), a return to the first, and a
tool call after restoration. All lengths are real tokenized counts from the
responses.

| Turn | What happens | Wall | Cached of prompt | Fact recall |
|---|---|---|---|---|
| A1 | 256K conversation A, first | 156.6 s | 0 | ok |
| A2 | same conversation continued | **0.97 s** | 261,354/261,417 | ok |
| B1 / C1 | two other 256K conversations | 159.1 / 160.0 s | 0 | ok |
| A2b | back to A after B and C ran | **1.8 s** | 261,413/261,417 | ok |
| B2 / C2 | alternation continues | 1.27 / 1.34 s | ~261K | ok |
| D1 | a 512K conversation (A/B/C park) | 397.5 s | 0 | ok |
| A3 | back to A after the 512K | **3.71 s** | 261,354/261,430 | ok |
| tool | tool call after restoration | 2.34 s | — | ok (1 call, correct args) |

Memory over the run: used RAM 43 → 62 GiB of 92, shared (the pool's region)
flat at 24 GiB, available floor 29 GiB (well above the 8 GiB admission
floor), memory PSI `full` 0.00 at every 10/60/300 s sample, swap used 49 MB
of 16 GB (OS noise, not sustained). The four conversations cost roughly
10-12 GiB of real RAM at int8 KV — far below the 40 GiB ceiling, which is
exactly what the ceiling is for: the budget headroom is what lets the box
take on a 1M-class parked conversation later without evicting the others.

## Production state after the window

The production config is the out-of-store JSON at `/var/lib/strata-q4lite-
0.1.84/qwen4-serve-8095.json` (the unit reads it; no rebuild was needed, a
plain restart). It now carries the five flags above. Verified after the
restart, through the mux on the consumer path: a 128K conversation 68.6 s
cold → 0.84 s warm (130,687 cached), recall ok, VRAM 11,231 MiB as before,
PSI 0.00. The other two rows (Flash-Next dual, Inkling 2 Mini) stay
unloaded-on-demand as before.

**Rollback:** set `--conversation-cache-mib` back to `0` in that JSON (and
drop the four companion flags), restart the unit; ~3 min to load. The
morning's engine/rollback material is unchanged.

## Deferred by design

Full 40 GiB saturation (filling the whole budget, eviction behaviour under
excess) and a 1M-class parked-restore test are queued for a later idle
window; the window budget did not allow them, and the selection rule did not
need them. The 1M restore is the interesting one: a million-token int8 KV
is a ~10+ GiB parked object, well inside the budget, but untested.
