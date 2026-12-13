# BD775i to 96 GB: the upgrade, the power model, and the Qwen4 deployment

Date: 2026-12-13. Machine: `bd775i` (the BD775i SE hybrid-inference node; see
`docs/hardware/bd775i.md`).

**Summary:** the node went from 1×48 GiB single-channel to **2×48 GiB
dual-channel (92 GB usable)**. Both WOL paths were verified end-to-end
(S5 standby and one relay-cut wake), the buffered-load workaround was removed
on the 96 GB expectation, the supervised reboot test passed, and the
boot-resident **Qwen4-35B-A3B** deployment re-benched **unchanged within
noise** (decode 92-97 t/s, flat; prefill 1,592-2,186 t/s). This report is the
deployment record for Qwen4 on the node (the model card carries the full
analysis) and the measurement record for the upgrade itself.

## 1. The memory upgrade (measured)

- Both DIMMs report 5200 MT/s (rated 5600), one per channel; `dmidecode`
  population and speed verified before and after the power cut.
- `MemTotal` 50,326,740 → 100,949,708 KiB (48 → 92 GB usable, the remainder
  reserved).
- **Bandwidth:** `memcpy` 4 MiB sustained **50-59 GB/s** (vs 41.6 GB/s at 48 GB
  single-channel); **STREAM triad (official 2×4 bookkeeping formula, 1 GiB
  arrays) 86.5-89.2 GB/s** (256 MiB arrays: 89.2; 1 GiB: 86.5). The naive raw
  theoretical for DDR5-5200 dual-channel is 83.2 GB/s; the triad number
  exceeds it because of the formula's double-counting of the destination, so
  treat the `memcpy` figure as the actual bytes-moved rate and the triad
  figure as the standard-formula figure. Either way: the CPU side of this box
  now has dual-channel DDR5.
- The 12-13 Qwen4 re-bench (below) is unchanged vs 12-08: this deployment's
  decode is not host-RAM-bandwidth-bound. What the upgrade buys is the
  host-KV / arena-streaming regime (the flash-next shapes) — quantified by
  the next campaign, not established here.

## 2. Power model (measured, both WOL paths)

- **S5 (sleep-off): WOL works end-to-end.** Magic packet from the LAN →
  ping up in ~25 s, SSH in under a minute, full serving stack up in under 90 s.
- **AC-side relay cut (power fully off for 12+ minutes, then restored): one
  wake.** The node came up and served after the magic packet. **Caveat: this
  wake is consistent with both the PSU 5 V standby rail staying alive (ErP is
  off on this board, recorded at first boot) and a true G3 state.** The
  relay's load meter cannot resolve sub-~2 W standby draw, so the test cannot
  distinguish the two; it is reported as "one wake after relay cut", not as a
  G3-verified wake. WOL during a *mechanical* disconnection (unplugged) was
  not tested and is not claimed.
- **No auto-boot on AC restore** (BIOS 1.15): the node stays off until woken.
  The Home Assistant card was patched so one click works from any state (the
  off-branch now sends the magic packet after the plug-on delay; backup kept
  on the HA box).
- **Boot path (established while working the relay wake):** the AMI firmware
  boots a fixed raw `bzImage`+`initrd` from the ESP (a content-swap done at
  first provisioning, because this firmware's boot-list NVRAM edits do not
  persist). The initrd's init script carries no `nixos.boot` parameter, so it
  falls back to `/boot/loader/loader.conf`'s default entry, and **each
  `nixos-rebuild` activation re-points that default to the newest generation** —
  which is why the kernel-pinned rebuild output boots correctly. A belt-and-
  braces initrd swap is kept in a backup directory as the fallback. The PiKVM
  console is the recovery path.

## 3. Config change: the buffered-load workaround is out

The 48 GB single-channel box ran the flash-next lanes with
`STRATA_UNBUFFERED_LOAD=1` (O_DIRECT) because the 9.4 GiB processed-pack
complement could not fit page cache behind the 19/24 GiB pinned expert
arenas. At 92 GB usable it fits with headroom, so the env was **removed from
both `strata-serve` and `strata-solo` units on 2026-12-13** (config change,
no engine rebuild; verified out of the live unit env). **The reversal is
predicted, not measured:** the buffered-vs-O_DIRECT A/B at 96 GB, with NVMe/
PCIe instrumentation, is the next campaign's battery (with the 24/32/36 GiB
and 40 GiB-full-arena configurations from the
[2026-11-19 plan](2026-11-19-bd775i-strata-96gb-plan.md) — whose headline
config B now fits: ~54 GiB used of 92 available).

## 4. Supervised reboot test (passed)

After the flake change, `systemctl reboot`: ~70 s to first ping, booted the
**current generation**, GPU 595.104.02, `qwen4-serve` + mux answering 200 s
in, 92 GB visible. The boot-resident path is proven end-to-end; the pending
item from the 12-08 deployment is closed.

## 5. The Qwen4 deployment (the node's boot-resident default since 12-08)

Deployed 2026-12-08: Qwen4-35B-A3B (35B total / ~3B active MoE, 20.5B engram
n-gram table, 2B MTP head, 1M native context) on Strata q4-lite **0.1.76**
(released prebuilt, re-linked against the OS driver, hash-pinned at deploy —
the documented supply-chain exception, see `docs/strata.md`), 262K window,
INT8 KV, MTP-3, `effort high`, thinking on, port 8095, fronted by the node's
mux (which carries the canonical `qwen4-35b-a3b` id; the serve's reported id
is coupled to its pack name, so the mux translates both ways). It is the
default boot-resident lane; the 12-13 re-bench (below) confirms it came back
from the reboot exactly as deployed.

**12-13 re-bench at 96 GB (vs 12-08 at 48 GB):**

| Prompt | Prefill 12-13 | Decode 12-13 | Decode 12-08 |
|---|---|---|---|
| 3.3K | 2,147 | 96.9 | ~95 |
| 13K | 2,186 | 92.2 | ~95 |
| 52K | 2,099 | 93.9 | ~90 |
| 105K | 1,876 | 91.9 | ~90 |
| 210K | 1,592 | 95.7 | ~85-90 |
| 256K baseline | — | 85-100 | 85-100 |

MTP acceptance 60-75%. **Verdict: unchanged within noise.** The upgrade
benefits the host-KV / arena-streaming shapes, not this deployment.

**The 262,144 ladder rung returned HTTP 400 — diagnosed, not an engine
fault:** the bench fixture expands a `target` ~1.6× into prompt tokens, so
the 262,144 target produced a **419,455-token prompt** against the 262,144
context window, and the engine rejected it ("request exceeds the context
window; requests are never truncated"). The 256K baseline serve is healthy.
The bench's top rung is fixed in the next campaign.

**1M context (hypothesis, not validated):** memory-model arithmetic says a
1M context is ≈ 44-45 GiB at 92 usable — i.e. *predicted* to be a
fully-resident stable profile (the 48 GB ceiling was engram-eviction
pressure). A successfully allocated 1M context is not a usable 1M-token
conversation; the ladder toward 1M with retention/comprehension cells is
campaign work, not a claim.

## 6. What this report does and does not establish

- **Established (measured):** dual-channel population and speed; 92 GB
  usable; memcpy 50-59 GB/s; STREAM 86.5-89.2 (official formula); WOL from
  S5; one wake after a 12+ minute AC-side relay cut (standby-rail ambiguity
  stated); no auto-boot on AC restore; the boot-path mechanism; the reboot
  test passing; Qwen4 decode/prefill unchanged at 96 GB; the 400 diagnosis.
- **Not established (do not carry as fact):** that the buffered-load removal
  is a net gain (the A/B is campaign work); that the 1M Qwen4 context is
  usable; that the relay-cut wake was a true G3 wake; anything about WOL
  during mechanical disconnection; the 40 GiB full-arena two-conversation
  config (it now fits, it has not run).

## 7. Next (the node's standing research program)

Phase 2: finish the Qwen4 campaign claims (MTP-off control via direct engine
launch, the 90-fixture battery against the archived 27B references, the
effort curve, parking, the 1M ladder). Phase 3: the 96 GB flash-next battery
(24/32/36/full-arena, buffered vs O_DIRECT, NVMe/PCIe instrumentation,
two-conversation 200K+128K). Phases 4-6: the engine track, the model
tournament (useful-work metric, not raw throughput), and the continuous
operation (frozen control suite, hypothesis register, failure log, upstream
reviews). The 91 GB free storage budget and the no-delete policy for unique
artifacts apply throughout.

## Addendum (12-13, later the same day): auto-update declaratively off

`STRATA_NO_AUTO_UPDATE=1` is now set declaratively in all four strata
units on the node (a new configuration generation; the unit diff was
exactly that one line; the running service inherits it, verified in its
process environment). Investigation of other automatic download or
replacement mechanisms found: the 0.1.76 control layer consumes no
variable of that name (it comes from the older generation); its update
path is consent-gated by the upstream owner rule (an update never starts
by itself while a model is loaded, and a service stops before any
download) and is not wired into the service entrypoints; no update
activity appears in the service journal since the 12-08 deployment, and
no cached version-check state exists. The engine release manifest's
published hashes and the local (post-patchelf) executable hashes are
recorded in the node's runtime notes as standing pins.
