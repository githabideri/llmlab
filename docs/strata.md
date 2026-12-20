# Strata — reading what the engine reports

**Status:** Active (added 2026-10-09)

Strata is the sparse-expert engine serving the flash-next, inkling and qwen4 class models. Launch flags are
serving facts and belong on the model card; this doc owns the *semantics* of what the engine
reports, and the project's supply-chain rules for running it, so a card can point here
instead of carrying an explanation.

## `spec` is the effective window, not the flag

The engine mutates the parsed `--spec` value at startup when the prompt/suffix drafter is
active (on by default, `--suffix-draft 3`). With `mtp_max_t == 0` it takes `mtp_max_t = spec`
and widens the verify window to `min(spec + 2, 8)` (`src/program/generate.cpp` L2192-2199,
v0.1.41). So a launch line of `--spec 4` reports `spec: 6` in `/metrics`.

Read the reported number as the effective window, the flag as the request. A reported `spec`
larger than the flag is the default widening, not config drift — confirm by checking that the
reported `mtp_max` equals the flag value and `lookup` equals the drafter default.

`--lookup-chain K` widens further (`max(spec, min(mtp_max_t + K, 8))`). Note the field naming
trap: the metrics `lookup` field is `suffix_draft`, not `lookup_chain`.

## The other fields

| Field | What it is | What it is evidence of |
|---|---|---|
| `arena_mib` | arena memory in use | whether the resident budget is being consumed as intended |
| `expert_slots` | resident expert slots | ladder fill — compare with the model's expert count, not with a target |
| `vram_free_mib` | free VRAM | headroom for the next tier; near zero means the ladder is at its ceiling |
| `pcie_frac` | PCIe transfer fraction | how much work is spilling off-card — the number that separates a resident run from a spilling one |

These are engine-reported state, not measured performance. Measured performance belongs on the
card, with the data file behind it.

## Security & supply chain

The official distribution path (`bash <(curl … update.sh)`, then `python3 setup.py
--install`) has three supply-chain properties worth knowing before using it; the October 2026
critique of the project ([the "maybe wait on this one" video](https://www.youtube.com/watch?v=i18vpg0T-mk),
Unbiased Bob, and the follow-ups it triggered) made them explicit:

1. **`update.sh` is a moving target by design.** It fetches the newest release binary at run
   time, the default is *auto-update on* (`STRATA_NO_AUTO_UPDATE=0`), and the model weights
   come from whatever repo string is in the installer at that moment
   (`huggingface.co/Strata-ML/…`). No hash pinning, no TOFU check.
2. **`setup.py` executes on your host during install.** It grew from ~1,700 to ~7,000 lines in
   a few weeks — the whole codebase effectively ships through this one file. The maintainer
   acknowledged the criticism: "setup.py has become a remote code execution channel. That is
   … an oversight. It should be broken into smaller pieces and the install step should be
   pinned to a hash."
3. **The git history was rewritten 2026-10-06** ([issue #1276](https://github.com/Niko1221/Strata/issues/1276):
   "Git history was rewritten. All PRs/commits are gone") — the same day the v0.1.41 model
   line was announced. A clone on the old history cannot fetch-upgrade; a version move is a
   deliberate re-branch.

Two further points from the video, verified against our builds: the MCP client ships in the
binary (never configured here; its egress code is inert), and an image-URL fetch path exists
(wired but unused — we serve local models only).

### How this project runs Strata (current 3060 deployments)

None of the three properties above is active, with one documented exception (below):

- **Pinned source, compiled locally.** Every box builds the engine from a source clone at an
  exact commit with in-tree CMake builds; the build logs are kept. No release binary is
  ever downloaded — with the one exception below. As of 2026-12-13 the pins are: the backup
  and secondary boxes at the v0.1.39/v0.1.41 tags (the 35B box on the branch merge carrying
  the v0.1.41 main); the BD775i flash-next lanes as NixOS derivations of the same recipe at
  v0.1.41 (two-consumer) and v0.1.45 (solo); the BD775i inkling lanes at strata-inkling
  commit 4560d037 (stock, vision-capable) and the PolyStrata fork at 42e489d1.
- **Two documented exceptions, both Qwen4 prebuilt.** The BD775i's boot-resident Qwen4-35B-A3B deployment runs the released q4-lite prebuilt, because the Qwen4 hybrid main-engine path only exists in that release line: 0.1.76 until 2026-12-20, **0.1.84 since then** (the v0.2.34 bundle, the shared-KV-pool / prefix-CoW release; sha256 + md5 hash-identical to the second GPU server's production copy, so the two Qwen4 nodes now run the exact same engine). It is re-linked against the OS driver (the loader step is the NixOS-specific one), hash-pinned at deploy time, isolated in its own directory and unit (`/var/lib/strata-q4lite-0.1.84/` + `/var/lib/strata-control-0.1.84/`), LAN-only like the rest, and `STRATA_NO_AUTO_UPDATE=1` set declaratively in the unit since 2026-12-13. The 0.1.76 tree stays at `/var/lib/strata-q4/` as the dormant rollback. The second GPU server runs the same 0.1.84 prebuilt (12-19). Everything else in this section applies to both. Note (12-20, corrected by the forensics closeout): the shared-pool env vars and the engine's in-process prefix cache are separate things — the re-send speedup the BD775i upgrade chased is the in-process one (it reproduces with the pool env unset: 68.1 s → 0.54 s). **On the BD775i node the pool is not active at all:** the 0.1.84 source (v0.2.34) gates the shared pool on `kv_resident <= 0` (plus serve, batch ≥ 2, no elastic, QSA layers present), and the node runs `--kv-resident 20480` — so the env vars in its unit are inert, and the arena would not fit anyway (it is a single GPU-VRAM `cudaMalloc`, ~2.3 GiB per QSA layer per 1M tokens: the 2M-cell pool is ~22.8 GiB on a 12 GB card). The "shared memory" that node's `free` shows (24 GiB at window time, 43.6 GiB by evening) is the **resident** pages of two private 10.31 GiB per-slot KV arenas plus the 12 GiB page-locked expert complement, backed by driver-VMM `/dev/zero` file mappings and accounted as shared - a resident quantity, distinct from the mapped totals (32.6 GiB at window time; the arenas grow with usage) - and not a shared object. The secondary GPU server's 524,288-cell pool (~5.7 GiB VRAM) *is* active there (`--kv-resident 0` passes the gate) and its prefix CoW is the measured case; its value is cross-process sharing (the vision-sidecar shape), not single-process re-sends. See the 12-20 forensics report. Note (12-20 afternoon): batch mode has two engine-side costs on this line — `--batch` hard-disables the adaptive expert prefetch (an explicit `STRATA_ADAPT_FETCH` is ignored while `--batch` is set; warm-tier prefill still lands within ~10% of batch 1), and MTP drafting, while it works under batch 2 (79-80% acceptance), multiplies prefill ~6× in the batch shape (142K: 95 s → 593 s) — the Qwen4 node therefore runs batch 2 with MTP off.
- **Local modifications are declared and minimal.** The only changes are a couple of
  documented `setup.py` lines (skipping the ~36 GB expert-weight staging where the box can't
  fit it); the unmodified original is kept alongside. Nothing else in the tree is touched.
- **No auto-update, ever** (`STRATA_NO_AUTO_UPDATE=1`). A version move is a deliberate,
  logged action (new clone, rebuild, re-test), never a background fetch. The Qwen4 0.1.84
  prebuilt is the one flagged exception (above); the 12-20 move from 0.1.76 to 0.1.84
  followed this rule: the release was fetched once, hash-verified against the sibling
  deployment before a single byte was installed, and the old tree was kept untouched.
- **No network exposure.** The engine API binds to loopback only; where a service needs a
  front door it is a local proxy with its own random API key. The weights are local files;
  the runtime makes no outbound calls in this configuration.

### If you are running the official install

You inherit the trust model above: the installer's word is the supply chain. Mitigations in
order of effect: build from a pinned tag commit instead of `update.sh`; disable auto-update;
keep your own auth in front of the API; and treat every update as a re-decision, because the
project's history has already been rewritten once. The video's author maintains a fork
(`UnbiasedStrata`) as an alternative distribution.

**Status as of 2026-10-10:** the maintainer has acknowledged the issues publicly and promised
the pinned-hash install; no fixing commits had landed yet (upstream's newest commit still
predates the video). Check the upstream repo before assuming the official path is improved.

**The llama.cpp side, checked (2026-10-10):** mainline has merged the one community PR aimed at this class of engine — #29887, "a GPU cache for MoE experts kept in host memory" (2026-10-07): an LRU cache for host-resident experts, only misses uploaded, small batches only, off by default (`--moe-cache-mib N`). It cannot be deployed on a 12 GB card at 128K context (no VRAM headroom — see the
[10-10 Re-A/B report](../reports/2026-10-10-llamacpp-mainline-rebuild-35b-a3b-single-3060.md)), which is part of why the Strata card on such a box still earns its keep.

**State as of 2026-12-01:** the stock 0.1.70 engine's flat ~145 t/s prefill on the Inkling family was identified as a dead tensor-core path (TG=1) that 0.1.71's TG=8 fixes 3.0-3.9× — upstream issue material, and the reason the BD775i inkling lane runs the PolyStrata fork rather than waiting on a fixed native build. The Qwen4 family entered llama.cpp master as `model: qwen4` (PR #33626, untagged at the time of the BD775i deployment) and is read by Strata as `qwen4exp` geometry.
