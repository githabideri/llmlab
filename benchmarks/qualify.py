"""qualify.py — the deploy gate: the REAL runner, exercised against the fixture.

This is the difference between 2026-09-10 (a dry-run proved the state machine and
then the night was spent on a wrong venv path and a quoting layer) and 2026-09-12
(cleanest night: the Python package had a selftest that executed the real code).
There is no parallel fake runner here: `Runner` runs against `FixtureBackend`,
the clients run as real subprocesses against a real in-process HTTP server, and
the historical failure corpus is replayed through the real classifier.

P0 (must all pass for a bundle to be FROZEN) — each row is the recurrence of a
specific observed failure:

   Q1  clean cell, real client over real sockets, metrics + determinism
   Q2  documented wall (25.4 GB alloc, no assert) -> EXPECTED_NEGATIVE, STOP-done,
       no "needs human review"                     [2026-09-12 gate failure]
   Q3  MiB-sized OOM below the wall -> RESOURCE_LIMIT (unit-blind matcher fix)
       [2026-09-12 classify.sh]
   Q4  meta-backend ASSERT + OOM -> BUILD_DEFECT_ASSERT / HARNESS_FAILURE, NOT
       the wall (precedence)                       [2026-09-12 B1, re-clarified 09-13]
   Q5  empty-body 200 /health -> readiness by HTTP code, cell proceeds
       [2026-09-02/09-10 body-grepping probes]
   Q6  runner hard-crash mid-campaign -> watchdog fires, restore verified,
       fresh runner RESUMES: cell 1 skipped, cell 2 runs [09-10 crash era]
   Q7  restore called twice -> idempotent: prod started once, watchdog disarmed
       once                                      [09-10 non-converging exit]
   Q8  host reboot mid-campaign (btime change) -> stop, forensics, restore,
       NO auto-resume                             [09-10 host crash]
   Q9  PVE dialect replay: temp changes rendered only from the verified command
       table; the 09-12 hand-rolled forms are rejected [2026-09-12 maint-fn.sh]
   Q10 false-complete: 2 tokens in 50 ms against min_wall_s/min_tokens gates
       -> INVALID, never PASS                     [09-10 LADDER-256k]

P1 (strongly recommended; a failure warns, does not block the freeze):
   Q11 malformed SSE frame -> HARNESS_FAILURE      [09-02 stage-1 client bugs]
   Q12 unsupported-arch control cell with documented_negative -> EXPECTED_NEGATIVE
       [09-12 B0]
   Q13 no-usage stream shape -> classifier SSE_NO_USAGE [09-10 usage lesson]

Usage:  qualify.py [--bundle DIR] [--out DIR]      exit 0 iff all P0 pass
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _load_mod(name, path):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# --------------------------------------------------------------------- helpers

class _Crash(BaseException):
    """A hard crash: not an Exception, so the runner's exit path never runs —
    exactly the mid-campaign death the watchdog exists for."""


def _spec(cells, doc_neg=None, stop_on=False, gates=None, client="llama"):
    client_block = {
        "llama": {"script": "clients/bench-llama.py",
                  "args": ["python3", "{bundle}/clients/bench-llama.py",
                           "--url", "http://127.0.0.1:{port}",
                           "--prompt-file", "{cell}/prompt.txt",
                           "--decode", "64", "--reps", "2", "--seed", "1",
                           "--json-out", "{cell}/client.json"]},
        "vllm": {"script": "clients/bench-vllm.py",
                 "args": ["python3", "{bundle}/clients/bench-vllm.py",
                          "--server", "http://127.0.0.1:{port}",
                          "--mode", "tgen", "--ctx-k", "0.064", "--ntok", "64",
                          "--reps", "2", "--min-overlap-s", "1",
                          "--out", "{cell}/client.json"]},
    }[client]
    return {
        "id": "qualify",
        "question": "platform qualification (no science)",
        "model": {"name": "fixture-1b", "quant": "Q4_K_M",
                  "artifact": {"source": "fixture", "sha256": "0" * 64}},
        "workload": {"client": "llama"},
        "client": client_block,
        "matrix": cells,
        "verdict_policy": {
            "retry": {"max": 2, "on": ["RETRYABLE_FAILURE", "RETRYABLE_INFRA"]},
            "stop_review": ["UNKNOWN"],
        },
        "repair_policy": {
            "allowed": ["runtime_path", "command_syntax", "parser_exception",
                        "log_format_support", "missing_fixture_copy", "quoting"],
            "requires_owner": ["metric_threshold", "workload", "expected_outcome",
                               "model", "quant", "benchmark_duration", "build_when_scientific"],
            "forbidden": ["delete_evidence", "invalid_to_pass", "skip_required_cell",
                          "rewrite_previous_attempt"],
        },
        "stop_policy": {"deadline_h": 0.05, "cell_max_s": 120},
    }


def _cell(cid, doc_neg=None, gates=None, stop_on=False):
    c = {"cell": cid,
         "launch": {"binary": "/opt/<build>/bin/llama-server",
                    "args": ["-m", "{model}", "-ngl", "99", "-c", "4096",
                             "--port", "{port}", "--host", "127.0.0.1"]},
         "requests": [{"kind": "completion", "prompt_tokens": 32, "decode": 64, "reps": 2}],
         "gates": gates or {"min_wall_s": 0.1, "min_tokens": 32, "min_tps": 1,
                            "require_determinism": True}}
    if doc_neg is not None:
        c["expects"] = {"documented_negative": doc_neg}
        c["stop_on_expected_negative"] = bool(stop_on)
    return c


def _profile(tmp, fault="ok"):
    return {
        "id": "fixture",
        "host": {"ssh": "fixture-host"},
        "target": {"ssh": "fixture-target"},
        "pve": {"version": 9, "dialect": "pve9"},
        "gpu": [{"model": "RTX 3060 12GB", "bdf": "00:01.0"}],
        "prod": {"unit": "fixture-prod",
                 "stop": "systemctl stop fixture-prod",
                 "start": "systemctl start fixture-prod",
                 "health_url": "http://127.0.0.1:8080/health",
                 "live_check_cmd": "curl -s fixture-live && echo LIVE_OK"},
        "storage": {"results": os.path.join(tmp, "results"),
                    "min_free_bytes": 1 << 30,
                    "model_path": "/mnt/<models>/gguf/fixture-1b.gguf"},
        "window": {"dir": os.path.join(tmp, "watchdog"),
                   "script": "/usr/local/bin/campaign-watchdog.sh",
                   "lease": os.path.join(tmp, "campaign.lock"),
                   "heartbeat": os.path.join(tmp, "campaign-hb"),
                   "restore_result": os.path.join(tmp, "results", "RESTORE-RESULT.md")},
        "deploy": {"target_dir": os.path.join(tmp, "bundle")},
        "readiness": {"attempts": 5, "sleep": 0.2},
        "ports": {"base": 18100},
    }


def _ctx(tmp, fault, spec=None, profile=None):
    """Assemble (runner, backend, run_dir, freeze) for a scenario."""
    from benchmarks import freeze as freeze_mod, runner as runner_mod
    from benchmarks.backends.fixture import FixtureBackend
    profile = profile or _profile(tmp, fault)
    spec = spec or _spec([_cell("c1")])
    run_dir = os.path.join(tmp, "runs", spec["id"] + "-" + fault)
    os.makedirs(run_dir, exist_ok=True)
    spec_file = os.path.join(tmp, "spec.yaml")
    import json as _json
    with open(spec_file, "w") as f:
        f.write(_json.dumps(spec, indent=2))
    bundle_dir = os.path.dirname(os.path.abspath(__file__))
    fz = freeze_mod.bake("qualify-" + fault, spec_file, spec,
                         bundle_dir, "fixture", {"p0": "pending"})
    freeze_mod.write(run_dir, fz)
    b = FixtureBackend(profile, bundle_dir, run_dir, fault=fault)
    r = runner_mod.Runner(spec, profile, fz, run_dir, b, bundle_dir, max_attempts=1)
    return r, b, run_dir, fz, spec, profile


P0 = []
P1 = []


def p0(name, failure):
    P0.append((name, failure))
    return failure


def p1(name, failure):
    P1.append((name, failure))
    return failure


# ------------------------------------------------------------------ P0 scenarios

def q1_clean(tmp):
    from benchmarks.runner import Runner
    r, b, run_dir, fz, spec, prof = _ctx(tmp, "ok")
    fin = r.run()
    ok = (fin["final"] == "completed" and fin["cells"].get("c1") == "PASS"
          and fin["valid"] and not fin["restore"].get("restored") is False
          and fin["restore"]["restored"] is True)
    a = os.path.join(run_dir, "attempts", "c1-01")
    art_ok = all(os.path.exists(os.path.join(a, f))
                 for f in ("launch.sh", "meta.json", "prompt.txt", "client.json",
                           "verdict.json", "nvml.csv"))
    cli = json.load(open(os.path.join(a, "client.json")))
    det_ok = cli.get("determinism") in ("OK", "SINGLE")
    return ok and art_ok and det_ok, \
        f"final={fin['final']} cell={fin['cells'].get('c1')} artifacts={art_ok} det={det_ok}"


def q2_documented_wall(tmp):
    r, b, run_dir, fz, spec, prof = _ctx(tmp, "fail-oom-25g",
                                         spec=_spec([_cell("wall",
                                                           doc_neg=["WALL_VRAM_FIT"],
                                                           stop_on=True)]))
    fin = r.run()
    ok = (fin["final"] == "expected-negative"
          and fin["cells"].get("wall") == "EXPECTED_NEGATIVE"
          and fin["restore"]["restored"] is True)
    return ok, f"final={fin['final']} cell={fin['cells'].get('wall')} (want expected-negative, NOT review)"


def q3_mib_oom(tmp):
    from benchmarks.classifier import engine
    # the 09-12 classifier bug: 'MiB' sizes were invisible -> 'generic OOM'
    res = engine.classify("allocating 8589.93 MiB on device 0: cudaMalloc failed: out of memory")
    ok = res["class"] == "CUDA_OOM"
    r, b, run_dir, fz, spec, prof = _ctx(tmp, "fail-oom-mib")
    fin = r.run()
    ok = ok and fin["cells"].get("c1") == "RESOURCE_LIMIT"
    return ok, f"classifier={res['class']} cell={fin['cells'].get('c1')} (want CUDA_OOM/RESOURCE_LIMIT)"


def q4_meta_assert(tmp):
    from benchmarks.classifier import engine
    log = ("ggml-backend-meta.cpp:1760: GGML_ASSERT(meta_buf_ctx->bufs[i]) failed\n"
           "allocating 24224.99 MiB on device 0: cudaMalloc failed: out of memory\n"
           "alloc_tensor_range: failed to allocate CUDA0 buffer of size 25401738496")
    res = engine.classify(log)
    ok = res["class"] == "BUILD_DEFECT_ASSERT"     # assert outranks the 25.4 GB OOM
    r, b, run_dir, fz, spec, prof = _ctx(tmp, "fail-assert")
    fin = r.run()
    v = fin["cells"].get("c1")
    ok = ok and v == "HARNESS_FAILURE" and not fin["final"] == "expected-negative"
    return ok, f"classifier={res['class']} cell={v} (want BUILD_DEFECT_ASSERT/HARNESS_FAILURE, not the wall)"


def q5_empty_200_health(tmp):
    from benchmarks.classifier import engine
    res = engine.classify_response("health", "")
    ok = res["class"] == "HTTP_EMPTY_200"
    r, b, run_dir, fz, spec, prof = _ctx(tmp, "prod-health-empty200")
    fin = r.run()
    ok = ok and fin["final"] == "completed" and fin["cells"].get("c1") == "PASS"
    return ok, f"health-shape={res['class']} final={fin['final']} cell={fin['cells'].get('c1')} (empty 200 must proceed)"


def q6_crash_watchdog_resume(tmp):
    """Hard crash mid-campaign: the watchdog restores; a fresh runner resumes
    (cell 1 skipped as complete, cell 2 runs)."""
    from benchmarks import runner as runner_mod
    from benchmarks.backends.fixture import FixtureBackend
    from benchmarks import freeze as freeze_mod
    spec = _spec([_cell("c1"), _cell("c2")])
    spec_file = os.path.join(tmp, "spec.yaml")
    import json as _json
    with open(spec_file, "w") as f:
        f.write(_json.dumps(spec, indent=2))
    run_dir = os.path.join(tmp, "runs", "q6-crash")
    os.makedirs(run_dir, exist_ok=True)
    bundle_dir = os.path.dirname(os.path.abspath(__file__))
    fz = freeze_mod.bake("q6", spec_file, spec, bundle_dir, "fixture",
                         {"p0": "pending"})
    freeze_mod.write(run_dir, fz)
    b1 = FixtureBackend(_profile(tmp), bundle_dir, run_dir, fault="ok")
    # crash after the first cell completes: run cell 1 manually, then hard-kill
    r1 = runner_mod.Runner(spec, _profile(tmp), fz, run_dir, b1, bundle_dir, max_attempts=1)
    r1.run.__globals__["_Crash"] = _Crash
    try:
        # monkeypatch: after the first cell, die hard (no exit path runs)
        orig = r1._run_cell
        def crash_after_first(cell, idx):
            v = orig(cell, idx)
            if cell["cell"] == "c1":
                r1.cells_done[cell["cell"]] = v
                r1._state_save()
                raise _Crash()
            return v
        r1._run_cell = crash_after_first
        r1.run()
        crashed = False
    except _Crash:
        crashed = True
    # the watchdog fires (deadline/lease still held)
    b1.simulate_watchdog_fire()
    restored = b1.watchdog.get("fired") and b1.prod_state == "active"
    rr = os.path.join(b1.p["window"]["restore_result"])
    rr_ok = os.path.exists(rr) and "VERDICT: RESTORED" in open(rr).read()
    # a FRESH runner (fresh process, same run dir) resumes
    b2 = FixtureBackend(_profile(tmp), bundle_dir, run_dir, fault="ok")
    r2 = runner_mod.Runner(spec, _profile(tmp), fz, run_dir, b2, bundle_dir, max_attempts=1)
    fin = r2.run()
    resumed = ("CELL_SKIPPED" in [json.loads(l)["event"] for l in open(os.path.join(run_dir, "events.jsonl"))]
               and fin["cells"].get("c1") == "PASS" and fin["cells"].get("c2") == "PASS"
               and fin["final"] == "completed")
    ok = crashed and restored and rr_ok and resumed
    return ok, f"crashed={crashed} watchdog_restored={restored} result_file={rr_ok} resume={resumed} final={fin['final']}"


def q7_restore_idempotent(tmp):
    from benchmarks.window import Window
    from benchmarks.backends.fixture import FixtureBackend
    from benchmarks import freeze as freeze_mod
    spec = _spec([_cell("c1")])
    spec_file = os.path.join(tmp, "spec.yaml")
    import json as _json
    with open(spec_file, "w") as f:
        f.write(_json.dumps(spec, indent=2))
    run_dir = os.path.join(tmp, "runs", "q7")
    os.makedirs(run_dir, exist_ok=True)
    bundle_dir = os.path.dirname(os.path.abspath(__file__))
    fz = freeze_mod.bake("q7", spec_file, spec, bundle_dir, "fixture",
                         {"p0": "pending"})
    freeze_mod.write(run_dir, fz)
    b = FixtureBackend(_profile(tmp), bundle_dir, run_dir)
    w = Window(b, _profile(tmp), run_dir, deadline_h=1)
    w.enter()          # the 09-10 state: prod was down when exit ran twice
    r1 = w.exit("first")
    r2 = w.exit("second")
    starts = sum(1 for e in b.events() if e == "prod_start")
    disarms = sum(1 for e in b.events() if e == "disarm_watchdog")
    ok = (r1["restored"] is True and r2["restored"] is True
          and starts == 1 and disarms == 1 and r1 == r2)
    return ok, f"prod_start x{starts} disarm x{disarms} (want 1/1); r1={r1['restored']} r2={r2['restored']}"


def q8_host_reboot(tmp):
    from benchmarks.backends.fixture import FixtureBackend
    from benchmarks import freeze as freeze_mod
    spec = _spec([_cell("c1"), _cell("c2")])
    spec_file = os.path.join(tmp, "spec.yaml")
    import json as _json
    with open(spec_file, "w") as f:
        f.write(_json.dumps(spec, indent=2))
    run_dir = os.path.join(tmp, "runs", "q8")
    os.makedirs(run_dir, exist_ok=True)
    bundle_dir = os.path.dirname(os.path.abspath(__file__))
    prof = _profile(tmp)
    fz = freeze_mod.bake("q8", spec_file, spec, bundle_dir, "fixture",
                         {"p0": "pending"})
    freeze_mod.write(run_dir, fz)
    b = FixtureBackend(prof, bundle_dir, run_dir, fault="reboot-mid")
    b.reboot_after_checks = 1          # first btime read is T0; after that it jumps
    from benchmarks import runner as runner_mod
    r = runner_mod.Runner(spec, prof, fz, run_dir, b, bundle_dir, max_attempts=1)
    fin = r.run()
    forensics = os.path.exists(os.path.join(run_dir, "host-forensics.txt"))
    no_resume = fin["final"] == "stopped-host-failure" and "c2" not in fin["cells"]
    ok = no_resume and forensics and fin["restore"]["restored"] is True
    return ok, f"final={fin['final']} cells={fin['cells']} forensics={forensics} (want stop, no auto-resume, prod restored)"


def q9_pve_dialect(tmp):
    from benchmarks import dialects
    good = dialects.render("pve9", "memory_set", "lxc", id=382, mi=61440)
    ok = (good == "pct set 382 --memory 61440")
    # the 09-12 hand-rolled forms must be unrenderable (not in the table)
    bad1 = dialects.render("pve9", "memory_kv", "lxc", id=382, mi=61440)   # 'memory:NNN' style
    bad2 = dialects.render("pve9", "restart", "lxc")                      # 'pct restart'
    ok = ok and bad1 is None and bad2 is None
    # dogfood #2 (2026-09-13): the guest axis. VMs use qm, and a pct command
    # must NOT validate for a vm profile (and vice versa).
    vm_good = dialects.render("pve9", "memory_set", "vm", id=135, mi=9216)
    ok = (ok and vm_good == "qm set 135 --memory 9216"
          and dialects.validate("pve9", vm_good, "vm")
          and not dialects.validate("pve9", vm_good, "lxc")
          and not dialects.validate("pve9", "pct set 135 --memory 9216", "vm")
          and not dialects.validate("pve9", "qm set 135 memory:9216", "vm"))
    # and the rendered form must flow through apply_temp_changes
    from benchmarks.backends.fixture import FixtureBackend
    from benchmarks import freeze as freeze_mod
    spec = _spec([_cell("c1")])
    spec_file = os.path.join(tmp, "spec.yaml")
    import json as _json
    with open(spec_file, "w") as f:
        f.write(_json.dumps(spec, indent=2))
    run_dir = os.path.join(tmp, "runs", "q9")
    os.makedirs(run_dir, exist_ok=True)
    bundle_dir = os.path.dirname(os.path.abspath(__file__))
    prof = _profile(tmp)
    prof["temp_changes"] = [{"cmd": good, "undo": "pct set 382 --memory 16384"}]
    fz = freeze_mod.bake("q9", spec_file, spec, bundle_dir, "fixture",
                         {"p0": "pending"})
    freeze_mod.write(run_dir, fz)
    b = FixtureBackend(prof, bundle_dir, run_dir)
    from benchmarks.window import Window
    w = Window(b, prof, run_dir, deadline_h=1, temp_changes=prof["temp_changes"])
    w.enter()
    applied = [e for e in b.events() if e.startswith("apply_temp_changes")]
    ok = ok and any(good in a for a in applied)
    return ok, f"rendered={good!r} bad1={bad1} bad2={bad2} applied={applied[:1]}"


def q10_false_complete(tmp):
    r, b, run_dir, fz, spec, prof = _ctx(
        tmp, "tiny-fast",
        spec=_spec([_cell("c1", gates={"min_wall_s": 0.5, "min_tokens": 32, "min_tps": 1})]))
    fin = r.run()
    ok = (fin["cells"].get("c1") == "INVALID" and fin["final"] != "completed")
    return ok, f"cell={fin['cells'].get('c1')} final={fin['final']} (2 tokens in 50 ms must be INVALID, not PASS)"


# ------------------------------------------------------------------ P1 scenarios

def q11_malformed_sse(tmp):
    from benchmarks.classifier import engine
    res = engine.classify_response("sse", "Expecting value: line 1 column 2 (char 1)")
    ok = res["class"] == "SSE_MALFORMED"
    r, b, run_dir, fz, spec, prof = _ctx(tmp, "sse-malformed")
    fin = r.run()
    ok = ok and fin["cells"].get("c1") == "HARNESS_FAILURE"
    return ok, f"classifier={res['class']} cell={fin['cells'].get('c1')} (malformed stream = our client broke)"


def q12_arch_control(tmp):
    r, b, run_dir, fz, spec, prof = _ctx(
        tmp, "fail-arch",
        spec=_spec([_cell("ctrl", doc_neg=["UNSUPPORTED_ARCH"], stop_on=True)]))
    fin = r.run()
    ok = fin["final"] == "expected-negative" and fin["cells"].get("ctrl") == "EXPECTED_NEGATIVE"
    return ok, f"final={fin['final']} cell={fin['cells'].get('ctrl')} (control cell documents the unsupported arch)"


def q13_no_usage(tmp):
    from benchmarks.classifier import engine
    res = engine.classify_response("usage", None)
    ok = res["class"] == "SSE_NO_USAGE"
    return ok, f"classifier={res['class']} (no usage -> token closure unavailable is a known shape)"


def q14_corpus_replay(tmp):
    """The historical failure corpus — every fixture must classify to its .expect."""
    from benchmarks.classifier import engine
    corpus = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "failures")
    failures = []
    for f in sorted(os.listdir(corpus)):
        if not (f.endswith(".log") or f.endswith(".resp")):
            continue
        expect = open(os.path.join(corpus, f + ".expect")).read().strip()
        if f.endswith(".log"):
            got = engine.classify(open(os.path.join(corpus, f)).read())["class"]
        else:
            kind = f.split(".")[0].split("-")[0]      # health / sse / usage
            body = open(os.path.join(corpus, f)).read().strip()
            got = engine.classify_response(kind, body)["class"]
        if got != expect:
            failures.append(f"{f}: got {got}, want {expect}")
    return (not failures), (", ".join(failures) if failures else f"{len(os.listdir(corpus)) // 2} fixtures")


# Q24-Q27 test bodies (spliced into qualify.py by the maintainers) —
# LMCache-campaign platform features: sidecar lifecycle, segment relaunch,
# zero-count effect gate, probe substitution + isolation reset + declared
# documented-negative.
def _mk2(tmp, cells):
    import json as _j
    from benchmarks import runner as runner_mod
    from benchmarks.backends.fixture import FixtureBackend
    bundle = os.path.join(tmp, "bundle")
    os.makedirs(os.path.join(bundle, "clients"), exist_ok=True)
    with open(os.path.join(bundle, "clients", "test-client.py"), "w") as f:
        f.write(_client_recorder())
    spec = {"id": "t", "owner": "t",
            "model": {"name": "m", "quant": "q",
                      "artifact": {"source": "gguf", "sha256": "0" * 64}},
            "workload": {"client": "x"},
            "client": {"script": "clients/test-client.py",
                       "args": ["python3", "{bundle}/clients/test-client.py",
                                "--url", "http://127.0.0.1:{port}",
                                "--json-out", "{cell}/client.json"]},
            "matrix": cells,
            "sidecar": {"script": "/opt/cam/sidecar.sh"},
            "verdict_policy": {"retry": {"max": 1, "on": ["RETRYABLE_FAILURE"]},
                               "stop_review": ["UNKNOWN"]},
            "stop_policy": {"deadline_h": 0.1, "cell_max_s": 60}}
    prof = _profile(tmp)
    prof["readiness"] = {"attempts": 20, "sleep": 0.1}
    prof["window"].update({"health_wait_s": 5})
    run_dir = os.path.join(tmp, "runs", "t")
    b2 = FixtureBackend(prof, bundle, run_dir)
    r2 = runner_mod.Runner(spec, prof, {}, run_dir, b2, bundle, max_attempts=1)
    return b2, r2


def _lmcache_fixture_campaign(tmp, spec_extra, client_src, fault="ok"):
    import json as _json
    from benchmarks import runner as runner_mod
    from benchmarks.backends.fixture import FixtureBackend
    bundle = os.path.join(tmp, "bundle")
    os.makedirs(os.path.join(bundle, "clients"), exist_ok=True)
    with open(os.path.join(bundle, "clients", "test-client.py"), "w") as f:
        f.write(client_src)
    cells = spec_extra.pop("cells")
    spec = {"id": "t", "owner": "t",
            "model": {"name": "m", "quant": "q",
                      "artifact": {"source": "gguf", "sha256": "0" * 64}},
            "workload": {"client": "x"},
            "client": {"script": "clients/test-client.py",
                       "args": ["python3", "{bundle}/clients/test-client.py",
                                "--url", "http://127.0.0.1:{port}",
                                "--json-out", "{cell}/client.json"]},
            "matrix": cells,
            "verdict_policy": {"retry": {"max": 1, "on": ["RETRYABLE_FAILURE"]},
                               "stop_review": ["UNKNOWN"]},
            "stop_policy": {"deadline_h": 0.1, "cell_max_s": 60}}
    spec.update(spec_extra)
    prof = _profile(tmp)
    prof["readiness"] = {"attempts": 20, "sleep": 0.1}
    prof["window"].update({"health_wait_s": 5})
    run_dir = os.path.join(tmp, "runs", "t")
    b = FixtureBackend(prof, bundle, run_dir, fault=fault)
    r = runner_mod.Runner(spec, prof, {}, run_dir, b, bundle, max_attempts=1)
    r.run()
    return b, r


def _client_recorder(declared=None, probe=None):
    import json as _j
    d = _j.dumps(declared or {})
    p = _j.dumps(probe or {})
    src = ('import argparse, json, urllib.request\n'
           'a = argparse.ArgumentParser()\n'
           'a.add_argument("--url"); a.add_argument("--json-out")\n'
           'a.add_argument("--segment", default=None); a.add_argument("--segments", default=None)\n'
           'a.add_argument("--dirty", action="store_true")\n'
           'a = a.parse_args()\n'
           'body = json.dumps({"prompt": "hi", "n_predict": 4}).encode()\n'
           'req = urllib.request.Request(a.url + "/completion", data=body,\n'
           '                             headers={"Content-Type": "application/json"})\n'
           'urllib.request.urlopen(req, timeout=30).read()\n'
           'res = {"valid": True, "rows": [{"decode_tps": 10.0, "decode_tokens": 4,\n'
           '        "wall_s": 0.5, "seg": a.segment}], "segment": a.segment}\n'
           + d + '.update(res)\n'
           + 'if ' + p + ':\n'
           + '    json.dump(' + p + ', open(a.json_out.replace("client.json", "probe.json"), "w"))\n'
           'json.dump(res, open(a.json_out, "w"))\n'
           'if a.segment is not None:\n'
           "    json.dump(res, open(a.json_out.replace('client.json', 'seg-' + str(a.segment) + '.json'), 'w'))\n"
           'print("ok")\n')
    return src


def q24_sidecar_lifecycle(tmp):
    # G1 (2026-09-13 LMCache): the window-level sidecar outlives per-cell
    # restarts; it dies exactly once — at the window's exit path — and the
    # watchdog fire path kills it too.
    cell = {"cell": "c1", "launch": {"binary": "/bin/true",
                                     "args": ["--port", "{port}"]},
            "requests": [{"kind": "completion", "prompt_tokens": 16,
                          "decode": 4, "reps": 1}],
            "gates": {"min_wall_s": 0.1}}
    b, r = _lmcache_fixture_campaign(
        tmp, {"cells": [cell],
              "sidecar": {"script": "/opt/cam/sidecar.sh",
                          "health_url": "http://127.0.0.1:1"}},
        _client_recorder())
    def idx(log, prefix):
        for i, e in enumerate(log):
            if e.startswith(prefix):
                return i
        return -1
    log = b.events()
    ok = (idx(log, "arm_watchdog") >= 0
          and idx(log, "arm_watchdog") < idx(log, "sidecar_start")
          and idx(log, "sidecar_stop") >= 0
          and idx(log, "sidecar_stop") < idx(log, "prod_start")
          and sum(1 for e in log if e.startswith("sidecar_stop")) == 1)
    # watchdog fire while the sidecar is alive (the 09-10 shape): simulated
    # after the first cell completes, with the sidecar still up.
    cell2 = dict(cell, cell="c2")
    b2 = None
    def mk():
        nonlocal b2
        return _mk2(tmp, [cell, cell2])
    b2, r2 = mk()
    orig = r2._run_cell
    def fire_after_first(c, idx):
        v = orig(c, idx)
        r2.cells_done[c["cell"]] = v
        if c["cell"] == "c1":
            b2.simulate_watchdog_fire()
        return v
    r2._run_cell = fire_after_first
    r2.run()
    l2 = b2.events()
    fired = any(e == "watchdog_fire" for e in l2)
    stop_after = fired and idx(l2, "sidecar_stop") > idx(l2, "watchdog_fire") \
        and idx(l2, "sidecar_stop") >= 0
    ok = ok and fired and stop_after
    return ok, (f"normal: armed<sidecar<exit-kill(x1) before prod_start; "
                f"fire-path: fired={fired} sidecar-killed-after-fire={stop_after}")


def q25_segments_relaunch(tmp):
    # the B-cell shape: segments: N => the cell's server is relaunched N
    # times (fresh state each time) while the sidecar persists; the client
    # runs once per segment with --segment/--segments.
    cell = {"cell": "c1", "segments": 3,
            "launch": {"binary": "/bin/true",
                       "args": ["--port", "{port}"]},
            "requests": [{"kind": "completion", "prompt_tokens": 16,
                          "decode": 4, "reps": 1}],
            "gates": {"min_wall_s": 0.1}}
    b, r = _lmcache_fixture_campaign(
        tmp, {"cells": [cell],
              "sidecar": {"script": "/opt/cam/sidecar.sh"}},
        _client_recorder())
    log = b.events()
    launches = [e.split(": ", 1)[1] for e in log if e.startswith("launch:")]
    kills = [e for e in log if e.startswith("kill pid=")]
    clients = [e for e in log if e.startswith("run_client")]
    ok = (len(launches) == 3 and len(kills) == 3
          and sum(1 for e in log if e.startswith("sidecar_start")) == 1
          and sum(1 for e in log if e.startswith("sidecar_stop")) == 1
          and len(clients) == 3 and len(set(launches)) == 3)
    seg_ok = 0
    for k in (1, 2, 3):
        sf = os.path.join(tmp, "runs", "t", "attempts", "c1-01",
                          f"seg-{k}.json")
        try:
            if json.load(open(sf)).get("segment") == str(k):
                seg_ok += 1
        except (OSError, ValueError):
            pass
    ok = ok and seg_ok == 3
    return ok, f"launches={len(launches)} kills={len(kills)} " \
               f"sidecar=1/1 distinct-scripts={len(set(launches))} " \
               f"segment-seen={seg_ok}/3"


def q26_zero_count_gate(tmp):
    # G3: the M phase gates on a ZERO condition over multiple cells.
    # all zero -> PASS; any non-zero -> VIOLATED (a result); a listed cell
    # without PASS evidence -> UNVERIFIABLE (absence of a result).
    from benchmarks import runner as runner_mod
    from benchmarks.backends.fixture import FixtureBackend
    spec = _spec([_cell("dep")])
    r = runner_mod.Runner(spec, _profile(tmp), {}, tmp,
                          FixtureBackend(_profile(tmp), ".", tmp), ".")
    _write_attempt(tmp, "b1", 1, "PASS", [])
    open(os.path.join(tmp, "attempts", "b1-01", "client.json"), "w").write(
        '{"restore_corruption_count": 0}')
    _write_attempt(tmp, "c1", 1, "PASS", [])
    open(os.path.join(tmp, "attempts", "c1-01", "client.json"), "w").write(
        '{"restore_corruption_count": 0}')
    eg = {"kind": "zero_count", "over": ["b1", "c1"],
          "metric": "restore_corruption_count"}
    s, d, u = r._effect_gate(eg)
    open(os.path.join(tmp, "attempts", "c1-01", "client.json"), "w").write(
        '{"restore_corruption_count": 2}')
    s2, d2, _ = r._effect_gate(eg)
    open(os.path.join(tmp, "attempts", "c1-01", "verdict.json"), "w").write(
        '{"class": "HARNESS_FAILURE"}')
    s3, d3, _ = r._effect_gate(eg)
    ok = (s == "PASS" and s2 == "VIOLATED" and s3 == "UNVERIFIABLE"
          and u.get("b1") == ["b1-01"] and "2" in d2)
    return ok, f"all-zero={s} non-zero={s2} no-evidence={s3} used={u}"


def q27_probe_isolation_declared(tmp):
    # G2/G4: (a) the S0 probe writes probe.json; the next cell's launch
    # consumes {probe_N}. (b) isolation_reset runs between cells. (c) a
    # client-declared documented-negative class is a completed negative;
    # the same class undeclared for the cell is review-required (never a
    # silent PASS, never a silent negative).
    s0 = {"cell": "s0", "launch": {"binary": "/bin/true",
                                   "args": ["--port", "{port}"]},
          "requests": [{"kind": "completion", "prompt_tokens": 16,
                        "decode": 4, "reps": 1}],
          "gates": {"min_wall_s": 0.1},
          "client": {"script": "clients/test-client.py",
                     "args": ["python3", "{bundle}/clients/test-client.py",
                              "--url", "http://127.0.0.1:{port}",
                              "--json-out", "{cell}/client.json"]}}
    c1 = {"cell": "c1",
          "launch": {"binary": "/bin/true",
                     "args": ["--port", "{port}", "--chunk", "{probe_N}"]},
          "requests": [{"kind": "completion", "prompt_tokens": 16,
                        "decode": 4, "reps": 1}],
          "gates": {"min_wall_s": 0.1}}
    b, r = _lmcache_fixture_campaign(
        tmp, {"cells": [s0, c1],
              "isolation_reset": "echo reset-sentinel"},
        _client_recorder(probe={"N": 784, "pool_tokens": 776928}))
    launch2 = open(os.path.join(tmp, "runs", "t", "attempts", "c1-01",
                                "launch.sh")).read()
    ok_a = "--chunk" in launch2 and "784" in launch2
    ok_b = any("reset-sentinel" in e for e in b.events())
    from benchmarks import verdict as v
    cls, _ = v.decide({"expects": {"documented_negative": ["LMCACHE_NO_HIT"]}},
                      None, [(True, "g", "ok")],
                      {"valid": True, "rows": [],
                       "declared_class": "LMCACHE_NO_HIT"}, 10)
    cls2, _ = v.decide({"expects": {}}, None, [(True, "g", "ok")],
                       {"valid": True, "rows": [],
                        "declared_class": "LMCACHE_NO_HIT"}, 10)
    ok_c = (cls == v.EXPECTED_NEGATIVE and cls2 == v.UNKNOWN)
    # a CLASSIFIER-sourced class with client data still maps through the
    # table (Q11 behavior must survive the declared-class change)
    cls3, _ = v.decide({"expects": {}}, {"class": "SSE_MALFORMED"},
                       [(True, "g", "ok")], {"valid": True, "rows": []}, 10)
    ok = ok_a and ok_b and ok_c and cls3 == v.HARNESS_FAILURE
    return ok, (f"probe={ok_a} isolation={ok_b} "
                f"declared-documented={cls} declared-undeclared={cls2} "
                f"classifier-sourced={cls3}")

def q28_pre_gate(tmp):
    # M-C runs and leaves a NON-ZERO corruption count in its PASS client.json;
    # M-B (pre_gate zero_count over M-C) must be SKIPPED (recorded) and the
    # campaign final must be review-required — not expected-negative, not a
    # silent gap.
    mc = {"cell": "mc", "launch": {"binary": "/bin/true",
                                   "args": ["--port", "{port}"]},
          "requests": [{"kind": "completion", "prompt_tokens": 16,
                        "decode": 4, "reps": 1}],
          "gates": {"min_wall_s": 0.1},
          "client": {"script": "clients/test-client.py",
                     "args": ["python3", "{bundle}/clients/test-client.py",
                              "--url", "http://127.0.0.1:{port}",
                              "--json-out", "{cell}/client.json",
                              "--dirty"]}}
    mb = {"cell": "mb",
          "launch": {"binary": "/bin/true", "args": ["--port", "{port}"]},
          "requests": [{"kind": "completion", "prompt_tokens": 16,
                        "decode": 4, "reps": 1}],
          "gates": {"min_wall_s": 0.1},
          "pre_gate": {"kind": "zero_count", "over": ["mc"],
                       "metric": "restore_corruption_count"}}
    src = (_client_recorder()
           + 'import sys\n'
           + 'if "--dirty" in sys.argv:\n'
           + '    d = json.load(open(a.json_out))\n'
           + "    d['restore_corruption_count'] = 1\n"
           + "    json.dump(d, open(a.json_out, 'w'))\n")
    b, r = _lmcache_fixture_campaign(tmp, {"cells": [mc, mb]}, src)
    st = json.load(open(os.path.join(tmp, "runs", "t", "cell-state.json")))
    fs = open(os.path.join(tmp, "runs", "t", "final.json")).read()
    ok = (st.get("mb", {}).get("status") == "SKIPPED"
          and st["mb"]["gate"]["status"] == "VIOLATED"
          and '"review-required"' in fs)
    return ok, (f"skip={st.get('mb', {}).get('status')} "
                f"gate={st.get('mb', {}).get('gate', {}).get('status')} "
                f"final={fs.strip()[:80]}")


p0("Q1  clean cell, real client over real sockets", q1_clean)
p0("Q2  documented wall -> EXPECTED_NEGATIVE, stop-done (09-12 gate)", q2_documented_wall)
p0("Q3  MiB OOM below wall -> RESOURCE_LIMIT (09-12 unit-blind matcher)", q3_mib_oom)
p0("Q4  meta-assert outranks the OOM it triggers (09-12 B1 / 09-13)", q4_meta_assert)
p0("Q5  empty-200 /health: readiness by code, not body (09-02/09-10)", q5_empty_200_health)
p0("Q6  hard crash -> watchdog restore -> resume (09-10 crash era)", q6_crash_watchdog_resume)
p0("Q7  restore idempotent across double exit (09-10 non-converging exit)", q7_restore_idempotent)
p0("Q8  host reboot mid-campaign: stop, forensics, no auto-resume (09-10)", q8_host_reboot)
p0("Q9  PVE dialect: only verified syntax renders (09-12 maint-fn)", q9_pve_dialect)
p0("Q10 false-complete gate: tiny/fast output is INVALID (09-10 LADDER-256k)", q10_false_complete)
p1("Q11 malformed SSE -> HARNESS_FAILURE (09-02 client bugs)", q11_malformed_sse)
p1("Q12 unsupported-arch control cell -> EXPECTED_NEGATIVE (09-12 B0)", q12_arch_control)
p1("Q13 no-usage stream shape -> SSE_NO_USAGE (09-10 usage lesson)", q13_no_usage)
p1("Q14 historical failure corpus replay", q14_corpus_replay)

def q15_slow_start(tmp):
    r, b, run_dir, fz, spec, prof = _ctx(tmp, "slow-start")
    prof["readiness"] = {"attempts": 20, "sleep": 0.2}
    fin = r.run()
    ok = fin["cells"].get("c1") == "PASS"
    return ok, f"cell={fin['cells'].get('c1')} final={fin['final']} (early 503 polls must not fail readiness)"
p1("Q15 slow-start health (2026-09-13 dogfood: all() readiness bug)", q15_slow_start)

def q16_cmd_with_json_braces(tmp):
    # the 2026-09-13 dogfood: str.format() ate the JSON braces of a
    # live-check command (KeyError: 'model') and aborted the restore loop.
    from benchmarks.backends.real import RealBackend
    prof = {"host": {"ssh": "x"}, "target": {"ssh": "x"},
            "prod": {"live_check_cmd": "curl -d '{\"model\":\"x\"}' && echo LIVE_OK"}}
    b = RealBackend(prof, "", "/tmp")
    got = b._prod("live_check_cmd")
    ok = got == prof["prod"]["live_check_cmd"]
    return ok, f"_prod passthrough: {got[:60]!r} (braces must survive unformatted)"
p1("Q16 profile commands with JSON braces survive _prod (2026-09-13 dogfood)", q16_cmd_with_json_braces)

def q17_arm_time_live_check_refusal(tmp):
    # the 2026-09-13 dogfood drill: a subtly-broken live_check_cmd made the
    # watchdog spin silently for 30 min at fire time (false ATTENTION).
    # The window must verify its sensor at arm time — with prod still healthy
    # — and refuse to open, disarming the watchdog.
    r, b, run_dir, fz, spec, prof = _ctx(tmp, "live-check-broken")
    b.prod_live = False          # the sensor is broken
    fin = r.run()
    ok = ("prod_stop" not in b.op_log and
          "disarm_watchdog" in b.op_log and
          fin["final"] == "aborted-failure")
    return ok, f"final={fin['final']} prod_stopped={'prod_stop' in b.op_log} disarmed={'disarm_watchdog' in b.op_log} (refuse with prod still up)"
p1("Q17 arm-time live-check verification refuses a broken sensor (2026-09-13 dogfood drill)", q17_arm_time_live_check_refusal)

def q18_kernel_scan_scoped_to_window(tmp):
    # the 2026-09-13 VM dogfood: an UNSCOPED kernel scan matched an
    # 8-week-old 'pcieport: AER: enabled' boot line and killed a healthy
    # window (the raw dmesg tail: no timestamps, full ring buffer). With a
    # t0 the probe must be journalctl-scoped to the window; the historical
    # form is only for pre-t0 callers. (The semantic proof — old AER lines
    # not firing live — is the VM window itself.)
    from benchmarks import host_failure
    scoped = host_failure.probe_cmd(since_epoch=1700000000)
    hist = host_failure.probe_cmd()
    ok = ("--since @1700000000" in scoped and "dmesg" not in scoped
          and "dmesg" in hist and host_failure.PROBE == hist)
    return ok, ("scoped since=%s dmesg-in-scoped=%s hist-dmesg=%s"
                % ("--since" in scoped, "dmesg" in scoped, "dmesg" in hist))
p0("Q18 kernel-log scan is window-scoped when a t0 exists (2026-09-13 VM dogfood)", q18_kernel_scan_scoped_to_window)

def q19_temp_change_undone_not_reapplied(tmp):
    # the 2026-09-13 VM dogfood: exit "undid" a temp change by re-running its
    # CMD — the host was left modified after every window. The undo must run
    # the entry's UNDO command, in reverse order.
    r, b, run_dir, fz, spec, prof = _ctx(tmp, "ok")
    prof["temp_changes"] = [{"cmd": "bump-to-9216", "undo": "restore-to-8192"}]
    fin = r.run()
    undo_events = [e for e in b.op_log if e.startswith("undo_temp_changes")]
    applied = [e for e in b.op_log if e.startswith("apply_temp_changes")]
    ok = (fin["final"] == "completed"
          and (fin.get("restore") or {}).get("restored") is True) and undo_events and \
         "restore-to-8192" in undo_events[0] and "bump-to-9216" not in undo_events[0]
    return ok, f"applied={applied[:1]} undo={undo_events[:1]} final={fin['final']}"
p1("Q19 temp changes are undone (not re-applied) at exit (2026-09-13 VM dogfood)", q19_temp_change_undone_not_reapplied)

def q20_temp_change_reQUIRES_undo(tmp):
    # external review blocker on 5b78803: the old undo path fell back to the
    # forward cmd when "undo" was missing — the exact bug it was fixing.
    # Invariant: every temp_change must have an explicit undo; prepare
    # (via check_temp_changes — the function prepare calls) rejects
    # cmd-without-undo, so the unsafe state is prepare-invalid and the host
    # is untouched (prepare never opens a window).
    from benchmarks import dialects
    prof_ok = {"host": {"pve_dialect": "pve9", "pve_guest": "vm"},
               "temp_changes": [{"cmd": "qm set 135 --memory 9216",
                                 "undo": "qm set 135 --memory 8192"}]}
    prof_bad = {"host": {"pve_dialect": "pve9", "pve_guest": "vm"},
                "temp_changes": [{"cmd": "qm set 135 --memory 9216"}]}
    ok = (dialects.check_temp_changes(prof_ok) == []
          and any("without undo" in p for p in dialects.check_temp_changes(prof_bad))
          and dialects.check_temp_changes({"temp_changes": []}) == [])
    return ok, "cmd+undo accepted; cmd-without-undo rejected; empty list clean"

def _write_attempt(base, cell, rep, verdict_class, client_rows, malformed=False):
    d = os.path.join(base, "attempts", f"{cell}-{rep:02d}")
    os.makedirs(d, exist_ok=True)
    if malformed:
        open(os.path.join(d, "client.json"), "w").write("{ not json")
    else:
        json.dump({"rows": client_rows}, open(os.path.join(d, "client.json"), "w"))
    json.dump({"class": verdict_class, "reason": "q-fixture"},
              open(os.path.join(d, "verdict.json"), "w"))
    return d

def q21_effect_gate_three_outcomes(tmp):
    # external review (B): PASS / BELOW_FLOOR / UNVERIFIABLE are DIFFERENT
    # verdicts. "cache bought only +2%" (a result) != "we could not measure
    # the cache gain" (absence of a result) — the runner maps them to
    # expected-negative vs review-required respectively.
    from benchmarks import runner as runner_mod
    from benchmarks.backends.fixture import FixtureBackend
    spec = _spec([_cell("dep")])
    r = runner_mod.Runner(spec, _profile(tmp), {}, tmp, FixtureBackend(_profile(tmp), ".", tmp), ".")
    _write_attempt(tmp, "base", 1, "PASS", [{"decode_tps": 100.0}, {"decode_tps": 102.0}])
    _write_attempt(tmp, "treat", 1, "PASS", [{"decode_tps": 150.0}, {"decode_tps": 148.0}])
    eg = {"base": "base", "treat": "treat", "metric": "decode_tps", "min_relative_gain_pct": 30}
    s_above, d1, u1 = r._effect_gate(eg)
    s_below, d2, _ = r._effect_gate(dict(eg, min_relative_gain_pct=60))
    s_unver, d3, u3 = r._effect_gate({"base": "ghost", "treat": "treat",
                                      "metric": "decode_tps", "min_relative_gain_pct": 1})
    # metric missing from a PASS attempt, and malformed client evidence
    _write_attempt(tmp, "m1", 1, "PASS", [{"other": 1}])
    _write_attempt(tmp, "treat", 2, "PASS", [])
    s_miss, d4, _ = r._effect_gate({"base": "m1", "treat": "treat",
                                    "metric": "decode_tps", "min_relative_gain_pct": 1})
    _write_attempt(tmp, "bad", 1, "PASS", None, malformed=True)
    s_mal, d5, _ = r._effect_gate({"base": "bad", "treat": "treat",
                                   "metric": "decode_tps", "min_relative_gain_pct": 1})
    ok = (s_above == "PASS" and s_below == "BELOW_FLOOR" and s_unver == "UNVERIFIABLE"
          and s_miss == "UNVERIFIABLE" and s_mal == "UNVERIFIABLE"
          and u1.get("base") == ["base-01"] and u1.get("treat") == ["treat-01"])
    return ok, (f"above={s_above} below={s_below} no-evidence={s_unver} "
                f"metric-missing={s_miss} malformed={s_mal}")
def q22_effect_gate_pass_only_estimator(tmp):
    # external review (A), verbatim case: an INVALID 1 t/s attempt must not
    # pollute the median. base-01 INVALID (1 t/s), base-02 PASS (20 t/s),
    # treat-01 PASS (22 t/s), 5% floor -> the comparison is 20 vs 22 ->
    # gate PASSES; the invalid attempt stays persisted but excluded.
    from benchmarks import runner as runner_mod
    from benchmarks.backends.fixture import FixtureBackend
    spec = _spec([_cell("dep")])
    r = runner_mod.Runner(spec, _profile(tmp), {}, tmp, FixtureBackend(_profile(tmp), ".", tmp), ".")
    _write_attempt(tmp, "base", 1, "INVALID", [{"decode_tps": 1.0}])
    _write_attempt(tmp, "base", 2, "PASS", [{"decode_tps": 20.0}])
    _write_attempt(tmp, "treat", 1, "PASS", [{"decode_tps": 22.0}])
    status, detail, used = r._effect_gate(
        {"base": "base", "treat": "treat", "metric": "decode_tps",
         "min_relative_gain_pct": 5})
    # sanity: the naive all-attempts estimator would see median(base)=1.0
    # vs 22 -> +2100%? no — with the 1 t/s included the base median is 1.0
    # only if it sorts first; the point is the invalid attempt must not be
    # among the attempts used AT ALL.
    ok = (status == "PASS"
          and used == {"base": ["base-02"], "treat": ["treat-01"]}
          and "base-02" in detail and "base-01" not in detail
          and "20" in detail and "22" in detail)
    # the INVALID attempt is still on disk (evidence preserved)
    preserved = os.path.exists(os.path.join(tmp, "attempts", "base-01", "client.json"))
    ok = ok and preserved
    return ok, f"status={status} used={used} preserved={preserved}"

def q23_campaign_final_mixed_sets(tmp):
    # external review (C): HARNESS_FAILURE and INVALID must not collapse to
    # an INFO-level expected-negative just because another cell produced a
    # documented negative.
    from benchmarks import verdict as v
    ok = (v.campaign_final({"a": v.EXPECTED_NEGATIVE, "b": v.HARNESS_FAILURE})
          == "review-required"
          and v.campaign_final({"a": v.EXPECTED_NEGATIVE, "b": v.INVALID})
          == "review-required"
          and v.campaign_final({"a": v.EXPECTED_NEGATIVE, "b": v.UNKNOWN})
          == "review-required"
          and v.campaign_final({"a": v.PASS, "b": v.EXPECTED_NEGATIVE})
          == "completed"
          and v.campaign_final({"a": v.EXPECTED_NEGATIVE, "b": v.EXPECTED_NEGATIVE})
          == "expected-negative"
          and v.campaign_final({"a": v.SAFETY_ABORT, "b": v.HARNESS_FAILURE})
          == "safety-abort")
    return ok, "mixed sets resolve conservatively; pure-negative and completed unchanged"

p0("Q20 every temp_change requires an explicit undo; prepare rejects the rest (external-review blocker)", q20_temp_change_reQUIRES_undo)
p0("Q21 effect gate: PASS / BELOW_FLOOR / UNVERIFIABLE are distinct outcomes (external review B)", q21_effect_gate_three_outcomes)
p0("Q22 effect gate: the estimator uses ONLY PASS attempts (external review A)", q22_effect_gate_pass_only_estimator)
p0("Q23 campaign final: a bad cell can never be masked by another cell's negative (external review C)", q23_campaign_final_mixed_sets)
# Q29 test body (spliced into qualify.py by the maintainers) —
# window rearm after a target restart: bounded ssh-readiness wait,
# deadline preservation, and a clean refusal when the target never comes back.
def q29_rearm_wait(tmp):
    from benchmarks import runner as runner_mod
    from benchmarks.backends.fixture import FixtureBackend
    from benchmarks.window import Window
    bundle = os.path.join(tmp, "bundle")
    os.makedirs(os.path.join(bundle, "clients"), exist_ok=True)
    with open(os.path.join(bundle, "clients", "test-client.py"), "w") as f:
        f.write(_client_recorder())
    cell = {"cell": "c1", "launch": {"binary": "/bin/true",
                                     "args": ["--port", "{port}"]},
            "requests": [{"kind": "completion", "prompt_tokens": 16,
                          "decode": 4, "reps": 1}],
            "gates": {"min_wall_s": 0.1},
            "client": {"script": "clients/test-client.py",
                       "args": ["python3", "{bundle}/clients/test-client.py",
                                "--url", "http://127.0.0.1:{port}",
                                "--json-out", "{cell}/client.json"]}}
    spec = {"id": "t", "owner": "t",
            "model": {"name": "m", "quant": "q",
                      "artifact": {"source": "gguf", "sha256": "0" * 64}},
            "workload": {"client": "x"},
            "client": {"script": "clients/test-client.py",
                       "args": ["python3", "{bundle}/clients/test-client.py",
                                "--url", "http://127.0.0.1:{port}",
                                "--json-out", "{cell}/client.json"]},
            "matrix": [cell],
            "verdict_policy": {"retry": {"max": 1, "on": ["RETRYABLE_FAILURE"]},
                               "stop_review": ["UNKNOWN"]},
            "stop_policy": {"deadline_h": 0.1, "cell_max_s": 60}}

    def _build(ping_seq):
        prof = _profile(tmp)
        prof["readiness"] = {"attempts": 20, "sleep": 0.05}
        prof["window"].update({"health_wait_s": 5,
                               "rearm_wait_s": 5, "rearm_poll_s": 0.05,
                               "permanent_steps": [
                                   {"cmd": "pct stop 999",
                                    "reason": "test lxc restart",
                                    "rearm_watchdog": True}]})
        run_dir = os.path.join(tmp, "runs", "t")
        b = FixtureBackend(prof, bundle, run_dir)
        b._ping_sequence = list(ping_seq)
        r = runner_mod.Runner(spec, prof, {}, run_dir, b, bundle,
                              max_attempts=1)
        return b, r

    # (a) target comes back after two failed pings: rearm with SAME deadline
    b, r = _build([False, False, True, True, True])
    d0 = []
    orig_arm = b.arm_watchdog

    def spy(deadline_epoch, lease_path, heartbeat_path, undo_manifest,
            prod_desc):
        d0.append(deadline_epoch)
        orig_arm(deadline_epoch, lease_path, heartbeat_path, undo_manifest,
                 prod_desc)

    b.arm_watchdog = spy
    r.run()
    arms = [e for e in b.op_log if e in ("arm_watchdog", "rearm_watchdog")]
    assert arms.count("rearm_watchdog") == 1, f"expected exactly one rearm: {arms}"
    assert len(d0) >= 2 and len(set(d0)) == 1, \
        f"deadline not preserved across rearm: {d0}"
    assert b.watchdog["deadline"] == d0[0]
    fs = open(os.path.join(tmp, "runs", "t", "final.json")).read()
    assert "PASS" in fs, fs

    # (b) target never comes back: bounded wait then a clean refusal
    b2, r2 = _build([False] * 50)
    r2.profile["window"]["rearm_wait_s"] = 0.3
    r2.profile["window"]["rearm_poll_s"] = 0.05
    w = Window(r2.backend, r2.profile, r2.run_dir, deadline_h=0.1)
    raised = None
    try:
        w.enter()
    except RuntimeError as e:
        raised = e
    assert raised and "not ssh-reachable" in str(raised), \
        f"expected clean refusal, got: {raised!r}"
    return True, (f"rearm={arms.count('rearm_watchdog')} "
                  f"deadline-preserved={b.watchdog['deadline'] == d0[0]} "
                  f"refusal=clean")

p0("Q24 window sidecar: survives per-cell restarts; killed on exit and on watchdog fire (LMCache G1)", q24_sidecar_lifecycle)
p0("Q25 segments: per-segment server relaunch (fresh state), sidecar persists, client sees its segment (LMCache G1/B)", q25_segments_relaunch)
p0("Q26 zero-count effect gate: PASS / VIOLATED / UNVERIFIABLE with attempt provenance (LMCache G3)", q26_zero_count_gate)
p1("Q27 probe substitution + isolation reset + client-declared doc-negative vs review (LMCache G2/G4)", q27_probe_isolation_declared)
p1("Q28 pre-gate: conditional cell runs on clean evidence, recorded-SKIPPED on a dirty gate, final=review-required (LMCache M-B/M-D)", q28_pre_gate)
p0("Q29 window rearm after target restart: bounded ssh wait, same-deadline rearm, clean refusal (permanent-step LXC restart: rearm after target reboot)", q29_rearm_wait)


# ------------------------------------------------------------------ Q34-Q37: 09-15 P0 fixes

def _stub_real_backend():
    """A RealBackend with _ssh replaced by a recorder (no network)."""
    from benchmarks.backends.real import RealBackend
    import importlib
    b = RealBase = RealBackend.__new__(RealBackend)
    b.p = {}
    b.run_dir = None
    b.b64_args = []
    def _ssh(recorder, where, cmd, timeout=120, stdin=None):
        recorder.b64_args.append((where, cmd, stdin))
        return 0, "WROTE\n", ""
    b._ssh = _ssh.__get__(b, RealBackend)
    return b


def q34_putfile_no_argv_e2big(tmp):
    """E2BIG regression (09-14 a40-off): a 300 KiB file's b64 (~400 KB) must
    never appear in an argv element (MAX_ARG_STRLEN ~131072); it goes over
    ssh stdin, and a remote size check guards the write."""
    src = os.path.join(tmp, "big.bin")
    with open(src, "wb") as f:
        f.write(os.urandom(300 * 1024))
    b = _stub_real_backend()
    b.put_file(src, "/remote/dir/big.bin", where="target")
    where, cmd, stdin = b.b64_args[0]
    argv_ok = len(cmd.encode()) < 131072
    import base64
    payload_ok = stdin is not None and \
        base64.b64decode(stdin.strip()) == open(src, "rb").read()
    size_check_ok = f"307200" in cmd and "stat -c%s" in cmd
    return argv_ok and payload_ok and size_check_ok, \
        f"cmd-len={len(cmd)} stdin-bytes={len(stdin or b'')} size-check={size_check_ok}"


def q35_arm_watchdog_creates_lease(tmp):
    """Arm contract (both backends): the arm creates the lease + an initial
    heartbeat — the in-LXC watchdog's first loop line is
    '[ -f $lease ] || exit 0', so an arm without the lease is a dead
    watchdog (the 09-14 dead-on-arrival defect)."""
    from benchmarks.backends.fixture import FixtureBackend
    b = FixtureBackend({}, tmp, os.path.join(tmp, "runs", "q35"))
    lease = os.path.join(tmp, "lease.lock")
    hb = os.path.join(tmp, "heartbeat")
    pid = b.arm_watchdog(9999999999, lease, hb, "{}", {"unit": "x.service"})
    lease_ok = os.path.exists(lease) and os.path.exists(hb)
    op_ok = any("lease_created" in o for o in b.op_log)
    held = b.watchdog.get("lease_held") is True
    b.disarm_watchdog(lease)
    released = b.watchdog.get("lease_held") is False and \
        "disarm_watchdog" in b.op_log
    return lease_ok and op_ok and held and released, \
        f"files={lease_ok} op={op_ok} held={held} released={released} pid={pid}"


class _LocalSh:
    """Executes the platform's own remote scripts with local bash — the
    script TEXT is what travels over ssh; here we prove the text is right
    (extraction, sha, parse-back). `corrupt_after_extract` mutates the
    extracted tree between the push and the verification hash."""
    name = "local"

    def __init__(self, target_dir, mutate=None):
        self.target_dir = target_dir
        self.mutate = mutate  # fn(extracted_root) called after successful extract

    def sh(self, cmd, timeout=120, stdin=None):
        p = subprocess.run(["bash", "-c", cmd], input=(stdin or "").encode(),
                           capture_output=True, timeout=timeout)
        if p.returncode == 0 and self.mutate and "tar xzf" in cmd:
            self.mutate(os.path.join(self.target_dir, "benchmarks"),
                        os.path.join(self.target_dir, "campaigns"))
        return p.returncode, p.stdout.decode(), p.stderr.decode()


def q36_deploy_push_verifies(tmp):
    """deploy.push: real transport + real verification. A freeze without
    file_hashes is refused; a changed/missing/unexpected file on the
    target is a hard failure (the 09-14 bundle-never-deployed +
    unfalsifiable-verifier pair)."""
    from benchmarks import deploy, freeze as freeze_mod
    fake = os.path.join(tmp, "llmlab")
    for rel in ("a.py", "sub/c.py"):
        p = os.path.join(fake, "benchmarks", rel)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        open(p, "w").write(f"# {rel}\n")
    frozen = {"file_hashes": freeze_mod.tree_hashes(fake)}
    tdir = os.path.join(tmp, "t")

    def mk(mutate):
        return _LocalSh(tdir, mutate=mutate)

    def do_push(mutate):
        tar, sha = deploy.build_bundle(fake, os.path.join(tmp, "b"))
        return deploy.push(mk(mutate), tar, tdir, frozen)

    # (a) no file_hashes -> refused
    refused = None
    tar, _ = deploy.build_bundle(fake, os.path.join(tmp, "b2"))
    try:
        deploy.push(mk(None), tar, tdir, {})
    except OSError as e:
        refused = str(e)
    # (b) happy path (capture the tar sha NOW — later sub-cases rebuild it)
    ok_sha = do_push(None)
    happy_tar_sha = deploy.sha256_file(os.path.join(tmp, "b", "campaign-bundle.tar.gz"))
    # (c) changed file
    os.system(f"mkdir -p {tdir}/benchmarks")
    changed = None
    try:
        do_push(lambda root, cr: open(os.path.join(root, "a.py"), "a").write("# tampered\n"))
    except OSError as e:
        changed = str(e)
    # (d) missing file
    missing = None
    try:
        do_push(lambda root, cr: os.remove(os.path.join(root, "sub", "c.py")))
    except OSError as e:
        missing = str(e)
    # (e) unexpected file
    unexpected = None
    try:
        do_push(lambda root, cr: open(os.path.join(root, "rogue.py"), "w").write("x\n"))
    except OSError as e:
        unexpected = str(e)
    ok = (refused and "no file_hashes" in refused
          and ok_sha == happy_tar_sha
          and changed and "changed: a.py" in changed
          and missing and "missing: sub/c.py" in missing
          and unexpected and "unexpected: rogue.py" in unexpected)
    return ok, (f"refused={bool(refused)} happy={ok_sha[:8] if ok_sha else None} "
                f"changed={'changed: a.py' in (changed or '')} "
                f"missing={'missing' in (missing or '')} "
                f"unexpected={'unexpected' in (unexpected or '')}")


def q37_real_arm_liveness(tmp):
    """real.arm_watchdog: lease touched BEFORE the spawn, the liveness check
    does NOT trust $! of the `&&`-chain (it is the wrapper subshell, 09-16
    run #2), and a watchdog dead 2 s after arming is refused."""
    from benchmarks.backends.real import RealBackend

    class Armed(RealBackend):
        def __init__(self, responses):
            self.p = {"window": {"script": "/x/campaign-watchdog.sh",
                                 "dir": "/tmp/wd", "restore_result": "/tmp/r.txt",
                                 "health_wait_s": 5}}
            self.run_dir = tmp
            self.responses = list(responses)
            self.calls = []

        def _ssh(self, where, cmd, timeout=120, stdin=None):
            self.calls.append(cmd)
            return self.responses.pop(0)

        def put_file(self, local, remote, where="target"):
            self.calls.append("PUTFILE:" + remote)

    manifest = os.path.join(tmp, "undo.json")
    open(manifest, "w").write('{"temp_changes": []}')

    # (a) healthy arm: lease before spawn; liveness from the watchdog's own
    # pidfile, not $!
    b = Armed([(0, "", ""), (0, "WD_ALIVE=12345\n", "")])
    pid = b.arm_watchdog(9999999999, "/tmp/lease.lock", "/tmp/hb", manifest, {"unit": "x"})
    arm_cmd = next(c for c in b.calls if "setsid" in c)
    lease_first = arm_cmd.index("touch /tmp/lease.lock") < arm_cmd.index("setsid")
    hb_first = arm_cmd.index("touch /tmp/hb") < arm_cmd.index("setsid")
    no_dollar_bang = "$!" not in arm_cmd
    check = b.calls[-1]
    uses_pidfile = ".watchdog.pid" in check and "kill -0" in check
    pgrep_self_exclusion = "watchdog[.]sh" in check
    alive_ok = pid == 12345

    # (b) dead at arm -> hard refusal (window never enters)
    b2 = Armed([(0, "", ""), (0, "Traceback... boom\nWD_DEAD=1\n", "")])
    refused = None
    try:
        b2.arm_watchdog(9999999999, "/tmp/lease.lock", "/tmp/hb", manifest, {"unit": "x"})
    except RuntimeError as e:
        refused = str(e)

    # (c) disarm/rearm pkill uses the self-exclusion idiom (a plain pattern
    # matches the checker's own `bash -c` cmdline and kills its own shell)
    b3 = Armed([(0, "", ""), (0, "WD_ALIVE=7\n", ""), (0, "", "")])
    b3.arm_watchdog(9999999999, "/tmp/lease.lock", "/tmp/hb", manifest, {"unit": "x"})
    b3.disarm_watchdog("/tmp/lease.lock")
    disarm_cmd = next(c for c in b3.calls if "pkill" in c)
    disarm_ok = "watchdog[.]sh" in disarm_cmd
    ok = (lease_first and hb_first and no_dollar_bang and uses_pidfile
          and pgrep_self_exclusion and alive_ok and refused
          and "died at arm" in refused and disarm_ok)
    return ok, f"lease={lease_first} hb={hb_first} no-$!={no_dollar_bang} " \
               f"pidfile={uses_pidfile} pgrep-idom={pgrep_self_exclusion} " \
               f"alive={alive_ok} refusal={bool(refused)} disarm={disarm_ok}"


def q39_watchdog_detach_shell_semantics(tmp):
    """09-16 run #2, proven at the shell level: the spawn is an `&&`-chain
    backgrounded with a single `&`, so $! is NOT reliably the watchdog (on the
    target it was a wrapper subshell that died while the setsid-detached
    watchdog lived — deterministic false negative, 2/2). The new protocol must
    therefore find the ACTUAL watchdog from a separate shell (the post-spawn
    ssh is a new session): the watchdog writes its own pidfile; the check reads
    it (pgrep self-exclusion as fallback). Asserts: arm returns the watchdog's
    own pid; that pid is alive 3 s later in a fresh shell; its cmdline is the
    watchdog script; disarm stops it without killing the checker's shell.
    (What $! of the old chain shape points at is machine-dependent — recorded,
    not asserted.)"""
    import subprocess
    wddir = os.path.join(tmp, "wd")
    os.makedirs(wddir)
    script = os.path.join(tmp, "watchdog.sh")
    with open(script, "w") as f:
        f.write(f"""#!/bin/bash
set -u
echo $$ > {wddir}/.watchdog.pid 2>/dev/null || true
trap 'rm -f {wddir}/.watchdog.pid 2>/dev/null' EXIT
sleep 120
""")
    os.chmod(script, 0o755)

    def sh(cmd):
        p = subprocess.run(["bash", "-c", cmd], capture_output=True, timeout=30)
        return p.returncode, p.stdout.decode(), p.stderr.decode()

    # (a) OLD shape: whole chain backgrounded — record what $! points at.
    # The chain subshell outlives the command (it waits on the watchdog), so
    # the harness must not wait on a captured pipe (over real ssh the sshd
    # channel closes anyway): stdout -> devnull, the echoed PID -> a file.
    oldpid = os.path.join(wddir, "oldpid.txt")
    subprocess.run(
        ["bash", "-c",
         f"mkdir -p {wddir} && touch {wddir}/lease && "
         f"setsid nohup bash {script} {wddir} > {wddir}/log 2>&1 < /dev/null & "
         f"echo PID=$! > {oldpid}"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30)
    old_pid = int(open(oldpid).read().strip().split("=")[1])
    time.sleep(1)
    _, out_a, _ = sh(
        f"kill -0 {old_pid} 2>/dev/null && echo OLD-ALIVE || echo OLD-DEAD; "
        f"[ -f {wddir}/.watchdog.pid ] && kill -0 \"$(cat {wddir}/.watchdog.pid)\" "
        f"2>/dev/null && echo WD-ALIVE || echo WD-GONE")
    old_note = "wrapper-died" if "OLD-DEAD" in out_a else "wrapper-alive"
    sh(f"kill \"$(cat {wddir}/.watchdog.pid 2>/dev/null)\" 2>/dev/null; "
       f"pkill -f 'watchdog[.]sh {wddir}' 2>/dev/null; sleep 0.5; true")
    if "WD-GONE" in out_a:
        # watchdog must be running for the old-shape record to mean anything;
        # if the spawn never produced one, the new-protocol part below will
        # fail on its own — fail now with a clear signal
        return False, f"old-shape: no watchdog produced ({out_a.strip()})"

    # (b) NEW protocol: real.py's exact command texts, separate shells
    from benchmarks.backends.real import RealBackend

    class Local2(RealBackend):
        def __init__(self):
            self.p = {"window": {"script": script, "dir": wddir,
                                 "restore_result": os.path.join(wddir, "r.md"),
                                 "health_wait_s": 5}}
            self.run_dir = tmp

        def _ssh(self, where, cmd, timeout=120, stdin=None):
            p = subprocess.run(["bash", "-c", cmd], capture_output=True, timeout=timeout)
            return p.returncode, p.stdout.decode(), p.stderr.decode()

        def put_file(self, local, remote, where="target"):
            import shutil
            shutil.copy(local, remote)

    l = Local2()
    manifest = os.path.join(tmp, "undo.json")
    open(manifest, "w").write('{"temp_changes": []}')
    pid = l.arm_watchdog(9999999999, wddir + "/lease", wddir + "/hb", manifest, {"unit": "x"})
    time.sleep(3)
    _, out_b, _ = sh(
        f"kill -0 {pid} 2>/dev/null && echo ALIVE || echo DEAD; "
        f"tr '\\0' ' ' < /proc/{pid}/cmdline 2>/dev/null | head -c 120; echo; "
        f"cat {wddir}/.watchdog.pid 2>/dev/null")
    alive = "ALIVE" in out_b and "DEAD" not in out_b
    is_the_watchdog = os.path.basename(script) in out_b
    pidfile_matches = out_b.strip().split()[-1:] == [str(pid)]
    # (c) disarm: the checker's shell must survive (pkill self-exclusion idiom)
    l.disarm_watchdog(wddir + "/lease")
    time.sleep(1)
    _, out_c, _ = sh(f"kill -0 {pid} 2>/dev/null && echo ALIVE || echo DEAD")
    disarm_killed_watchdog = "DEAD" in out_c
    ok = alive and is_the_watchdog and pidfile_matches and disarm_killed_watchdog
    return ok, (f"old-shape={old_note}(recorded) new-alive={alive} "
                f"cmdline={is_the_watchdog} pidfile-match={pidfile_matches} "
                f"disarm={disarm_killed_watchdog} pid={pid}")


p0("Q34 put_file: >128 KiB b64 never in argv (E2BIG), stdin transport + remote size check", q34_putfile_no_argv_e2big)
p0("Q35 arm_watchdog creates lease + heartbeat before the watchdog can die on them (fixture contract)", q35_arm_watchdog_creates_lease)
p0("Q36 deploy.push: no-file_hashes refusal, happy sha, changed/missing/unexpected all hard-fail", q36_deploy_push_verifies)
p0("Q37 real.arm_watchdog: lease before spawn, liveness via pidfile not $!, dead-at-arm refusal, self-excluding pkill", q37_real_arm_liveness)
p0("Q39 watchdog detach: old $!-of-chain protocol false-negatives a healthy watchdog; new pidfile/pgrep check finds it from a separate shell (09-16 run #2)", q39_watchdog_detach_shell_semantics)


def q40_launch_logdir_dead_on_arrival(tmp):
    import subprocess
    from benchmarks.backends.real import RealBackend
    from benchmarks.backends.base import StartupFailure

    class Local3(RealBackend):
        def __init__(self):
            self.p = {}
            self.run_dir = tmp
            self.name = "local"
            self._events = []

        def _ssh(self, where, cmd, timeout=120, stdin=None):
            p = subprocess.run(["bash", "-c", cmd], capture_output=True, timeout=timeout)
            return p.returncode, p.stdout.decode(), p.stderr.decode()

    # (a) healthy script, log dir that does not exist yet
    logdir = os.path.join(tmp, "does-not-exist-yet", "nested")
    svc = os.path.join(tmp, "svc.sh")
    with open(svc, "w") as f:
        f.write("#!/bin/bash\necho started\nsleep 120\n")
    os.chmod(svc, 0o755)
    b = Local3()
    h = b.launch(svc, logdir + "/svc.log")
    log_ok = os.path.exists(os.path.join(logdir, "svc.log")) \
        and "started" in open(os.path.join(logdir, "svc.log")).read()
    pid_ok = h.get("pid") and os.path.exists(f"/proc/{h['pid']}")
    b.kill(h)
    # (b) a script that exits immediately must surface as dead-at-start,
    # not as a ghost pid that the health poll burns 5 minutes on
    die = os.path.join(tmp, "die.sh")
    with open(die, "w") as f:
        f.write("#!/bin/bash\nexit 0\n")
    os.chmod(die, 0o755)
    raised = False
    try:
        b.launch(die, logdir + "/die.log")
    except StartupFailure as e:
        raised = "died at start" in str(e)
    ok = log_ok and pid_ok and raised
    return ok, f"logdir-created={log_ok} pid-alive={bool(pid_ok)} dead-at-start-raised={raised}"


p0("Q40 launch(): log-dir mkdir in foreground + dead-at-start probe (09-16 run #6: redirect into a missing run dir failed inside the background subshell; the parent reported a ghost pid and the failure surfaced 5 min later as 'sidecar never became ready')", q40_launch_logdir_dead_on_arrival)


def q41_final_sci_hash_same_projection(tmp):
    """09-16 run #7: _final_json recomputed the scientific hash WITHOUT the
    campaigns payload while freeze.bake computed it WITH it — two different
    projections can never match, so every payload campaign ended
    'scientific_hash_moved: true' by construction (the live files were
    byte-identical all along). The final assertion must use the SAME
    projection, from LIVE files: untouched payload -> not moved; a mid-run
    edit of any payload file -> moved (the guard keeps its teeth)."""
    import json as _json
    import shutil
    from benchmarks import spec as specmod
    from benchmarks import campaign as cam
    from benchmarks.backends.fixture import FixtureBackend
    from benchmarks.runner import Runner

    specdir = os.path.join(tmp, "specdir")
    plansdir = os.path.join(specdir, "plans")
    os.makedirs(plansdir)
    spec_path = os.path.join(specdir, "spec.shipped.jsonc")
    # a minimal but parseable spec (the repo's dogfood spec has a trailing
    # comma that _strip_jsonc does not accept — not this test's concern)
    open(spec_path, "w").write(
        '{"id": "q41-cam", "model": "m", "quant": "q4", '
        '"workload": {"prompt": "p"}, '
        '"cells": {"c1": {"launch": {"binary": "true"}, '
        '"requests": [{"prompt_tokens": 8, "decode": 2}]}}}')
    open(os.path.join(plansdir, "p1.json"), "w").write('{"seg": 1}')
    spec_obj = specmod.load_spec(spec_path)
    payload = cam._campaigns_payload(spec_path)
    run_dir = os.path.join(tmp, "run")
    os.makedirs(run_dir)
    shutil.copy(spec_path, os.path.join(run_dir, "spec.shipped.jsonc"))
    fz = {
        "campaign_id": spec_obj.get("id"),
        "spec_path": spec_path,
        "scientific_hash": specmod.scientific_hash(spec_obj, payload),
        "campaigns_payload": dict(sorted(payload.items())),
    }
    b = FixtureBackend({"host": {"ssh": "fixture"}}, tmp, run_dir)
    r = Runner(spec_obj, {"host": {"ssh": "fixture"}}, fz, run_dir, b, tmp)
    # (a) untouched payload -> the final assertion must NOT flag a move
    r._final_json("completed", "test", {})
    f1 = _json.load(open(os.path.join(run_dir, "final.json")))
    ok_a = f1["scientific_hash_now"] == fz["scientific_hash"] and not f1["scientific_hash_moved"]
    # (b) mid-run edit of a payload file -> must move (guard keeps its teeth)
    with open(os.path.join(plansdir, "p1.json"), "a") as f:
        f.write(" // edited mid-run")
    r._final_json("completed", "test2", {})
    f2 = _json.load(open(os.path.join(run_dir, "final.json")))
    ok_b = f2["scientific_hash_moved"]
    ok = ok_a and ok_b
    return ok, f"untouched-not-moved={ok_a} mid-run-edit-moved={ok_b}"


p0("Q41 _final_json uses the SAME projection as bake (live spec + live payload): 09-16 run #7 false-positive 'moved' (no-payload vs with-payload) and mid-run payload-edit detection", q41_final_sci_hash_same_projection)


def q42_getfile_retry_and_diagnosis(tmp):
    """09-16 run #7: a40-off's GOOD client.json was lost to one un-retried
    transient ssh failure (empty error detail — the old get_file swallowed
    stderr with 2>/dev/null), voiding a cell that had actually run. The new
    contract: retry with backoff, and the final error must say whether the
    file exists remotely."""
    import base64 as _b64
    from benchmarks.backends.real import RealBackend

    class Flaky(RealBackend):
        def __init__(self, fail_first_n):
            self.p = {}
            self.run_dir = tmp
            self.name = "local"
            self._events = []
            self.calls = 0
            self.fail_first_n = fail_first_n

        def _ssh(self, where, cmd, timeout=120, stdin=None):
            self.calls += 1
            if self.fail_first_n and cmd.startswith("base64 ") and self.calls <= self.fail_first_n:
                return 255, "", "ssh: connection reset by peer"
            if cmd.startswith("base64 "):
                return 0, _b64.b64encode(b"client-payload").decode(), ""
            if "ABSENT" in cmd:
                return 0, "ABSENT", ""
            return 0, "", ""

    # (a) two transient failures, then success -> the file is retrieved
    a = Flaky(fail_first_n=2)
    dst = os.path.join(tmp, "in.json")
    a.get_file("/remote/client.json", dst)
    ok_a = open(dst).read() == "client-payload" and a.calls >= 3
    # (b) persistent failure -> retry budget exhausted, and the error tells
    # us the remote file state (the old version said nothing at all)
    b = Flaky(fail_first_n=99)
    try:
        b.get_file("/remote/client.json", os.path.join(tmp, "in2.json"))
        ok_b = False
    except OSError as e:
        ok_b = "after 3 attempts" in str(e) and ("ABSENT" in str(e) or "EXISTS" in str(e))
    return ok_a and ok_b, f"transient-recovered={ok_a} persistent-diagnosed={ok_b}"


p0("Q42 get_file retries transient ssh failures (run #7: one lost fetch voided a good cell) and the final error reports the remote file state (the old version's 2>/dev/null made every failure an empty string)", q42_getfile_retry_and_diagnosis)


# ------------------------------------------------- Q43: the generation budget

def q43_budget_exhausted_verdict(tmp):
    """2026-12-27: a cell whose declared generation budget was reached is
    BUDGET_EXHAUSTED — its own verdict, decided BEFORE the plausibility gates
    (the gate below PASSES on purpose, to prove nothing downstream can mask a
    budget-hit), never a pass, never read as a model finding; the campaign
    final is review-required. A spec that declared the budget boundary as the
    question gets EXPECTED_NEGATIVE instead (the 09-12 lesson)."""
    from benchmarks import verdict as v
    client = {"valid": True,
              "runs": [{"finish_reason": "length", "completion_tokens": 4096}],
              "declared_class": "BUDGET_EXHAUSTED",
              "budget": {"purpose": "semantic", "budget_tokens": 4096,
                         "observed_tokens": 4096, "finish_reason": "length"}}
    gates = [(True, "min_wall_s", "passing gate: a budget-hit must not reach it")]
    cell = {"cell": "c", "requests": [{"prompt_tokens": 4096, "decode": 4096}],
            "gates": {"min_wall_s": 30.0}, "expects": {"documented_negative": []}}
    (verdict, reason) = v.decide(cell, None, gates, client, 40.0)
    final = v.campaign_final({"c": verdict})
    ok1 = verdict == "BUDGET_EXHAUSTED" and final == "review-required" \
        and "4096" in reason and "4096" in reason
    cell2 = dict(cell)
    cell2["expects"] = {"documented_negative": ["BUDGET_EXHAUSTED"]}
    (verdict2, reason2) = v.decide(cell2, None, gates, client, 40.0)
    ok2 = verdict2 == "EXPECTED_NEGATIVE"
    return ok1 and ok2, f"inconclusive={verdict} final={final} documented={verdict2}"


p0("Q43 budget exhaustion: a budget-hit cell is BUDGET_EXHAUSTED (before any gate, never a pass, final=review-required); a documented budget boundary is EXPECTED_NEGATIVE (2026-12-27 misattribution)", q43_budget_exhausted_verdict)


# ------------------------------------------------- Q30-Q33: the workload contract
def _cell_declared(tokens, min_wall=30.0):
    return {"cell": "c", "requests": [{"prompt_tokens": tokens, "decode": 128}],
            "gates": {"min_wall_s": min_wall}}


def _row(declared, encoded=None, usage=None, wall=1.0, toks=128):
    return {"declared_prompt_tokens": declared, "client_encoded_tokens": encoded,
            "server_usage_prompt_tokens": usage, "wall_s": wall,
            "decode_tokens": toks, "completion_tokens": toks, "ttft_s": 0.01}


def _decide(cell, row, log_text, engine, wall):
    from benchmarks import evidence, verdict as v
    client = {"valid": True, "rows": [row]}
    contract = evidence.evaluate(cell, client, log_text, engine)
    gates = [(wall >= (cell["gates"].get("min_wall_s") or 0), "min_wall_s",
              f"wall {wall}s vs floor {cell['gates'].get('min_wall_s')}")]
    return v.decide(cell, None, gates, client, wall, contract=contract), contract


def q30_contract_noop_proven(tmp):
    """LADDER-256k shape, proven not guessed: declared 256K, client claims a
    2-token PASS, server log IS pulled and contains NO request. The log being
    present with zero request lines is VIOLATED (proven no-op) -> INVALID,
    not the old wall-floor guess."""
    cell = _cell_declared(256 * 1024)
    row = _row(256 * 1024, encoded=None, usage=None, wall=0.05, toks=2)
    (verdict, reason), contract = _decide(
        cell, row, "INFO:engine  heartbeat tick\n", "vllm", 0.05)
    ok = verdict == "INVALID" and contract["status"] == "VIOLATED" and "no record" in reason
    return ok, f"verdict={verdict} contract={contract['status']} reason={reason[:70]}"


def q31_contract_wrong_prompt(tmp):
    """The 09-14 fill-row shape: 60K declared, client actually encoded 200
    (the server is perfectly HONEST about the 200). 1.7 s wall — the old floor
    missed this; the declared-vs-encoded mismatch is the violation."""
    cell = _cell_declared(60 * 1024)
    row = _row(60 * 1024, encoded=200, usage=200, wall=1.7, toks=128)
    (verdict, reason), contract = _decide(
        cell, row, "INFO: 127.0.0.1 \"POST /v1/completions HTTP/1.1\" 200 OK\n", "vllm", 1.7)
    ok = verdict == "INVALID" and contract["status"] == "VIOLATED" \
        and "61440" in contract["detail"]
    return ok, f"verdict={verdict} contract={contract['status']} detail={contract['detail'][:70]}"


def q32_contract_fast_but_proven(tmp):
    """A cached return that is legitimately fast (1.5 s for 40K — the whole
    point of the cache) with complete evidence: declared=encoded=usage, request
    in the log. The wall floor firing here is a REVIEW anomaly, never INVALID."""
    cell = _cell_declared(40 * 1024, min_wall=30.0)
    row = _row(40 * 1024, encoded=40 * 1024, usage=40 * 1024, wall=1.5)
    (verdict, reason), contract = _decide(
        cell, row, "INFO: 127.0.0.1 \"POST /v1/completions HTTP/1.1\" 200 OK\n", "vllm", 1.5)
    ok = verdict == "PLAUSIBILITY_ANOMALY" and contract["status"] == "SATISFIED"
    return ok, f"verdict={verdict} contract={contract['status']} reason={reason[:60]}"


def q33_contract_evidence_gap(tmp):
    """40K declared, client encoded 40K, but no usage and NO server log was
    pulled (evidence pipeline broken), wall 40 s (plausible). This is an
    evidence GAP: HARNESS_FAILURE — never INVALID, never PASS, and it must
    block dependent science (the campaign final goes review-required)."""
    cell = _cell_declared(40 * 1024)
    row = _row(40 * 1024, encoded=40 * 1024, usage=None, wall=40.0)
    (verdict, reason), contract = _decide(cell, row, None, "vllm", 40.0)
    from benchmarks import verdict as v
    final = v.campaign_final({"c": verdict})
    ok = (verdict == "HARNESS_FAILURE" and contract["status"] == "UNVERIFIABLE"
          and final == "review-required")
    return ok, f"verdict={verdict} contract={contract['status']} final={final}"


p0("Q30 workload contract: 256K no-op PROVEN by a present-but-empty log -> INVALID (LADDER-256k, exact)", q30_contract_noop_proven)
p0("Q31 workload contract: declared 60K vs encoded 200 (honest server) -> INVALID (09-14 fill-row, the floor missed it)", q31_contract_wrong_prompt)
p0("Q32 workload contract: fast but fully evidenced return -> PLAUSIBILITY_ANOMALY, never INVALID", q32_contract_fast_but_proven)
p0("Q33 workload contract: evidence gap (no usage, no log) -> HARNESS_FAILURE, campaign review-required", q33_contract_evidence_gap)

def q38_campaigns_payload_in_bundle(tmp):
    """The campaign payload (shipped spec + plans) ships INSIDE the frozen
    bundle, is verified on the target, and enters the SCIENTIFIC
    projection. 09-14: the plans lived outside every projection (the
    store/return bug sat in them for a whole campaign unnoticed)."""
    from benchmarks import deploy, freeze as freeze_mod, spec as spec_mod, campaign as camp_mod
    fake = os.path.join(tmp, "llmlab38")
    os.makedirs(os.path.join(fake, "benchmarks"), exist_ok=True)
    open(os.path.join(fake, "benchmarks", "a.py"), "w").write("# a\n")
    cdir = os.path.join(tmp, "camps38")
    os.makedirs(os.path.join(cdir, "plans"), exist_ok=True)
    open(os.path.join(cdir, "spec.jsonc"), "w").write('{\n"question": "q"\n}\n')
    open(os.path.join(cdir, "plans", "a.json"), "w").write('[{"requests": []}]\n')
    payload = camp_mod._campaigns_payload(os.path.join(cdir, "spec.jsonc"))
    assert set(payload) == {"spec.jsonc", "plans/a.json"}, payload
    fz = freeze_mod.bake("c1", os.path.join(cdir, "spec.jsonc"), {"question": "q"},
                         fake, "p", {"p0": "x"}, campaigns_payload=payload)
    assert any(k.startswith("campaigns/") for k in fz["file_hashes"])
    # the payload is in the scientific projection: tamper it, hash changes
    h1 = spec_mod.scientific_hash({"question": "q"}, payload)
    h2 = spec_mod.scientific_hash({"question": "q"},
                                  dict(payload, **{"plans/a.json": "0" * 64}))
    assert h1 != h2 and fz["scientific_hash"] == h1
    # push + verify: happy, then a tampered plan on the target
    tdir = os.path.join(tmp, "t38")
    tar, _ = deploy.build_bundle(fake, os.path.join(tmp, "b38"),
                                 campaigns_src=cdir, spec_name="spec.jsonc")
    ok_sha = deploy.push(_LocalSh(tdir), tar, tdir, fz)
    def mut(bench_root, camps_root):
        open(os.path.join(camps_root, "plans", "a.json"), "a").write("# tampered\n")
    changed = None
    try:
        deploy.push(_LocalSh(tdir, mutate=mut), tar, tdir, fz)
    except OSError as e:
        changed = str(e)
    ok = (bool(ok_sha) and bool(changed) and "campaigns/plans/a.json" in changed)
    return ok, f"happy={bool(ok_sha)} tamper-detected={'campaigns/plans/a.json' in (changed or '')}"

p0("Q38 campaigns payload: in bundle, target-verified, in the scientific projection", q38_campaigns_payload_in_bundle)



def run_all(out=None):
    results = {"P0": [], "P1": []}
    for tier, items in (("P0", P0), ("P1", P1)):
        tmp = tempfile.mkdtemp(prefix=f"qualify-{tier.lower()}-")
        for name, fn in items:
            t0 = time.time()
            try:
                ok, detail = fn(tmp)
            except Exception as e:
                import traceback
                ok, detail = False, f"scenario raised: {type(e).__name__}: {e}\n" \
                    + "".join(traceback.format_exception(type(e), e, e.__traceback__))[-800:]
            results[tier].append((name, ok, detail, round(time.time() - t0, 1)))
            print(f"  [{'PASS' if ok else 'FAIL'}] {name}  ({results[tier][-1][3]}s)  {detail}")
    shutil.rmtree(tmp, ignore_errors=True)
    p0_pass = sum(1 for _, ok, _, _ in results["P0"] if ok)
    p1_pass = sum(1 for _, ok, _, _ in results["P1"] if ok)
    print(f"\n== QUALIFICATION: P0 {p0_pass}/{len(P0)} (must be 10/10 to freeze), "
          f"P1 {p1_pass}/{len(P1)} (warn-only) ==")
    return p0_pass == len(P0), results


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    ok, results = run_all(a.out)
    if a.out:
        slim = {"P0": [{"name": n, "pass": o, "detail": d} for n, o, d, _ in results["P0"]],
                "P1": [{"name": n, "pass": o, "detail": d} for n, o, d, _ in results["P1"]]}
        with open(a.out, "w") as f:
            json.dump(slim, f, indent=2)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
