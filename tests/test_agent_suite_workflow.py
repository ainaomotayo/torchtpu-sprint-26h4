"""CPU tests for code/agent_suite/ (Part 5, the TPU Agent Suite capstone).

Run: python -m pytest tests/test_agent_suite_workflow.py -q

What is checked:
  * every request payload in code/agent_suite/requests/ (and the captured
    kb-result) validates against its tpu-agent-suite 0.7.0 schema with
    `jsonschema`, using the draft each schema declares;
  * the vendored schemas are byte-identical to a tpu-agent-suite checkout when
    one is available (TPU_AGENT_SUITE_REPO, or the default path below);
  * broken payloads are rejected the way the runtime's validate-schema hook
    rejects them;
  * the journal and noise-floor rules match framework/journal.py and
    framework/study.py (compared against the real modules when available);
  * the driver's CPU path runs end to end and its hand-offs are consistent.

The schema checks need `jsonschema` (`pip install jsonschema`); without it they
are skipped. To keep it out of your main environment, install it into a
separate directory and point AGENT_SUITE_PKGS at it, e.g.:

  pip install --target "$AGENT_SUITE_PKGS" jsonschema
"""

from __future__ import annotations

import copy
import importlib.util
import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
AGENT_DIR = ROOT / "code" / "agent_suite"
_PKGS = os.environ.get("AGENT_SUITE_PKGS", "")
if _PKGS and Path(_PKGS).is_dir() and _PKGS not in sys.path:
  sys.path.insert(0, _PKGS)

jsonschema = pytest.importorskip(
    "jsonschema", reason="install jsonschema into AGENT_SUITE_PKGS to validate the requests")

_REPO = Path(os.environ.get("TPU_AGENT_SUITE_REPO",
                            "/Users/ainaomotayo/Projects/torchtpu/tpu-agent-suite"))
REAL_SCHEMAS = _REPO / "package" / "schemas"

_spec = importlib.util.spec_from_file_location("p5_run_workflow", AGENT_DIR / "run_workflow.py")
wf = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = wf
_spec.loader.exec_module(wf)

WORKFLOW = json.loads((AGENT_DIR / "workflow.json").read_text())
PAIRS = []
for _st in WORKFLOW["steps"]:
  PAIRS.append((_st["request"], _st["schema"]))
  if "inner_request" in _st:
    PAIRS.append((_st["inner_request"], _st["inner_schema"]))
  if "captured_result" in _st:
    PAIRS.append((_st["captured_result"], _st["result_schema"]))


def _schema(name: str) -> dict:
  base = REAL_SCHEMAS if REAL_SCHEMAS.is_dir() else AGENT_DIR / "schemas"
  return json.loads((base / name).read_text())


def _errors(instance, schema):
  cls = jsonschema.validators.validator_for(schema)
  cls.check_schema(schema)
  return [e.message for e in cls(schema).iter_errors(instance)]


# ------------------------------------------------------------ schemas


@pytest.mark.parametrize("rel,schema_name", PAIRS, ids=[p[0] for p in PAIRS])
def test_every_request_validates_against_its_real_schema(rel, schema_name):
  instance = json.loads((AGENT_DIR / rel).read_text())
  assert _errors(instance, _schema(schema_name)) == []


def test_every_request_file_is_listed_in_the_workflow():
  listed = {p[0] for p in PAIRS}
  on_disk = {f"requests/{p.name}" for p in (AGENT_DIR / "requests").glob("*.json")}
  assert on_disk <= listed


def test_run_ids_are_consistent_and_well_formed():
  run_ids = set()
  for rel, _ in PAIRS:
    inst = json.loads((AGENT_DIR / rel).read_text())
    if "run_id" in inst:
      run_ids.add(inst["run_id"])
  assert run_ids == {WORKFLOW["suite"]["run_id"]}
  assert wf.RUN_ID_RE.match(WORKFLOW["suite"]["run_id"])


@pytest.mark.skipif(not REAL_SCHEMAS.is_dir(), reason="no tpu-agent-suite checkout")
def test_vendored_schemas_match_the_suite():
  for vendored in (AGENT_DIR / "schemas").glob("*.json"):
    assert vendored.read_bytes() == (REAL_SCHEMAS / vendored.name).read_bytes(), vendored.name


@pytest.mark.skipif(not REAL_SCHEMAS.is_dir(), reason="no tpu-agent-suite checkout")
def test_release_manifest_is_0_7_0_and_router_has_no_shell():
  manifest = json.loads((_REPO / "package" / "package.release.json").read_text())
  assert manifest["version"] == "0.7.0" == WORKFLOW["suite"]["version"]
  skill = (_REPO / "package" / "skills" / "tpu-agent" / "SKILL.md").read_text()
  front = skill.split("---")[1]
  tools = front.split("tools:")[1].split("host_dependencies:")[0]
  assert [t.strip("- \n") for t in tools.strip().splitlines()] == ["read", "write", "ask"]


@pytest.mark.parametrize("mutate,schema_name,fragment", [
    (lambda r: r.pop("run_id"), "profiling-request.json", "run_id"),
    (lambda r: r.update(run_id="run-1"), "kernel-request.json", "does not match"),
    (lambda r: r.pop("base_kernel_path"), "kernel-request.json", "base_kernel_path"),
    (lambda r: r.update(input_language="cuda"), "kernel-request.json", "cuda"),
    (lambda r: r.update(mode="serve"), "onboarding-request.json", "serve"),
    (lambda r: r.update(shell="kubectl get pods"), "kb-request.json", "shell"),
    (lambda r: r.update(work_dir="/tmp/k01"), "kernel-worker-request.json", "does not match"),
])
def test_broken_payloads_are_rejected(mutate, schema_name, fragment):
  src = {"profiling-request.json": "03-profiling-request.json",
         "kernel-request.json": "05-kernel-request.json",
         "onboarding-request.json": "02-onboarding-request.json",
         "kb-request.json": "01-kb-request.json",
         "kernel-worker-request.json": "06-kernel-worker-request.json"}[schema_name]
  inst = json.loads((AGENT_DIR / "requests" / src).read_text())
  mutate(inst)
  errs = _errors(inst, _schema(schema_name))
  assert errs and any(fragment in e for e in errs), errs


def test_structural_fallback_agrees_on_the_basics():
  inst = json.loads((AGENT_DIR / "requests" / "03-profiling-request.json").read_text())
  schema = _schema("profiling-request.json")
  assert wf._structural_errors(inst, schema) == []
  bad = copy.deepcopy(inst)
  bad.pop("run_id")
  bad["extra"] = 1
  errs = wf._structural_errors(bad, schema)
  assert any("run_id" in e for e in errs) and any("extra" in e for e in errs)


# ------------------------------------------------------------ journal and study rules


def test_journal_refuses_what_framework_journal_refuses(tmp_path):
  j = wf.Journal(tmp_path)
  with pytest.raises(wf.JournalRefused):
    j.add("kernel-worker", "result", "1.2x", verdict="supported", evidence=["x"])  # no parent
  h = j.add("kernel-worker", "hypothesis", "block 256 fits")
  with pytest.raises(wf.JournalRefused):
    j.add("kernel-worker", "result", "faster", parent=h["id"], verdict="supported")  # no evidence
  with pytest.raises(wf.JournalRefused):
    j.add("kernel-worker", "note", "x", verdict="supported")
  r = j.add("kernel-worker", "result", "fits", parent=h["id"], verdict="supported", evidence=["plan.json"])
  assert (h["id"], r["id"]) == ("H1", "R1")
  assert j.status("H1") == "supported"
  lines = (tmp_path / "journal.jsonl").read_text().splitlines()
  assert [json.loads(line)["id"] for line in lines] == ["H1", "R1"]
  assert "| H1 | kernel-worker | supported |" in (tmp_path / "experiment.md").read_text()


@pytest.mark.skipif(not (_REPO / "framework" / "journal.py").is_file(), reason="no checkout")
def test_journal_entries_match_the_real_build(tmp_path):
  sys.path.insert(0, str(_REPO))
  try:
    real = importlib.import_module("framework.journal")
  finally:
    sys.path.remove(str(_REPO))
  ours = wf.Journal(tmp_path)
  real_entries: list = []
  steps = [dict(agent="kernel-worker", kind="hypothesis", text="H"),
           dict(agent="kernel-worker", kind="experiment", text="E", parent="H1"),
           dict(agent="kernel-worker", kind="result", text="R", parent="H1",
                verdict="refuted", evidence=["p.json"], metrics={"vmem_mib": 34.0}),
           dict(agent="tpu-kernel-development", kind="decision", text="D")]
  for s in steps:
    a = ours.add(**s)
    b = real.build(real_entries, wf.RUN_ID, **s)
    real_entries.append(b)
    assert {k: v for k, v in a.items() if k != "ts"} == {k: v for k, v in b.items() if k != "ts"}


VERDICT_CASES = [
    (110.0, 100.0, "maximize", 2.0, True, 3, 3),   # clear win
    (101.0, 100.0, "maximize", 2.0, True, 3, 3),   # inside the floor: tie
    (110.0, 100.0, "maximize", 2.0, False, 3, 3),  # faster but failed parity: invalid
    (110.0, 100.0, "maximize", 2.0, True, 1, 3),   # too few replicates: tie
    (90.0, 100.0, "minimize", 2.0, True, 3, 3),    # latency down 10%: win
    (95.0, 100.0, "maximize", 2.0, True, 3, 3),    # loss
    (None, 100.0, "maximize", 2.0, True, 3, 3),    # nothing measured: invalid
]


@pytest.mark.parametrize("case", VERDICT_CASES)
def test_noise_floor_verdict_matches_expectations(case):
  m, b, d, floor, gates, reps, req = case
  verdict, _ = wf.noise_floor_verdict(m, b, d, floor, gates, reps, req)
  expected = {0: "win", 1: "tie", 2: "invalid", 3: "tie", 4: "win", 5: "loss", 6: "invalid"}
  assert verdict == expected[VERDICT_CASES.index(case)]


@pytest.mark.skipif(not (_REPO / "framework" / "study.py").is_file(), reason="no checkout")
def test_noise_floor_verdict_is_study_compute_arm_verdict():
  sys.path.insert(0, str(_REPO))
  try:
    study = importlib.import_module("framework.study")
  finally:
    sys.path.remove(str(_REPO))
  for m, b, d, floor, gates, reps, req in VERDICT_CASES:
    assert wf.noise_floor_verdict(m, b, d, floor, gates, reps, req) == study.compute_arm_verdict(
        m, b, d, noise_floor_pct=floor, gates_passed=gates, replicates=reps, required_replicates=req)


# ------------------------------------------------------------ driver CPU path


def test_fused_block_cost_arithmetic():
  c = wf.fused_block_cost(2048, 1024, 2048)
  assert c["flops"] == 2 * 2 * 2048 * 1024 * 2048
  # Fused reads x, residual, the norm weight and both weights once and writes once.
  assert c["bytes_fused"] == 2 * (2 * 2048 * 1024 + 1024 + 2 * 1024 * 2048 + 2048 * 2048)
  assert c["bytes_unfused"] > c["bytes_fused"]
  # At decode-sized rows the weights dominate, so fusing barely moves intensity.
  d = wf.fused_block_cost(32, 1024, 2048)
  assert d["intensity_fused"] / d["intensity_unfused"] < 1.2 < c["intensity_fused"] / c["intensity_unfused"]


def test_base_kernel_matches_sample_01_reference():
  spec = importlib.util.spec_from_file_location("p5_base_kernel", AGENT_DIR / "base_kernel.py")
  bk = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(bk)
  args = bk.get_dummy_inputs(rows=64, hidden=128, inter=256)
  out = bk.computation(*args)
  assert tuple(out.shape) == (64, 256)
  s1 = wf.load_sample("s1")
  assert bool((out == s1.fused_rmsnorm_swiglu_reference(*args)).all())


@pytest.fixture(scope="module")
def cpu_run(tmp_path_factory):
  out = tmp_path_factory.mktemp("p5")
  return out, wf.run(out, verbose=False)


def test_driver_validates_everything(cpu_run):
  _, res = cpu_run
  assert all(not r["errors"] for r in res["validation"])
  assert len(res["validation"]) == len(PAIRS)


def test_driver_kb_step_does_not_treat_cited_only_as_an_answer(cpu_run):
  _, res = cpu_run
  assert res["kb"]["status"] == "cited-only" and res["kb"]["established"] is False
  assert abs(res["kb"]["ridges"]["TPU v6e"] - 918e12 / 1638e9) < 1e-6


def test_driver_parity_catches_a_layer_fault_the_output_misses(cpu_run):
  out, res = cpu_run
  o = res["onboard"]
  assert o["parity_verdict"] == "PASS"
  assert o["clean"]["verdict"] == "PASS"
  assert o["faulty"]["verdict"] == "FAIL" and o["faulty"]["first_breach"] == "fc1"
  assert o["faulty"]["output_only_verdict"] == "PASS"  # end-to-end alone would miss it
  assert (o["serving_clean"], o["serving_bug"]) == ("PASS", "FAIL")
  report = json.loads(Path(o["report"]).read_text())
  assert report["parity_verdict"] in _schema("onboarding-result.json")["properties"]["parity_verdict"]["enum"]


def test_driver_profile_step_writes_a_trace(cpu_run):
  _, res = cpu_run
  assert res["profile"]["files"]


def test_driver_roofline_result_is_schema_valid_and_modelled(cpu_run):
  _, res = cpu_run
  r = res["roofline"]
  assert r["result_errors"] == []
  assert r["result"]["provenance"] == "modeled"
  assert abs(r["mfu"] - 0.4398) < 5e-4
  fused = [p for p in r["points"] if p["rows"] == 2048 and p["kind"] == "fused"]
  assert all(p["bound"] == "compute" for p in fused)
  assert all(p["bound"] == "memory" for p in r["points"] if p["rows"] == 32)


def test_driver_kernel_loop_is_bounded_and_journaled(cpu_run):
  out, res = cpu_run
  k = res["kernel"]
  assert len(k["table"]) == k["budget"] == 5
  assert [r["verdict"] for r in k["table"]] == ["refuted"] * 3 + ["supported"] * 2
  assert k["best"]["block_rows"] == 256
  assert all(r["latency_ms"] is None for r in k["table"])  # never invented on CPU
  ids = [json.loads(line)["id"] for line in (out / "journal.jsonl").read_text().splitlines()]
  assert ids[:4] == ["N1", "H1", "E1", "R1"] and "D1" in ids and "D2" in ids
  for line in (out / "journal.jsonl").read_text().splitlines():
    e = json.loads(line)
    if e["kind"] == "result":
      assert e["verdict"] in ("supported", "refuted") and Path(e["evidence"][0]).is_file()
  assert (out / "handoff.json").is_file()


def test_cli_validate_only_exits_zero():
  assert wf.main(["--validate-only"]) == 0
