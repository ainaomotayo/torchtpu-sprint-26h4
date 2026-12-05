#!/usr/bin/env python3
"""Part 5 driver: the onboard -> parity -> profile -> roofline -> kernel ladder.

Companion code for Part 5 of "TorchTPU in Production: From First Tensor to Pod
Scale" (posts/blog-05-tpu-agent-suite-onboard-profile-tune.md).

The TPU Agent Suite (github.com/google-pytorch/tpu-agent-suite, 0.7.0) runs
this ladder for you inside Claude Code or Antigravity: `tpu-agent` routes each
step to a specialist over a JSON request that must match the specialist's
schema. This script does not call any agent. It runs the CPU-checkable half of
every step by importing the three sample scripts from Parts 1, 3 and 4, and it
prints the hand-off artifacts a human reviewer reads before trusting an agent:

  step      agent (sprint persona)                   sample function it mirrors
  kb        tpu-knowledge-base (Librarian)           sample_01.inspect_tpu_environment
  onboard   tpu-model-onboarding (Architect)         sample_01.cpu_vs_tpu_parity,
                                                     sample_02.verify_cpu_vs_tpu_serving_parity
  profile   tpu-diagnostics (Mechanic)               sample_01.run_xprof_trace
  roofline  tpu-roofline / roofline-analysis         sample_01.roofline_ridge_point,
                                                     sample_03.compute_mfu
  kernel    tpu-kernel-development (Specialist)      sample_01.plan_pallas_tiles,
                                                     sample_01.register_and_verify_pallas_kernel

What it checks, and where each rule comes from in the suite's source:

  * every request in requests/ validates against its real schema
    (package/schemas/*.json; the runtime's PreToolUse `validate-schema` hook);
  * module-level parity uses compare_parity.py's rule: max_rel = max|ref - cand|
    / max|ref|, PASS under 5% (DEFAULT_REL_TOLERANCE), graded per hooked module;
  * the kernel loop writes journal entries with framework/journal.py's rules
    (ids H1/E1/R1, a result needs --verdict and --evidence) and stops at the
    request's max_iterations, like tpu-kernel-development's loop;
  * `noise_floor_verdict()` is framework/study.py::compute_arm_verdict, the
    gate that refuses to record a win inside the pre-registered noise floor.

Run:

  python code/agent_suite/run_workflow.py --cpu-smoke             # every CPU step
  python code/agent_suite/run_workflow.py --validate-only         # schemas only
  python code/agent_suite/run_workflow.py --cpu-smoke --steps kb,kernel --out /tmp/p5

Requests are validated with `jsonschema` when it is importable, and with a
small structural checker (required keys, closed objects, run_id pattern)
otherwise. Set TPU_AGENT_SUITE_REPO to a tpu-agent-suite checkout to validate
against its schemas instead of the vendored copies in ./schemas.
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import importlib.util
import json
import os
import re
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

HERE = Path(__file__).resolve().parent
CODE = HERE.parent
WORKFLOW = json.loads((HERE / "workflow.json").read_text())
RUN_ID = WORKFLOW["suite"]["run_id"]
RUN_ID_RE = re.compile(r"^[0-9]{8}T[0-9]{6}Z-[a-f0-9]{12}$")

# compare_parity.py: DEFAULT_REL_TOLERANCE = 0.05, calibrated on mamba-130m
# (device noise alone reached 3.09%; a 10% injected error read 10.85%).
PARITY_REL_TOLERANCE = 0.05
# write-tpu-kernels/hardware-facts.md (measured on v7x): physical VMEM is
# 64 MiB per TensorCore and the default scoped limit a kernel compiles
# against is 32 MiB.
V7X_SCOPED_VMEM_BYTES = 32 * 2**20
V7X_PHYSICAL_VMEM_BYTES = 64 * 2**20


# --------------------------------------------------------------------------- #
# Loading the three samples                                                    #
# --------------------------------------------------------------------------- #

SAMPLE_FILES = {
    "s1": "sample_01_torchtpu_execution_xprof_and_pallas.py",
    "s2": "sample_02_vllm_sglang_agentic_serving_and_raiden.py",
    "s3": "sample_03_torchtitan_simple_fsdp_scan_and_ray_grpo.py",
}


def load_sample(key: str):
    """Imports code/<sample>.py once, under its file name, like the tests do."""
    name = SAMPLE_FILES[key][:-3]
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, CODE / SAMPLE_FILES[key])
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return sys.modules[name]


def _say(verbose: bool) -> Callable[..., None]:
    return print if verbose else (lambda *a, **k: None)


def _header(say, title: str) -> None:
    say(f"\n== {title} " + "=" * max(0, 72 - len(title)))


# --------------------------------------------------------------------------- #
# Schemas                                                                      #
# --------------------------------------------------------------------------- #

def schema_dir() -> Path:
    """The real schemas when TPU_AGENT_SUITE_REPO points at a checkout, else ./schemas."""
    repo = os.environ.get("TPU_AGENT_SUITE_REPO")
    if repo and (Path(repo) / "package" / "schemas").is_dir():
        return Path(repo) / "package" / "schemas"
    return HERE / "schemas"


def load_schema(name: str) -> dict[str, Any]:
    return json.loads((schema_dir() / name).read_text())


def _structural_errors(instance: Any, schema: dict[str, Any], path: str = "$") -> list[str]:
    """Fallback when jsonschema is missing: required, closed objects, types, patterns, enums."""
    errs: list[str] = []
    types = schema.get("type")
    types = [types] if isinstance(types, str) else (types or [])
    pytypes = {"object": dict, "array": list, "string": str, "boolean": bool,
               "integer": int, "number": (int, float), "null": type(None)}
    if types and not any(isinstance(instance, pytypes[t]) for t in types if t in pytypes):
        return [f"{path}: expected {types}"]
    if "enum" in schema and instance not in schema["enum"]:
        errs.append(f"{path}: {instance!r} not in {schema['enum']}")
    if isinstance(instance, str) and "pattern" in schema and not re.search(schema["pattern"], instance):
        errs.append(f"{path}: does not match {schema['pattern']}")
    if isinstance(instance, dict):
        props = schema.get("properties", {})
        for key in schema.get("required", []):
            if key not in instance:
                errs.append(f"{path}/{key}: required property is missing")
        if schema.get("additionalProperties") is False:
            errs += [f"{path}/{k}: not allowed" for k in instance if k not in props]
        for k, v in instance.items():
            if k in props:
                errs += _structural_errors(v, props[k], f"{path}/{k}")
    if isinstance(instance, list) and isinstance(schema.get("items"), dict):
        for i, v in enumerate(instance):
            errs += _structural_errors(v, schema["items"], f"{path}[{i}]")
    return errs


def validate(instance: Any, schema: dict[str, Any]) -> tuple[str, list[str]]:
    """Returns (validator name, error messages). Uses the draft the schema declares."""
    try:
        import jsonschema  # noqa: PLC0415
    except ImportError:
        return "structural-fallback", _structural_errors(instance, schema)
    cls = jsonschema.validators.validator_for(schema)
    errors = sorted(cls(schema).iter_errors(instance), key=lambda e: list(e.absolute_path))
    return cls.__name__, [f"$/{'/'.join(map(str, e.absolute_path))}: {e.message}" for e in errors]


def validate_requests(verbose: bool = True) -> list[dict[str, Any]]:
    """Validates every request (and captured result) named in workflow.json."""
    say = _say(verbose)
    _header(say, "0. Requests against the real schemas")
    say(f"schemas: {schema_dir()}")
    rows = []
    pairs = []
    for st in WORKFLOW["steps"]:
        pairs.append((st["request"], st["schema"], st["agent"]))
        if "inner_request" in st:
            pairs.append((st["inner_request"], st["inner_schema"], "kernel-worker"))
        if "captured_result" in st:
            pairs.append((st["captured_result"], st["result_schema"], st["agent"]))
    for rel, schema_name, agent in pairs:
        inst = json.loads((HERE / rel).read_text())
        validator, errors = validate(inst, load_schema(schema_name))
        rows.append({"file": rel, "schema": schema_name, "agent": agent,
                     "validator": validator, "errors": errors})
        mark = "ok " if not errors else "BAD"
        say(f"  [{mark}] {rel:<40} -> {schema_name:<26} ({validator})")
        for e in errors:
            say(f"        {e}")
    return rows


# --------------------------------------------------------------------------- #
# The session journal (framework/journal.py rules)                             #
# --------------------------------------------------------------------------- #

class JournalRefused(ValueError):
    """A write framework/journal.py would refuse."""


class Journal:
    """journal.jsonl + experiment.md, with the same id scheme and refusals.

    Mirrors `framework/journal.py::build`: kinds map to id letters, an
    experiment, result or rejection must name a hypothesis as its parent, and a
    result needs a verdict (supported | refuted | inconclusive) and evidence
    (the file or job id the numbers came from).
    """

    KINDS = {"hypothesis": "H", "experiment": "E", "result": "R", "decision": "D",
             "rejected": "X", "blocked": "B", "note": "N"}
    VERDICTS = ("supported", "refuted", "inconclusive")
    NEEDS_HYPOTHESIS = ("experiment", "result", "rejected")

    def __init__(self, run_dir: Path, run_id: str = RUN_ID):
        self.run_dir, self.run_id = run_dir, run_id
        self.entries: list[dict[str, Any]] = []
        run_dir.mkdir(parents=True, exist_ok=True)
        # Each driver run is a fresh run namespace, so start an empty journal.
        (run_dir / "journal.jsonl").write_text("", encoding="utf-8")

    def add(self, agent: str, kind: str, text: str, parent: str | None = None,
            verdict: str | None = None, evidence: list[str] | None = None,
            metrics: dict[str, Any] | None = None) -> dict[str, Any]:
        kinds = {e["id"]: e["kind"] for e in self.entries}
        if kind in self.NEEDS_HYPOTHESIS and kinds.get(parent) != "hypothesis":
            raise JournalRefused(f"a {kind} names the hypothesis it answers: --parent "
                                 f"{parent or '<id>'} is not a hypothesis in this journal")
        if parent and parent not in kinds:
            raise JournalRefused(f"--parent {parent} is not in this journal")
        if kind == "result" and (verdict not in self.VERDICTS or not evidence):
            raise JournalRefused("a result needs --verdict (supported, refuted, inconclusive) "
                                 "and --evidence: the path or job id its numbers came from")
        if verdict and kind != "result":
            raise JournalRefused("--verdict belongs on a result")
        n = 1 + sum(e["kind"] == kind for e in self.entries)
        entry = {"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                 "id": f"{self.KINDS[kind]}{n}", "run_id": self.run_id, "agent": agent,
                 "kind": kind, "text": " ".join(text.split()), "parent": parent,
                 "verdict": verdict, "evidence": evidence, "metrics": metrics}
        entry = {k: v for k, v in entry.items() if v}
        self.entries.append(entry)
        with open(self.run_dir / "journal.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, sort_keys=True) + "\n")
        (self.run_dir / "experiment.md").write_text(self.render(), encoding="utf-8")
        return entry

    def status(self, hyp_id: str) -> str:
        state = "open"
        for e in self.entries:
            if e.get("parent") == hyp_id and e["kind"] in ("result", "rejected"):
                state = e.get("verdict", "rejected")
        return state

    def render(self) -> str:
        lines = [f"# Experiment journal: run {self.run_id}", "",
                 "| ID | Agent | Status | Hypothesis | Latest result |", "| --- | --- | --- | --- | --- |"]
        for h in (e for e in self.entries if e["kind"] == "hypothesis"):
            answers = [e["text"] for e in self.entries
                       if e.get("parent") == h["id"] and e["kind"] in ("result", "rejected")]
            lines.append(f"| {h['id']} | {h['agent']} | {self.status(h['id'])} | {h['text']} | "
                         f"{answers[-1] if answers else ''} |")
        lines += ["", "## Timeline", ""]
        for e in self.entries:
            head = f"- `{e['ts']}` **{e['agent']}** {e['kind']} {e['id']}"
            head += f" (for {e['parent']})" if e.get("parent") else ""
            head += f": **{e['verdict']}**" if e.get("verdict") else ""
            lines.append(f"{head}. {e['text']}")
        return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- #
# Trust gates                                                                  #
# --------------------------------------------------------------------------- #

def noise_floor_verdict(metric_value: float | None, baseline_value: float, direction: str,
                        noise_floor_pct: float = 0.0, gates_passed: bool = True,
                        replicates: int = 1, required_replicates: int = 1,
                        telemetry_valid: bool = True) -> tuple[str, float | None]:
    """framework/study.py::compute_arm_verdict, line for line.

    A failed admissibility gate (accuracy, parity) makes the arm 'invalid'.
    Fewer replicates than pre-registered can only tie. A win must beat the
    noise floor strictly; anything within +/- the floor is a tie.
    """
    if not telemetry_valid or metric_value is None or baseline_value <= 0:
        return "invalid", None
    if direction == "maximize":
        delta_pct = round(((metric_value - baseline_value) / baseline_value) * 100.0, 4)
    elif direction == "minimize":
        delta_pct = round(((baseline_value - metric_value) / baseline_value) * 100.0, 4)
    else:
        return "invalid", None
    if not gates_passed:
        return "invalid", delta_pct
    if replicates < required_replicates:
        return "tie", delta_pct
    if delta_pct > noise_floor_pct:
        return "win", delta_pct
    if abs(delta_pct) <= noise_floor_pct:
        return "tie", delta_pct
    return "loss", delta_pct


# --------------------------------------------------------------------------- #
# Step 1: tpu-knowledge-base                                                   #
# --------------------------------------------------------------------------- #

def step_kb(out: Path, verbose: bool = True) -> dict[str, Any]:
    """Reads the captured kb-result and applies the agent's own reading rules.

    results/kb-result.offline.json is real output: tpu-agent-suite's
    `kb_lookup.py --no-crawl vmem pallas-double-buffer`, run on a laptop.
    With crawling off, both keys matched but no page was read, so the status
    is `cited-only`: the agent may cite the URLs and must say nothing on them
    is established. The sample's spec table is printed next to it, labelled as
    what it is.
    """
    say = _say(verbose)
    s1 = load_sample("s1")
    _header(say, "1. tpu-knowledge-base (Librarian): cited facts, or nothing")
    req = json.loads((HERE / "requests/01-kb-request.json").read_text())
    res = json.loads((HERE / "results/kb-result.offline.json").read_text())
    say(f"request.query: {req['query'][:88]}...")
    say(f"result.status: {res['status']}   matched={res['matched']} unmatched={res['unmatched']}")
    for r in res["references"]:
        say(f"  cite: {r['url']} ({r['authority']})")
    established = res["status"] in ("cached", "partial") and bool(res["sources"])
    say("  reviewer rule: 'cited-only' and 'near' are not answers; 'uncited' came from the model alone.")
    say(f"  established by the KB in this run: {established}")
    say("Sample 01's offline table (hand-checked in Part 1, not a KB answer):")
    ridges = {}
    for name, spec in s1.CHIP_SPECS.items():
        ridge = s1.roofline_ridge_point(spec.bf16_flops_per_device, spec.hbm_bytes_per_s_per_device)
        ridges[name] = ridge
        say(f"  {name:8s} {spec.hbm_bytes_per_device / 2**30:6.1f} GiB/device  "
            f"{spec.bf16_flops_per_device / 1e12:7.1f} bf16 TFLOP/s  ridge {ridge:5.0f} FLOP/B")
    return {"status": res["status"], "established": established,
            "references": [r["url"] for r in res["references"]], "ridges": ridges}


# --------------------------------------------------------------------------- #
# Step 2: tpu-model-onboarding (parity before the endpoint)                    #
# --------------------------------------------------------------------------- #

MODULES = ("norm1", "qkv", "proj", "norm2", "fc1", "fc2")


def capture_modules(model, x, dtype, inject: str | None = None, scale: float = 1.10) -> dict[str, Any]:
    """Teacher-forced capture with forward hooks on MODULES (capture_parity.py's idea).

    `inject` multiplies one module's weight by `scale` in the candidate, the
    same fault compare_parity.py was calibrated with (a 10% error in one layer).
    """
    import torch  # noqa: PLC0415
    m = copy.deepcopy(model).to(dtype).eval()
    if inject:
        with torch.no_grad():
            getattr(m, inject).weight.mul_(scale)
    outs: dict[str, Any] = {}
    hooks = [getattr(m, n).register_forward_hook(
        lambda _mod, _i, o, n=n: outs.__setitem__(n, o.detach().float())) for n in MODULES]
    with torch.no_grad():
        outs["output"] = m(x.to(dtype)).float()
    for h in hooks:
        h.remove()
    return outs


def module_parity(reference: dict[str, Any], candidate: dict[str, Any],
                  rel_tolerance: float = PARITY_REL_TOLERANCE) -> dict[str, Any]:
    """compare_parity.py's grading: max_rel per tensor against its own peak magnitude."""
    rows = []
    for key in (*MODULES, "output"):
        ref, cand = reference[key], candidate[key]
        max_abs = (ref - cand).abs().max().item()
        scale = max(ref.abs().max().item(), 1e-6)
        rows.append({"module": key, "max_abs": max_abs, "max_rel": max_abs / scale,
                     "breach": max_abs / scale > rel_tolerance})
    breaches = [r["module"] for r in rows if r["breach"]]
    return {"verdict": "FAIL" if breaches else "PASS", "rel_tolerance": rel_tolerance,
            "rows": rows, "first_breach": breaches[0] if breaches else None,
            "output_only_verdict": "FAIL" if rows[-1]["breach"] else "PASS"}


def step_onboard(out: Path, verbose: bool = True) -> dict[str, Any]:
    """The parity gate tpu-model-onboarding runs before it hands back an endpoint.

    (a) Module-level parity, CPU fp32 reference vs bf16 candidate (stand-in for
        the TPU), graded with compare_parity.py's 5% max_rel rule. Then the same
        with a 10% fault in fc1: watch the output-only check pass it.
    (b) Part 1's cpu_vs_tpu_parity(): CPU vs the default device (the TPU on a
        TPU host; CPU vs CPU here, which only proves the plumbing).
    (c) Part 3's verify_cpu_vs_tpu_serving_parity() against a local
        OpenAI-compatible mock serving a bf16 copy of a tiny LM, then with a
        10% LM-head bug.
    """
    import torch  # noqa: PLC0415
    say = _say(verbose)
    s1, s2 = load_sample("s1"), load_sample("s2")
    _header(say, "2. tpu-model-onboarding (Architect): parity before the endpoint")
    torch.manual_seed(0)
    block = s1.TinyTransformerBlock(256, 4).eval()
    x = torch.randn(2, 32, 256)
    ref = capture_modules(block, x, torch.float32)
    clean = module_parity(ref, capture_modules(block, x, torch.bfloat16))
    faulty = module_parity(ref, capture_modules(block, x, torch.bfloat16, inject="fc1"))
    say(f"(a) module parity, fp32 CPU reference vs bf16 candidate, tolerance "
        f"{PARITY_REL_TOLERANCE:.0%} max_rel")
    say(f"    {'module':<8} {'clean':>8} {'fc1 +10%':>9}")
    for rc, rf in zip(clean["rows"], faulty["rows"]):
        say(f"    {rc['module']:<8} {rc['max_rel']:8.2%} {rf['max_rel']:9.2%}" + ("  <- breach" if rf["breach"] else ""))
    say(f"    clean: {clean['verdict']}   fault: {faulty['verdict']} (first breach: "
        f"{faulty['first_breach']}); output-only check on the fault: {faulty['output_only_verdict']}")

    rep = s1.cpu_vs_tpu_parity(block, x, atol=1e-5, rtol=1.3e-6, check_grads=True)
    say(f"(b) cpu_vs_tpu_parity on {rep.device}: passed={rep.passed}, {rep.num_tensors_compared} "
        f"tensors (outputs + grads), max_abs={rep.max_abs_diff:.2e}")

    lm = s2.build_tiny_lm()
    state = s2.MockServingState(candidate=s2.tiny_lm_reference(lm, "bfloat16"))
    with s2.MockOpenAIServer(state) as srv:
        good = s2.verify_cpu_vs_tpu_serving_parity(srv.url, "mock-tpu-model",
                                                   s2.tiny_lm_reference(lm, "float32"))
        state.candidate = s2.tiny_lm_reference(lm, "bfloat16", logit_bias_bug=0.10)
        bad = s2.verify_cpu_vs_tpu_serving_parity(srv.url, "mock-tpu-model",
                                                  s2.tiny_lm_reference(lm, "float32"))
    say(f"(c) serving parity gate: bf16 endpoint {good.verdict} ({good.compared_tokens} tokens, "
        f"max |dlogp| {good.max_abs_logprob_diff:.4f}); with LM-head bug {bad.verdict} "
        f"(max |dlogp| {bad.max_abs_logprob_diff:.4f})")

    verdict = "PASS" if (clean["verdict"] == "PASS" and rep.passed and good.verdict == "PASS") else "FAIL"
    report = {"run_id": RUN_ID, "parity_verdict": verdict, "module_parity_clean": clean,
              "module_parity_fault_fc1": faulty,
              "cpu_vs_tpu_parity": dataclasses.asdict(rep),
              "serving_parity": {"clean": good.verdict, "lm_head_bug": bad.verdict,
                                 "clean_max_abs_logprob_diff": good.max_abs_logprob_diff,
                                 "bug_max_abs_logprob_diff": bad.max_abs_logprob_diff}}
    path = out / "tpu-model-onboarding" / "parity" / "parity_report.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, default=float))
    say(f"    hand-off: onboarding-result.parity_verdict = {verdict!r}; report {path}")
    return {"parity_verdict": verdict, "clean": clean, "faulty": faulty,
            "serving_clean": good.verdict, "serving_bug": bad.verdict, "report": str(path)}


# --------------------------------------------------------------------------- #
# Step 3: tpu-diagnostics                                                      #
# --------------------------------------------------------------------------- #

def step_profile(out: Path, verbose: bool = True) -> dict[str, Any]:
    """Part 1's run_xprof_trace(): the capture half of what tpu-diagnostics does.

    On a TPU host this writes .xplane.pb files that XProf reads; here it writes
    a CPU trace. Reading the trace, ranking `levers` and tracing each hot op to
    a `source_file` is tpu-diagnostics' job, and in the suite only that agent
    may touch XProf (the `xplane-access` and `xprof-outside-analyst` checks).
    """
    say = _say(verbose)
    s1 = load_sample("s1")
    _header(say, "3. tpu-diagnostics (Mechanic): capture a trace")
    log_dir = out / "tpu-diagnostics" / "capture"
    res = s1.run_xprof_trace(log_dir=log_dir, steps=3, size=128, verbose=False)
    say(f"trace dir: {res['log_dir']}  ({len(res['files'])} file(s))")
    for f in res["files"][:3]:
        say(f"  {f}")
    say("  reviewer rule: rank levers from a trace only after checking `coverage`;")
    say("  a lever of kind 'kernel-block' with a source_file is the only one that routes to kernels.")
    return {"log_dir": res["log_dir"], "files": res["files"]}


# --------------------------------------------------------------------------- #
# Step 4: roofline (modelled)                                                  #
# --------------------------------------------------------------------------- #

def fused_block_cost(rows: int, hidden: int, inter: int, bytes_per_el: int = 2) -> dict[str, float]:
    """Modelled FLOPs and HBM bytes of residual RMSNorm + SwiGLU, unfused vs fused.

    Matmul FLOPs only (2 * rows * hidden * inter per projection, two
    projections); the elementwise work is under 1% at these shapes.
    Unfused: (add + RMSNorm) writes y; gate and up matmuls each read y and a
    weight and write g or u; silu(g) * u reads both and writes the output.
    Fused (the Part 1 Pallas kernel): read x, residual, the norm weight and
    both weights once, write the output once.
    """
    r, h, i, b = rows, hidden, inter, bytes_per_el
    flops = 2 * (2.0 * r * h * i)
    unfused = b * ((2 * r * h + h + r * h)          # add + RMSNorm
                   + 2 * (r * h + h * i + r * i)    # gate and up matmuls
                   + (2 * r * i + r * i))           # silu(g) * u
    fused = b * (2 * r * h + h + 2 * h * i + r * i)
    return {"flops": flops, "bytes_unfused": unfused, "bytes_fused": fused,
            "intensity_unfused": flops / unfused, "intensity_fused": flops / fused}


def step_roofline(out: Path, verbose: bool = True) -> dict[str, Any]:
    """Modelled roofline of the kernel the profile pointed at, plus MFU arithmetic.

    Produces a roofline-result (provenance 'modeled') and validates it against
    the real result schema, the way the runtime's SubagentStop hook would.
    """
    say = _say(verbose)
    s1, s3 = load_sample("s1"), load_sample("s3")
    _header(say, "4. roofline (modelled): where the kernel sits against the ridge")
    req = json.loads((HERE / "requests/04-roofline-request.json").read_text())
    shp = req["context"]["call_shapes"]
    chips = {"TPU v7 (1 TensorCore)": s1.CHIP_SPECS["TPU v7"], "TPU v6e": s1.CHIP_SPECS["TPU v6e"]}
    points = []
    for rows in shp["rows"]:
        c = fused_block_cost(rows, shp["hidden"], shp["inter"])
        for label, spec in chips.items():
            peak, bw = spec.bf16_flops_per_device, spec.hbm_bytes_per_s_per_device
            ridge = s1.roofline_ridge_point(peak, bw)
            for kind in ("unfused", "fused"):
                ai = c[f"intensity_{kind}"]
                t_ms = max(c["flops"] / peak, c[f"bytes_{kind}"] / bw) * 1e3
                points.append({"rows": rows, "chip": label, "kind": kind, "intensity": ai,
                               "ridge": ridge, "bound": "compute" if ai >= ridge else "memory",
                               "roofline_us": t_ms * 1e3,
                               "attainable_tflops": min(peak, ai * bw) / 1e12})
    say(f"{'rows':>5} {'chip':<22} {'kind':<8} {'FLOP/B':>7} {'ridge':>6} {'bound':<8} {'floor us':>9}")
    for p in points:
        say(f"{p['rows']:>5} {p['chip']:<22} {p['kind']:<8} {p['intensity']:7.1f} {p['ridge']:6.0f} "
            f"{p['bound']:<8} {p['roofline_us']:9.2f}")

    mg = s3.MUSE_GLIMMER_30B
    params = s3.decoder_active_params(mg)
    attn = s3.attention_flops_per_token(mg, 16384)
    mfu = s3.compute_mfu(5848 * 64, params, 64, s3.PEAK_BF16_FLOPS_PER_CHIP["v7x"], attn)
    say(f"MFU sanity check (Part 4's compute_mfu): Muse Glimmer 30B, 5,848 tok/s/chip on 64 v7x "
        f"-> {mfu:.2%} (Google published 43.98%)")

    path = out / "roofline" / "roofline_points.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(points, indent=2))
    v7 = {p["kind"]: p for p in points if p["rows"] == max(shp["rows"]) and p["chip"].startswith("TPU v7")}
    result = {
        "status": "completed", "run_id": RUN_ID, "provenance": "modeled",
        "summary": (f"Prefill case ({max(shp['rows'])} rows): unfused {v7['unfused']['intensity']:.0f} "
                    f"FLOP/B vs fused {v7['fused']['intensity']:.0f} FLOP/B against a v7x ridge of "
                    f"{v7['fused']['ridge']:.0f}; fusing removes "
                    f"{1 - v7['fused']['roofline_us'] / v7['unfused']['roofline_us']:.0%} of the modelled floor."),
        "results": {"intensity_unfused": v7["unfused"]["intensity"],
                    "intensity_fused": v7["fused"]["intensity"],
                    "ridge_flop_per_byte": v7["fused"]["ridge"],
                    "bound_by_fused": v7["fused"]["bound"],
                    "mfu_check_muse_glimmer": mfu},
        "artifacts": [str(path)],
    }
    validator, errors = validate(result, load_schema("roofline-result.json"))
    (out / "roofline" / "roofline-result.json").write_text(json.dumps(result, indent=2))
    say(f"hand-off: roofline-result ({validator}): {'valid' if not errors else errors}")
    say(f"  {result['summary']}")
    return {"points": points, "mfu": mfu, "result": result, "result_errors": errors}


# --------------------------------------------------------------------------- #
# Step 5: tpu-kernel-development (bounded H/E/R loop)                          #
# --------------------------------------------------------------------------- #

def _dims(hlo_shape: str) -> tuple[int, ...]:
    """'bf16[2048,1024]{1,0}' -> (2048, 1024): the dims of an HLO shape string."""
    return tuple(int(d) for d in hlo_shape.split("[", 1)[1].split("]", 1)[0].split(","))


def step_kernel(out: Path, verbose: bool = True,
                candidates: tuple[int, ...] = (2048, 1024, 512, 256, 128, 64)) -> dict[str, Any]:
    """The CPU half of the kernel loop: one hypothesis per block_rows, bounded.

    For each candidate (largest first: fewer grid steps), H says it is
    (16, 128)-aligned and fits the 32 MiB scoped VMEM limit, E runs Part 1's
    plan_pallas_tiles() at the served prefill shape, R records the verdict
    with the plan file as evidence. The loop stops at the request's
    max_iterations whether or not candidates remain, which is the suite's
    only stop condition too. The kept block size then goes through Part 1's
    register_and_verify_pallas_kernel() (Pallas interpret mode when jax is
    installed, the PyTorch reference otherwise). Latency is not measured here:
    on TPU, run_autotune.py ranks trials only on the harness's RESULT_TIME line.
    """
    import torch  # noqa: PLC0415
    say = _say(verbose)
    s1 = load_sample("s1")
    _header(say, "5. tpu-kernel-development (Specialist): bounded block_rows loop")
    req = json.loads((HERE / "requests/05-kernel-request.json").read_text())
    budget = req.get("max_iterations", 5)
    prefill = next(c for c in req["served_calls"]["cases"] if c.get("phase") == "prefill")
    rows, hidden = _dims(prefill["call_shapes"]["operands"][0])
    inter = _dims(prefill["call_shapes"]["outputs"][0])[1]
    work = out / "tpu-kernel-development" / "k01"
    journal = Journal(out)
    agent = "kernel-worker"
    journal.add("tpu-kernel-development", "note",
                f"slot k01, base {req['base_kernel_path']}, budget {budget} iterations, "
                f"atol {req['atol']} rtol {req['rtol']}, shape rows={rows} hidden={hidden} inter={inter}")
    table = []
    for it, br in enumerate(candidates, start=1):
        if it > budget:
            journal.add("tpu-kernel-development", "decision",
                        f"budget of {budget} iterations reached; block_rows "
                        f"{list(candidates[it - 1:])} not tried")
            break
        h = journal.add(agent, "hypothesis",
                        f"block_rows={br} is aligned and fits the 32 MiB scoped VMEM limit at {rows}x{hidden}x{inter} bf16")
        plan = s1.plan_pallas_tiles(rows, hidden, inter, torch.bfloat16, block_rows=br)
        evidence = work / f"iter{it}" / "tile_plan.json"
        evidence.parent.mkdir(parents=True, exist_ok=True)
        evidence.write_text(json.dumps(dataclasses.asdict(plan), indent=2))
        journal.add(agent, "experiment", f"plan_pallas_tiles(rows={rows}, hidden={hidden}, "
                    f"inter={inter}, bf16, block_rows={br})", parent=h["id"])
        fits = plan.vmem_bytes <= V7X_SCOPED_VMEM_BYTES
        ok = plan.aligned and fits
        why = ("; ".join(plan.problems) if not plan.aligned else
               f"{plan.vmem_mib:.1f} MiB {'<=' if fits else '>'} 32 MiB scoped"
               + ("" if plan.vmem_bytes <= V7X_PHYSICAL_VMEM_BYTES else ", over 64 MiB physical too"))
        journal.add(agent, "result", why, parent=h["id"],
                    verdict="supported" if ok else "refuted", evidence=[str(evidence)],
                    metrics={"vmem_mib": round(plan.vmem_mib, 2), "grid_steps": rows // plan.block_rows})
        table.append({"iteration": it, "block_rows": br, "aligned": plan.aligned,
                      "vmem_mib": plan.vmem_mib, "fits_scoped_vmem": fits,
                      "grid_steps": rows // plan.block_rows, "verdict": "supported" if ok else "refuted",
                      "latency_ms": None})
    fitting = [r for r in table if r["verdict"] == "supported"]
    best = min(fitting, key=lambda r: r["grid_steps"]) if fitting else None
    check = None
    if best:
        small = min(best["block_rows"], 128)
        check = s1.register_and_verify_pallas_kernel(rows=256, hidden=256, inter=512,
                                                     block_rows=small, verbose=False)
        journal.add("tpu-kernel-development", "decision",
                    f"keep block_rows={best['block_rows']} ({best['grid_steps']} grid steps, "
                    f"{best['vmem_mib']:.1f} MiB); correctness on CPU: pallas={check['pallas']}; "
                    "latency and speedup need the TPU autotune sweep")
    say(f"{'iter':>4} {'block_rows':>10} {'aligned':>7} {'VMEM MiB':>9} {'<=32MiB':>8} {'grid':>5} {'verdict':>10} {'latency':>8}")
    for r in table:
        say(f"{r['iteration']:>4} {r['block_rows']:>10} {str(r['aligned']):>7} {r['vmem_mib']:9.1f} "
            f"{str(r['fits_scoped_vmem']):>8} {r['grid_steps']:>5} {r['verdict']:>10} {'TPU only':>8}")
    if best:
        say(f"kept block_rows={best['block_rows']}; correctness check: {check['pallas']} "
            f"(reference output {check['reference_shape']})")
    say(f"journal: {out / 'journal.jsonl'} ({len(journal.entries)} entries), view {out / 'experiment.md'}")
    return {"table": table, "best": best, "check": check, "budget": budget,
            "journal": [dict(e) for e in journal.entries]}


# --------------------------------------------------------------------------- #
# CLI                                                                          #
# --------------------------------------------------------------------------- #

STEPS = {"kb": step_kb, "onboard": step_onboard, "profile": step_profile,
         "roofline": step_roofline, "kernel": step_kernel}


def run(out: Path, steps: tuple[str, ...] = tuple(STEPS), verbose: bool = True) -> dict[str, Any]:
    """Validates every request, then runs the CPU half of each requested step."""
    out.mkdir(parents=True, exist_ok=True)
    say = _say(verbose)
    rows = validate_requests(verbose)
    results: dict[str, Any] = {"validation": rows}
    for name in steps:
        results[name] = STEPS[name](out, verbose)
    _header(say, "Hand-off summary (what a reviewer reads)")
    bad = [r["file"] for r in rows if r["errors"]]
    say(f"requests valid: {len(rows) - len(bad)}/{len(rows)}" + (f"  invalid: {bad}" if bad else ""))
    if "kb" in results:
        say(f"kb:       status {results['kb']['status']}, established={results['kb']['established']}")
    if "onboard" in results:
        o = results["onboard"]
        say(f"onboard:  parity_verdict {o['parity_verdict']}; fault in fc1 caught at module level "
            f"({o['faulty']['verdict']}), missed by output-only ({o['faulty']['output_only_verdict']})")
    if "profile" in results:
        say(f"profile:  {len(results['profile']['files'])} trace file(s) at {results['profile']['log_dir']}")
    if "roofline" in results:
        say(f"roofline: {results['roofline']['result']['summary']}")
    if "kernel" in results:
        k = results["kernel"]
        kept = k["best"]["block_rows"] if k["best"] else None
        say(f"kernel:   {len(k['table'])}/{k['budget']} iterations, kept block_rows={kept}, latency: TPU only")
    (out / "handoff.json").write_text(json.dumps(
        {k: v for k, v in results.items() if k != "profile"}, indent=2, default=str))
    say(f"\nwrote {out / 'handoff.json'}")
    return results


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cpu-smoke", action="store_true", help="run every CPU-checkable step")
    ap.add_argument("--validate-only", action="store_true", help="validate the requests and stop")
    ap.add_argument("--steps", default=",".join(STEPS), help=f"comma list of {list(STEPS)}")
    ap.add_argument("--out", default=None, help="artifact directory (default: a temp dir)")
    args = ap.parse_args(argv)
    if args.validate_only:
        rows = validate_requests()
        return 1 if any(r["errors"] for r in rows) else 0
    if not args.cpu_smoke:
        ap.print_help()
        return 0
    steps = tuple(s.strip() for s in args.steps.split(",") if s.strip())
    unknown = [s for s in steps if s not in STEPS]
    if unknown:
        ap.error(f"unknown steps {unknown}")
    out = Path(args.out) if args.out else Path(tempfile.mkdtemp(prefix=f"p5-{RUN_ID}-"))
    results = run(out, steps)
    return 1 if any(r["errors"] for r in results["validation"]) else 0


if __name__ == "__main__":
    sys.exit(main())
