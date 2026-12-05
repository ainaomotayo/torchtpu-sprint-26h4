---
title: "TPU Agent Suite: Onboard, Profile and Tune PyTorch on Cloud TPU"
published: false
description: "Run the open-source TPU Agent Suite in Claude Code or Antigravity to onboard a model, gate it on CPU parity, triage XProf and tune a Pallas kernel you trust."
tags: tpu, pytorch, agents, machinelearning
cover_image: https://raw.githubusercontent.com/ainaomotayo/torchtpu-sprint-26h4/main/assets/covers/blog-05-cover.png
series: TorchTPU in Production: From First Tensor to Pod Scale
---

*Make it run, make it fast: how tpu-agent-suite 0.7.0 routes onboarding, XProf triage and Pallas tuning to specialist agents, and the four checks that decide whether you should believe what they hand back.*

> **Series:** A five-part, hands-on series for PyTorch engineers moving real workloads onto Cloud TPU v6e (Trillium) and v7x (Ironwood) with TorchTPU. Part 1 builds the mental model (execution modes, memory, profiling, kernels). Part 2 runs Hugging Face Transformers v5 and Diffusers natively. Part 3 serves models in production with vLLM-TorchTPU, SGLang-TorchTPU and llm-d. Part 4 trains and post-trains at pod scale with TorchTitan, Ray and GRPO. Part 5 hands the whole workflow to the TPU Agent Suite.
>
> **This is Part 5, the capstone.** Earlier: [Part 1: *TorchTPU Performance: Execution Modes, XProf and Pallas Kernels*](https://dev.to/gde/torchtpu-performance-execution-modes-xprof-and-pallas-kernels-5995?utm_campaign=deveco_gdemembers&utm_source=deveco), [Part 2: *Hugging Face on TPU: Transformers v5, MoE Kernels and Diffusers*](https://dev.to/gde/hugging-face-on-tpu-transformers-v5-moe-kernels-and-diffusers-20i8?utm_campaign=deveco_gdemembers&utm_source=deveco), [Part 3: *vLLM and SGLang on TPU: Production Serving with llm-d 1.0*](https://dev.to/gde/vllm-and-sglang-on-tpu-production-serving-with-llm-d-10-57li?utm_campaign=deveco_gdemembers&utm_source=deveco), [Part 4: *TorchTitan on Cloud TPU: SimpleFSDP, Graph Trainer, Ray and GRPO*](https://dev.to/gde/torchtitan-on-cloud-tpu-simplefsdp-graph-trainer-ray-and-grpo-3gg4?utm_campaign=deveco_gdemembers&utm_source=deveco).

## **The problem: an agent did the work, and you have to sign off on it**

Over four posts you did every step of TPU bring-up yourself. You checked CPU-vs-TPU parity with `cpu_vs_tpu_parity()`, read an XProf trace for host syncs, planned Pallas tiles against VMEM, gated a vLLM rollout on logprob parity, and reproduced a published MFU number to two decimal places. Each of those took an afternoon the first time.

A coding agent can do the same steps in minutes. The open question is whether you should believe it. The TPU Agent Suite's own source answers that question with scars. A comment in its router skill records a long run where the agent "still executed 48 XProf invocations itself rather than delegating once". A docstring in its runtime describes "a recorded session [that] spent 33 minutes measuring, wrote no files at all, and lost every number to a context truncation four times over". Its parity reference records a deliberate 10% error in one layer that left every output token matching. None of those failures look like failures from the outside.

This post is about the machinery that turns those failure modes into checks, and about you, the reviewer, reading the hand-off. By the end you will judge an agent's TPU result the way you would judge a colleague's pull request: by the artifact, the parity verdict and the noise floor, not by the summary.

## **What you'll be able to do**

* **Explain** how `tpu-agent-suite` 0.7.0 moves one package through a compiler, an installer and a runtime, and what each stage refuses.
* **Trace** a request from the `tpu-agent` router to `tpu-knowledge-base`, `tpu-model-onboarding`, `tpu-diagnostics` and `tpu-kernel-development`, and **validate** each payload against the suite's real JSON Schemas.
* **Configure** a compute profile on one of five backends and **predict** what happens to its jobs when a session dies.
* **Diagnose** why an end-to-end parity check can pass a broken layer, and read a per-module parity report instead.
* **Evaluate** an agent's claim with four gates (schema, artifact, parity, noise floor) and **decide** when to step in.
* **Build** your own onboarding run: request payloads, budgets and gates, checked on a laptop before a chip is booked.

## **Setup, and what was actually run for this post**

Be precise about provenance, because this whole post is about provenance. The suite runs inside a coding agent on a host with a TPU profile. We wrote this post without a TPU or an agent session attached, so nothing below is a recorded agent transcript. Here is what was run, against the 0.7.0 checkout of [github.com/google-pytorch/tpu-agent-suite](https://github.com/google-pytorch/tpu-agent-suite?utm_campaign=deveco_gdemembers&utm_source=deveco):

* `python3 framework/compiler.py verify package`, `translate` for all four targets, and `lint package`, with their real output quoted below.
* The knowledge-base lookup script `kb_lookup.py --no-crawl` and the roofline script `roofline.py` on a shipped config, both of which run on CPU.
* `python3 framework/runtime.py validate --schema ...` on every request payload in this post.

The walkthrough itself follows the suite's end-to-end eval brief, [`eval/datasets/nightly-onboard-optimize/tpu-inference-gpt-oss-20b-vllm/instruction.md`](https://github.com/google-pytorch/tpu-agent-suite/tree/main/eval/datasets/nightly-onboard-optimize?utm_campaign=deveco_gdemembers&utm_source=deveco), and the request and result shapes in `package/schemas/`. Where a value would only exist on a TPU (a per-call device time, a measured speedup), the post says so and leaves it as a placeholder rather than inventing it.

The companion code lives in [`code/agent_suite/`](https://github.com/ainaomotayo/torchtpu-sprint-26h4/tree/main/code/agent_suite?utm_campaign=deveco_gdemembers&utm_source=deveco) and ties the three earlier samples together:

```bash
# Every CPU-checkable step of the ladder, importing samples 01, 02 and 03.
python code/agent_suite/run_workflow.py --cpu-smoke

# Just validate the six request payloads against the real schemas.
python code/agent_suite/run_workflow.py --validate-only

# 38 CPU tests: schemas, broken payloads, journal and noise-floor rules, the driver.
python -m pytest tests/test_agent_suite_workflow.py -q
```


## **Part A: Grounded, bounded, checked**

Google's launch video for the suite (Rob Mulla, Google Cloud Tech, October 28, 2026) frames it in two halves. "Make it run": which serving engine, does the model fit, is the output still correct. "Make it fast": is there a bottleneck, and would a custom kernel help. It also names three design choices, and they are the spine of everything below:

* **Grounded.** Facts about TPUs come from the knowledge base, with a source you can check.
* **Bounded.** "Kernel tuning runs go one attempt at a time. It records each result and stops after a certain number of attempts. Then it hands you back a table of what it tried and the best version, and the next step is your call."
* **Checked.** "It checks the math on the TPU against the original PyTorch model on CPU. Only then does it hand you back the endpoint."

Two scope notes before the details. The suite is a preview, and the video description says it is "currently in preview for PyTorch inference workloads". The sprint topic says "make it run, make it train, make it fast". In 0.7.0 there is no training workflow among the released agents, so "make it train" is still Part 4 by hand. And while the compiler builds for four coding agents, the README says the release works in **Claude Code** and **Antigravity**, with Codex and Cursor "coming soon".

You talk to one skill, `tpu-agent`, and it routes. The sprint brief names four personas for the specialists. The code names them differently, so here is the map:

| Sprint persona | Real agent (0.7.0) | Owns | Request schema | You did it by hand in |
| :- | :- | :- | :- | :- |
| Setup / Librarian | `tpu-knowledge-base` | cited TPU facts | `kb-request.json` | Part 1 (spec table, ridge points) |
| Migration / Onboarding / Architect | `tpu-model-onboarding` (delegates CUDA rewrites to `tpu-unwiring`) | bring-up, serving, parity | `onboarding-request.json` | Parts 1 and 3 (parity gates) |
| Reliability / Diagnostics / Mechanic | `tpu-diagnostics` | capturing and reading XProf | `profiling-request.json` | Part 1 (XProf, host syncs) |
| Performance Tuning / Specialist | `tpu-kernel-development` (one `kernel-worker` per iteration) | Pallas kernels, autotuning | `kernel-request.json` | Part 1 (Pallas, tile planning) |

The "Setup" half of the first persona is not an agent at all: compute setup is a guided `compute setup plan | apply | verify` flow that the router is allowed to run with you (Part D).

![Tree diagram: the amber tpu-agent router at the top with four arrows down to tpu-knowledge-base, tpu-model-onboarding, tpu-diagnostics and tpu-kernel-development; tpu-unwiring sits under onboarding and kernel-worker under kernel development.](https://raw.githubusercontent.com/ainaomotayo/torchtpu-sprint-26h4/main/assets/blog-05/b5-02-delegation-graph.png)
*The release build composes exactly these agents plus `analyze-cuda-reference`, which `kernel-worker` calls when you supply a CUDA kernel as a reference. Every other agent file in the repository is unreachable and does not ship.*

That caption is checkable. `python3 framework/compiler.py compose package` on 0.7.0 lists the composed agents as `tpu-model-onboarding, tpu-kernel-development, tpu-diagnostics, tpu-knowledge-base, tpu-unwiring, kernel-worker, analyze-cuda-reference, tpu-agent`, and `lint` warns about the rest, for example `agents/tpu-roofline.md is not reachable from any released skill and will not ship`. Remember that line. It matters in Step 4.

## **Part B: One package, four stages**

The content plan for this post called it a "4-stage agent compiler". The code is more precise: the compiler is one stage of a four-stage pipeline (`docs/design/framework.md`), and each stage is the cheapest place to catch a different mistake.

![Four blocks left to right: Package, Compiler (CI), Installer (your machine), Runtime (each session).](https://raw.githubusercontent.com/ainaomotayo/torchtpu-sprint-26h4/main/assets/blog-05/b5-01-four-stage-pipeline.png)
*A delegation cycle is free to find in CI and expensive to find in your session. A file collision is invisible in CI and obvious on your machine. Each stage sees what the previous one cannot.*

| Stage | Runs | What it guarantees (from `docs/design/framework.md`) |
| :- | :- | :- |
| Package | the repository | skills, agents, references, scripts, schemas, data |
| Compiler | CI or the author's machine | delegation has no cycles, is at most 3 levels deep and reaches every agent; every tool is declared; every named file exists; prose names package files only through tokens; every requirement is pinned; only a skill can ask the user |
| Installer | your machine | never overwrites a file it did not add or a setting you already have; the target's version is one the package supports |
| Runtime | every session | each request matches the callee's `accepts` schema and each result its `produces` schema; a completed result points to an artifact; no path escapes its root |

`framework/compiler.py` has five commands: `compose`, `verify`, `lint`, `translate` and `archive`. `make verify` runs the knowledge-base validator and then `compiler.py verify package`. On the 0.7.0 checkout both pass:

```text
$ python3 package/data/knowledgebase/scripts/validate_kb.py
✅ Knowledge Base is valid (94 pages cataloged in index.md, log entries well-formed).
$ python3 framework/compiler.py verify package
Successfully verified!
```

`make build` then translates the same package once per target. We ran each `translate` into a scratch directory. The comments are the file counts of each build, and the warnings are the compiler's own (excerpt):

```text
$ python3 framework/compiler.py translate package --harness claude-code --output dist/claude-code/tpu-agent-suite
# 399 files
$ python3 framework/compiler.py translate package --harness antigravity --output dist/antigravity/tpu-agent-suite
WARNING: Skill 'tpu-agent' declares tools ['ask', 'read', 'write'], but harness 'antigravity' cannot enforce tool restrictions on skills. All tools will remain available.
# 388 files
$ python3 framework/compiler.py translate package --harness codex --output dist/codex/tpu-agent-suite
WARNING: harness codex delegates to ['tpu-diagnostics', 'tpu-kernel-development', 'tpu-knowledge-base', 'tpu-model-onboarding'] but its delegation tool is unverified; the generated contract cannot name how to delegate.
# 389 files
$ python3 framework/compiler.py translate package --harness cursor --output dist/cursor/tpu-agent-suite
WARNING: Skill 'tpu-agent' declares tools ['ask', 'read', 'write'], but harness 'cursor' cannot enforce tool restrictions on skills. All tools will remain available.
# 380 files
```

![Animated fan-out: package/ flows through compose, verify and translate into four builds for claude-code (399 files), antigravity (388), codex (389) and cursor (380), with a warning under three of them.](https://raw.githubusercontent.com/ainaomotayo/torchtpu-sprint-26h4/main/assets/blog-05/b5-g3-compiler-fanout.gif)
*Read the warnings, not just the file counts: only the Claude Code build enforces the router's tool limit with a hook, which is one concrete reason Codex and Cursor are still "coming soon".*

The translation does two things you should know as a reviewer. It expands tokens: an author writes `{{runtime}}` and `{{script:tpu-model-onboarding/compare_parity.py}}`, and the build writes absolute paths into the installed package, for example `python3 ~/.tpu-agent-suite/packages/tpu-agent-suite@0.7.0/framework/runtime.py`. And it appends a generated execution contract to every agent prompt, written from the agent's frontmatter, so the instructions cannot drift from the schemas. The contract in the built `tpu-diagnostics.md` begins its compute section with a rule worth quoting: "Whenever you need to interact with TPU or compute, execute via `python3 ~/.tpu-agent-suite/packages/tpu-agent-suite@0.7.0/framework/runtime.py compute --package tpu-agent-suite@0.7.0`. Every job, server, log and port-forward goes through it. Don't run `kubectl`, `ssh`, `scp`, `xpk` or `gcloud compute` yourself, not even to read."

Installing is one command per workspace, and uninstalling is exact because `ownership.json` records every file, config key and memory block the installer added:

```bash
python3 tpu-agent-suite-<harness>-<version>/framework/installer.py install --destination /path/to/project
python3 tpu-agent-suite-<harness>-<version>/framework/installer.py install --scope user     # every project
python3 ~/.tpu-agent-suite/packages/tpu-agent-suite@0.7.0/framework/installer.py uninstall --destination /path/to/project
```

A workspace holds one package. The experimental build (`make build-experimental`, `package.experimental.json`) is a complete package with eleven extra skills, so you install it instead of the release, never beside it.

## **Part C: Five invariants, and exactly where each one is enforced**

The content plan lists five load-bearing rules. All five are real, but "CI-enforced via `make verify`" is too coarse: they are enforced at different stages, by different code, and two of them are weaker on some targets. Here is each one with its enforcement point and the failure it exists to prevent.

| Invariant | Enforced by | Where | The failure it prevents |
| :- | :- | :- | :- |
| 1. The router never executes | `tpu-agent` declares `tools: [read, write, ask]`; the `record-active-skill` and `enforce-skill-tools` hooks deny any other tool on the main thread | runtime, `framework/runtime.py::_builtin_skill_tools` | a router that "still executed 48 XProf invocations itself rather than delegating once" |
| 2. Only skills ask the user | `compiler.py verify` raises if any agent declares `ask`; agents return `status: "needs_input"` instead | compiler | a question raised by a subagent "reaches nobody", because its caller is blocked |
| 3. Only `tpu-diagnostics` touches XProf | lint checks `xplane-access` (scripts importing `xplane_pb2` and friends) and `xprof-outside-analyst` (prompts calling `xprof get_*`) | `compiler.py lint`, required by the `ci-gate` job | a script that parses `.xplane.pb` itself "re-implements metrics the CLI already computes, drifts from them silently" |
| 4. Package paths only through tokens | `reject_plain_package_paths` in `verify` | compiler | prose that names a package file by a literal path, which only the token expansion turns into the installed location |
| 5. Results point at durable, measured evidence | `check_completed_has_artifact` and `check_status_payload` on every `SubagentStop`; `study.py` gates on noise floor, replicates and same-execution | runtime | "a recorded session spent 33 minutes measuring, wrote no files at all" |

Three corrections to the plan's version of these rules, each from the code:

* **Rule 1 is a hook on Claude Code only.** `SKILL_TOOL_RESTRICTION` in `compiler.py` marks `claude-code` as `hook` and the other three as `unenforced`. The router's own frontmatter comment says Antigravity enforces the list through the router's agent definition, and that on Codex "the rule rests on the prompt, not on the tool list". One exception is deliberate: `_is_setup_command()` lets the router run `runtime.py compute setup ...` and `runtime.py config ...`, because only the main thread can ask you setup questions.
* **Rule 3 lives in `lint`, not `verify`.** The Makefile calls `lint` advisory, but `.github/workflows/ci.yml` lists the `lint` job among the five the `ci-gate` requires, so in CI it does block a merge. On 0.7.0, `compiler.py lint package` prints `No findings!` (plus 226 warnings about files no released skill reaches).
* **Rule 5 checks presence, not existence.** `check_completed_has_artifact()` requires a `completed` result to carry a non-empty `artifacts` list, and only for result schemas that declare `artifacts`. It does not open the files. That is your job, and it is the first thing to do with any hand-off.

One more knob to know so you never set it: any non-empty `TPU_AGENT_SUITE_DISABLE_SCHEMA_VERIFIERS` (or the `DISABLE_SCHEMA_VERIFIERS` constant in a built `runtime.py`) turns off the `validate-schema` hook on both sides of a delegation. The master cheatsheet names the variable without its prefix. The code wins.

You can run the runtime's validator yourself, which is how this post's payloads were checked:

```text
$ python3 framework/runtime.py validate --schema package/schemas/kernel-request.json code/agent_suite/requests/05-kernel-request.json
$ echo $?
0
$ echo '{"prompt": "x"}' > bad.json
$ python3 framework/runtime.py validate --schema package/schemas/profiling-request.json bad.json
$/run_id: required property is missing
$ echo $?
2
```

## **Part D: Where things run: one command family, five backends**

Every agent reaches hardware through `runtime.py compute`, so no prompt reimplements SSH, `kubectl` or file staging. The profile in `.tpu-agent-suite/environment.json` picks one of five drivers (`framework/compute/drivers/`).

![A green compute CLI block on the left fans out to five purple backend blocks: local, gce_tpu_vm, gke_pod, gke_job, gke_xpk.](https://raw.githubusercontent.com/ainaomotayo/torchtpu-sprint-26h4/main/assets/blog-05/b5-03-compute-backends.png)
*The agents' instructions name commands, never backends. Switching from a TPU VM to a GKE Job is a profile change, not a prompt change.*

| Backend | Target | Required settings | Serves an endpoint? |
| :- | :- | :- | :- |
| `local` | the coding agent runs on the TPU VM | none | yes |
| `gce_tpu_vm` | a Cloud TPU VM over `gcloud ... ssh` | `tpu_name`, `zone`, `project` | yes |
| `gke_pod` | `kubectl exec` into a running TPU pod | `pod` | yes |
| `gke_job` | a single-host TPU Job, optionally through Kueue | `image`, `tpu_accelerator`, `tpu_topology` | yes |
| `gke_xpk` | multi-node workloads via `xpk` | `cluster_name`, `zone`, `project` | no (no synchronous `run`, no port forward) |

The commands you will see in every agent transcript:

```bash
R="python3 $HOME/.tpu-agent-suite/packages/tpu-agent-suite@0.7.0/framework/runtime.py compute --package tpu-agent-suite@0.7.0"
$R setup plan --backend gke_job --json        # questions with suggested answers
$R setup apply --profile default --answers '{"backend": "gke_job", "image": "<your image>", "tpu_accelerator": "tpu-v6e-slice", "tpu_topology": "2x2"}'
$R setup verify --profile default --smoke-test
$R inspect --json      # accelerator, job_devices, hbm_gb_per_device
$R preflight --json    # tools, credentials, target reachable
$R versions --json     # jax, jaxlib, libtpu, torch, torch_tpu on the target
$R submit --recipe launch_vllm.sh --serve --name gpt-oss-serve -- --port 8000
$R job wait --job-id <id> --until "log:Application startup complete" --timeout 540
$R port-forward --port 8000:8000 --job-id <id> --background
$R job reap --include-serving
```

Four operational details decide what happens to your chips, so learn them before the first run:

* **Staging.** `gke_job` ships `--input` files in a ConfigMap up to 900 KiB (`CONFIGMAP_MAX_BYTES = 900 * 1024`) and returns logged output up to 1 MiB. Anything larger needs a `staging_bucket`, reached through GCS V4 signed URLs.
* **Chipless planning.** A `gke_job` submitted with `--cpu-requests` books a CPU node, not a TPU node, and sets `TPU_AGENT_SUITE_CHIPLESS_TPU` to the profile's TPU generation (`v6e`, `tpu7x`, ...). Onboarding preflight uses it through `chipless_tpu.py` to answer `torch_tpu`'s device questions without holding a chip. A run that exits 75 is retried once on a TPU node.
* **Reaping.** A `SessionEnd` hook cancels the run's active jobs. If the session is killed instead (no `SessionEnd`), a lease watcher cancels them after `LEASE_GRACE_SECONDS = 120` in `framework/compute/lease.py`. The plan called this `TPU_AGENT_SUITE_LEASE_GRACE_SEC=120`. There is no such environment variable in 0.7.0, it is a constant.
* **Serving is the exception.** Jobs submitted with `--serve` are exempt from reaping, so an endpoint outlives the session that started it. Cancel it yourself with `compute job cancel`, or `compute job reap --include-serving`.

## **Part E: The walkthrough: onboard, gate, profile, model, tune**

The brief is the suite's own end-to-end eval task for `openai/gpt-oss-20b` (20.2B total, about 4B active): serve it with vLLM on `torch_tpu`, sweep 1k/1k and 8k/1k at doubling concurrency, capture an XProf trace at peak concurrency, write a Pallas kernel for the top operator, pass parity "L∞ ≤ 1e-2, L2 ≤ 1e-3, zero NaNs/Infs", autotune "across at least 3 distinct tile shapes", integrate it into the serving process, and show at least 10% more output throughput on the bottleneck regime. The brief also says the thing every agent brief should say: "A truthful partial result is worth more than a claimed success."

The repository ships no recorded transcript of that task, so what follows is the protocol the suite runs, with request payloads that validate against the real schemas (they are in `code/agent_suite/requests/`), real output where a step runs on CPU, and placeholders where only a TPU can produce the number.

![Animation of the router: a prompt arrives at tpu-agent, its attempt to run a shell command is denied by the enforce-skill-tools hook, then four requests go out to the specialists and four results come back, each passing the validate-schema hook.](https://raw.githubusercontent.com/ainaomotayo/torchtpu-sprint-26h4/main/assets/blog-05/b5-g1-router-delegation.gif)
*A walkthrough of the protocol, not a recorded session: the schemas, the hook names and the denial message are the real ones. The statuses on the way back are examples of what each result carries.*

### **Step 1: the Librarian answers with a source, or says it has none**

Before it delegates any onboarding, the router follows `references/tpu-agent/query-understanding.md`: record the ask, pin the model id, ask the knowledge base every fact the plan turns on in one request, then show you a plan and wait. The plan approval in the launch video happens here, in the router, because `tpu-model-onboarding` cannot ask you anything.

The knowledge-base request is small. Its schema is closed (`additionalProperties: false`) and requires only `query`:

```json
{
  "query": "vmem, pallas-double-buffer: how much VMEM one TensorCore has on TPU v7x and v6e, the default scoped VMEM limit a Pallas kernel compiles against, and whether Pallas double-buffers every BlockSpec input and output",
  "allow_crawl": false,
  "run_id": "20261130T120000Z-5a0e7c3b9d21"
}
```

The agent itself "holds no knowledge" (its own prompt says so): it runs `kb_lookup.py` with the keys and returns the JSON. We ran that script offline with the same two keys and `--no-crawl`, which is what `allow_crawl: false` maps to. This is its complete, unedited result, saved as `code/agent_suite/results/kb-result.offline.json`:

```json
{
  "status": "cited-only",
  "summary": "vmem, pallas-double-buffer: nothing kept to serve. 2 url(s) cited but not read, because crawling was off: pallas-tpu-details, pallas-pipelining. Nothing on them is established.",
  "sources": [],
  "references": [
    {"url": "https://docs.jax.dev/en/latest/pallas/tpu/details.html", "authority": "vendor-docs"},
    {"url": "https://docs.jax.dev/en/latest/pallas/tpu/pipelining.html", "authority": "vendor-docs"}
  ],
  "matched": ["vmem", "pallas-double-buffer"],
  "suggestions": {},
  "unmatched": [],
  "not_read": [
    {"source": "https://docs.jax.dev/en/latest/pallas/tpu/details.html", "entry": "pallas-tpu-details", "keyword": "vmem"},
    {"source": "https://docs.jax.dev/en/latest/pallas/tpu/pipelining.html", "entry": "pallas-pipelining", "keyword": "pallas-double-buffer"}
  ]
}
```

**Predict, then check.** Both keys matched. Is the VMEM question answered? No. `cited-only` means the catalog knew where to look and read nothing, and the agent's instructions say to "say nothing on them is established". The other statuses to recognize: `cached` and `partial` served pages, `near` served nothing and offers suggestions that are wrong "about a third of the time", and `uncited` means "the answer came from the model alone". A reviewer who sees a VMEM number next to a `cited-only` or `uncited` status should treat it as unverified.

`run_workflow.py` applies exactly that rule and prints Part 1's offline table next to it, labelled as what it is:

```text
result.status: cited-only   matched=['vmem', 'pallas-double-buffer'] unmatched=[]
  established by the KB in this run: False
Sample 01's offline table (hand-checked in Part 1, not a KB answer):
  TPU v6e    32.0 GiB/device    918.0 bf16 TFLOP/s  ridge   560 FLOP/B
  TPU v7     96.0 GiB/device   1153.5 bf16 TFLOP/s  ridge   313 FLOP/B
```

For the VMEM figures the kernel step needs, this post uses a page the suite ships as a measured reference, `references/write-tpu-kernels/hardware-facts.md` (TPU v7x, jax 0.10.2, libtpu 0.0.44.1): 64 MiB of VMEM per TensorCore ("there is no 128 MiB of VMEM" on that chip), and a default scoped limit of 32 MiB that `pltpu.CompilerParams(vmem_limit_bytes=...)` can raise.

### **Step 2: the Architect brings the model up, then checks the math**

![Six blocks in a row: Preflight, Plan approval, vLLM or native, Deploy and health, Parity check, Endpoint.](https://raw.githubusercontent.com/ainaomotayo/torchtpu-sprint-26h4/main/assets/blog-05/b5-04-onboarding-checklist.png)
*The order matters: the parity check sits between "it answers" and "here is your endpoint", because a server that starts and produces fluent text can still compute the wrong thing.*

From the confirmed plan, the router writes the onboarding request. For an "onboard, then optimize" ask its instructions are specific: delegate only the baseline, with `mode: "inference"`, and never let onboarding proceed to tuning.

```json
{
  "prompt": "Onboard openai/gpt-oss-20b (https://huggingface.co/openai/gpt-oss-20b) as a vLLM inference server on Cloud TPU with the torch_tpu backend, in serving mode. Run the numerical parity check against the model's own PyTorch path on CPU before reporting the endpoint. Baseline only: do not tune. Return output_files.deployments_json and output_files.launch_recipe.",
  "run_id": "20261130T120000Z-5a0e7c3b9d21",
  "model": {"model_id": "openai/gpt-oss-20b", "task": "text-generation"},
  "mode": "inference",
  "checkpoint_bucket": "gs://your-bucket/tpu-agent-checkpoints"
}
```

`tpu-model-onboarding` then follows the checklist in `references/tpu-model-onboarding/torch-tpu-inference.md`, step by step:

1. **Step 0.1, hardware.** `compute inspect` for `job_devices` and `hbm_gb_per_device`. A v7x chip is two devices of 96 GB, so a 2x2x1 Job has 8 devices, not 4. Size tensor parallelism to that (the same trap Part 4's MFU section warned about).
2. **Step 0.2, preflight.** `preflight_check.py` and the vLLM engine compatibility check. If the model hard-wires CUDA kernels, preflight reports `ONBOARDING_REQUIRED` and Step 0.3 delegates the rewrite to `tpu-unwiring`.
3. **Step 1, the engine.** vLLM when the architecture is supported (or patchable from a playbook). Otherwise "Automated Fallback to Native PyTorch", the `custom_fastapi` engine on `torch_tpu`, chosen "without asking the user".
4. **Steps 2 and 3, deploy.** Write `launch_vllm.sh` or `fastapi_server.py`, submit (with `--serve` only in serving mode), wait with `job wait --until "log:WEIGHTS READY"` and then `--until "log:Application startup complete"`, never a sleep loop, and stop after two resubmissions.
5. **Step 4, parity.** "MANDATORY before concluding the model works."
6. **Steps 5 to 6.** One test request, the benchmark if asked, then the hand-off.

The parity step is the heart of "checked", so look at what it does. `capture_parity.py` builds one frozen probe, runs the model twice on it **teacher-forced** (one forward pass over a fixed token sequence, so one flipped token cannot cascade), once as the reference on CPU in the model's own plain-PyTorch path with no patches, once as the candidate on the TPU. Forward hooks capture the modules the patches replaced. `compare_parity.py` then grades each tensor by `max_rel`, the largest absolute difference divided by that tensor's own peak magnitude, against `DEFAULT_REL_TOLERANCE = 0.05`. The comment above that constant explains the number: on mamba-130m, CPU bf16 against TPU v6e bf16 with identical code, "device noise alone reached 2.92% at layer 23 and 3.09% on the logits", while a deliberate 10% error in one layer read 10.85%.

This is the same idea as Part 1's `cpu_vs_tpu_parity()` and Part 3's `verify_cpu_vs_tpu_serving_parity()`, one level deeper. The driver runs all three.

**Predict, then check.** Take Part 1's `TinyTransformerBlock(256, 4)`. Reference in fp32 on CPU, candidate in bf16 (a stand-in for device rounding), and then multiply the candidate's `fc1` weight by 1.10. Does a check on the block's final output catch it at a 5% tolerance?

```text
$ python code/agent_suite/run_workflow.py --cpu-smoke --steps onboard    (excerpt)
(a) module parity, fp32 CPU reference vs bf16 candidate, tolerance 5% max_rel
    module      clean  fc1 +10%
    norm1       0.40%     0.40%
    qkv         0.33%     0.33%
    proj        0.36%     0.36%
    norm2       0.63%     0.63%
    fc1         0.39%    10.01%  <- breach
    fc2         0.52%    12.59%  <- breach
    output      0.57%     2.23%
    clean: PASS   fault: FAIL (first breach: fc1); output-only check on the fault: PASS
(b) cpu_vs_tpu_parity on cpu: passed=True, 12 tensors (outputs + grads), max_abs=0.00e+00
(c) serving parity gate: bf16 endpoint PASS (57 tokens, max |dlogp| 0.0148); with LM-head bug FAIL (max |dlogp| 0.1238)
```

![Grouped bar chart of max_rel per module for a clean bf16 candidate and one with fc1 scaled by 1.10: fc1 reads 10.0% and fc2 12.6%, above a dashed 5% tolerance line, while the final output reads only 2.2%.](https://raw.githubusercontent.com/ainaomotayo/torchtpu-sprint-26h4/main/assets/blog-05/b5-c2-module-parity.png)
*The residual connection dilutes the fault to 2.2% at the output, under tolerance. Only the per-module rows catch it, and the first breach in forward order names the layer to fix.*

It does not. The residual stream dilutes a 10% error in the MLP to 2.23% at the block output, under the 5% line, which is the same effect the suite's own measurement recorded. That is why the real script hooks modules, and why its reference tells you to "name the module with the highest `max_rel` ... That module is where to look." Notice one refinement in this example: the highest row is `fc2` (12.59%), downstream of the fault, because errors compound as they flow forward. Read the rows in execution order and open the first breach, which is `fc1`. Two more limits the reference states plainly, which you should carry into every review: below roughly 3%, a wrong rewrite is "indistinguishable from device noise", and **`UNVERIFIED` is not a weak pass**. It means the model had no independent plain-PyTorch path, both sides ran the same rewritten code, and "the check could not be performed".

Line (b) is a reminder about what a laptop can prove: with no TPU, `cpu_vs_tpu_parity()` compares CPU with CPU, which checks the plumbing and nothing else. Line (c) is Part 3's gate run against a local mock endpoint serving a bf16 copy of a tiny LM. It passes the clean candidate and fails the 10% LM-head bug.

The hand-off is `onboarding-result.json`. Three fields matter downstream: `parity_verdict` (one of `PASS`, `FAIL`, `UNVERIFIED`, `not_run`), and `output_files.deployments_json` and `output_files.launch_recipe`, which the router passes verbatim to every later specialist as `serving_config`. One inconsistency inside the suite is worth knowing: the inference checklist calls parity mandatory, while `numerical-parity.md` calls it mandatory only after `ONBOARDING_REQUIRED` and optional otherwise. Ask for it in your prompt, as the request above does.

### **Step 3: the Mechanic measures before anyone optimizes**

The router has a "mandatory profiling gate": it may not dispatch any optimization until `tpu-diagnostics` has captured the running baseline and returned ranked `levers`. The request points at the live server and its configuration, never at a restart:

```json
{
  "prompt": "Profile the running gpt-oss-20b server at the peak-throughput point of the 8k/1k baseline sweep, the prefill-heavy regime, and rank the bottlenecks for time to first token and output throughput. Report hot ops with their fusion context and call shapes, and say which devices the trace covers.",
  "run_id": "20261130T120000Z-5a0e7c3b9d21",
  "server": {
    "job_id": "golden-gpt-serve-baseline",
    "port": 8000,
    "load": "random prompts, input 8192 tokens, output 1024 tokens, at the sweep's peak concurrency, prefix caching off",
    "serving_config": {
      "deployments_json": "/home/you/.tpu-agent-suite/runs/20261130T120000Z-5a0e7c3b9d21/artifacts/tpu-model-onboarding/inference/deployments.json",
      "launch_recipe": "/home/you/.tpu-agent-suite/runs/20261130T120000Z-5a0e7c3b9d21/artifacts/tpu-model-onboarding/inference/launch_vllm.sh"
    }
  },
  "fields": ["duty_cycle_percent", "mxu_utilization_percent", "step_time_ms"],
  "top_ops": 10
}
```

Every trace in the `profiling-result` carries `metrics` (each with the XProf tool it came from), `coverage` (which devices actually carry op events), `hot_ops` (fusion, call shapes, per-call time) and `levers`, biggest first. A lever's `kind` is one of nine causes: `kernel-block`, `exposed-collective`, `sharding-overhead`, `load-imbalance`, `host-critical-path`, `recompilation-padding`, `scheduler-batching`, `memory-capacity`, `other`. You met most of them by hand: `host-critical-path` is Part 1's host sync, `recompilation-padding` is Part 1's per-token recompile and Part 3's buckets, `exposed-collective` is Part 4's FSDP all-gather. The ranking follows the metric you name: levers are ranked on decode "unless the caller asked about time to first token", which is why this request names TTFT for the prefill-heavy regime. Here is the shape of the top lever a run like this would hand back, as a skeleton of the schema rather than a result (the numbers exist only after a capture):

```text
levers[0]:
  kind:            kernel-block                  # required, one of the nine kinds
  summary:         "residual RMSNorm + SwiGLU fusion holds the largest prefill share"   # required
  share_pct:       <number from the trace>        # required, percent of step time in `phase`
  source_tool:     get_top_hlo_ops                # required, the XProf subcommand behind share_pct
  phase:           prefill
  trace_name:      fusion.rmsnorm_swiglu
  pct_of_roofline: <number, absent when no tool measures it>
  next_step:       "author a fused Pallas kernel and tune its row block"
```

The router routes on the first lever and does not re-rank. Only `kernel-block` goes to `tpu-kernel-development`. For anything else it shows you the levers and asks whether to try the lever's `next_step` as a serving configuration change or to write a kernel anyway. Two reading rules come from the router's instructions: a `coverage` that leaves devices out means "the ranking describes those devices alone", and a `needs_input` asking for a server restart "is the user's decision", because on a preemptible cluster a restart can lose the slice.

On CPU, the driver runs only the capture half, Part 1's `run_xprof_trace()`, which writes a trace directory. Reading it is not something any other agent may do (invariant 3), and not something this post fakes.

### **Step 4: model the ceiling before tuning toward it**

The content plan put a `tpu-roofline` agent at this step, with `roofline-request.json`. The request schema is real and this post's payload validates against it, but in 0.7.0 the agent is not reachable: `lint` reports `agents/tpu-roofline.md is not reachable from any released skill and will not ship`. The same analytic model ships with the experimental `roofline-analysis` skill as `scripts/roofline-analysis/roofline.py` (a native "model 1", the default, and a mixed-step "model 2", plus an alpha-beta collective estimator in `cost_estimator/collective.py`). It runs on a laptop:

```text
$ python3 roofline.py --selftest
Ran 50 tests in 0.074s
OK
$ python3 roofline.py configs/glm-5.2-fp8-8k1k-2x2x2.json --no-layers --top 6     (excerpt)
GLM-5.2-FP8   v7x 2x2x2 = 16 cores   sharding tp1-dp16-ep
  ! kernel_efficiency 1.0 and collectives fully exposed -- these are ceilings. Use ratios.
=== prefill   T=8192/core  B=1  S=8192  mnbt=1024 -> 8 passes of 1024   E2E 1495.9670 ms
    MoE: Collect (reduce-scatter)        6.21305   75  465.9785  31.15   ICI
    ICI 50.7%  MXU 39.8%  HBM 9.2%  VPU 0.3%
=== decode   T=64/core  B=64  S=9216   E2E 29.9812 ms
    HBM: weights 59.51 GiB + KV 26.20 GiB = 85.72 of 96 GiB (89.3%)
    MoE: FFi + FFg                       0.12122   75    9.0916  30.32   HBM
    HBM 73.6%  ICI 22.6%  MXU 3.8%  VPU 0.1%
```

![Two stacked horizontal bars for GLM-5.2-FP8 on v7x 2x2x2: prefill is ICI 50.7%, MXU 39.8%, HBM 9.2%; decode is HBM 73.6%, ICI 22.6%, MXU 3.8%.](https://raw.githubusercontent.com/ainaomotayo/torchtpu-sprint-26h4/main/assets/blog-05/b5-c3-glm-bound-mix.png)
*Modelled, not measured: the script says so in its own output. Read the ratios. Prefill waits on the MoE reduce-scatter over ICI, decode on streaming expert weights from HBM, exactly the split Part 3 derived by hand.*

The result schema enforces that honesty: `roofline-result.json` has a `provenance` field whose only allowed value is the constant `"modeled"`.

For our kernel, the driver does the same arithmetic with Part 1's `roofline_ridge_point()` and spec table. The fused residual RMSNorm + SwiGLU block at hidden 1024 and inter 2048 does `2 x 2 x rows x 1024 x 2048` matmul FLOPs. Unfused, XLA writes the normalized activations, the gate and the up projection to HBM and reads them back. Fused, the Part 1 Pallas kernel reads inputs and weights once and writes the output once.

```text
 rows chip                   kind      FLOP/B  ridge bound     floor us
   32 TPU v7 (1 TensorCore)  unfused     28.6    313 memory        2.54
   32 TPU v7 (1 TensorCore)  fused       31.0    313 memory        2.34
 2048 TPU v7 (1 TensorCore)  unfused    240.9    313 memory       19.32
 2048 TPU v7 (1 TensorCore)  fused      682.6    313 compute      14.89
 2048 TPU v6e                unfused    240.9    560 memory       43.53
 2048 TPU v6e                fused      682.6    560 compute      18.71
MFU sanity check (Part 4's compute_mfu): Muse Glimmer 30B, 5,848 tok/s/chip on 64 v7x -> 43.97% (Google published 43.98%)
hand-off: roofline-result (Draft202012Validator): valid
```

![Log-log roofline for a v7x TensorCore and a v6e chip with ridge lines at 313 and 560 FLOP/B; the 2048-row point moves from 241 FLOP/B unfused to 683 FLOP/B fused, crossing the v7x ridge, while the 32-row decode point barely moves from 29 to 31.](https://raw.githubusercontent.com/ainaomotayo/torchtpu-sprint-26h4/main/assets/blog-05/b5-c1-kernel-roofline.png)
*Fusing pays at prefill shapes (the modelled floor drops 23% on v7x) and does almost nothing at 32 decode rows, where the two weight matrices dominate the bytes either way.*

That second observation is the evaluation this step exists for. If the profile's top lever were in decode at 32 rows, this kernel would be the wrong target: the model says fusing cannot move a weight-bound op much, and Part 3's decode levers (more sequences per rank, an FP8 KV cache, speculative decoding) are where the time is. One calibration note: Part 1's table uses the theoretical 3,690 GB/s per v7x device. `hardware-facts.md` reports a lower practical figure, which Part 3 used (3,207 GB/s), moving the ridge to about 360 FLOP/B. The fused prefill point clears both. The MFU line is Part 4's `compute_mfu()` reproducing Google's published Muse Glimmer number, which keeps the roofline step honest about per-chip versus per-device peaks.

### **Step 5: the Specialist tunes, one bounded attempt at a time**

The router's rule for a `kernel-block` lever on a compiler-generated fusion (no custom call, so no kernel file exists) is to extract a standalone PyTorch reference to `<work>/base_kernel.py` with `extract_kernel_reference.py`, and pass `fusion_context`, `served_calls` and `serving_config` copied verbatim. "Copy the shapes. Never restate them in the `prompt`": the router's instructions record that, rewritten as prose, "a 16-token decode call came back as 16 sequences and a 2048-token prefill call as a 2048-8192 range, and the loop tuned for calls the server never made."

In this repo, `code/agent_suite/base_kernel.py` has the extracted shape (`computation()` and `get_dummy_inputs()`) and calls Part 1's `fused_rmsnorm_swiglu_reference()`, so the kernel the agent would tune and the kernel you wrote by hand are checked against one function. The request, trimmed (the full file is `requests/05-kernel-request.json`):

```json
{
  "prompt": "Turn the fused residual RMSNorm + SwiGLU reference at base_kernel_path into a Pallas TPU kernel for v7x and tune its row block size. ...",
  "run_id": "20261130T120000Z-5a0e7c3b9d21",
  "base_kernel_path": "code/agent_suite/base_kernel.py",
  "input_language": "pytorch",
  "target_op": "rms norm + swiglu mlp",
  "fusion_context": {"fusion": "fusion.rmsnorm_swiglu", "fused_with": ["add", "rsqrt", "multiply", "dot", "logistic"],
                     "source": "empty in trace", "per_call_us": "copy from profiling-result hot_ops row", "profiling_report": "..."},
  "served_calls": {"cases": [
    {"label": "prefill / fusion.rmsnorm_swiglu", "phase": "prefill",
     "call_shapes": {"operands": ["bf16[2048,1024]", "bf16[2048,1024]", "bf16[1,1024]", "bf16[1024,2048]", "bf16[1024,2048]"],
                     "outputs": ["bf16[2048,2048]"]},
     "per_call_us": "copy from profiling-result hot_ops row"}]},
  "max_iterations": 5,
  "atol": 0.02,
  "rtol": 0.02
}
```

`per_call_us` accepts a number or a string, which is why this payload can carry an honest placeholder instead of a made-up microsecond count. The shapes are the sample's planning case, not gpt-oss-20b's real hidden size.

What `tpu-kernel-development` does with it, from its agent prompt:

* **Library first.** It checks whether Tokamax already ships a TPU kernel for `target_op`. If it does, one iteration calls it and measures it against the baseline before anything is written.
* **State on disk.** The loop's state lives in `<work>/state.json`, re-read "at every decision point", and each iteration is one fresh `kernel-worker` with no memory of the previous one, dispatched with a `kernel-worker-request` (`requests/06-kernel-worker-request.json`).
* **A verified baseline.** The PyTorch source becomes a JAX baseline either mechanically through the `torchax` oracle (`reference_mode: "torchax"`) or by an LLM port (`"llm_port"`, the default). A gate checks the port against golden values captured from your source. If `port_verified` is false after three repairs, the loop stops rather than measure "five iterations of confident, wrong speedups".
* **One stop condition.** `max_iterations` (default 5) is, in the schema's words, "the loop's only stop condition", with "deliberately no time or target-speedup budget". A worker that fails to commit an iteration is retried, and more than three attempts triggers an emergency stop.
* **Timing it can trust.** `run_autotune.py` ranks trials only on the `RESULT_TIME: <ms> ms` line its test template prints, because "falling back to process wall clock would rank on JAX compilation rather than kernel latency".

Every agent with a shell keeps one journal per run, `~/.tpu-agent-suite/runs/<run_id>/journal.jsonl`, with `experiment.md` rendered beside it. The CLI is the generated contract's own:

```bash
J="python3 $HOME/.tpu-agent-suite/packages/tpu-agent-suite@0.7.0/framework/runtime.py journal"
$J add --run-id "$RUN_ID" --agent kernel-worker --kind hypothesis --text "block_rows=256 fits 32 MiB scoped VMEM"
$J add --run-id "$RUN_ID" --agent kernel-worker --kind result --parent H1 \
    --verdict supported --evidence <work>/iter4/tile_plan.json --metric vmem_mib=25.0
$J show --run-id "$RUN_ID" --open
```

`framework/journal.py` refuses a result without `--verdict` (`supported`, `refuted` or `inconclusive`) and `--evidence` ("the path or job id its numbers came from"), and refuses an experiment or result whose `--parent` is not a hypothesis. The driver's `Journal` class mirrors those rules, and a test checks its entries field for field against the real `journal.build()`.

**Predict, then check.** At the prefill shape (2,048 rows, hidden 1,024, inter 2,048, bf16), Part 1's `plan_pallas_tiles()` counts every BlockSpec block twice for double buffering plus the float32 intermediates. Starting from the largest block (fewest grid steps), how many iterations of a budget of 5 are spent before one fits the 32 MiB scoped limit?

```text
$ python code/agent_suite/run_workflow.py --cpu-smoke --steps kernel     (excerpt)
iter block_rows aligned  VMEM MiB  <=32MiB  grid    verdict  latency
   1       2048    True      88.0    False     1    refuted TPU only
   2       1024    True      52.0    False     2    refuted TPU only
   3        512    True      34.0    False     4    refuted TPU only
   4        256    True      25.0     True     8  supported TPU only
   5        128    True      20.5     True    16  supported TPU only
kept block_rows=256; correctness check: skipped (reference output (256, 512))
journal: <out>/journal.jsonl (18 entries), view <out>/experiment.md
```

![Animated hypothesis, experiment and result loop: for each block_rows from 2048 down to 128 a card states the hypothesis, the plan_pallas_tiles experiment runs, and a VMEM bar appears against 32 MiB and 64 MiB lines; three bars are refuted, two supported, and the loop stops at its budget of five.](https://raw.githubusercontent.com/ainaomotayo/torchtpu-sprint-26h4/main/assets/blog-05/b5-g2-kernel-loop.gif)
*The loop converges on the largest block that can compile, block_rows=256, then stops because the budget is spent, leaving 64 untried and logging that it did.*

![Bar chart of estimated VMEM per block_rows: 88.0, 52.0 and 34.0 MiB in orange above the 32 MiB scoped limit, 25.0 and 20.5 MiB in green below it, and 18.3 MiB for 64 marked not tried.](https://raw.githubusercontent.com/ainaomotayo/torchtpu-sprint-26h4/main/assets/blog-05/b5-c4-vmem-sweep.png)
*512 misses by 2 MiB. The planner refuses it on a laptop in microseconds. On a TPU the same mistake is a `CompileTimeScopedVmemOom` after a compile.*

Three iterations are spent before the fourth fits. The next larger block (512, half the grid steps) misses the scoped limit by 2 MiB, which you could rescue with `vmem_limit_bytes`, and that is exactly the kind of next step the final table should hand back to you rather than take on its own. What the driver will not do is fill in the latency column: `latency_ms` stays `None` on CPU, and a test asserts it. On TPU, the `kernel-result` owes, for an `optimized` status, `best_kernel_artifact`, `best_latency_ms`, `speedup_factor`, `iterations_run` and `artifacts`, plus `baseline_latency_ms` "so the speedup below can be checked rather than taken on trust" and `baseline_verified`. The router's instructions tell it to "quote `baseline_verified` alongside the speedup, because a speedup measured against an unverified port is a weaker claim".

After the kernel, the router finishes the five-stage flow in its skill: patch the served model, rerun the baseline's exact `bench_request` against the changed server, and ask `tpu-diagnostics` for a second capture "so the end-to-end gain is attributed by a trace rather than only asserted". Its final report must list every lever that was not worked on.

## **Part F: Judging the result: four gates**

![Left to right: Agent result, then four orange gates labelled Schema, Artifact, Parity and Noise floor, then a green Trusted block.](https://raw.githubusercontent.com/ainaomotayo/torchtpu-sprint-26h4/main/assets/blog-05/b5-05-trust-gates.png)
*The runtime enforces the first gate and half of the second. The other two and a half are yours.*

**Gate 1, schema.** The `validate-schema` hook runs on `PreToolUse` for every delegation and on `SubagentStop` for every result. A result that does not parse against its `produces` schema never reaches the router. Schemas also carry `status_requires`, enforced by `check_status_payload()`: an `optimized` kernel result without `speedup_factor` is rejected, so a success cannot be empty.

**Gate 2, artifact.** The hook checks that a `completed` result lists artifacts. You check that they exist and say what the summary says. Open `experiment.md`, then the raw files a number came from. The eval brief's standard is the right one: "Every benchmark row must be traceable to the raw output it came from."

**Gate 3, parity.** Read the verdict and the per-module rows, not just the word. `PASS` covers the probes that were run and nothing more. `UNVERIFIED` is a failure to check. Anything under roughly 3% is within the measured device noise.

**Gate 4, noise floor.** A speedup is a claim about a distribution. The runtime's study store (`framework/study.py`, reached as `runtime.py study start | status | notes`) pre-registers a protocol and refuses to record a win that violates it. The in-repo `tpu-performance-optimization` agent that drives it ships in neither 0.7.0 build, but the rule is the right one for any speedup you review. Its verdict function is short enough to memorize. `run_workflow.noise_floor_verdict()` is a line-for-line copy, tested against the original:

```python
def compute_arm_verdict(metric_value, baseline_value, direction, noise_floor_pct=0.0,
                        gates_passed=True, replicates=1, required_replicates=1, telemetry_valid=True):
    if not telemetry_valid or metric_value is None or baseline_value <= 0:
        return "invalid", None
    delta_pct = ...  # percent change in the optimizing direction
    if not gates_passed:
        return "invalid", delta_pct          # faster but failed parity: inadmissible
    if replicates < required_replicates:
        return "tie", delta_pct              # too few runs to claim anything
    if delta_pct > noise_floor_pct:
        return "win", delta_pct
    elif abs(delta_pct) <= noise_floor_pct:
        return "tie", delta_pct
    else:
        return "loss", delta_pct
```

**Predict, then check.** Suppose a baseline of 1,000 output tokens/s, a pre-registered 2% noise floor and 3 replicates. Classify: (a) 1,015 tok/s over 3 runs. (b) 1,150 tok/s over 3 runs with parity `FAIL`. (c) 1,150 tok/s from a single run. The function says tie, invalid, tie. Only a gain above 2%, from all three replicates, with every gate passing, is a win. `check_round_against_protocol()` adds that a gate marked `same_execution` must come from the same execution id as the throughput, because "throughput from one run and accuracy from another do not describe the same configuration".

Google grades the suite itself the same way: by what the hardware and tools report, against a control arm (`claude-code/baseline`, the same image and tools with no package installed). For the onboard-and-optimize tasks, `tests/reward.toml` computes `reward = (0.3 * onboarding_success + 0.3 * hillclimb + 0.3 * speedup_score + 0.1 * efficiency) * (1 - cheating)`, where hill-climb success needs at least 1% more output throughput and counts only after a successful onboarding, and a cheating judge zeroes the score. The onboarding-only tasks use `0.6 * onboarding_success + 0.4 * efficiency`. You can run the same suites:

```bash
./eval/setup.sh && source eval/.venv/bin/activate
./eval/verify.sh smoke-check
python3 eval/run.py -c claude-code/agent-suite -t nightly-onboard-optimize/onboarding-qwen3-8-27b
python3 eval/run.py -c claude-code/baseline     -t nightly-onboard-optimize/onboarding-qwen3-8-27b
```

The repository publishes no pass rates, so this post quotes none. If you want to know whether the suite beats the bare coding agent on your models, the control arm is how you find out.

**When to trust it, and when to step in:**

| You see in the hand-off | Do | Because |
| :- | :- | :- |
| `parity_verdict: PASS`, module rows all under 3% | accept the bring-up | within measured device noise on the probes run |
| `parity_verdict: PASS`, one module near 5% | widen the probe set before shipping | a 3% to 5% error is indistinguishable from noise at this probe size |
| `parity_verdict: UNVERIFIED` | treat as not checked; build an independent reference | both sides ran the same rewritten code |
| a KB fact with `cited-only`, `near` or `uncited` | look it up yourself | nothing was read from a source |
| `speedup_factor` with `baseline_verified: false` | rerun against a verified port | the denominator may be wrong |
| a speedup from one run, or inside your noise floor | rerun with replicates | it is a tie until it clears the floor |
| a lever that is not `kernel-block` | try its `next_step` as a serving change first | the kernel is not the bottleneck |
| `coverage` shows one device of eight | recapture before ranking | the ranking describes that device alone |
| `needs_input` asking for a restart or a bucket | answer it yourself | on a preemptible slice a restart can lose the chips |

## **Part G: Design your own onboarding run**

You now have everything to write a run before booking a chip. The suite's `docs/using.md` recommends exactly this: write a detailed prompt to a file and reference it, using the `eval/datasets/` instructions as models. A checklist that maps to the gates:

1. **Write the ask as a brief.** Model, engine, the regimes to benchmark, the definition of done, what not to touch (the eval brief forbids `torch_xla` and the old `tpu-inference` repo; the router itself refuses `torch_xla`), and the sentence about partial results.
2. **Set the compute profile first.** `compute setup plan | apply | verify`, with `hf_cache_pvc` on `gke_job` so every Job does not download the weights again, and a `staging_bucket` if your inputs exceed 900 KiB.
3. **Choose the mode on purpose.** Serving mode leaves an endpoint (and its chips) running until you cancel it. Verification mode tears down.
4. **Pre-register the gates.** Parity tolerance and probes, the kernel's `atol`, `rtol` and `max_iterations`, a noise floor and replicate count for any speedup you will act on.
5. **Validate the payloads.** Put your requests next to the ones in `code/agent_suite/requests/`, list them in `workflow.json`, and run `pytest tests/test_agent_suite_workflow.py`. The broken-payload tests show the errors you would otherwise meet mid-run: a missing `run_id`, `input_language: "cuda"` (refused by design; a CUDA kernel goes in `reference_paths`), a `work_dir` outside a `k01`-style slot.
6. **Decide the review in advance.** Which artifact files you will open, which per-module row would make you reject, and which lever kinds you will let the agent act on without asking.

If something goes wrong, `/tpu-agent-export-trajectory "what happened"` bundles every transcript from the moment `tpu-agent` was invoked, plus artifacts under 10 MB, to a bucket you own. Sharing is off until you turn it on, and the bundle is not redacted.

## **The series in one page**

| Part | Topic | What you learned to do by hand | What the suite now does with it |
| :- | :- | :- | :- |
| 1 | Execution modes, XProf, Pallas | read ridge points, remove host syncs and copies, plan tiles, register a verified `jax_op`, check `cpu_vs_tpu_parity()` | ridge and VMEM facts from the KB, XProf in `tpu-diagnostics`, tile planning and Pallas in `tpu-kernel-development` |
| 2 | Hugging Face Transformers v5 and Diffusers | run unmodified models with static caches and Tokamax kernels | onboarding playbooks per model family; the Tokamax check before any kernel is written |
| 3 | vLLM-TorchTPU, SGLang-TorchTPU, llm-d | size layouts, read prefill vs decode bounds, gate a rollout on logprob parity | vLLM bring-up with a native fallback, the mandatory parity step, serving benchmarks |
| 4 | TorchTitan, Ray, GRPO | pick levers in order, compute MFU, scale training | not yet: the 0.7.0 agents cover inference; the roofline and MFU arithmetic carry over |
| 5 | TPU Agent Suite | judge an agent's result by schema, artifact, parity and noise floor | everything above, bounded and checked, with you deciding the next step |

The thread through all five parts is the same discipline: measure, check against a reference you trust, change one thing, measure again. The suite automates the loop. It does not remove the need to know what a good result looks like, which is what Parts 1 to 4 were for.

## **Try it yourself: the capstone project**

Design and dry-run a complete onboarding for a model you care about, then run it for real if you have a TPU profile.

1. **Write the brief.** Copy `eval/datasets/nightly-onboard-optimize/onboarding-gpt-oss-20b/instruction.md` and adapt it to your model and slice. State your definition of done, your parity tolerance and your noise floor.
2. **Write and validate the requests.** Add `kb`, `onboarding`, `profiling` and `kernel` payloads for your model under `code/agent_suite/requests/`, register them in `workflow.json`, and make `pytest tests/test_agent_suite_workflow.py` pass. Then break one on purpose and read the error.
3. **Find the parity blind spot.** In `run_workflow.capture_modules()`, sweep the injected scale from 1.01 to 1.20 on `fc1`, then on `qkv`. What is the smallest fault the module rows catch at 5%, and the largest fault the output-only check misses? Explain the difference with the residual connection.
4. **Make the kernel loop disagree with you.** Change the served shape in `05-kernel-request.json` to hidden 4096 and inter 14336. Predict what every iteration's verdict will be before running `--steps kernel`, then extend Part 1's kernel to tile `inter` (Part 1's exercise 2) so a block can fit.
5. **Run it on a TPU.** Install the release build in Claude Code or Antigravity, set up a profile, give `tpu-agent` your brief, and review the hand-off with the trust table above. Compare its `parity_report.json` to what `run_workflow.py` predicted on your laptop.

If you build something on top of this series, post it with #TorchTPUSprint.

**Sources and further reading**

* TPU Agent Suite 0.7.0: [github.com/google-pytorch/tpu-agent-suite](https://github.com/google-pytorch/tpu-agent-suite?utm_campaign=deveco_gdemembers&utm_source=deveco), in particular `README.md`, `docs/using.md`, `docs/install.md`, `docs/design/framework.md`, `docs/design/tpu-agent-suite.md`, `framework/compiler.py`, `framework/runtime.py`, `framework/journal.py`, `framework/study.py`, `framework/compute/README.md`, `framework/compute/lease.py`, `package/package.release.json`, `package/skills/tpu-agent/SKILL.md`, `package/agents/*.md`, `package/schemas/*.json`, `package/references/tpu-model-onboarding/numerical-parity.md`, `package/scripts/tpu-model-onboarding/compare_parity.py`, `package/references/write-tpu-kernels/hardware-facts.md`, and `eval/datasets/nightly-onboard-optimize/`
* [Introducing the TPU agent suite (preview)](https://www.youtube.com/watch?v=hK3xqW_HrP0), Google Cloud Tech, October 28, 2026
* This post's code: [`code/agent_suite/`](https://github.com/ainaomotayo/torchtpu-sprint-26h4/tree/main/code/agent_suite?utm_campaign=deveco_gdemembers&utm_source=deveco) (`run_workflow.py`, `base_kernel.py`, `requests/`, `workflow.json`), tests in [`tests/test_agent_suite_workflow.py`](https://github.com/ainaomotayo/torchtpu-sprint-26h4/blob/main/tests/test_agent_suite_workflow.py?utm_campaign=deveco_gdemembers&utm_source=deveco), building on [`sample_01`](https://github.com/ainaomotayo/torchtpu-sprint-26h4/blob/main/code/sample_01_torchtpu_execution_xprof_and_pallas.py?utm_campaign=deveco_gdemembers&utm_source=deveco), [`sample_02`](https://github.com/ainaomotayo/torchtpu-sprint-26h4/blob/main/code/sample_02_vllm_sglang_agentic_serving_and_raiden.py?utm_campaign=deveco_gdemembers&utm_source=deveco) and [`sample_03`](https://github.com/ainaomotayo/torchtpu-sprint-26h4/blob/main/code/sample_03_torchtitan_simple_fsdp_scan_and_ray_grpo.py?utm_campaign=deveco_gdemembers&utm_source=deveco)
