# TorchTPU in Production: From First Tensor to Pod Scale

Companion repository for a five-part Dev.to series written for the **TorchTPU Sprint 26H4** (#TorchTPUSprint). It contains the posts, the sample code they walk through, CPU tests for every sample, and the images the posts use.

The series is for PyTorch engineers moving real workloads onto Cloud TPU v6e (Trillium) and v7x (Ironwood) with TorchTPU. Each part builds on the previous one, moving from the mental model (Part 1) to applying it (Parts 2 and 3), to judging trade-offs at scale (Part 4), to designing and checking an agent-driven workflow (Part 5).

## The posts

| Part | Post | Sprint topic | Code |
| :-: | :- | :- | :- |
| 1 | [TorchTPU Performance: Execution Modes, XProf and Pallas Kernels](posts/blog-01-torchtpu-execution-modes-xprof-pallas.md) | TorchTPU & Hugging Face: 2. Maximizing TPU performance (plus 1. Getting started) | [`sample_01`](code/sample_01_torchtpu_execution_xprof_and_pallas.py) |
| 2 | [Hugging Face on TPU: Transformers v5, MoE Kernels and Diffusers](posts/blog-02-huggingface-transformers-v5-diffusers-on-torchtpu.md) | TorchTPU & Hugging Face: 3. Hugging Face on TorchTPU | [`sample_01`](code/sample_01_torchtpu_execution_xprof_and_pallas.py) (Part 2 section) |
| 3 | [vLLM and SGLang on TPU: Production Serving with llm-d 1.0](posts/blog-03-production-serving-vllm-sglang-llm-d-on-tpu.md) | Inference: 2. Scaling up (plus 3. SGLang agentic workloads and 4. GKE & llm-d 1.0) | [`sample_02`](code/sample_02_vllm_sglang_agentic_serving_and_raiden.py) |
| 4 | [TorchTitan on Cloud TPU: SimpleFSDP, Graph Trainer, Ray and GRPO](posts/blog-04-torchtitan-simplefsdp-graph-trainer-ray-grpo.md) | Training, Fine-Tuning & RL: 1. TorchTitan (plus 2. VeRL and 3. Ray) | [`sample_03`](code/sample_03_torchtitan_simple_fsdp_scan_and_ray_grpo.py) |
| 5 | [TPU Agent Suite: Onboard, Profile and Tune PyTorch on Cloud TPU](posts/blog-05-tpu-agent-suite-onboard-profile-tune.md) | TPU Agent Suite: 1. Make it run, make it fast (plus 2. Specialized agents demo) | [`agent_suite/`](code/agent_suite/) (drives all three samples) |

## The code

| File | What it shows |
| :- | :- |
| `code/sample_01_torchtpu_execution_xprof_and_pallas.py` | Device and roofline inspection, the four execution modes across MXU precision settings, FLUX block copy-free rewrites with exact gradient parity, a fused Pallas op via `torch.tpu.pallas.jax_op`, a zero-recompile static-cache decoder, XProf capture, and (Part 2) Hugging Face helpers: `device_map="tpu"`, static-cache generation, the Kernels Hub ragged-dot MoE kernel, tensor-parallel Diffusers. |
| `code/sample_02_vllm_sglang_agentic_serving_and_raiden.py` | Validated vLLM-TorchTPU and SGLang-TorchTPU launch profiles (single host, long context, speculative decoding, Raiden disaggregated prefill/decode), a multi-turn tool-calling client with llm-d headers and TTFT/TPOT measurement, a serving parity gate, and llm-d 1.0 GKE manifests. |
| `code/sample_03_torchtitan_simple_fsdp_scan_and_ray_grpo.py` | Topology-aware distributed setup, SimpleFSDP-style sharding, chunkwise soft-capped fused cross-entropy, whole-step capture with functional AdamW, a Ray GRPO loop, and MFU arithmetic checked against published numbers. |
| `code/agent_suite/` | tpu-agent-suite request payloads that validate against the suite's real schemas, and `run_workflow.py`, which runs the CPU-checkable onboard, parity, profile, roofline and kernel steps by importing the three samples. |

Every sample has a CPU path, so you can read and run the logic before you have a TPU:

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install pytest pyyaml numpy

python code/sample_01_torchtpu_execution_xprof_and_pallas.py --cpu-smoke
python code/sample_02_vllm_sglang_agentic_serving_and_raiden.py --cpu-smoke
python code/sample_03_torchtitan_simple_fsdp_scan_and_ray_grpo.py --cpu-smoke
python code/agent_suite/run_workflow.py --cpu-smoke
python -m pytest tests -q
```

Optional libraries widen the CPU coverage: `jax` (Pallas interpreter tests), `transformers`, `accelerate`, `diffusers` and `kernels` (Part 2 tests), and `jsonschema` (Part 5 schema validation). Tests that need one of them skip cleanly when it is missing.

On a TPU VM with TorchTPU installed, the same files run the real paths. Each post lists the exact commands, flags and environment variables, all checked against the TorchTPU, vLLM-TorchTPU, SGLang-TorchTPU, TorchTitan and tpu-agent-suite sources. The TPU-only paths have not been benchmarked by this repository, so the posts quote published numbers with their source and do not invent new ones.

## Layout

```
posts/      the five Dev.to posts (front matter ready, published: false)
code/       sample_01, sample_02, sample_03 and agent_suite/
tests/      CPU pytest suites for every sample
assets/     blog-0N/ images and GIFs, covers/
```

## License

Licensed under the [Apache License, Version 2.0](LICENSE), the same license as [TorchTPU](https://github.com/google-pytorch/torch_tpu). Copyright 2026 Omotayo Aina.

The JSON Schemas in `code/agent_suite/schemas/` are unmodified copies from [tpu-agent-suite](https://github.com/google-pytorch/tpu-agent-suite), also Apache-2.0; see `code/agent_suite/schemas/NOTICE.md`.
