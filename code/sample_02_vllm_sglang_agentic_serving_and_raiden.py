#!/usr/bin/env python3
"""Production serving on Cloud TPU with vLLM-TorchTPU, SGLang-TorchTPU and llm-d 1.0.

Companion code for Part 3 of "TorchTPU in Production: From First Tensor to Pod
Scale" (posts/blog-03-production-serving-vllm-sglang-llm-d-on-tpu.md). Part 5
(TPU Agent Suite) reuses `verify_cpu_vs_tpu_serving_parity()` as its serving
parity gate, so keep the public names stable:

    TpuServingProfileBuilder        launch profiles A-D for vllm-torchtpu / sglang-torchtpu
    MultiTurnAgenticClient          multi-turn tool-calling client with llm-d headers, TTFT/TPOT
    verify_cpu_vs_tpu_serving_parity()  greedy-token + top-k logprob parity gate
    generate_llmd_gke_manifests()   DisaggregatedSet / LWS / InferencePool / InferenceObjective / EPP config

Nothing here needs a TPU to import. The CPU smoke path builds and validates
every profile, reimplements the engine's bucket and KV-layout arithmetic,
emits and parses the GKE manifests, starts a tiny OpenAI-compatible mock
server (stdlib `http.server`) with a simulated prefix cache, runs the agent
client against it, and runs the parity gate against a small PyTorch model:

    python code/sample_02_vllm_sglang_agentic_serving_and_raiden.py --cpu-smoke

Against a real server (a TPU VM running `vllm serve` or `sglang.launch_server`):

    python code/sample_02_vllm_sglang_agentic_serving_and_raiden.py \
        --agent --base-url http://localhost:8000 --model Qwen/Qwen3.5-35B-A3B-FP8
    python code/sample_02_vllm_sglang_agentic_serving_and_raiden.py \
        --parity --base-url http://localhost:8000 --model Qwen/Qwen3-0.6B \
        --hf-reference Qwen/Qwen3-0.6B
    python code/sample_02_vllm_sglang_agentic_serving_and_raiden.py --print-profiles
    python code/sample_02_vllm_sglang_agentic_serving_and_raiden.py --emit-manifests out/

Every env var, flag, connector name and CRD field below was checked against
the sources in the TorchTPU sprint corpus. Where a doc and the code disagree,
the code wins and the comment says so.
"""
from __future__ import annotations

import argparse
import copy
import dataclasses
import hashlib
import json
import math
import os
import re
import shlex
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

# --------------------------------------------------------------------------- #
# 0. Hardware catalog                                                          #
# --------------------------------------------------------------------------- #
# Per *logical device* (what one engine rank binds). TPU v7x exposes 2 devices
# per chip (vllm_torchtpu_deployment_v7x_recipes.md: 192 GB per chip, 96 GB per
# device, tpu7x-8 = 8 devices). v6e has 1 TensorCore and 32 GB per chip
# (vllm_torchtpu_deployment_v6e_recipes.md). Peak numbers: tpu-agent-suite
# package/references/write-tpu-kernels/hardware-facts.md (v7x practical HBM
# 3207 GB/s per chiplet) and the golden cheatsheet hardware table (v6e).


@dataclass(frozen=True)
class TpuSlice:
    name: str
    accelerator: str          # cloud.google.com/gke-tpu-accelerator
    topology: str             # cloud.google.com/gke-tpu-topology
    hosts: int
    chips_per_host: int       # google.com/tpu request per pod
    devices_per_chip: int
    hbm_gb_per_device: float
    bf16_tflops_per_device: float
    fp8_tflops_per_device: float
    hbm_gbps_per_device: float

    @property
    def devices(self) -> int:
        return self.hosts * self.chips_per_host * self.devices_per_chip

    @property
    def hbm_gb_total(self) -> float:
        return self.devices * self.hbm_gb_per_device


SLICES: dict[str, TpuSlice] = {
    "v6e-1": TpuSlice("v6e-1", "tpu-v6e-slice", "1x1", 1, 1, 1, 32, 918, 1836, 1638),
    "v6e-4": TpuSlice("v6e-4", "tpu-v6e-slice", "2x2", 1, 4, 1, 32, 918, 1836, 1638),
    "v6e-8": TpuSlice("v6e-8", "tpu-v6e-slice", "2x4", 1, 8, 1, 32, 918, 1836, 1638),
    "v6e-16": TpuSlice("v6e-16", "tpu-v6e-slice", "4x4", 2, 8, 1, 32, 918, 1836, 1638),
    "v7x-8": TpuSlice("v7x-8", "tpu7x", "2x2x1", 1, 4, 2, 96, 1153.5, 2307, 3207),
    "v7x-16": TpuSlice("v7x-16", "tpu7x", "2x2x2", 2, 4, 2, 96, 1153.5, 2307, 3207),
    "v7x-32": TpuSlice("v7x-32", "tpu7x", "2x2x4", 4, 4, 2, 96, 1153.5, 2307, 3207),
}


# --------------------------------------------------------------------------- #
# 1. Engine arithmetic you can reason about on a laptop                        #
# --------------------------------------------------------------------------- #

def token_buckets(max_num_batched_tokens: int, min_token_size: int = 16,
                  extra: Iterable[int] = ()) -> list[int]:
    """Token buckets vllm-torchtpu precompiles when compile_sizes is unset.

    Mirrors `_get_exponential_token_paddings` + `_get_token_paddings` in
    vllm-torchtpu/src/vllm_torchtpu/platforms/tpu_platform.py: sizes double
    from 16 and the last bucket is exactly `--max-num-batched-tokens`.
    `extra` plays the role of TPU_TOKEN_BUCKET_EXTRA.
    """
    if min_token_size <= 0 or min_token_size & (min_token_size - 1):
        raise ValueError("min_token_size must be a positive power of two")
    sizes, n = [], min_token_size
    while n < max_num_batched_tokens:
        sizes.append(n)
        n *= 2
    sizes.append(max_num_batched_tokens)
    sizes = sorted(set(sizes) | {e for e in extra if 0 < e <= max_num_batched_tokens})
    return sizes


def padded_len(buckets: Sequence[int], n: int) -> int:
    """First bucket >= n (vllm-torchtpu runner/tpu_runner.py `_get_padded_token_len`)."""
    for b in buckets:
        if b >= n:
            return b
    raise ValueError(f"{n} tokens exceeds the largest compiled bucket {buckets[-1]}")


def request_buckets(max_num_seqs: int, min_num_seqs: int = 8) -> list[int]:
    """Request-count paddings (`_get_req_paddings`, MIN_NUM_SEQS = 8)."""
    def nxt(x: int) -> int:
        res = min_num_seqs if x <= min_num_seqs else 1 << (x - 1).bit_length()
        return min(res, max_num_seqs)

    out, n = [], min_num_seqs
    while n <= max_num_seqs and (not out or out[-1] != n):
        out.append(n)
        n = nxt(n + 1)
    return out


def snake_deal(buckets: Sequence[int], ranks: int) -> dict[int, list[int]]:
    """Which local rank compiles which bucket under TPU_PRECOMPILE_PEER_REPLAY=1.

    Mirrors `_patch_vllm_compile_all_ranges` in vllm_torchtpu/__init__.py:
    biggest bucket first, dealt in a snake (0,1,..,R-1,R-1,..,0,...), so rank 0
    starts on the longest compile and a rank whose first range was small gets
    the next one. Every other rank replays the owner's artifact from vLLM's
    compile cache instead of compiling it again.
    """
    order = sorted(buckets, reverse=True)
    owners: dict[int, list[int]] = {r: [] for r in range(ranks)}
    for i, b in enumerate(order):
        turn, pos = divmod(i, ranks)
        owner = pos if turn % 2 == 0 else ranks - 1 - pos
        owners[owner].append(b)
    return owners


_DTYPE_BYTES = {"bf16": 2, "bfloat16": 2, "fp8": 1, "fp8_e4m3": 1, "fp8_e5m2": 1, "int4": 0.5}


def _cdiv(a: int, b: int) -> int:
    return -(-a // b)


def kv_bytes_per_token_per_layer(layout: str, num_kv_heads: int, head_dim: int,
                                 kv_dtype: str = "fp8") -> int:
    """KV bytes one token costs in one layer, per rank, for SGLang-TorchTPU pools.

    `token_major` mirrors TpuFusedMHATokenToKVPool.kv_bytes_per_token_per_layer
    (sglang_tpu/kv_pool.py): K and V heads are fused on one axis that is padded
    up to `kv_packing = 32 // bits` (4 for fp8, 2 for bf16), and head_dim pads
    to 128. `seq_along_lane` mirrors TpuSeqAlongLaneKVPool: the token index
    sits on the 128-lane axis, `num_kv_heads * 2` is never padded and head_dim
    rounds to a sublane tile (8 * kv_packing). At one KV head per rank with fp8
    that is 256 B instead of 512 B, the number quoted in sglang_tpu/envs.py.
    """
    elem = _DTYPE_BYTES[kv_dtype]
    packing = int(32 // (elem * 8))
    if layout == "token_major":
        heads_x2 = _cdiv(num_kv_heads * 2, packing) * packing
        return int(heads_x2 * _cdiv(head_dim, 128) * 128 * elem)
    if layout == "seq_along_lane":
        hd = _cdiv(head_dim, 8 * packing) * 8 * packing
        return int(num_kv_heads * 2 * hd * elem)
    raise ValueError(f"unknown layout {layout!r}")


# --------------------------------------------------------------------------- #
# 2. Models, layouts and the decision table                                    #
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class ModelSpec:
    """What the layout decision needs to know about a checkpoint.

    Parameter counts come from the checkpoint name (e.g. 397B total, 17B
    active). The attention shape fields are inputs you read from the model's
    config.json; the defaults in MODELS below are illustrative, not quoted.
    """
    hf_id: str
    total_params_b: float
    active_params_b: float
    weight_dtype: str = "fp8"
    num_layers: int = 60
    num_kv_heads: int = 8
    head_dim: int = 128
    attention: str = "gqa"        # gqa | mla | hybrid_linear
    has_mtp: bool = False

    @property
    def is_moe(self) -> bool:
        return self.active_params_b < self.total_params_b

    @property
    def weight_gb(self) -> float:
        # llm_d_infrastructure_providers_gke_tpu.md: ~2 GB per billion params
        # in BF16, ~1 GB in FP8.
        return self.total_params_b * _DTYPE_BYTES[self.weight_dtype]


MODELS: dict[str, ModelSpec] = {
    "qwen3.5-397b-a17b-fp8": ModelSpec("Qwen/Qwen3.5-397B-A17B-FP8", 397, 17, "fp8",
                                       attention="hybrid_linear", has_mtp=True),
    "qwen3.5-35b-a3b-fp8": ModelSpec("Qwen/Qwen3.5-35B-A3B-FP8", 35, 3, "fp8",
                                     attention="hybrid_linear", has_mtp=True),
    "qwen3-32b": ModelSpec("Qwen/Qwen3-32B", 32, 32, "bf16"),
    "qwen3-8b": ModelSpec("Qwen/Qwen3-8B", 8, 8, "bf16"),
    "llama-3.3-70b": ModelSpec("meta-llama/Llama-3.3-70B-Instruct", 70, 70, "fp8"),
}


@dataclass(frozen=True)
class ParallelLayout:
    tp: int = 1
    dp: int = 1
    pp: int = 1
    pcp: int = 1
    dcp: int = 1
    ep: bool = False

    @property
    def devices(self) -> int:
        # vllm_torchtpu_user_guide_parallelism.md: an engine group consumes
        # DP * TP * PP * PCP logical devices. DCP reuses the TP ranks.
        return self.dp * self.tp * self.pp * self.pcp

    def vllm_args(self) -> list[str]:
        args = ["--tensor-parallel-size", str(self.tp)]
        if self.dp > 1:
            args += ["--data-parallel-size", str(self.dp)]
        if self.pp > 1:
            args += ["--pipeline-parallel-size", str(self.pp)]
        if self.pcp > 1:
            args += ["--prefill-context-parallel-size", str(self.pcp)]
        if self.dcp > 1:
            args += ["--decode-context-parallel-size", str(self.dcp)]
        if self.ep:
            args.append("--enable-expert-parallel")
        return args

    def short(self) -> str:
        parts = [f"TP={self.tp}"]
        for k in ("dp", "pp", "pcp", "dcp"):
            v = getattr(self, k)
            if v > 1:
                parts.append(f"{k.upper()}={v}")
        if self.ep:
            parts.append("EP")
        return ", ".join(parts)


@dataclass
class LayoutDecision:
    layout: ParallelLayout
    kv_layout: str
    rationale: list[str]


def recommend_layout(model: ModelSpec, slice_name: str, workload: str = "throughput",
                     kv_dtype: str = "fp8") -> LayoutDecision:
    """Encode the parallelism decision table from Part 3.

    workload: throughput | interactive | long_context | prefill_pool | decode_pool
    Rules trace to vllm_torchtpu_user_guide_parallelism.md (DP+EP for large
    MoE, TP=2 inside one v7x chip for latency, PCP/DCP for long context) and
    llm_d_architecture_disaggregation_pd_disaggregation.md (prefill is
    FLOPs-bound, decode is HBM-bandwidth-bound).
    """
    s = SLICES[slice_name]
    why: list[str] = []
    # Leave ~35% of HBM for KV cache, activations and compiled programs.
    usable = 0.65 * s.hbm_gb_total
    if model.weight_gb > usable:
        raise ValueError(
            f"{model.hf_id}: {model.weight_gb:.0f} GB of {model.weight_dtype} weights does not "
            f"fit {slice_name} ({s.hbm_gb_total:.0f} GB HBM, {usable:.0f} GB usable); pick a larger slice")
    why.append(f"weights {model.weight_gb:.0f} GB vs {s.hbm_gb_total:.0f} GB HBM on {s.devices} devices")
    n = s.devices
    if model.is_moe:
        if workload == "interactive" and s.devices_per_chip == 2 and n >= 4:
            lay = ParallelLayout(tp=2, dp=n // 2, ep=True)
            why.append("interactive MoE: TP=2 spans the two cores of one v7x chip, DP+EP across chips")
        elif workload in ("long_context", "prefill_pool"):
            tp = 2 if n >= 8 else 1
            lay = ParallelLayout(tp=tp, pcp=n // tp, ep=True)
            why.append("long prompts: PCP splits each prefill chunk across ranks to cut TTFT")
        else:
            lay = ParallelLayout(tp=1, dp=n, ep=True)
            why.append("throughput MoE: DP attention stays chip-local, EP shards experts over the slice")
    else:
        # Smallest power-of-two TP whose weight shard leaves room for KV.
        tp = 1
        while model.weight_gb / tp > 0.65 * s.hbm_gb_per_device and tp < n:
            tp *= 2
        if workload in ("long_context", "prefill_pool") and n // tp >= 2:
            lay = ParallelLayout(tp=tp, pcp=n // tp)
            why.append(f"dense: TP={tp} fits the weights, PCP={n // tp} splits long prefills")
        elif workload == "decode_pool" or workload == "throughput":
            lay = ParallelLayout(tp=tp, dp=n // tp)
            why.append(f"dense: TP={tp} fits the weights, DP={n // tp} replicas for throughput")
        else:
            lay = ParallelLayout(tp=n)
            why.append(f"dense interactive: TP={n} aggregates HBM bandwidth for one stream")
    heads_per_rank = max(1, model.num_kv_heads // lay.tp)
    tm = kv_bytes_per_token_per_layer("token_major", heads_per_rank, model.head_dim, kv_dtype)
    sal = kv_bytes_per_token_per_layer("seq_along_lane", heads_per_rank, model.head_dim, kv_dtype)
    if sal < tm:
        kv = "seq_along_lane"
        why.append(f"{heads_per_rank} KV head/rank in {kv_dtype}: SEQ_ALONG_LANE {sal} B vs token-major {tm} B per token per layer")
    else:
        kv = "token_major"
        why.append(f"{heads_per_rank} KV heads/rank: both layouts cost {tm} B, keep the default token-major pool")
    return LayoutDecision(lay, kv, why)


# --------------------------------------------------------------------------- #
# 3. Prefill vs decode: a first-order roofline                                  #
# --------------------------------------------------------------------------- #

@dataclass
class PhaseEstimate:
    phase: str
    flops: float
    bytes: float
    intensity: float
    ridge: float
    bound: str
    step_ms: float


def phase_roofline(model: ModelSpec, slice_name: str, layout: ParallelLayout,
                   phase: str, batch: int, context: int, chunk_tokens: int = 2048,
                   kv_dtype: str = "fp8") -> PhaseEstimate:
    """Per-device FLOPs vs bytes for one prefill chunk or one decode step.

    This is a whiteboard model (2 * active params FLOPs per token; weights
    plus the KV read for bytes), not a benchmark. It is enough to show why
    llm-d calls prefill FLOPs-bound and decode HBM-bandwidth-bound.
    """
    s = SLICES[slice_name]
    n = layout.devices
    tflops = s.fp8_tflops_per_device if model.weight_dtype == "fp8" else s.bf16_tflops_per_device
    peak_flops = tflops * 1e12
    bw = s.hbm_gbps_per_device * 1e9
    weight_bytes = model.weight_gb * 1e9 / n
    kv_tok = kv_bytes_per_token_per_layer("token_major", max(1, model.num_kv_heads // layout.tp),
                                          model.head_dim, kv_dtype) * model.num_layers
    if phase == "prefill":
        tokens = chunk_tokens / max(1, layout.pcp)
        flops = 2 * model.active_params_b * 1e9 * tokens / max(1, layout.tp)
        bytes_ = weight_bytes + tokens * kv_tok
    elif phase == "decode":
        tokens = batch / max(1, layout.dp)
        flops = 2 * model.active_params_b * 1e9 * tokens / max(1, layout.tp)
        bytes_ = weight_bytes + tokens * context * kv_tok
    else:
        raise ValueError(phase)
    intensity = flops / bytes_
    ridge = peak_flops / bw
    step = max(flops / peak_flops, bytes_ / bw) * 1e3
    return PhaseEstimate(phase, flops, bytes_, intensity, ridge,
                         "compute" if intensity >= ridge else "memory", step)


def crossover_tokens(model: ModelSpec, slice_name: str, layout: ParallelLayout) -> float:
    """Tokens per device per step at which a step stops being weight-bandwidth-bound.

    Solves 2 * active * t / tp = ridge * weight_bytes_per_device for t (KV
    traffic ignored). Dense models cross over after a few hundred tokens; a
    sparse MoE needs (total / active) times more, because every step still
    streams the whole expert shard while only `active` parameters do work.
    """
    s = SLICES[slice_name]
    tflops = s.fp8_tflops_per_device if model.weight_dtype == "fp8" else s.bf16_tflops_per_device
    ridge = tflops * 1e12 / (s.hbm_gbps_per_device * 1e9)
    weight_bytes = model.weight_gb * 1e9 / layout.devices
    return ridge * weight_bytes / (2 * model.active_params_b * 1e9 / layout.tp)


# --------------------------------------------------------------------------- #
# 4. Serving profiles A-D                                                      #
# --------------------------------------------------------------------------- #

class ProfileError(ValueError):
    """A profile combines settings the engine would refuse at startup."""


@dataclass
class ServingProfile:
    name: str
    engine: str                       # vllm | sglang
    role: str                         # unified | prefill | decode
    model: str
    layout: ParallelLayout
    env: dict[str, str] = field(default_factory=dict)
    args: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def command(self) -> list[str]:
        if self.engine == "vllm":
            return ["vllm", "serve", self.model, *self.args]
        return ["python", "-m", "sglang.launch_server", "--model-path", self.model, *self.args]

    def to_shell(self) -> str:
        lines = [f"# {self.name} ({self.engine}, {self.role}, {self.layout.short()})"]
        lines += [f"export {k}={shlex.quote(v)}" for k, v in self.env.items()]
        cmd = self.command()
        head = 3 if self.engine == "vllm" else 5          # "vllm serve MODEL" / "python -m ... --model-path MODEL"
        parts, i = [" ".join(cmd[:head])], head
        while i < len(cmd):
            tok, j = cmd[i], i + 1
            while j < len(cmd) and not cmd[j].startswith("--"):
                j += 1                                     # flags like --tpu-compile-bs take several values
            parts.append(" ".join([tok, *(shlex.quote(v) for v in cmd[i + 1:j])]))
            i = j
        lines.append(" \\\n  ".join(parts))
        return "\n".join(lines)

    def arg(self, flag: str) -> str | None:
        if flag in self.args:
            i = self.args.index(flag)
            if i + 1 < len(self.args) and not self.args[i + 1].startswith("--"):
                return self.args[i + 1]
            return ""
        return None

    def validate(self, slice_name: str | None = None) -> list[str]:
        """Return the problems the engine would reject at startup (empty = OK)."""
        p: list[str] = []
        e = self.env
        on = lambda k: e.get(k, "0").lower() in ("1", "true", "yes", "on")  # noqa: E731
        if slice_name:
            s = SLICES[slice_name]
            if self.layout.devices > s.devices:
                p.append(f"layout needs {self.layout.devices} devices, {slice_name} has {s.devices}")
            if s.devices % self.layout.devices:
                p.append(f"{self.layout.devices} devices does not divide {s.devices}")
        if self.engine == "vllm":
            # envs.py: peer replay only has an effect with parallel precompile and
            # the compile cache enabled.
            if on("TPU_PRECOMPILE_PEER_REPLAY") and not on("TPU_PARALLEL_PRECOMPILE"):
                p.append("TPU_PRECOMPILE_PEER_REPLAY requires TPU_PARALLEL_PRECOMPILE=1")
            if on("TPU_PRECOMPILE_PEER_REPLAY") and on("VLLM_DISABLE_COMPILE_CACHE"):
                p.append("TPU_PRECOMPILE_PEER_REPLAY needs vLLM's compile cache (VLLM_DISABLE_COMPILE_CACHE=1 set)")
            if e.get("MOE_FUSED_EP_KERNEL_IMPL") not in (None, "v1", "v2", "adaptive"):
                p.append("MOE_FUSED_EP_KERNEL_IMPL must be v1, v2 or adaptive")
            # envs.py env_with_choices: the docs table says `host`/`tcp`, the code
            # accepts controller|store and zmq|raiden.
            if e.get("TPU_RAIDEN_RESHARD_IMPL", "controller") not in ("controller", "store"):
                p.append("TPU_RAIDEN_RESHARD_IMPL must be controller or store")
            if e.get("TPU_KV_RESHARD_TRANSPORT", "zmq") not in ("zmq", "raiden"):
                p.append("TPU_KV_RESHARD_TRANSPORT must be zmq or raiden")
            spec = self.arg("--speculative-config")
            if on("VLLM_TPU_FUSED_DRAFT_LOOP"):
                cfg = json.loads(spec) if spec else {}
                if cfg.get("method") != "mtp" or int(cfg.get("num_speculative_tokens", 0)) < 2:
                    p.append("VLLM_TPU_FUSED_DRAFT_LOOP applies to method=mtp with num_speculative_tokens >= 2")
            kvt = self.arg("--kv-transfer-config")
            if kvt is not None:
                cfg = json.loads(kvt)
                if cfg.get("kv_role") not in ("kv_producer", "kv_consumer", "kv_both"):
                    p.append(f"kv_role {cfg.get('kv_role')!r} is not kv_producer/kv_consumer/kv_both")
                names = [cfg.get("kv_connector")] + [
                    c.get("kv_connector") for c in cfg.get("kv_connector_extra_config", {}).get("connectors", [])]
                if any(n and "Raiden" in n and n != n.replace("Tpu", "TPU") for n in names):
                    p.append("connector class is TPURaidenConnector (TpuRaidenConnector does not exist)")
                if "TPURaidenConnector" in names and not on("TPU_USE_RAIDEN_KV_CACHE_MANAGER"):
                    p.append("TPURaidenConnector needs TPU_USE_RAIDEN_KV_CACHE_MANAGER=1")
            if on("VLLM_TPU_BLOCK_MAJOR_KV") and kvt is None:
                p.append("VLLM_TPU_BLOCK_MAJOR_KV only pays off with a Raiden transfer/offload connector")
        else:
            backend = self.arg("--attention-backend") or "pallas_tpu_rpa_v3"
            page = int(self.arg("--page-size") or 64)
            spec_algo = self.arg("--speculative-algorithm")
            # sglang_tpu/attention_pallas_rpa_batched.py: SEQ_ALONG_LANE is read by
            # the batched RPA kernel and needs a page size of at least 256.
            if on("SGLANG_TPU_USE_SEQ_ALONG_LANE_KV"):
                if backend != "pallas_tpu_rpa_batched":
                    p.append("SGLANG_TPU_USE_SEQ_ALONG_LANE_KV needs --attention-backend pallas_tpu_rpa_batched")
                if page < 256:
                    p.append("SGLANG_TPU_USE_SEQ_ALONG_LANE_KV needs --page-size >= 256")
            # sglang_tpu/tpu_platform.py `_check_block_major_supported`.
            if on("SGLANG_TPU_USE_BLOCK_MAJOR_KV"):
                if backend != "pallas_tpu_rpa_v3":
                    p.append("SGLANG_TPU_USE_BLOCK_MAJOR_KV requires pallas_tpu_rpa_v3")
                if spec_algo:
                    p.append("SGLANG_TPU_USE_BLOCK_MAJOR_KV does not support speculative decoding")
                mode = self.arg("--disaggregation-mode")
                if mode and self.arg("--disaggregation-transfer-backend") != "raiden":
                    p.append("SGLANG_TPU_USE_BLOCK_MAJOR_KV supports P/D over raiden only")
            if on("SGLANG_TPU_USE_SEQ_ALONG_LANE_KV") and on("SGLANG_TPU_USE_BLOCK_MAJOR_KV"):
                p.append("pick one KV layout: SEQ_ALONG_LANE or block-major")
            if self.arg("--disaggregation-transfer-backend") not in (None, "raiden", "tpu", "nixl", "mooncake"):
                p.append("unexpected --disaggregation-transfer-backend")
            if self.arg("--hicache-io-backend") not in (None, "raiden", "torch_tpu"):
                p.append("--hicache-io-backend on TPU is raiden or torch_tpu")
            if e.get("SGLANG_PLATFORM") not in (None, "tpu", "tpu_oot"):
                p.append("SGLANG_PLATFORM must be tpu or tpu_oot")
        return p


class TpuServingProfileBuilder:
    """Build validated launch profiles for vllm-torchtpu and sglang-torchtpu.

    Profile A  single host, dense or MoE, fast cold start
    Profile B  long context: SEQ_ALONG_LANE fp8 KV (SGLang) / PCP (vLLM)
    Profile C  speculative decoding: DFlash or fused MTP
    Profile D  disaggregated prefill/decode over TPU Sync (Raiden) + host offload
    """

    def __init__(self, engine: str = "vllm", slice_name: str = "v7x-8",
                 model: ModelSpec | str = "qwen3.5-397b-a17b-fp8",
                 cache_root: str = "/cache", max_model_len: int = 16384):
        if engine not in ("vllm", "sglang"):
            raise ValueError("engine must be vllm or sglang")
        self.engine = engine
        self.slice_name = slice_name
        self.slice = SLICES[slice_name]
        self.model = MODELS[model] if isinstance(model, str) else model
        self.cache_root = cache_root
        self.max_model_len = max_model_len

    # -- helpers -------------------------------------------------------------
    def _finish(self, prof: ServingProfile, slice_name: str | None = None) -> ServingProfile:
        problems = prof.validate(slice_name or self.slice_name)
        if problems:
            raise ProfileError(f"{prof.name}: " + "; ".join(problems))
        return prof

    def _cache_env(self) -> dict[str, str]:
        # vllm_torchtpu_user_guide_compilation_cache.md: Tier-3 PJRT binaries vs
        # vLLM's Python-level artifacts are separate roots.
        if self.engine == "vllm":
            return {
                "TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT": f"{self.cache_root}/torch_tpu",
                "VLLM_CACHE_ROOT": f"{self.cache_root}/vllm",
            }
        return {"TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT": f"{self.cache_root}/torch_tpu",
                "SGLANG_PLATFORM": "tpu_oot"}

    # -- Profile A -------------------------------------------------------------
    def profile_a(self, workload: str = "throughput", max_num_batched_tokens: int = 1024,
                  max_num_seqs: int = 64) -> ServingProfile:
        dec = recommend_layout(self.model, self.slice_name, workload)
        env = self._cache_env()
        if self.engine == "vllm":
            env.update({"TPU_PARALLEL_PRECOMPILE": "1", "TPU_PRECOMPILE_PEER_REPLAY": "1"})
            if self.model.is_moe:
                # Fused EP MoE v2: top-k, dispatch, GMMs and combine in one SPMD
                # Pallas program (vllm_torchtpu_user_guide_parallelism.md).
                env.update({"USE_MOE_FUSED_EP_KERNEL": "1", "MOE_FUSED_EP_KERNEL_IMPL": "v2"})
            args = dec.layout.vllm_args() + [
                "--kv-cache-dtype", "fp8", "--max-model-len", str(self.max_model_len),
                "--max-num-batched-tokens", str(max_num_batched_tokens),
                "--max-num-seqs", str(max_num_seqs), "--async-scheduling"]
            if self.model.weight_dtype == "fp8":
                args += ["--quantization", "fp8"]
        else:
            args = self._sglang_layout_args(dec.layout) + [
                "--attention-backend", "pallas_tpu_rpa_v3", "--page-size", "64",
                "--kv-cache-dtype", "fp8_e4m3", "--enable-torch-compile",
                "--tpu-compile-tokens", "128", "256", "512", "1024", "2048", "4096",
                "--tpu-compile-bs", "1", "2", "4", "8", "16", "32", "64"]
        prof = ServingProfile("Profile A: single host, fast cold start", self.engine, "unified",
                              self.model.hf_id, dec.layout, env, args, dec.rationale)
        return self._finish(prof)

    def _sglang_layout_args(self, lay: ParallelLayout) -> list[str]:
        # SGLang counts TP over the whole engine; DP attention splits it.
        n = lay.devices
        args = ["--tp-size", str(n)]
        if lay.dp > 1:
            args += ["--dp-size", str(lay.dp), "--enable-dp-attention"]
        if lay.ep:
            args += ["--ep-size", str(n)]
        return args

    # -- Profile B -------------------------------------------------------------
    def profile_b(self, context_len: int = 262144) -> ServingProfile:
        env = self._cache_env()
        if self.engine == "sglang":
            # sglang-torchtpu benchmark/tpu/recipe/configs/muse_spark/agentic.py
            # `_FP8_1M_KV`: fp8 SEQ_ALONG_LANE pool, page 256, batched RPA.
            lay = ParallelLayout(tp=self.slice.devices)
            env["SGLANG_TPU_USE_SEQ_ALONG_LANE_KV"] = "1"
            args = ["--tp-size", str(lay.tp), "--attention-backend", "pallas_tpu_rpa_batched",
                    "--page-size", "256", "--kv-cache-dtype", "fp8_e4m3",
                    "--context-length", str(context_len), "--enable-torch-compile",
                    "--tpu-compile-tokens", "1024", "2048", "4096"]
            notes = ["SEQ_ALONG_LANE: 256 B/token/layer vs 512 B at 1 KV head per rank in fp8"]
        else:
            dec = recommend_layout(self.model, self.slice_name, "long_context")
            lay = dec.layout
            args = lay.vllm_args() + ["--kv-cache-dtype", "fp8",
                                      "--max-model-len", str(context_len),
                                      "--attention-backend", "CUSTOM", "--block-size", "256"]
            env["TPU_PCP_TOPOLOGY_AWARE_MESH"] = "1"   # default on; stated for the reader
            notes = dec.rationale
        prof = ServingProfile("Profile B: long context", self.engine, "unified",
                              self.model.hf_id, lay, env, args, notes)
        return self._finish(prof)

    # -- Profile C -------------------------------------------------------------
    def profile_c(self, method: str = "dflash", draft_model: str | None = None,
                  num_speculative_tokens: int | None = None) -> ServingProfile:
        dec = recommend_layout(self.model, self.slice_name, "interactive")
        env = self._cache_env()
        method = method.lower()
        if self.engine == "vllm":
            # vllm_torchtpu_user_guide_speculative_decoding.md methods:
            # eagle3, mtp, dflash, dspark, ngram, suffix.
            k = num_speculative_tokens or {"dflash": 15, "dspark": 7, "mtp": 3}.get(method, 3)
            cfg: dict[str, Any] = {"method": method, "num_speculative_tokens": k}
            if method in ("dflash", "dspark", "eagle3"):
                cfg["model"] = draft_model or "z-lab/Qwen3-8B-DFlash-b16"
            if method == "mtp" and k >= 2:
                # envs.py: runs MTP draft steps 1..K-1 as one compiled program.
                env["VLLM_TPU_FUSED_DRAFT_LOOP"] = "1"
                if dec.layout.dp > 1 and dec.layout.ep:
                    dec.rationale.append("note: under EP-DP lockstep the MTP draft still takes the "
                                         "per-step loop (envs.py TODO), so the fused loop helps TP layouts")
            args = dec.layout.vllm_args() + ["--kv-cache-dtype", "fp8",
                                             "--max-model-len", str(self.max_model_len),
                                             "--speculative-config", json.dumps(cfg, separators=(",", ":"))]
        else:
            algo = {"dflash": "DFLASH", "dspark": "DSPARK", "eagle3": "EAGLE3", "mtp": "NEXTN"}[method]
            # sglang_tpu/envs.py: host padding is unconditional; this flag (default
            # on) routes speculative batches to the experimental spec worker.
            env["SGLANG_TPU_HOST_PADDING_NO_D2H"] = "1"
            args = self._sglang_layout_args(dec.layout) + [
                "--speculative-algorithm", algo,
                "--speculative-num-draft-tokens", str(num_speculative_tokens or 8),
                "--attention-backend", "pallas_tpu_rpa_v3", "--enable-torch-compile"]
            if algo != "NEXTN":
                args += ["--speculative-draft-model-path", draft_model or "<draft-checkpoint>"]
        prof = ServingProfile(f"Profile C: speculative decoding ({method})", self.engine, "unified",
                              self.model.hf_id, dec.layout, env, args, dec.rationale)
        return self._finish(prof)

    # -- Profile D -------------------------------------------------------------
    def profile_d(self, controller: str = "raiden-controller:50055",
                  host_offload_gib: int = 64, block_size: int = 256,
                  prefill: ParallelLayout | None = None,
                  decode: ParallelLayout | None = None) -> tuple[ServingProfile, ServingProfile]:
        """Asymmetric P/D: prefill PCP=4,TP=2 (kv_producer) -> decode DP=8,TP=1 (kv_consumer).

        The layouts are the example in the vLLM-TorchTPU launch post. Connector
        names and module paths are the ones registered in
        vllm_torchtpu/platforms/tpu_platform.py (`_register_tpu_kv_connectors`).
        """
        prefill = prefill or ParallelLayout(tp=2, pcp=4, ep=self.model.is_moe)
        decode = decode or ParallelLayout(tp=1, dp=8, ep=self.model.is_moe)
        if self.engine == "sglang":
            return self._profile_d_sglang(prefill, decode)
        common_env = {
            **self._cache_env(),
            "TPU_USE_RAIDEN_KV_CACHE_MANAGER": "1",
            "TPU_RAIDEN_CONTROLLER_ADDRESS": controller,
            "TPU_RAIDEN_RESHARD_IMPL": "controller",
            "TPU_KV_RESHARD_TRANSPORT": "raiden",
            "TPU_RAIDEN_TRANSFER_PARALLELISM": "8",
            "VLLM_TPU_BLOCK_MAJOR_KV": "1",
            # Block hashes must match across engines (llm-d TPU7x P/D overlay).
            "PYTHONHASHSEED": "0",
        }
        if self.model.attention == "hybrid_linear":
            common_env.update({"TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL": "1",
                               "TPU_RAIDEN_QWEN35_ADMISSION": "1"})
        raiden = {"kv_connector": "TPURaidenConnector",
                  "kv_connector_module_path": "vllm_torchtpu.distributed.kv_transfer.tpu_connector"}
        offload = {"kv_connector": "TPURaidenOffloadingConnector",
                   "kv_connector_module_path": "vllm_torchtpu.offload.raiden_connector",
                   "kv_role": "kv_both",
                   "kv_connector_extra_config": {"cpu_bytes_to_use": host_offload_gib * 2**30}}
        # Prefill: TPUMultiConnector lists both children explicitly
        # (examples/disagg/launch_qwen35_p4d2_v2_baseline.sh order).
        p_kv = {"kv_connector": "TPUMultiConnector",
                "kv_connector_module_path": "vllm_torchtpu.distributed.kv_transfer.tpu_multi_connector",
                "kv_role": "kv_producer",
                "kv_connector_extra_config": {"connectors": [
                    {**raiden, "kv_role": "kv_producer"}, offload]}}
        d_kv = {**raiden, "kv_role": "kv_consumer"}
        common_args = ["--kv-cache-dtype", "fp8", "--block-size", str(block_size),
                       "--max-model-len", str(self.max_model_len),
                       "--attention-backend", "CUSTOM", "--enable-prefix-caching"]
        pf = ServingProfile(
            "Profile D: prefill (kv_producer)", "vllm", "prefill", self.model.hf_id, prefill,
            {**common_env, "TPU_RAIDEN_JOB_NAME": "prefill", "TPU_RAIDEN_ENGINE_ID": "0"},
            prefill.vllm_args() + common_args + ["--port", "8000",
                                                 "--kv-transfer-config", json.dumps(p_kv, separators=(",", ":"))],
            ["compute-bound prefill: PCP splits each chunk, host DRAM tier keeps old prefixes"])
        dc = ServingProfile(
            "Profile D: decode (kv_consumer)", "vllm", "decode", self.model.hf_id, decode,
            {**common_env, "TPU_RAIDEN_JOB_NAME": "decode", "TPU_RAIDEN_ENGINE_ID": "0"},
            decode.vllm_args() + common_args + ["--port", "8200",
                                                "--kv-transfer-config", json.dumps(d_kv, separators=(",", ":"))],
            ["bandwidth-bound decode: DP attention, KV resharded in flight from the prefill layout"])
        return self._finish(pf), self._finish(dc)

    def _profile_d_sglang(self, prefill: ParallelLayout, decode: ParallelLayout):
        # SGLang's own P/D recipe (benchmark/tpu/recipe/configs/muse_spark/agentic.py)
        # runs the opposite shape to the vLLM example: a DP-attention prefill
        # (attention TP=1, as the Raiden pipeline producer needs) into a TP=8 decode.
        n = self.slice.devices
        prefill = ParallelLayout(tp=1, dp=n, ep=self.model.is_moe)
        decode = ParallelLayout(tp=n)
        env = self._cache_env()
        # Block-major puts every layer of a page in one HBM row (one DMA per page),
        # but tpu_platform.py refuses it for hybrid linear-attention models.
        if self.model.attention != "hybrid_linear":
            env["SGLANG_TPU_USE_BLOCK_MAJOR_KV"] = "1"
        common = ["--attention-backend", "pallas_tpu_rpa_v3", "--page-size", "64",
                  "--kv-cache-dtype", "fp8_e4m3", "--disaggregation-transfer-backend", "raiden",
                  "--enable-hierarchical-cache", "--hicache-io-backend", "raiden",
                  "--hicache-write-policy", "write_back", "--enable-torch-compile"]
        pf = ServingProfile("Profile D: prefill", "sglang", "prefill", self.model.hf_id, prefill, dict(env),
                            [*self._sglang_layout_args(prefill), "--disaggregation-mode", "prefill",
                             "--disaggregation-bootstrap-port", "8998", *common],
                            ["consumer-pull: decode pulls chunk i while chunk i+1 computes"])
        dc = ServingProfile("Profile D: decode", "sglang", "decode", self.model.hf_id, decode, dict(env),
                            ["--tp-size", str(decode.devices), "--disaggregation-mode", "decode", *common],
                            ["pages the decode already holds in its radix cache are never sent"])
        return self._finish(pf), self._finish(dc)

    def build_all(self) -> list[ServingProfile]:
        out = [self.profile_a(), self.profile_b(),
               self.profile_c("mtp" if self.model.has_mtp else "dflash")]
        out.extend(self.profile_d())
        return out


# --------------------------------------------------------------------------- #
# 5. Multi-turn agentic client                                                 #
# --------------------------------------------------------------------------- #

@dataclass
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]
    fn: Callable[..., Any]

    def openai(self) -> dict[str, Any]:
        return {"type": "function", "function": {"name": self.name, "description": self.description,
                                                 "parameters": self.parameters}}


@dataclass
class RequestMetrics:
    turn: int
    kind: str                 # tool_call | answer | json
    ttft_ms: float
    tpot_ms: float
    e2e_ms: float
    prompt_tokens: int
    cached_tokens: int
    completion_tokens: int


@dataclass
class ChatResult:
    content: str
    tool_calls: list[dict[str, Any]]
    metrics: RequestMetrics
    finish_reason: str | None


def default_planner_tools() -> list[ToolSpec]:
    """Tools backed by this module, so the agent plans real TPU deployments."""
    def lookup_tpu_slice(slice: str = "v7x-8") -> dict[str, Any]:
        s = SLICES[slice]
        return {"slice": s.name, "devices": s.devices, "hbm_gb_total": s.hbm_gb_total,
                "accelerator": s.accelerator, "topology": s.topology, "hosts": s.hosts}

    def kv_bytes_per_token(layout: str = "seq_along_lane", num_kv_heads_per_rank: int = 1,
                           head_dim: int = 128, kv_dtype: str = "fp8") -> dict[str, Any]:
        return {"kv_layout": layout, "bytes_per_token_per_layer":
                kv_bytes_per_token_per_layer(layout, num_kv_heads_per_rank, head_dim, kv_dtype)}

    def recommend_parallelism(model: str = "qwen3.5-397b-a17b-fp8", slice: str = "v7x-8",
                              workload: str = "throughput") -> dict[str, Any]:
        d = recommend_layout(MODELS[model], slice, workload)
        return {"layout": d.layout.short(), "kv_layout": d.kv_layout, "why": d.rationale}

    S = lambda **props: {"type": "object", "properties": props, "required": []}  # noqa: E731
    return [
        ToolSpec("lookup_tpu_slice", "Return device count and HBM for a TPU slice.",
                 S(slice={"type": "string", "enum": list(SLICES), "default": "v7x-8"}), lookup_tpu_slice),
        ToolSpec("kv_bytes_per_token", "KV bytes per token per layer for a KV pool layout.",
                 S(layout={"type": "string", "enum": ["token_major", "seq_along_lane"], "default": "seq_along_lane"},
                   num_kv_heads_per_rank={"type": "integer", "default": 1},
                   head_dim={"type": "integer", "default": 128},
                   kv_dtype={"type": "string", "enum": ["fp8", "bf16"], "default": "fp8"}),
                 kv_bytes_per_token),
        ToolSpec("recommend_parallelism", "Recommend TP/DP/EP/PCP for a model on a slice.",
                 S(model={"type": "string", "enum": list(MODELS), "default": "qwen3.5-397b-a17b-fp8"},
                   slice={"type": "string", "enum": list(SLICES), "default": "v7x-8"},
                   workload={"type": "string", "default": "throughput"}),
                 recommend_parallelism),
    ]


PLAN_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "slice": {"type": "string"},
        "layout": {"type": "string"},
        "kv_layout": {"type": "string", "enum": ["token_major", "seq_along_lane"]},
        "bytes_per_token_per_layer": {"type": "integer"},
        "speculative_method": {"type": "string"},
    },
    "required": ["slice", "layout", "kv_layout", "bytes_per_token_per_layer"],
    "additionalProperties": False,
}


def validate_json_schema(obj: Any, schema: dict[str, Any], path: str = "$") -> list[str]:
    """Small JSON Schema subset (type, enum, required, properties, items)."""
    errs: list[str] = []
    t = schema.get("type")
    py = {"object": dict, "array": list, "string": str, "integer": int, "number": (int, float),
          "boolean": bool, "null": type(None)}
    if t and not isinstance(obj, py[t]) or (t in ("integer", "number") and isinstance(obj, bool)):
        return [f"{path}: expected {t}, got {type(obj).__name__}"]
    if "enum" in schema and obj not in schema["enum"]:
        errs.append(f"{path}: {obj!r} not in {schema['enum']}")
    if t == "object":
        for k in schema.get("required", []):
            if k not in obj:
                errs.append(f"{path}: missing required {k!r}")
        props = schema.get("properties", {})
        for k, v in obj.items():
            if k in props:
                errs += validate_json_schema(v, props[k], f"{path}.{k}")
            elif schema.get("additionalProperties") is False:
                errs.append(f"{path}: unexpected property {k!r}")
    if t == "array" and "items" in schema:
        for i, v in enumerate(obj):
            errs += validate_json_schema(v, schema["items"], f"{path}[{i}]")
    return errs


class MultiTurnAgenticClient:
    """Drive /v1/chat/completions the way an agent does, and time every request.

    Each request streams (SSE), so TTFT is the wall time to the first content
    or tool-call delta and TPOT is (t_last - t_first) / (tokens - 1). Every
    request carries the llm-d 1.0 EPP headers from
    llm_d_api_reference_epp_http_headers.md. `cached_tokens` comes from
    `usage.prompt_tokens_details` (vLLM: --enable-prompt-tokens-details).
    """

    def __init__(self, base_url: str, model: str, tools: list[ToolSpec] | None = None,
                 system_prompt: str | None = None, objective: str = "interactive-agent",
                 fairness_id: str = "agent-session-1", slo_ttft_ms: int | None = 2000,
                 slo_tpot_ms: int | None = 50, timeout_s: float = 120.0,
                 extra_headers: dict[str, str] | None = None):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.tools = {t.name: t for t in (tools if tools is not None else default_planner_tools())}
        self.objective, self.fairness_id = objective, fairness_id
        self.slo_ttft_ms, self.slo_tpot_ms = slo_ttft_ms, slo_tpot_ms
        self.timeout_s = timeout_s
        self.extra_headers = extra_headers or {}
        self.messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt or (
            "You are a TPU serving capacity planner. Use the tools to look up slices, KV layouts "
            "and parallelism before answering. Answer briefly.")}]
        self.metrics: list[RequestMetrics] = []
        self._turn = 0

    def routing_headers(self) -> dict[str, str]:
        h = {"x-llm-d-inference-objective": self.objective,
             "x-llm-d-inference-fairness-id": self.fairness_id}
        if self.slo_ttft_ms is not None:
            h["x-llm-d-slo-ttft-ms"] = str(self.slo_ttft_ms)
        if self.slo_tpot_ms is not None:
            h["x-llm-d-slo-tpot-ms"] = str(self.slo_tpot_ms)
        return {**h, **self.extra_headers}

    def chat(self, messages: list[dict[str, Any]], tool_choice: str = "auto",
             response_format: dict[str, Any] | None = None, max_tokens: int = 256,
             kind: str = "answer") -> ChatResult:
        body: dict[str, Any] = {"model": self.model, "messages": messages, "max_tokens": max_tokens,
                                "temperature": 0, "stream": True,
                                "stream_options": {"include_usage": True}}
        if self.tools:
            # Send the same tool list on every request, even when tools are off
            # (tool_choice="none"): the chat template renders tools near the top
            # of the prompt, so changing them would break the cached prefix.
            body["tools"] = [t.openai() for t in self.tools.values()]
            body["tool_choice"] = tool_choice
        if response_format:
            body["response_format"] = response_format
        req = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions", data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json", "Accept": "text/event-stream",
                     **self.routing_headers()}, method="POST")
        t0 = time.perf_counter()
        t_first = t_last = None
        n_tok = 0
        content: list[str] = []
        calls: dict[int, dict[str, Any]] = {}
        usage: dict[str, Any] = {}
        finish = None
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            for raw in resp:
                line = raw.decode().strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                chunk = json.loads(data)
                if chunk.get("usage"):
                    usage = chunk["usage"]
                for ch in chunk.get("choices", []):
                    delta = ch.get("delta", {})
                    finish = ch.get("finish_reason") or finish
                    got = False
                    if delta.get("content"):
                        content.append(delta["content"])
                        got = True
                    for tc in delta.get("tool_calls") or []:
                        slot = calls.setdefault(tc.get("index", 0),
                                                {"id": "", "type": "function",
                                                 "function": {"name": "", "arguments": ""}})
                        slot["id"] = tc.get("id") or slot["id"]
                        fn = tc.get("function", {})
                        slot["function"]["name"] += fn.get("name") or ""
                        slot["function"]["arguments"] += fn.get("arguments") or ""
                        got = True
                    if got:
                        now = time.perf_counter()
                        t_first = t_first or now
                        t_last = now
                        n_tok += 1
        t_end = time.perf_counter()
        n_out = int(usage.get("completion_tokens") or n_tok)
        ttft = ((t_first or t_end) - t0) * 1e3
        tpot = ((t_last - t_first) * 1e3 / (n_tok - 1)) if (t_first and n_tok > 1) else 0.0
        cached = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
        m = RequestMetrics(self._turn, kind, ttft, tpot, (t_end - t0) * 1e3,
                           int(usage.get("prompt_tokens") or 0), cached, n_out)
        self.metrics.append(m)
        return ChatResult("".join(content), [calls[i] for i in sorted(calls)], m, finish)

    def run_turn(self, user_message: str, response_format: dict[str, Any] | None = None,
                 max_tool_rounds: int = 3) -> ChatResult:
        """One user turn: call tools until the model answers (or the JSON plan arrives)."""
        self._turn += 1
        self.messages.append({"role": "user", "content": user_message})
        for _ in range(max_tool_rounds + 1):
            res = self.chat(self.messages, tool_choice="none" if response_format else "auto",
                            response_format=response_format,
                            kind="json" if response_format else "answer")
            if res.tool_calls:
                res.metrics.kind = "tool_call"
                self.messages.append({"role": "assistant", "content": res.content or None,
                                      "tool_calls": res.tool_calls})
                for call in res.tool_calls:
                    tool = self.tools[call["function"]["name"]]
                    args = json.loads(call["function"]["arguments"] or "{}")
                    out = tool.fn(**args)
                    self.messages.append({"role": "tool", "tool_call_id": call["id"],
                                          "content": json.dumps(out)})
                continue
            self.messages.append({"role": "assistant", "content": res.content})
            return res
        raise RuntimeError("tool loop did not converge")

    def run_planning_workflow(self, slice_name: str = "v7x-8",
                              model_key: str = "qwen3.5-397b-a17b-fp8") -> dict[str, Any]:
        """Five turns: three tool-using questions, one follow-up, one JSON plan."""
        turns = [
            f"Use lookup_tpu_slice: how many devices and how much HBM does {slice_name} have?",
            f"Use recommend_parallelism for {model_key} on {slice_name} for throughput.",
            "Use kv_bytes_per_token: what does SEQ_ALONG_LANE cost at 1 fp8 KV head per rank?",
            "Which speculative method would you try first for this model, and why?",
        ]
        for t in turns:
            self.run_turn(t)
        rf = {"type": "json_schema", "json_schema": {"name": "tpu_serving_plan", "schema": PLAN_SCHEMA,
                                                     "strict": True}}
        final = self.run_turn("Return the final plan as JSON matching the schema.", response_format=rf)
        plan = json.loads(final.content)
        errors = validate_json_schema(plan, PLAN_SCHEMA)
        first = {}
        for m in self.metrics:
            first.setdefault(m.turn, m)
        t1 = first[1].ttft_ms
        speedups = {t: (t1 / m.ttft_ms if m.ttft_ms else float("inf")) for t, m in first.items()}
        return {"plan": plan, "schema_errors": errors, "metrics": self.metrics,
                "first_request_ttft_speedup": speedups}

    @staticmethod
    def format_metrics(metrics: list[RequestMetrics]) -> str:
        rows = ["turn  kind        TTFT ms  TPOT ms   E2E ms  prompt  cached  hit%",
                "----  ----------  -------  -------  -------  ------  ------  ----"]
        for m in metrics:
            hit = 100.0 * m.cached_tokens / m.prompt_tokens if m.prompt_tokens else 0.0
            rows.append(f"{m.turn:>4}  {m.kind:<10}  {m.ttft_ms:7.1f}  {m.tpot_ms:7.2f}  "
                        f"{m.e2e_ms:7.1f}  {m.prompt_tokens:6d}  {m.cached_tokens:6d}  {hit:4.0f}")
        return "\n".join(rows)


# --------------------------------------------------------------------------- #
# 6. CPU-vs-TPU serving parity                                                  #
# --------------------------------------------------------------------------- #

@dataclass
class ParityReport:
    verdict: str                         # PASS | FAIL
    prompts: int
    exact_prefix_tokens: int
    compared_tokens: int
    max_abs_logprob_diff: float
    mean_topk_overlap: float
    tie_gap: float
    details: list[dict[str, Any]]


# Same idea as tpu-agent-suite compare_parity.py: a top-1 disagreement counts
# as rounding when the reference's own margin between its best and second-best
# candidate is under TIE_GAP_SLACK x the observed noise.
TIE_GAP_SLACK = 2.0
MIN_TIE_GAP = 1e-3


def completions_logprobs(base_url: str, model: str, prompt: str, max_tokens: int,
                         top_k: int, timeout_s: float = 120.0) -> dict[str, Any]:
    """Greedy /v1/completions with legacy OpenAI logprobs (tokens, token_logprobs, top_logprobs)."""
    body = {"model": model, "prompt": prompt, "max_tokens": max_tokens, "temperature": 0,
            "logprobs": top_k}
    req = urllib.request.Request(f"{base_url.rstrip('/')}/v1/completions",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout_s) as r:
        lp = json.loads(r.read())["choices"][0]["logprobs"]
    return {"tokens": lp["tokens"], "token_logprobs": lp["token_logprobs"],
            "top_logprobs": lp["top_logprobs"]}


def verify_cpu_vs_tpu_serving_parity(
        base_url: str, model: str,
        reference: Callable[[str, int, int], dict[str, Any]],
        prompts: Sequence[str] | None = None, max_tokens: int = 16, top_k: int = 5,
        logprob_atol: float = 0.1, min_topk_overlap: float = 0.6,
        max_tie_gap: float = 0.05, timeout_s: float = 120.0) -> ParityReport:
    """Compare a serving endpoint against a CPU PyTorch reference on fixed prompts.

    `reference(prompt, max_tokens, top_k)` returns the same dict shape as
    `completions_logprobs`. For each prompt: walk the greedy tokens; on the
    first disagreement, accept it only if the reference was itself near a tie
    (top-1 minus top-2 logprob under the tie gap) and stop comparing that
    prompt, because the sequences diverge from there. On agreeing positions,
    check the chosen token's logprob within `logprob_atol` and the top-k
    candidate overlap. The tie gap is derived from the measured noise, as in
    tpu-agent-suite package/scripts/tpu-model-onboarding/compare_parity.py;
    if the noise alone pushes the tie gap past `max_tie_gap`, the endpoint is
    not at parity (a systematic error inflates the noise estimate, and a gap
    that wide would excuse real mismatches). Calibrate `logprob_atol` on a
    known-good run of your model before trusting a PASS.
    """
    prompts = list(prompts or DEFAULT_PARITY_PROMPTS)
    pairs = []
    for p in prompts:
        cand = completions_logprobs(base_url, model, p, max_tokens, top_k, timeout_s)
        ref = reference(p, max_tokens, top_k)
        pairs.append((p, ref, cand))
    # Noise estimate: RMS logprob difference on positions where both agree.
    diffs = []
    for _, ref, cand in pairs:
        for a, b, x, y in zip(ref["tokens"], cand["tokens"], ref["token_logprobs"], cand["token_logprobs"]):
            if a != b:
                break
            diffs.append(float(x) - float(y))
    rms = math.sqrt(sum(d * d for d in diffs) / len(diffs)) if diffs else 0.0
    tie_gap = max(MIN_TIE_GAP, TIE_GAP_SLACK * rms)
    details, fail, exact, compared, maxdiff, overlaps = [], False, 0, 0, 0.0, []
    for p, ref, cand in pairs:
        status, why = "match", ""
        for i, (a, b) in enumerate(zip(ref["tokens"], cand["tokens"])):
            if a != b:
                top = sorted(ref["top_logprobs"][i].values(), reverse=True)
                margin = top[0] - top[1] if len(top) > 1 else float("inf")
                if margin < tie_gap:
                    status, why = "tie", f"pos {i}: {a!r} vs {b!r}, ref margin {margin:.4f} < {tie_gap:.4f}"
                else:
                    status, why = "mismatch", f"pos {i}: {a!r} vs {b!r}, ref margin {margin:.4f}"
                    fail = True
                break
            compared += 1
            exact += 1
            d = abs(float(ref["token_logprobs"][i]) - float(cand["token_logprobs"][i]))
            maxdiff = max(maxdiff, d)
            rk, ck = set(ref["top_logprobs"][i]), set(cand["top_logprobs"][i])
            overlaps.append(len(rk & ck) / max(1, len(rk)))
            if d > logprob_atol:
                status, why, fail = "logprob", f"pos {i}: |dlogp| {d:.3f} > {logprob_atol}", True
                break
        details.append({"prompt": p, "status": status, "why": why})
    mean_ov = sum(overlaps) / len(overlaps) if overlaps else 0.0
    if mean_ov < min_topk_overlap:
        fail = True
    if tie_gap > max_tie_gap:
        fail = True
        details.append({"prompt": "*", "status": "noise",
                        "why": f"tie gap {tie_gap:.4f} > {max_tie_gap} (logprob noise rms {rms:.4f})"})
    return ParityReport("FAIL" if fail else "PASS", len(prompts), exact, compared, maxdiff,
                        mean_ov, tie_gap, details)


DEFAULT_PARITY_PROMPTS = [
    "The TPU v7x chip has two TensorCores and",
    "def fibonacci(n):\n    ",
    "Prefill is compute bound while decode is",
    "KV cache pages move from prefill to decode",
    "Speculative decoding drafts several tokens and",
]


def hf_cpu_reference(model_id: str, dtype: str = "float32") -> Callable[[str, int, int], dict[str, Any]]:
    """CPU reference from Hugging Face transformers (loaded lazily, float32 by default)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id)
    mdl = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=getattr(torch, dtype)).eval()

    def ref(prompt: str, max_tokens: int, top_k: int) -> dict[str, Any]:
        ids = tok(prompt, return_tensors="pt").input_ids
        out = {"tokens": [], "token_logprobs": [], "top_logprobs": []}
        with torch.no_grad():
            for _ in range(max_tokens):
                lp = torch.log_softmax(mdl(ids).logits[0, -1].float(), -1)
                v, i = lp.topk(top_k)
                nxt = int(i[0])
                out["tokens"].append(tok.decode([nxt]))
                out["token_logprobs"].append(float(v[0]))
                out["top_logprobs"].append({tok.decode([int(j)]): float(x) for x, j in zip(v, i)})
                ids = torch.cat([ids, torch.tensor([[nxt]])], 1)
        return out
    return ref


# A tiny deterministic character LM: the CPU smoke path's "model", served by
# the mock endpoint (in bf16, standing in for the TPU) and run as the float32
# reference.
VOCAB = [chr(c) for c in range(32, 127)] + ["\n"]
STOI = {c: i for i, c in enumerate(VOCAB)}


def build_tiny_lm(seed: int = 0):
    import torch
    torch.manual_seed(seed)

    class TinyCharLM(torch.nn.Module):
        def __init__(self, vocab: int = len(VOCAB), dim: int = 64):
            super().__init__()
            self.emb = torch.nn.Embedding(vocab, dim)
            self.rnn = torch.nn.GRU(dim, dim, batch_first=True)
            self.head = torch.nn.Linear(dim, vocab)

        def forward(self, ids):
            h, _ = self.rnn(self.emb(ids))
            return self.head(h) * 3.0

    return TinyCharLM().eval()


def tiny_lm_reference(model, dtype: str = "float32", logit_bias_bug: float = 0.0):
    """Greedy decode + top-k logprobs for the tiny LM (on CPU, any dtype)."""
    import torch
    m = copy.deepcopy(model).to(getattr(torch, dtype))
    if logit_bias_bug:
        with torch.no_grad():
            m.head.weight.mul_(1.0 + logit_bias_bug)

    def ref(prompt: str, max_tokens: int, top_k: int) -> dict[str, Any]:
        ids = torch.tensor([[STOI.get(c, 0) for c in prompt]])
        out = {"tokens": [], "token_logprobs": [], "top_logprobs": []}
        with torch.no_grad():
            for _ in range(max_tokens):
                lp = torch.log_softmax(m(ids)[0, -1].float(), -1)
                v, i = lp.topk(top_k)
                out["tokens"].append(VOCAB[int(i[0])])
                out["token_logprobs"].append(float(v[0]))
                out["top_logprobs"].append({VOCAB[int(j)]: float(x) for x, j in zip(v, i)})
                ids = torch.cat([ids, i[:1].view(1, 1)], 1)
        return out
    return ref


# --------------------------------------------------------------------------- #
# 7. llm-d 1.0 + GKE manifests                                                  #
# --------------------------------------------------------------------------- #

# apiVersion/kind pairs verified against the llm-d 1.0 API reference and the
# LWS docs mirrored by llm-d. Two corrections to the content plan: the
# DisaggregatedSet group is disaggregatedset.x-k8s.io/v1 (it ships with the LWS
# controller), and the EPP profile handler for P/D is `disagg-profile-handler`.
EXPECTED_KINDS = {
    ("disaggregatedset.x-k8s.io/v1", "DisaggregatedSet"),
    ("leaderworkerset.x-k8s.io/v1", "LeaderWorkerSet"),
    ("inference.networking.k8s.io/v1", "InferencePool"),
    ("llm-d.ai/v1", "InferenceObjective"),
    ("v1", "ConfigMap"),
    ("apps/v1", "Deployment"),
    ("v1", "Service"),
}


def _engine_container(profile: ServingProfile, image: str, port: int, name: str) -> dict[str, Any]:
    env = [{"name": k, "value": v} for k, v in profile.env.items()
           if k not in ("TPU_RAIDEN_ENGINE_ID",)]
    # llm-d TPU7x overlay: each pod takes its tpu-sync engine ID from its own name,
    # so raising role replicas gives xPyD without other changes.
    env.append({"name": "TPU_RAIDEN_ENGINE_ID",
                "valueFrom": {"fieldRef": {"fieldPath": "metadata.name"}}})
    env.append({"name": "VLLM_HOST_IP", "valueFrom": {"fieldRef": {"fieldPath": "status.podIP"}}})
    return {
        "name": name, "image": image,
        "command": profile.command()[:2] if profile.engine == "vllm" else ["python", "-m"],
        "args": profile.command()[2:] + ["--shutdown-timeout=90"] if profile.engine == "vllm"
        else profile.command()[2:],
        "env": env,
        "ports": [{"containerPort": port, "name": "http"}],
        "resources": {"limits": {"google.com/tpu": "4"}, "requests": {"google.com/tpu": "4"}},
        "lifecycle": {"preStop": {"sleep": {"seconds": 20}}},
        "volumeMounts": [{"name": "dshm", "mountPath": "/dev/shm"},
                         {"name": "model-cache", "mountPath": "/root/.cache/huggingface"},
                         {"name": "compile-cache", "mountPath": "/cache"}],
    }


def _pod_spec(containers, accelerator, topology, init_containers=None) -> dict[str, Any]:
    spec = {
        "terminationGracePeriodSeconds": 150,
        "nodeSelector": {"cloud.google.com/gke-tpu-accelerator": accelerator,
                         "cloud.google.com/gke-tpu-topology": topology},
        "containers": containers,
        "volumes": [{"name": "dshm", "emptyDir": {"medium": "Memory"}},
                    {"name": "model-cache", "hostPath": {"path": "/var/cache/huggingface",
                                                         "type": "DirectoryOrCreate"}},
                    {"name": "compile-cache", "emptyDir": {}}],
    }
    if init_containers:
        spec["initContainers"] = init_containers
    return spec


def generate_llmd_gke_manifests(
        model: str = "Qwen/Qwen3.5-397B-A17B-FP8", namespace: str = "llm-d-tpu",
        name: str = "qwen35-tpu", image: str = "vllm/vllm-torchtpu:latest",
        accelerator: str = "tpu7x", topology: str = "2x2x1",
        prefill_replicas: int = 1, decode_replicas: int = 1,
        interactive_priority: int = 100, batch_priority: int = -10,
        profiles: tuple[ServingProfile, ServingProfile] | None = None,
        include_unified_lws: bool = True) -> dict[str, str]:
    """Emit the GKE objects for a disaggregated vllm-torchtpu deployment behind llm-d.

    Returns {filename: yaml_text}. Objects: a DisaggregatedSet (prefill and
    decode roles, each a LeaderWorkerSet), an optional unified multi-host
    LeaderWorkerSet alternative, the InferencePool, two InferenceObjectives
    (interactive, sheddable batch), the EndpointPickerConfig in a ConfigMap,
    and a Raiden controller Deployment + Service.
    """
    import yaml

    if profiles is None:
        b = TpuServingProfileBuilder("vllm", "v7x-8", MODELS.get("qwen3.5-397b-a17b-fp8"))
        profiles = b.profile_d(controller=f"{name}-raiden-controller:50055")
    pf, dc = profiles
    labels = {"llm-d.ai/inferenceServing": "true", "llm-d.ai/model": name}
    files: dict[str, str] = {}

    def role(role_name: str, prof: ServingProfile, replicas: int) -> dict[str, Any]:
        engine_port = 8000 if role_name == "prefill" else 8200
        containers = [_engine_container(prof, image, engine_port, "modelserver")]
        init = None
        if role_name == "decode":
            # Decode pods put the llm-d routing sidecar in front of the engine
            # (llm_d_architecture_disaggregation_pd_disaggregation.md). As a native
            # sidecar it stops after the engine exits (safe_rollouts doc). Copy its
            # args (connector protocol, engine port) from the llm-d release overlay
            # you deploy: guides/pd-disaggregation/modelserver/tpu/v7.
            init = [{"name": "routing-proxy", "image": "ghcr.io/llm-d/llm-d-router-disagg-sidecar:main",
                     "restartPolicy": "Always", "ports": [{"containerPort": 8000, "name": "http"}]}]
        return {"name": role_name, "spec": {
            "replicas": replicas,
            "leaderWorkerTemplate": {"size": 1, "workerTemplate": {
                "metadata": {"labels": {**labels, "llm-d.ai/role": role_name},
                             "annotations": {"cluster-autoscaler.kubernetes.io/safe-to-evict": "false"}},
                "spec": _pod_spec(containers, accelerator, topology, init)}}}}

    ds = {"apiVersion": "disaggregatedset.x-k8s.io/v1", "kind": "DisaggregatedSet",
          "metadata": {"name": f"{name}-pd", "namespace": namespace},
          "spec": {"roles": [role("prefill", pf, prefill_replicas), role("decode", dc, decode_replicas)]}}
    files["00-disaggregatedset.yaml"] = yaml.safe_dump(ds, sort_keys=False)

    if include_unified_lws:
        # Alternative without P/D: one engine across two v7x hosts (2x2x2, 16
        # devices) started together by LWS; host 0 serves HTTP, workers run
        # --headless (vllm_torchtpu_user_guide_multihost.md, Mode B).
        uni = ParallelLayout(tp=1, dp=16, ep=True)
        base = ["serve", model, *uni.vllm_args(), "--data-parallel-size-local", "8",
                "--kv-cache-dtype", "fp8", "--enable-prefix-caching"]
        leader = {"name": "modelserver", "image": image, "command": ["vllm"],
                  "args": base + ["--data-parallel-start-rank", "0",
                                  "--data-parallel-address", "$(LWS_LEADER_ADDRESS)",
                                  "--data-parallel-rpc-port", "13345", "--port", "8000"],
                  "ports": [{"containerPort": 8000}],
                  "resources": {"limits": {"google.com/tpu": "4"}, "requests": {"google.com/tpu": "4"}}}
        worker = copy.deepcopy(leader)
        worker["args"] = base + ["--data-parallel-start-rank", "8",
                                 "--data-parallel-address", "$(LWS_LEADER_ADDRESS)",
                                 "--data-parallel-rpc-port", "13345", "--headless"]
        worker.pop("ports")
        lws = {"apiVersion": "leaderworkerset.x-k8s.io/v1", "kind": "LeaderWorkerSet",
               "metadata": {"name": f"{name}-unified", "namespace": namespace},
               "spec": {"replicas": 1, "leaderWorkerTemplate": {
                   "size": 2,
                   "leaderTemplate": {"metadata": {"labels": {**labels, "llm-d.ai/role": "prefill-decode"}},
                                      "spec": _pod_spec([leader], accelerator, "2x2x2")},
                   "workerTemplate": {"spec": _pod_spec([worker], accelerator, "2x2x2")}}}}
        files["01-leaderworkerset-unified.yaml"] = yaml.safe_dump(lws, sort_keys=False)

    pool = {"apiVersion": "inference.networking.k8s.io/v1", "kind": "InferencePool",
            "metadata": {"name": f"{name}-pool", "namespace": namespace},
            "spec": {"selector": {"matchLabels": labels},
                     "targetPorts": [{"number": 8000}],
                     "endpointPickerRef": {"name": f"{name}-epp", "port": {"number": 9002},
                                           "failureMode": "FailClose"}}}
    files["02-inferencepool.yaml"] = yaml.safe_dump(pool, sort_keys=False)

    objs = [
        {"apiVersion": "llm-d.ai/v1", "kind": "InferenceObjective",
         "metadata": {"name": "interactive-agent", "namespace": namespace},
         "spec": {"priority": interactive_priority, "poolRefs": [{"name": f"{name}-pool"}]}},
        # Negative priority = sheddable (llm_d_api_reference_inferenceobjective.md).
        {"apiVersion": "llm-d.ai/v1", "kind": "InferenceObjective",
         "metadata": {"name": "batch-rollouts", "namespace": namespace},
         "spec": {"priority": batch_priority, "poolRefs": [{"name": f"{name}-pool"}]}},
    ]
    files["03-inferenceobjectives.yaml"] = yaml.safe_dump_all(objs, sort_keys=False)

    epp = {
        "apiVersion": "llm-d.ai/v1", "kind": "EndpointPickerConfig",
        "featureGates": ["flowControl"],
        "plugins": [
            {"type": "prefill-filter"}, {"type": "decode-filter"},
            {"type": "prefix-cache-scorer"}, {"type": "queue-scorer"},
            {"type": "kv-cache-utilization-scorer"},
            # vLLM decode can run prefill locally, so P/D can be conditional:
            # skip it when the uncached suffix is short. SGLang decode workers
            # must use always-disagg-pd-decider instead.
            {"type": "prefix-based-pd-decider", "parameters": {"nonCachedTokens": 2048}},
            {"type": "disagg-profile-handler",
             "parameters": {"deciders": {"prefill": "prefix-based-pd-decider"}}},
        ],
        "schedulingProfiles": [
            {"name": "prefill", "plugins": [{"pluginRef": "prefill-filter"},
                                            {"pluginRef": "prefix-cache-scorer", "weight": 2},
                                            {"pluginRef": "queue-scorer", "weight": 1}]},
            {"name": "decode", "plugins": [{"pluginRef": "decode-filter"},
                                           {"pluginRef": "prefix-cache-scorer", "weight": 2},
                                           {"pluginRef": "kv-cache-utilization-scorer", "weight": 1}]},
        ],
        "flowControl": {
            "enableEviction": True,
            "priorityBands": [{"priority": interactive_priority, "maxRequests": 500}],
            "defaultNegativePriorityBand": {"maxRequests": 200},
        },
    }
    cm = {"apiVersion": "v1", "kind": "ConfigMap",
          "metadata": {"name": f"{name}-epp-config", "namespace": namespace},
          "data": {"epp-config.yaml": yaml.safe_dump(epp, sort_keys=False)}}
    files["04-epp-config.yaml"] = yaml.safe_dump(cm, sort_keys=False)

    ctrl_labels = {"app": f"{name}-raiden-controller"}
    dep = {"apiVersion": "apps/v1", "kind": "Deployment",
           "metadata": {"name": f"{name}-raiden-controller", "namespace": namespace},
           "spec": {"replicas": 1, "selector": {"matchLabels": ctrl_labels},
                    "template": {"metadata": {"labels": ctrl_labels}, "spec": {"containers": [{
                        "name": "controller", "image": image, "command": ["python"],
                        "args": ["examples/disagg/run_raiden_controller.py", "--host", "0.0.0.0",
                                 "--port", "50055"],
                        "ports": [{"containerPort": 50055}]}]}}}}
    svc = {"apiVersion": "v1", "kind": "Service",
           "metadata": {"name": f"{name}-raiden-controller", "namespace": namespace},
           "spec": {"selector": ctrl_labels, "ports": [{"port": 50055, "targetPort": 50055}]}}
    files["05-raiden-controller.yaml"] = yaml.safe_dump_all([dep, svc], sort_keys=False)
    return files


def validate_manifests(files: dict[str, str]) -> list[tuple[str, str, str]]:
    """Parse every document, check apiVersion/kind and cross-references. Returns (file, apiVersion, kind)."""
    import yaml

    seen, pools, profiles_ok = [], set(), True
    for fname, text in files.items():
        for doc in yaml.safe_load_all(text):
            key = (doc["apiVersion"], doc["kind"])
            if key not in EXPECTED_KINDS:
                raise ValueError(f"{fname}: unexpected {key}")
            seen.append((fname, *key))
            if doc["kind"] == "InferencePool":
                sp = doc["spec"]
                assert sp["selector"]["matchLabels"] and sp["targetPorts"] and sp["endpointPickerRef"]["name"]
                pools.add(doc["metadata"]["name"])
            if doc["kind"] == "DisaggregatedSet":
                roles = {r["name"] for r in doc["spec"]["roles"]}
                assert roles == {"prefill", "decode"}, roles
                for r in doc["spec"]["roles"]:
                    lbl = r["spec"]["leaderWorkerTemplate"]["workerTemplate"]["metadata"]["labels"]
                    assert lbl["llm-d.ai/role"] == r["name"]
            if doc["kind"] == "ConfigMap" and "epp-config.yaml" in doc.get("data", {}):
                epp = yaml.safe_load(doc["data"]["epp-config.yaml"])
                assert (epp["apiVersion"], epp["kind"]) == ("llm-d.ai/v1", "EndpointPickerConfig")
                declared = {p.get("name", p["type"]) for p in epp["plugins"]}
                for prof in epp["schedulingProfiles"]:
                    for ref in prof["plugins"]:
                        profiles_ok &= ref["pluginRef"] in declared
                assert {p["name"] for p in epp["schedulingProfiles"]} == {"prefill", "decode"}
    if not profiles_ok:
        raise ValueError("an EPP schedulingProfile references an undeclared plugin")
    for fname, text in files.items():
        for doc in yaml.safe_load_all(text):
            if doc["kind"] == "InferenceObjective":
                for ref in doc["spec"]["poolRefs"]:
                    if ref["name"] not in pools:
                        raise ValueError(f"{fname}: poolRef {ref['name']} has no InferencePool")
    return seen


# --------------------------------------------------------------------------- #
# 8. Mock OpenAI-compatible server (CPU smoke)                                  #
# --------------------------------------------------------------------------- #

def _toks(text: str) -> list[str]:
    return re.findall(r"\w+|[^\w\s]", text)


def _serialize(messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None) -> list[str]:
    out = _toks(json.dumps(tools or [], sort_keys=True))
    for m in messages:
        out += _serialize_one(m)
    return out


def _serialize_one(m: dict[str, Any]) -> list[str]:
    body = m.get("content") or ""
    if m.get("tool_calls"):
        body += json.dumps([{"name": c["function"]["name"], "arguments": c["function"]["arguments"]}
                            for c in m["tool_calls"]], sort_keys=True)
    return [f"<|{m['role']}|>"] + _toks(body)


class PrefixCacheSim:
    """Block-hash prefix cache (16-token blocks), the RadixAttention idea in miniature."""

    def __init__(self, block: int = 16):
        self.block = block
        self.blocks: set[str] = set()
        self.lock = threading.Lock()

    def _chain(self, toks: list[str]) -> list[str]:
        out, h = [], hashlib.sha1()
        for i in range(0, len(toks) - len(toks) % self.block, self.block):
            h.update("\x1f".join(toks[i:i + self.block]).encode())
            out.append(h.hexdigest())
        return out

    def match(self, toks: list[str]) -> int:
        with self.lock:
            n = 0
            for d in self._chain(toks):
                if d not in self.blocks:
                    break
                n += self.block
            return n

    def insert(self, toks: list[str]) -> None:
        with self.lock:
            self.blocks.update(self._chain(toks))


class MockServingState:
    def __init__(self, prefill_ms_per_token: float = 0.05, decode_ms_per_token: float = 1.0,
                 base_ms: float = 3.0, candidate: Callable | None = None):
        self.prefill_ms = prefill_ms_per_token
        self.decode_ms = decode_ms_per_token
        self.base_ms = base_ms
        self.cache = PrefixCacheSim()
        self.candidate = candidate
        self.requests: list[dict[str, Any]] = []
        self.call_seq = 0


def _mock_reply(body: dict[str, Any]) -> tuple[str, list[dict[str, Any]]]:
    msgs = body["messages"]
    last = msgs[-1]
    rf = body.get("response_format")
    if rf and rf.get("type") == "json_schema":
        schema = rf["json_schema"]["schema"]
        facts: dict[str, Any] = {}
        for m in msgs:
            if m["role"] == "tool":
                try:
                    facts.update(json.loads(m["content"]))
                except (ValueError, TypeError):
                    pass
        obj = {}
        for k, s in schema.get("properties", {}).items():
            if k == "speculative_method":
                obj[k] = "mtp"
            elif k in facts and not validate_json_schema(facts[k], s):
                obj[k] = facts[k]
            elif "enum" in s:
                obj[k] = facts.get(k, s["enum"][0]) if facts.get(k) in s["enum"] else s["enum"][0]
            else:
                obj[k] = {"string": "", "integer": 0, "number": 0.0}.get(s.get("type"), None)
        return json.dumps(obj), []
    tools = body.get("tools") or []
    if tools and body.get("tool_choice", "auto") != "none" and last["role"] == "user":
        text = last["content"]
        for t in tools:
            fn = t["function"]
            if fn["name"] in text:
                args = {k: v.get("default") for k, v in fn["parameters"]["properties"].items()
                        if "default" in v}
                for k, v in fn["parameters"]["properties"].items():
                    for opt in v.get("enum", []):
                        if re.search(rf"\b{re.escape(opt)}\b", text):
                            args[k] = opt
                return "", [{"name": fn["name"], "arguments": json.dumps(args)}]
    if last["role"] == "tool":
        return f"Tool result: {last['content'][:160]}", []
    return ("Start with MTP if the checkpoint ships MTP heads, otherwise a DFlash draft; "
            "measure acceptance length before raising the draft size."), []


def _make_handler(state: MockServingState):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"

        def log_message(self, *a):  # quiet
            pass

        def _json(self, code: int, obj: Any) -> None:
            data = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/health":
                return self._json(200, {"ok": True})
            if self.path == "/v1/models":
                return self._json(200, {"data": [{"id": "mock-tpu-model"}]})
            self._json(404, {"error": "not found"})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            hdrs = {k.lower(): v for k, v in self.headers.items() if k.lower().startswith("x-llm-d-")}
            state.requests.append({"path": self.path, "headers": hdrs})
            if self.path == "/v1/completions":
                return self._completions(body)
            if self.path == "/v1/chat/completions":
                return self._chat(body)
            self._json(404, {"error": "not found"})

        def _completions(self, body):
            if state.candidate is None:
                return self._json(400, {"error": "no candidate model"})
            res = state.candidate(body["prompt"], int(body.get("max_tokens", 16)),
                                  int(body.get("logprobs") or 1))
            self._json(200, {"object": "text_completion", "model": body["model"], "choices": [{
                "index": 0, "text": "".join(res["tokens"]), "finish_reason": "length",
                "logprobs": res}]})

        def _chat(self, body):
            toks = _serialize(body["messages"], body.get("tools"))
            cached = state.cache.match(toks)
            content, calls = _mock_reply(body)
            # Prefill cost scales with the uncached suffix, like a radix-cache hit.
            time.sleep((state.base_ms + (len(toks) - cached) * state.prefill_ms) / 1e3)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()

            def send(obj):
                self.wfile.write(f"data: {json.dumps(obj)}\n\n".encode())
                self.wfile.flush()

            base = {"id": "chatcmpl-mock", "object": "chat.completion.chunk", "model": body["model"]}
            n = 0
            out_msg: dict[str, Any] = {"role": "assistant", "content": ""}
            if calls:
                tool_calls = []
                for i, c in enumerate(calls):
                    state.call_seq += 1
                    cid = f"call_{state.call_seq}"
                    tool_calls.append({"id": cid, "type": "function",
                                       "function": {"name": c["name"], "arguments": c["arguments"]}})
                    pieces = [c["arguments"][j:j + 8] for j in range(0, len(c["arguments"]), 8)] or [""]
                    for j, piece in enumerate(pieces):
                        tc = {"index": i, "function": {"arguments": piece}}
                        if j == 0:
                            tc.update({"id": cid, "type": "function"})
                            tc["function"]["name"] = c["name"]
                        send({**base, "choices": [{"index": 0, "delta": {"tool_calls": [tc]},
                                                   "finish_reason": None}]})
                        n += 1
                        time.sleep(state.decode_ms / 1e3)
                out_msg["content"] = None
                out_msg["tool_calls"] = tool_calls
                finish = "tool_calls"
            else:
                for piece in re.findall(r"\S+\s*", content) or [content]:
                    send({**base, "choices": [{"index": 0, "delta": {"content": piece},
                                               "finish_reason": None}]})
                    n += 1
                    time.sleep(state.decode_ms / 1e3)
                out_msg["content"] = content
                finish = "stop"
            send({**base, "choices": [{"index": 0, "delta": {}, "finish_reason": finish}]})
            if (body.get("stream_options") or {}).get("include_usage"):
                send({**base, "choices": [], "usage": {
                    "prompt_tokens": len(toks), "completion_tokens": n, "total_tokens": len(toks) + n,
                    "prompt_tokens_details": {"cached_tokens": cached}}})
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            # Like RadixAttention, keep the prompt and the generated turn in the tree.
            state.cache.insert(toks + _serialize_one(out_msg))

    return Handler


class MockOpenAIServer:
    """Context manager running the mock endpoint on 127.0.0.1:<free port>."""

    def __init__(self, state: MockServingState | None = None):
        self.state = state or MockServingState()
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(self.state))
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.httpd.shutdown()
        self.httpd.server_close()


# --------------------------------------------------------------------------- #
# 9. CLI                                                                        #
# --------------------------------------------------------------------------- #

def cpu_smoke(verbose: bool = True) -> dict[str, Any]:
    say = print if verbose else (lambda *a, **k: None)
    out: dict[str, Any] = {}

    say("== 1. Static buckets (predict, then check) ==")
    b = token_buckets(1024)
    say(f"--max-num-batched-tokens 1024 -> {len(b)} token buckets: {b}")
    say(f"request buckets for --max-num-seqs 64: {request_buckets(64)}")
    for n in (17, 300, 1000):
        say(f"  {n:>4} scheduled tokens pad to {padded_len(b, n)}")
    deal = snake_deal(token_buckets(8192), 8)
    say("peer-replay snake deal over 8 ranks (bucket owners): "
        + ", ".join(f"r{r}:{v}" for r, v in deal.items()))
    out["buckets"] = b

    say("\n== 2. KV bytes per token per layer (SGLang pools) ==")
    for h in (1, 2, 4):
        for dt in ("fp8", "bf16"):
            tm = kv_bytes_per_token_per_layer("token_major", h, 128, dt)
            sal = kv_bytes_per_token_per_layer("seq_along_lane", h, 128, dt)
            say(f"  {h} KV head/rank {dt:>4}: token-major {tm:4d} B   SEQ_ALONG_LANE {sal:4d} B")

    say("\n== 3. Layout decisions ==")
    for key, sl, wl in [("qwen3.5-397b-a17b-fp8", "v7x-8", "throughput"),
                        ("qwen3.5-397b-a17b-fp8", "v7x-8", "interactive"),
                        ("qwen3.5-397b-a17b-fp8", "v7x-8", "prefill_pool"),
                        ("qwen3-32b", "v6e-8", "throughput"),
                        ("llama-3.3-70b", "v6e-8", "interactive")]:
        d = recommend_layout(MODELS[key], sl, wl)
        say(f"  {key:<22} {sl:<6} {wl:<12} -> {d.layout.short():<22} kv={d.kv_layout}")
    m = MODELS["qwen3.5-397b-a17b-fp8"]
    for ph, lay, kw in [("prefill", ParallelLayout(tp=2, pcp=4, ep=True), {"batch": 1}),
                        ("decode", ParallelLayout(tp=1, dp=8, ep=True), {"batch": 64})]:
        e = phase_roofline(m, "v7x-8", lay, ph, context=16384, **kw)
        say(f"  roofline {ph:<7} {lay.short():<18} intensity {e.intensity:8.1f} FLOP/B "
            f"(ridge {e.ridge:.0f}) -> {e.bound}-bound")
    for key, sl, lay in [("qwen3.5-397b-a17b-fp8", "v7x-8", ParallelLayout(tp=2, pcp=4, ep=True)),
                         ("llama-3.3-70b", "v6e-8", ParallelLayout(tp=8))]:
        say(f"  {key:<22} {sl}: a step is compute-bound above ~"
            f"{crossover_tokens(MODELS[key], sl, lay):,.0f} tokens per device")

    say("\n== 4. Serving profiles ==")
    profs = []
    for eng in ("vllm", "sglang"):
        pb = TpuServingProfileBuilder(eng, "v7x-8", "qwen3.5-397b-a17b-fp8")
        for p in pb.build_all():
            profs.append(p)
            say(f"  [ok] {eng:<6} {p.name:<45} {p.layout.short()}")
    out["profiles"] = profs
    try:
        bad = ServingProfile("bad", "sglang", "unified", "x", ParallelLayout(tp=8),
                             {"SGLANG_TPU_USE_SEQ_ALONG_LANE_KV": "1"},
                             ["--attention-backend", "pallas_tpu_rpa_v3", "--page-size", "64"])
        TpuServingProfileBuilder("sglang")._finish(bad)
    except ProfileError as exc:
        say(f"  [rejected as expected] {exc}")

    say("\n== 5. llm-d / GKE manifests ==")
    files = generate_llmd_gke_manifests()
    for f, av, k in validate_manifests(files):
        say(f"  {f:<32} {av:<34} {k}")
    out["manifests"] = files

    say("\n== 6. Multi-turn agent against the mock server ==")
    import torch  # noqa: F401  (the parity step below needs it)
    lm = build_tiny_lm()
    state = MockServingState(candidate=tiny_lm_reference(lm, "bfloat16"))
    with MockOpenAIServer(state) as srv:
        client = MultiTurnAgenticClient(srv.url, "mock-tpu-model")
        rep = client.run_planning_workflow()
        say(MultiTurnAgenticClient.format_metrics(rep["metrics"]))
        say(f"final JSON plan: {json.dumps(rep['plan'])}")
        say(f"schema errors: {rep['schema_errors'] or 'none'}")
        sp = rep["first_request_ttft_speedup"]
        say("first-request TTFT speedup vs turn 1: " + ", ".join(f"t{t}={v:.1f}x" for t, v in sp.items()))
        hdr = state.requests[0]["headers"]
        say(f"llm-d headers seen by server: {sorted(hdr)}")
        out["agent"] = rep

        say("\n== 7. CPU-vs-'TPU' parity gate ==")
        ok = verify_cpu_vs_tpu_serving_parity(srv.url, "mock-tpu-model", tiny_lm_reference(lm, "float32"))
        say(f"  bf16 endpoint vs fp32 reference: {ok.verdict}  (compared {ok.compared_tokens} tokens, "
            f"max |dlogp| {ok.max_abs_logprob_diff:.4f}, top-k overlap {ok.mean_topk_overlap:.2f}, "
            f"tie gap {ok.tie_gap:.4f})")
        state.candidate = tiny_lm_reference(lm, "bfloat16", logit_bias_bug=0.10)
        bad_rep = verify_cpu_vs_tpu_serving_parity(srv.url, "mock-tpu-model", tiny_lm_reference(lm, "float32"))
        whys = [d["why"] for d in bad_rep.details if d["status"] not in ("match", "tie")]
        say(f"  with a 10% LM-head scale bug:     {bad_rep.verdict}  "
            f"(max |dlogp| {bad_rep.max_abs_logprob_diff:.4f}; {whys[0] if whys else ''})")
        out["parity_ok"], out["parity_bad"] = ok, bad_rep
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cpu-smoke", action="store_true")
    ap.add_argument("--print-profiles", action="store_true")
    ap.add_argument("--engine", default="vllm", choices=["vllm", "sglang"])
    ap.add_argument("--slice", default="v7x-8", choices=list(SLICES))
    ap.add_argument("--model-key", default="qwen3.5-397b-a17b-fp8", choices=list(MODELS))
    ap.add_argument("--emit-manifests", metavar="DIR")
    ap.add_argument("--agent", action="store_true")
    ap.add_argument("--parity", action="store_true")
    ap.add_argument("--base-url", default="http://localhost:8000")
    ap.add_argument("--model", help="served model name for --agent/--parity")
    ap.add_argument("--hf-reference", help="HF model id for the CPU reference in --parity")
    a = ap.parse_args(argv)
    if a.cpu_smoke:
        cpu_smoke()
        return 0
    if a.print_profiles:
        for p in TpuServingProfileBuilder(a.engine, a.slice, a.model_key).build_all():
            print(p.to_shell(), end="\n\n")
        return 0
    if a.emit_manifests:
        files = generate_llmd_gke_manifests()
        validate_manifests(files)
        d = Path(a.emit_manifests)
        d.mkdir(parents=True, exist_ok=True)
        for f, t in files.items():
            (d / f).write_text(t)
            print(d / f)
        return 0
    if a.agent:
        c = MultiTurnAgenticClient(a.base_url, a.model or a.model_key)
        rep = c.run_planning_workflow(a.slice, a.model_key)
        print(MultiTurnAgenticClient.format_metrics(rep["metrics"]))
        print(json.dumps(rep["plan"], indent=2), rep["schema_errors"])
        return 0
    if a.parity:
        if not a.hf_reference:
            ap.error("--parity needs --hf-reference <model id> for the CPU reference")
        r = verify_cpu_vs_tpu_serving_parity(a.base_url, a.model or a.hf_reference,
                                             hf_cpu_reference(a.hf_reference))
        print(json.dumps(dataclasses.asdict(r), indent=2))
        return 0 if r.verdict == "PASS" else 1
    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
