#!/usr/bin/env python3
"""Sample 03: compiler-visible FSDP, whole-step training, fused soft-capped loss
and a Ray GRPO loop for Cloud TPU (TorchTPU + TorchTitan patterns).

Supports Part 4 of the series "TorchTPU in Production: From First Tensor to Pod
Scale" (posts/blog-04-torchtitan-simplefsdp-graph-trainer-ray-grpo.md). Part 5
(TPU Agent Suite) reuses `compute_mfu()`, `decoder_training_flops_per_token()`
and the sharding helpers below for roofline and MFU reasoning.

What is in here (names are stable, other posts import them):

  setup_torchtpu_distributed()            flags -> launch env -> "tpu_dist" -> mesh
  SimpleFSDPLinear                        all-gather (bf16) on weight read,
                                          reduce-scatter (fp32) in backward
  MuseGlimmerDecoderLayer                 toy-size Muse Glimmer block: GQA,
                                          sliding window, NoPE every 4th layer,
                                          sandwich norms, activation checkpointing
  ChunkwiseFusedSoftcapCrossEntropyLoss   LM head + cap*tanh(z*alpha/cap) + CE,
                                          chunked over tokens, never builds [N, V]
  run_single_trace_training_step()        forward + loss + backward + AdamW as one
                                          traced program; MFU from measured time
  RayTpuGrpoPipeline                      rollout -> reward -> group advantage ->
                                          policy update -> weight sync
  compute_mfu()                           pure-Python MFU arithmetic

How to run
----------
CPU (laptop, no TPU, no Ray needed). Exercises every pure-PyTorch path:

    python code/sample_03_torchtitan_simple_fsdp_scan_and_ray_grpo.py --cpu-smoke

Single TPU host (for example v6e-8 or a v7x host). The parent process renders
the libtpu flags and calls torch.tpu.distributed.set_tpu_launch_env(), then
spawns one worker per TPU device:

    python code/sample_03_torchtitan_simple_fsdp_scan_and_ray_grpo.py --tpu

Or with torchrun, exporting the launch env first (docs: distributed_support):

    eval $(python3 -m torch.tpu.distributed | sed 's/^/export /')
    torchrun --nproc_per_node=$WORLD_SIZE \
        code/sample_03_torchtitan_simple_fsdp_scan_and_ray_grpo.py --tpu-worker

GRPO with Ray actors (pip install ray; on TPU each actor asks for {"TPU": 1}):

    python code/sample_03_torchtitan_simple_fsdp_scan_and_ray_grpo.py --ray-grpo

Notes on what was verified against source code
-----------------------------------------------
* Flag bundles are copied from torchtitan/experiments/tpu/tpu_flags.py.
* `torch.tpu.distributed.set_tpu_launch_env`, `topology_aware_mesh` and the
  backend name "tpu_dist" are from torch_tpu/src/torch_tpu/_internal/distributed.
* `torch.tpu.optimizers.SingleTraceTrainer` / `AdamW` are exported in
  torch_tpu/src/torch_tpu/_internal/public_api.py and marked experimental.
* Do NOT export TORCH_DEVICE_BACKEND_AUTOLOAD=0 on a TPU run: in TorchTitan's
  launcher (experiments/tpu/gmain.py) that variable *unregisters* the TPU
  backend and yields CPU. The CPU smoke path is where it is useful.
"""

from __future__ import annotations

import argparse
import dataclasses
import functools
import math
import os
import statistics
import sys
import time
from collections.abc import Mapping, Sequence
from typing import Any

import torch
import torch.distributed as dist
import torch.distributed._functional_collectives as funcol
import torch.nn.functional as F
from torch import nn

# ---------------------------------------------------------------------------
# 0. Device detection
# ---------------------------------------------------------------------------


def tpu_available() -> bool:
  """True when the TorchTPU backend is registered and a TPU is attached."""
  try:
    acc = torch.accelerator.current_accelerator()
  except Exception:  # pragma: no cover - very old torch
    return False
  return acc is not None and acc.type == "tpu"


# ---------------------------------------------------------------------------
# 1. Flags and distributed setup
# ---------------------------------------------------------------------------

# libtpu flag bundles, copied verbatim from
# torchtitan/torchtitan/experiments/tpu/tpu_flags.py. Recipes compose them with
# tpu_flags.merge_flags(); here plain dict merges do the same job.
SPARSECORE_LATENCY_HIDING_SCHEDULER = {
    "xla_tpu_enable_sparse_core_collective_aggregator": "true",
    "xla_tpu_enable_latency_hiding_layer_scheduler": "true",
}
HIERARCHICAL_REDUCE_SCATTER = {
    "xla_tpu_use_single_sparse_core_for_reduce_scatter_offload": "false",
    "xla_tpu_enable_sparse_core_collective_offload_nd_reduce_scatter": "true",
    "xla_tpu_enable_sparse_core_hierarchical_reduce_scatter": "true",
}
ICI_AG_PIPELINING = {"xla_tpu_enable_ici_ag_pipelining": "true"}
SPARSECORE_COLLECTIVE_OFFLOAD = {
    "xla_tpu_enable_sparse_core_collective_aggregator": "true",
    "xla_tpu_enable_sparse_core_offload_queuing_in_lhs": "true",
    "xla_tpu_enable_sparse_core_collective_offload_2d_all_gather": "true",
    "xla_tpu_enable_sparse_core_collective_offload_3d_all_gather": "true",
    "xla_tpu_enable_sparse_core_collective_offload_reduce_scatter": "true",
}
TPU7X_THROUGHPUT_P_STATE = {"xla_tpu_dvfs_p_state": "7"}

# The dense tpu7x-4x4x4 set used by the Muse Glimmer 30B and Qwen3-8B/32B
# recipes (experiments/tpu/muse_glimmer/config_registry.py).
MUSE_GLIMMER_4X4X4_LIBTPU_FLAGS: dict[str, str] = {
    **TPU7X_THROUGHPUT_P_STATE,
    "xla_tpu_scoped_vmem_limit_kib": "65472",
    **SPARSECORE_LATENCY_HIDING_SCHEDULER,
    **HIERARCHICAL_REDUCE_SCATTER,
}
# Every GraphTrainer recipe also disables Shardy HLO sharding v3 on libtpu
# 0.0.48+ (torch-tpu-optimization-guide.md, section 8).
GRAPH_TRAINER_XLA_FLAGS: dict[str, str] = {"xla_enable_hlo_sharding_v3": "false"}


def render_flags(flags: Mapping[str, str]) -> str:
  """Renders {name: value} the way tpu_flags.format_flags() does."""
  return " ".join(f"--{k}={v}" if v != "" else f"--{k}" for k, v in flags.items())


def apply_tpu_init_flags(
    libtpu_flags: Mapping[str, str] | None,
    xla_flags: Mapping[str, str] | None,
    environ: dict[str, str] | None = None,
) -> dict[str, str]:
  """Exports LIBTPU_INIT_ARGS / XLA_FLAGS before the first TPU op.

  Precedence matches tpu_flags.py: a flag already present in the environment
  wins over the value passed here. libtpu latches these while the first
  program compiles, so calling this later is silently ignored.
  """
  environ = os.environ if environ is None else environ
  for var, flags in (("LIBTPU_INIT_ARGS", libtpu_flags), ("XLA_FLAGS", xla_flags)):
    if not flags:
      continue
    existing = {}
    for entry in environ.get(var, "").split():
      name, _, value = entry.lstrip("-").partition("=")
      existing[name] = value
    merged = {**flags, **existing}  # environment has the last word
    environ[var] = render_flags(merged)
  return {k: environ.get(k, "") for k in ("LIBTPU_INIT_ARGS", "XLA_FLAGS")}


@dataclasses.dataclass
class DistContext:
  """What a worker needs after setup."""

  rank: int
  world_size: int
  device: torch.device
  on_tpu: bool
  mesh: Any = None  # torch.distributed.device_mesh.DeviceMesh or None
  group: Any = None  # ProcessGroup used for FSDP collectives, None if 1 rank


def setup_torchtpu_distributed(
    mesh_shape: Sequence[int] | None = None,
    mesh_dim_names: Sequence[str] = ("fsdp",),
    *,
    libtpu_flags: Mapping[str, str] | None = None,
    xla_flags: Mapping[str, str] | None = None,
    fsdp_dim: str = "fsdp",
) -> DistContext:
  """Flags -> TPU launch env -> process group "tpu_dist" -> topology mesh.

  On TPU (order matters, see distributed_support.md):
    1. LIBTPU_INIT_ARGS / XLA_FLAGS are rendered before any TPU op.
    2. torch.tpu.distributed.set_tpu_launch_env() fills TORCH_TPU_TOPOLOGY and
       TORCH_TPU_SLICEBUILDER_ADDRESSES. It is idempotent and never overwrites a
       variable that is already set. Every rank must agree on the addresses, so
       it belongs in the parent launcher; in a torchrun worker this function
       insists the env is already populated instead of guessing per rank.
    3. dist.init_process_group(backend="tpu_dist").
    4. torch.tpu.distributed.topology_aware_mesh(mesh_shape) returns a rank
       tensor aligned to physical ICI rings; DeviceMesh(..., preserve_rank_order
       =True) keeps that order.

  On CPU it degrades gracefully: a single process gets world_size 1 and no
  process group (SimpleFSDPLinear then skips its collectives); a multi-process
  CPU launch (WORLD_SIZE > 1) uses gloo so the sharding logic can be tested.
  """
  on_tpu = tpu_available()
  world_size = int(os.environ.get("WORLD_SIZE", "1"))
  if on_tpu:
    apply_tpu_init_flags(
        libtpu_flags if libtpu_flags is not None else MUSE_GLIMMER_4X4X4_LIBTPU_FLAGS,
        xla_flags if xla_flags is not None else GRAPH_TRAINER_XLA_FLAGS,
    )
    if "TORCH_TPU_SLICEBUILDER_ADDRESSES" not in os.environ:
      if world_size > 1:
        raise RuntimeError(
            "TORCH_TPU_SLICEBUILDER_ADDRESSES is unset in a multi-rank worker. "
            "Run `eval $(python3 -m torch.tpu.distributed | sed 's/^/export /')` "
            "before torchrun, or launch with --tpu so the parent calls "
            "torch.tpu.distributed.set_tpu_launch_env()."
        )
      torch.tpu.distributed.set_tpu_launch_env()
    if not dist.is_initialized():
      dist.init_process_group(backend="tpu_dist")
    device = torch.device("tpu")
  else:
    device = torch.device("cpu")
    if world_size > 1 and not dist.is_initialized():
      dist.init_process_group(backend="gloo")

  if not dist.is_initialized():
    return DistContext(rank=0, world_size=1, device=device, on_tpu=on_tpu)

  from torch.distributed.device_mesh import DeviceMesh  # pylint: disable=g-import-not-at-top

  rank, world_size = dist.get_rank(), dist.get_world_size()
  mesh_shape = tuple(mesh_shape) if mesh_shape else (world_size,)
  if on_tpu:
    rank_tensor = torch.tpu.distributed.topology_aware_mesh(mesh_shape)
    mesh = DeviceMesh(
        "tpu", mesh=rank_tensor, mesh_dim_names=tuple(mesh_dim_names),
        preserve_rank_order=True,
    )
  else:
    mesh = DeviceMesh(
        "cpu", mesh=torch.arange(world_size).reshape(mesh_shape),
        mesh_dim_names=tuple(mesh_dim_names),
    )
  return DistContext(
      rank=rank, world_size=world_size, device=device, on_tpu=on_tpu,
      mesh=mesh, group=mesh.get_group(fsdp_dim),
  )


# ---------------------------------------------------------------------------
# 2. SimpleFSDP-style sharded linear
# ---------------------------------------------------------------------------


class _GatherInParamDtypeReduceInReduceDtype(torch.autograd.Function):
  """All-gather in param_dtype on the way in, reduce-scatter in reduce_dtype back.

  This is the shape of SimpleFSDP's ReplicateComputation
  (torchtitan/experiments/graph_trainer/simple_fsdp.py), which calls
  DTensor.redistribute(Shard -> Replicate, forward_dtype=param_dtype,
  backward_dtype=reduce_dtype). Both collectives are plain functional
  collectives, so a tracer (torch.compile, make_fx, GraphTrainer) records them
  as ordinary graph nodes and XLA can schedule them next to the matmuls.
  Gradients are SUMMED across ranks (Partial(reduce_op="sum")), so scale the
  loss by 1 / world_size to match FSDP2's AVG (fsdp_to_simple_fsdp.md).
  """

  @staticmethod
  def forward(shard, group, world_size, param_dtype, reduce_dtype):
    w = shard.to(param_dtype)
    if world_size > 1:
      w = funcol.wait_tensor(funcol.all_gather_single(w, gather_dim=0, group=group))
    return w

  @staticmethod
  def setup_context(ctx, inputs, output):
    shard, group, world_size, _param_dtype, reduce_dtype = inputs
    ctx.group, ctx.world_size = group, world_size
    ctx.reduce_dtype, ctx.shard_dtype = reduce_dtype, shard.dtype

  @staticmethod
  def backward(ctx, grad_full):
    g = grad_full.to(ctx.reduce_dtype)
    if ctx.world_size > 1:
      g = funcol.wait_tensor(
          funcol.reduce_scatter_single(g, "sum", scatter_dim=0, group=ctx.group)
      )
    return g.to(ctx.shard_dtype), None, None, None, None


class SimpleFSDPLinear(nn.Module):
  """nn.Linear whose weight lives as a 1/world_size row shard.

  Reading the weight all-gathers it (bf16 by default); the backward of that
  read reduce-scatters the gradient (fp32 by default). No hooks, no streams,
  no flat staging buffer: each parameter is gathered directly, which is the
  copy FSDP2 paid in Google's FLUX case study (9.95 s -> 6.52 s per step).

  The shard is the master copy in `master_dtype` (fp32), matching the TPU
  recipes' bf16 compute / fp32 master weights and fp32 gradient reduction.
  """

  def __init__(
      self,
      in_features: int,
      out_features: int,
      *,
      group: Any = None,
      param_dtype: torch.dtype = torch.bfloat16,
      reduce_dtype: torch.dtype = torch.float32,
      master_dtype: torch.dtype = torch.float32,
      full_weight: torch.Tensor | None = None,
      init_std: float = 0.02,
  ):
    super().__init__()
    self.group = group
    self.world_size = dist.get_world_size(group) if group is not None else 1
    rank = dist.get_rank(group) if group is not None else 0
    if out_features % self.world_size:
      raise ValueError(
          f"out_features={out_features} must divide by the FSDP degree "
          f"{self.world_size} (case_studies_fsdp.md, best practice 3)"
      )
    self.in_features, self.out_features = in_features, out_features
    self.param_dtype, self.reduce_dtype = param_dtype, reduce_dtype
    if full_weight is None:
      full_weight = torch.randn(out_features, in_features) * init_std
    shard = full_weight.detach().chunk(self.world_size, dim=0)[rank]
    self.weight_shard = nn.Parameter(shard.clone().to(master_dtype))

  def unsharded_weight(self) -> torch.Tensor:
    return _GatherInParamDtypeReduceInReduceDtype.apply(
        self.weight_shard, self.group, self.world_size,
        self.param_dtype, self.reduce_dtype,
    )

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return F.linear(x.to(self.param_dtype), self.unsharded_weight())

  def extra_repr(self) -> str:
    return (f"{self.in_features}->{self.out_features}, shards={self.world_size}, "
            f"gather={self.param_dtype}, reduce={self.reduce_dtype}")


# ---------------------------------------------------------------------------
# 3. Muse Glimmer style decoder layer (toy size by default)
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class MuseGlimmerConfig:
  """Shape of a Muse Glimmer decoder. Defaults are a CPU-friendly toy."""

  vocab_size: int = 512
  dim: int = 64
  n_layers: int = 4
  n_heads: int = 4
  n_kv_heads: int = 2
  head_dim: int = 16
  ffn_dim: int = 192
  # Cyclic (window, window, window, global) pattern, 0 = global attention.
  window_pattern: tuple[int, ...] = (16, 16, 16, 0)
  soft_cap: float = 20.0
  output_multiplier: float = 1.0
  rope_theta: float = 10000.0
  norm_eps: float = 1e-6


# The real 30B shape (torchtitan/models/muse_glimmer/__init__.py,
# _muse_glimmer_30b and SoftCappedLinear output_soft_cap_temp=20.0).
MUSE_GLIMMER_30B = MuseGlimmerConfig(
    vocab_size=202048, dim=6656, n_layers=52, n_heads=32, n_kv_heads=2,
    head_dim=128, ffn_dim=19968, window_pattern=(2048, 2048, 2048, 0),
    soft_cap=20.0, output_multiplier=0.19611613513,
)

_EVERY_N_LAYERS_NOPE = 4


def layer_window_size(layer_id: int, cfg: MuseGlimmerConfig) -> int | None:
  """Same indexing as torchtitan's _layer_window_size (counts from the end)."""
  count_backward = layer_id + _EVERY_N_LAYERS_NOPE - cfg.n_layers % _EVERY_N_LAYERS_NOPE
  val = cfg.window_pattern[count_backward % len(cfg.window_pattern)]
  return val if val > 0 else None


def layer_uses_rope(layer_id: int, cfg: MuseGlimmerConfig) -> bool:
  """iRoPE: every 4th layer counted backward from the last one is NoPE."""
  return (cfg.n_layers - layer_id - 1) % _EVERY_N_LAYERS_NOPE != 0


def rope_cos_sin(seq_len: int, head_dim: int, theta: float) -> tuple[torch.Tensor, torch.Tensor]:
  """Compact cos/sin tables (no materialized 2x2 rotation matrices)."""
  inv = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
  ang = torch.outer(torch.arange(seq_len, dtype=torch.float32), inv)
  return torch.cos(ang), torch.sin(ang)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
  """Elementwise rotation of (even, odd) pairs; x is [B, S, H, D]."""
  b, s, h, d = x.shape
  xf = x.float().view(b, s, h, d // 2, 2)
  x0, x1 = xf[..., 0], xf[..., 1]
  c, s_ = cos[None, :, None, :], sin[None, :, None, :]
  out = torch.stack([x0 * c - x1 * s_, x0 * s_ + x1 * c], dim=-1)
  return out.view(b, s, h, d).type_as(x)


class RMSNormFp32(nn.Module):
  """RMSNorm computed in fp32 and cast back (optimization guide, section 6)."""

  def __init__(self, dim: int, eps: float, affine: bool = True):
    super().__init__()
    self.eps = eps
    self.weight = nn.Parameter(torch.ones(dim)) if affine else None

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    xf = x.float()
    y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
    if self.weight is not None:
      y = y * self.weight.float()
    return y.type_as(x)


class MuseGlimmerDecoderLayer(nn.Module):
  """One decoder block: sandwich norms, GQA with output gate, gated FFN.

  Every projection is a SimpleFSDPLinear. Activation checkpointing wraps the
  block body (torch.utils.checkpoint, use_reentrant=False) and torch.compile is
  applied OUTSIDE the block, the ordering case_studies_muse_glimmer_30b_training
  says is required. Under a whole-step tracer (GraphTrainer, SingleTraceTrainer)
  set `activation_checkpoint=False`: the graph's memory policy decides what to
  save or recompute instead.
  """

  def __init__(
      self,
      cfg: MuseGlimmerConfig,
      layer_id: int,
      *,
      group: Any = None,
      param_dtype: torch.dtype = torch.bfloat16,
      activation_checkpoint: bool = True,
      seed: int = 0,
  ):
    super().__init__()
    self.cfg, self.layer_id = cfg, layer_id
    self.window = layer_window_size(layer_id, cfg)
    self.use_rope = layer_uses_rope(layer_id, cfg)
    self.activation_checkpoint = activation_checkpoint
    gen = torch.Generator().manual_seed(seed * 1000 + layer_id)

    def lin(i, o):
      full = torch.randn(o, i, generator=gen) * (0.02 if o != cfg.dim else 0.02 / math.sqrt(2 * cfg.n_layers))
      return SimpleFSDPLinear(i, o, group=group, param_dtype=param_dtype, full_weight=full)

    d, h, kv, hd, f = cfg.dim, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, cfg.ffn_dim
    self.input_layernorm = RMSNormFp32(d, cfg.norm_eps)
    self.post_attention_layernorm = RMSNormFp32(d, cfg.norm_eps)
    self.pre_feedforward_layernorm = RMSNormFp32(d, cfg.norm_eps)
    self.post_feedforward_layernorm = RMSNormFp32(d, cfg.norm_eps)
    self.q_proj, self.k_proj, self.v_proj = lin(d, h * hd), lin(d, kv * hd), lin(d, kv * hd)
    self.o_gate = lin(d, h * hd)
    self.o_proj = lin(h * hd, d)
    self.gate_proj, self.up_proj, self.down_proj = lin(d, f), lin(d, f), lin(f, d)

  def attention_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
    i = torch.arange(seq_len, device=device)[:, None]
    j = torch.arange(seq_len, device=device)[None, :]
    mask = j <= i
    if self.window is not None:
      mask = mask & (i - j < self.window)
    return mask

  def _attention(self, x, cos, sin):
    b, s, _ = x.shape
    cfg = self.cfg
    q = self.q_proj(x).view(b, s, cfg.n_heads, cfg.head_dim)
    k = self.k_proj(x).view(b, s, cfg.n_kv_heads, cfg.head_dim)
    v = self.v_proj(x).view(b, s, cfg.n_kv_heads, cfg.head_dim)
    if self.use_rope:
      q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
    rep = cfg.n_heads // cfg.n_kv_heads
    k, v = k.repeat_interleave(rep, dim=2), v.repeat_interleave(rep, dim=2)
    out = F.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
        attn_mask=self.attention_mask(s, x.device),
    ).transpose(1, 2).reshape(b, s, cfg.n_heads * cfg.head_dim)
    out = out * torch.sigmoid(self.o_gate(x))
    return self.o_proj(out)

  def _ffn(self, x):
    return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))

  def forward_impl(self, h, cos, sin):
    h = h + self.post_attention_layernorm(self._attention(self.input_layernorm(h), cos, sin)).type_as(h)
    h = h + self.post_feedforward_layernorm(self._ffn(self.pre_feedforward_layernorm(h))).type_as(h)
    return h

  def forward(self, h, cos, sin):
    if self.activation_checkpoint and torch.is_grad_enabled():
      return torch.utils.checkpoint.checkpoint(self.forward_impl, h, cos, sin, use_reentrant=False)
    return self.forward_impl(h, cos, sin)


# ---------------------------------------------------------------------------
# 4. Chunkwise fused LM head + soft-cap + cross-entropy
# ---------------------------------------------------------------------------


def softcap_logits(z: torch.Tensor, cap: float | None, alpha: float) -> torch.Tensor:
  """Muse Glimmer's head transform: cap * tanh(z * alpha / cap)."""
  if cap is None:
    return z * alpha
  return cap * torch.tanh(z * (alpha / cap))


def naive_softcap_cross_entropy(
    h: torch.Tensor, weight: torch.Tensor, targets: torch.Tensor,
    cap: float | None, alpha: float, ignore_index: int = -100,
) -> torch.Tensor:
  """Reference: materializes the full [N, V] logits (what the kernel avoids)."""
  acc = torch.promote_types(h.dtype, torch.float32)
  logits = softcap_logits(F.linear(h.reshape(-1, h.shape[-1]).to(acc), weight.to(acc)), cap, alpha)
  return F.cross_entropy(logits, targets.reshape(-1), ignore_index=ignore_index)


class _ChunkwiseSoftcapCE(torch.autograd.Function):
  """Forward and backward of each token chunk in one pass.

  Per chunk of `chunk` tokens it computes u = h_c @ W^T, z = cap*tanh(u*a/cap),
  the CE loss and, analytically, dL/du = (softmax(z) - onehot) * a * (1 -
  (z/cap)^2). Only [chunk, V] is ever live. That is the same split the Muse
  Glimmer example uses (backward done inside the chunk loop) and the same
  logit-transform derivative the Pallas kernel applies per vocabulary tile
  (kernels/linear_softmax_ce_softcap_kernel.py, _logit_transform_with_derivative).
  """

  @staticmethod
  def forward(h, weight, targets, cap, alpha, chunk, ignore_index):
    n = h.shape[0]
    valid = targets != ignore_index
    acc = torch.promote_types(h.dtype, torch.float32)  # fp32 or better
    denom = valid.sum().clamp(min=1).to(acc)
    w32 = weight.to(acc)
    loss = torch.zeros((), dtype=acc, device=h.device)
    grad_h_chunks = []
    grad_w = torch.zeros_like(w32)
    for start in range(0, n, chunk):
      hc = h[start:start + chunk].to(acc)
      tc = targets[start:start + chunk]
      vc = valid[start:start + chunk]
      u = hc @ w32.t()
      if cap is None:
        z, dz_du = u * alpha, None
      else:
        t = torch.tanh(u * (alpha / cap))
        z, dz_du = cap * t, alpha * (1.0 - t * t)
      lse = torch.logsumexp(z, dim=-1)
      safe_t = torch.where(vc, tc, torch.zeros_like(tc))
      picked = z.gather(-1, safe_t[:, None]).squeeze(-1)
      loss = loss + ((lse - picked) * vc).sum()
      g = torch.softmax(z, dim=-1)
      # scatter instead of F.one_hot: one_hot reads max(targets), a host sync
      # that a whole-step tracer cannot follow.
      g = g - torch.zeros_like(g).scatter(-1, safe_t[:, None], 1.0)
      g = g * vc[:, None].to(g.dtype)
      g = g * alpha if dz_du is None else g * dz_du
      grad_h_chunks.append(g @ w32)
      grad_w = grad_w + g.t() @ hc
    grad_h = torch.cat(grad_h_chunks, dim=0) / denom
    return loss / denom, grad_h.to(h.dtype), (grad_w / denom).to(weight.dtype)

  @staticmethod
  def setup_context(ctx, inputs, output):
    _, grad_h, grad_w = output
    ctx.mark_non_differentiable(grad_h, grad_w)
    ctx.save_for_backward(grad_h, grad_w)

  @staticmethod
  def backward(ctx, grad_loss, _gh, _gw):
    grad_h, grad_w = ctx.saved_tensors
    return grad_loss * grad_h, grad_loss * grad_w, None, None, None, None, None


class ChunkwiseFusedSoftcapCrossEntropyLoss(nn.Module):
  """Mean CE over valid tokens of cap*tanh((h @ W^T) * alpha / cap).

  Inputs: h [B, S, D] (or [N, D]), weight [V, D] (the LM head), targets [B, S].
  The full [B*S, V] logits never exist; peak extra memory is [chunk, V] plus
  one [N, D] gradient buffer. On TPU, TorchTitan's fused Pallas kernel goes
  further and tiles the vocabulary too (LossKernelConfig: b/h/v block sizes).
  """

  def __init__(self, cap: float | None = 20.0, alpha: float = 1.0,
               chunk_size: int = 1024, ignore_index: int = -100):
    super().__init__()
    self.cap, self.alpha = cap, alpha
    self.chunk_size, self.ignore_index = chunk_size, ignore_index

  def forward(self, h, weight, targets):
    loss, _, _ = _ChunkwiseSoftcapCE.apply(
        h.reshape(-1, h.shape[-1]), weight, targets.reshape(-1),
        self.cap, self.alpha, self.chunk_size, self.ignore_index,
    )
    return loss


def logits_hbm_bytes(tokens: int, vocab: int, bytes_per_el: int = 2) -> int:
  """Bytes for a materialized [tokens, vocab] logits tensor."""
  return tokens * vocab * bytes_per_el


# ---------------------------------------------------------------------------
# 5. Toy model, whole-step trainer, MFU
# ---------------------------------------------------------------------------


class ToyMuseGlimmer(nn.Module):
  """Embedding -> N MuseGlimmerDecoderLayer -> norm; loss through the fused CE."""

  def __init__(self, cfg: MuseGlimmerConfig, *, group=None, param_dtype=torch.bfloat16,
               activation_checkpoint=True, seq_len=32, chunk_size=16, seed=0):
    super().__init__()
    self.cfg = cfg
    gen = torch.Generator().manual_seed(seed)
    # Embedding stays replicated here; TorchTitan shards it too.
    self.embed = nn.Embedding(cfg.vocab_size, cfg.dim)
    with torch.no_grad():
      self.embed.weight.copy_(torch.randn(cfg.vocab_size, cfg.dim, generator=gen) * 0.02)
    self.embed_norm = RMSNormFp32(cfg.dim, cfg.norm_eps, affine=False)
    self.layers = nn.ModuleList(
        MuseGlimmerDecoderLayer(cfg, i, group=group, param_dtype=param_dtype,
                                activation_checkpoint=activation_checkpoint, seed=seed)
        for i in range(cfg.n_layers)
    )
    self.norm = RMSNormFp32(cfg.dim, cfg.norm_eps)
    self.lm_head = SimpleFSDPLinear(
        cfg.dim, cfg.vocab_size, group=group, param_dtype=param_dtype,
        full_weight=torch.randn(cfg.vocab_size, cfg.dim, generator=gen) * 0.02,
    )
    self.loss_fn = ChunkwiseFusedSoftcapCrossEntropyLoss(
        cap=cfg.soft_cap, alpha=cfg.output_multiplier, chunk_size=chunk_size)
    cos, sin = rope_cos_sin(seq_len, cfg.head_dim, cfg.rope_theta)
    self.register_buffer("rope_cos", cos, persistent=False)
    self.register_buffer("rope_sin", sin, persistent=False)
    self.loss_scale = 1.0  # set to 1/world_size: SimpleFSDP reduces with SUM

  def hidden(self, tokens):
    h = self.embed_norm(self.embed(tokens))
    s = tokens.shape[1]
    cos, sin = self.rope_cos[:s], self.rope_sin[:s]
    for layer in self.layers:
      h = layer(h, cos, sin)
    return self.norm(h)

  def forward(self, tokens, targets):
    h = self.hidden(tokens)
    return self.loss_fn(h, self.lm_head.unsharded_weight(), targets) * self.loss_scale


def compile_layers(model: ToyMuseGlimmer, backend: str = "tpu") -> ToyMuseGlimmer:
  """Per-layer torch.compile with static shapes (Muse Glimmer case study)."""
  model.layers = nn.ModuleList(
      torch.compile(layer, backend=backend, dynamic=False) for layer in model.layers
  )
  return model


def functional_adamw(params, grads, exp_avg, exp_avg_sq, step, *, lr, beta1=0.9,
                     beta2=0.95, eps=1e-8, weight_decay=0.1):
  """Out-of-place AdamW, numerically the same as torch.optim.AdamW (non-fused).

  Being out-of-place is what lets a tracer put it in the same graph as the
  backward pass (TorchTitan: compile.optimizer_compile="in_graph", which calls
  compiled_optimizers/functional.py:functional_adamw_step).
  """
  step = step + 1
  bc1 = 1 - beta1 ** step
  sqrt_bc2 = torch.sqrt(1 - beta2 ** step)
  new_p, new_m, new_v = {}, {}, {}
  for k, p in params.items():
    g = grads[k]
    m = exp_avg[k] * beta1 + g * (1 - beta1)
    v = exp_avg_sq[k] * beta2 + g * g * (1 - beta2)
    denom = v.sqrt() / sqrt_bc2 + eps
    new_p[k] = p * (1 - lr * weight_decay) - (lr / bc1) * m / denom
    new_m[k], new_v[k] = m, v
  return new_p, new_m, new_v, step


class CpuWholeStepTrainer:
  """CPU stand-in for torch.tpu.optimizers.SingleTraceTrainer.

  Same recipe as the real one (torch_tpu/_internal/optimizers/
  single_trace_trainer.py): make_fx traces func.grad_and_value(loss) plus the
  optimizer update into ONE FX graph over flat tensors. On TPU that graph goes
  to torch.compile(backend="tpu"); here it runs as generated Python.
  """

  def __init__(self, model: nn.Module, *, lr=1e-3, weight_decay=0.1, beta1=0.9,
               beta2=0.95, eps=1e-8):
    self.model = model
    self.hparams = dict(lr=lr, weight_decay=weight_decay, beta1=beta1, beta2=beta2, eps=eps)
    self.params = {k: v.detach().clone() for k, v in model.named_parameters()}
    self.exp_avg = {k: torch.zeros_like(v) for k, v in self.params.items()}
    self.exp_avg_sq = {k: torch.zeros_like(v) for k, v in self.params.items()}
    self.step = torch.zeros((), dtype=torch.float32)
    self.graph = None

  def _step_fn(self, params, exp_avg, exp_avg_sq, step, tokens, targets):
    def loss_of(p):
      return torch.func.functional_call(self.model, p, (tokens, targets))
    grads, loss = torch.func.grad_and_value(loss_of)(params)
    new_p, new_m, new_v, new_step = functional_adamw(
        params, grads, exp_avg, exp_avg_sq, step, **self.hparams)
    return loss, new_p, new_m, new_v, new_step

  def trace(self, tokens, targets):
    from torch.fx.experimental.proxy_tensor import make_fx  # pylint: disable=g-import-not-at-top
    def whole_step(params, exp_avg, exp_avg_sq, step, tokens, targets):
      return self._step_fn(params, exp_avg, exp_avg_sq, step, tokens, targets)

    self.graph = make_fx(whole_step)(
        self.params, self.exp_avg, self.exp_avg_sq, self.step, tokens, targets)
    return self.graph

  def __call__(self, tokens, targets):
    if self.graph is None:
      self.trace(tokens, targets)
    loss, self.params, self.exp_avg, self.exp_avg_sq, self.step = self.graph(
        self.params, self.exp_avg, self.exp_avg_sq, self.step, tokens, targets)
    return loss

  def graph_summary(self) -> dict[str, int]:
    nodes = [n for n in self.graph.graph.nodes if n.op == "call_function"]
    names = [str(n.target) for n in nodes]
    return {
        "call_function_nodes": len(nodes),
        "matmul_like": sum(any(t in s for t in ("mm", "addmm", "bmm", "linear")) for s in names),
        "adamw_sqrt": sum(s.startswith("aten.sqrt") for s in names),
    }


# Peak bf16 FLOP/s per CHIP, from torchtitan/torchtitan/tools/utils.py
# get_peak_flops(). TorchTPU exposes a v7x chip as two devices, so TorchTitan
# divides 2307e12 by 2 per device; per chip it is the full figure.
PEAK_BF16_FLOPS_PER_CHIP = {"v6e": 918e12, "v7x": 2307e12}


def decoder_active_params(cfg: MuseGlimmerConfig) -> int:
  """Matmul-active parameters as TorchTitan counts them for MFU.

  get_nparams_and_active_nparams() excludes the embedding table (unless tied)
  and keeps the LM head. Muse Glimmer attention has q, k, v, o and an output
  gate projection; norms are included (they are tiny).
  """
  d, h, kv, hd, f = cfg.dim, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, cfg.ffn_dim
  attn = d * h * hd + 2 * d * kv * hd + h * hd * d + d * h * hd
  ffn = 3 * d * f
  norms = 4 * d
  return cfg.n_layers * (attn + ffn + norms) + d + cfg.vocab_size * d


def attention_flops_per_token(cfg: MuseGlimmerConfig, seq_len: int) -> int:
  """models/utils.py quadratic_attention_flops_per_token, summed over layers."""
  total = 0
  for i in range(cfg.n_layers):
    w = layer_window_size(i, cfg)
    attended = seq_len if w is None else min(seq_len, w)
    total += 6 * cfg.n_heads * (cfg.head_dim + cfg.head_dim) * attended
  return total


def decoder_training_flops_per_token(cfg: MuseGlimmerConfig, seq_len: int) -> int:
  """6 * active params + attention (no causal discount, no recompute)."""
  return 6 * decoder_active_params(cfg) + attention_flops_per_token(cfg, seq_len)


def compute_mfu(tokens_per_sec: float, params: float, chips: int,
                peak_flops_per_chip: float, attention_flops_per_token: float = 0.0) -> float:
  """Model FLOPs utilization as a fraction in [0, 1].

  tokens_per_sec is the job-wide rate. Training FLOPs per token use the
  standard 6 * params (forward + backward) plus optional attention FLOPs.
  """
  achieved = tokens_per_sec * (6.0 * params + attention_flops_per_token)
  return achieved / (chips * peak_flops_per_chip)


def fsdp_bytes_per_step(params: float, fsdp_degree: int, gather_bytes: int = 2,
                        reduce_bytes: int = 4, regathers_in_backward: int = 1) -> float:
  """Per-device FSDP traffic estimate for one step (ring collectives).

  Each all-gather or reduce-scatter of P elements moves (n-1)/n * P elements
  per device. Forward gathers once, full recompute gathers again in backward,
  and gradients reduce-scatter once (in reduce_bytes, fp32 in TPU recipes).
  """
  frac = (fsdp_degree - 1) / fsdp_degree
  gathers = (1 + regathers_in_backward) * params * gather_bytes * frac
  return gathers + params * reduce_bytes * frac


def _tpu_compile_fn(gm):
  return torch.compile(gm, backend="tpu", dynamic=False)


def run_single_trace_training_step(
    model: ToyMuseGlimmer,
    tokens: torch.Tensor,
    targets: torch.Tensor,
    *,
    steps: int = 5,
    lr: float = 1e-3,
    on_tpu: bool = False,
    chips: int = 1,
    peak_flops_per_chip: float = PEAK_BF16_FLOPS_PER_CHIP["v6e"],
    world_size: int = 1,
) -> dict[str, Any]:
  """Forward + loss + backward + AdamW in one compiled program; reports MFU.

  TPU: torch.tpu.optimizers.SingleTraceTrainer with torch.tpu.optimizers.AdamW
  (both experimental). make_compiled_train_step() traces with make_fx and
  hands the FX graph to compile_fn, here torch.compile(backend="tpu"). The
  model forward is marked @spmd_safe so its collectives fuse into the program.
  CPU: CpuWholeStepTrainer, the same structure without the TPU compiler.
  """
  for layer in model.layers:
    layer.activation_checkpoint = False  # the graph's memory policy owns this
  model.loss_scale = 1.0 / world_size
  if on_tpu:
    if world_size > 1:
      model.forward = torch.tpu.distributed.spmd_safe(model.forward)
    trainer = torch.tpu.optimizers.SingleTraceTrainer(
        model,
        optimizer=torch.tpu.optimizers.AdamW(lr=lr, weight_decay=0.1, beta2=0.95),
        compile_fn=_tpu_compile_fn,
        compute_loss_fn=lambda m, args, kwargs: m(*args, **kwargs),
    )
    step_fn = trainer.make_compiled_train_step((tokens, targets))
    run = lambda: step_fn((tokens, targets))  # noqa: E731
    sync = torch.accelerator.synchronize
    summary = {}
  else:
    trainer = CpuWholeStepTrainer(model, lr=lr)
    trainer.trace(tokens, targets)
    run = lambda: trainer(tokens, targets)  # noqa: E731
    sync = lambda: None  # noqa: E731
    summary = trainer.graph_summary()

  losses = [run().detach()]  # first call compiles
  sync()
  t0 = time.perf_counter()
  for _ in range(steps):
    losses.append(run().detach())
  sync()  # one sync after back-to-back steps, as in the FLUX case study
  dt = (time.perf_counter() - t0) / max(steps, 1)
  cfg = model.cfg
  tok_per_step = tokens.numel() * world_size
  flops_tok = decoder_training_flops_per_token(cfg, tokens.shape[1])
  tps = tok_per_step / dt
  return {
      "losses": [float(x) for x in losses],
      "step_time_s": dt,
      "tokens_per_sec": tps,
      "achieved_tflops": tps * flops_tok / 1e12,
      "mfu": compute_mfu(tps, decoder_active_params(cfg), chips, peak_flops_per_chip,
                         attention_flops_per_token(cfg, tokens.shape[1])),
      "graph": summary,
  }


# ---------------------------------------------------------------------------
# 6. Scan over layers vs unrolled: what the tracer sees
# ---------------------------------------------------------------------------


def traced_forward_nodes(n_layers: int, use_scan: bool, dim: int = 32) -> int:
  """Count FX nodes in a forward trace of n identical layers.

  Unrolled: the graph grows with depth. Scan (torch._higher_order_ops.scan,
  what TorchTitan's StackedLayers uses with compile.use_scan_layers) keeps one
  loop body over stacked [n_layers, ...] weights, so the count is flat.
  """
  from torch._higher_order_ops.scan import scan  # pylint: disable=g-import-not-at-top
  from torch.fx.experimental.proxy_tensor import make_fx  # pylint: disable=g-import-not-at-top

  def body(h, w):
    nxt = h + torch.tanh(h @ w)
    return nxt, nxt.clone()

  def unrolled(h, stacked):
    for i in range(stacked.shape[0]):
      h, _ = body(h, stacked[i])
    return h.sum()

  def scanned(h, stacked):
    h, _ = scan(body, h, stacked)
    return h.sum()

  fn = scanned if use_scan else unrolled
  g = make_fx(fn, tracing_mode="fake")(torch.randn(4, dim), torch.randn(n_layers, dim, dim))
  return sum(1 for n in g.graph.nodes if n.op == "call_function")


# ---------------------------------------------------------------------------
# 7. GRPO pieces and the Ray pipeline
# ---------------------------------------------------------------------------


def group_relative_advantages(rewards: torch.Tensor, std_normalize: bool = True,
                              eps: float = 1e-6) -> torch.Tensor:
  """A_i = (r_i - mean(r)) / (pstdev(r) + eps) per group (last dim = group).

  Matches torchtitan/experiments/rl/rollout/advantage.py: population std, and
  std_normalize=False gives the Dr.GRPO mean-baseline variant.
  """
  centered = rewards - rewards.mean(dim=-1, keepdim=True)
  if not std_normalize:
    return centered
  return centered / (rewards.std(dim=-1, unbiased=False, keepdim=True) + eps)


def grpo_policy_loss(logprobs, old_logprobs, advantages, mask, clip_eps=0.2):
  """Per-token clipped surrogate, mean over valid tokens (losses/dapo.py)."""
  ratio = torch.exp(torch.clamp(logprobs - old_logprobs, -20.0, 20.0))
  clipped = torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps)
  token_loss = -torch.min(ratio * advantages, clipped * advantages)
  return (token_loss * mask).sum() / mask.sum().clamp(min=1)


def math_reward(answer: int, expected: int) -> float:
  return 1.0 if answer == expected else 0.0


class ToyPolicy(nn.Module):
  """Maps a prompt (a, b) to a distribution over answers 0..18."""

  def __init__(self, hidden: int = 64, seed: int = 0):
    super().__init__()
    torch.manual_seed(seed)
    self.emb = nn.Embedding(10, hidden)
    self.mlp = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.GELU(), nn.Linear(hidden, 19))

  def forward(self, prompts: torch.Tensor) -> torch.Tensor:
    e = self.emb(prompts)  # [B, 2, H]
    return self.mlp(e.flatten(1))


class RolloutWorker:
  """Sampler side. In production this is vLLM-TorchTPU or SGLang-TorchTPU."""

  def __init__(self, device: str = "cpu", seed: int = 0):
    self.device = torch.device(device)
    self.policy = ToyPolicy(seed=seed).to(self.device).eval()
    self.gen = torch.Generator(device="cpu").manual_seed(seed + 1)
    self.policy_version = 0
    self.visible_chips = os.environ.get("TPU_VISIBLE_CHIPS")  # set by Ray on TPU

  def load_state_dict(self, version: int, state_ref: list) -> int:
    state = state_ref[0]
    if not isinstance(state, Mapping):  # a ray.ObjectRef passed unresolved
      import ray  # pylint: disable=g-import-not-at-top
      state = ray.get(state)
    self.policy.load_state_dict({k: v.to(self.device) for k, v in state.items()})
    self.policy_version = version
    return version

  @torch.no_grad()
  def generate(self, prompts: torch.Tensor, group_size: int) -> dict[str, torch.Tensor]:
    logits = self.policy(prompts.to(self.device)).float().cpu()
    probs = torch.softmax(logits, dim=-1)
    answers = torch.multinomial(probs, group_size, replacement=True, generator=self.gen)
    old_lp = torch.log_softmax(logits, -1).gather(-1, answers)
    return {"answers": answers, "old_logprobs": old_lp, "version": torch.tensor(self.policy_version)}


class TrainerWorker:
  """Policy-update side. In production this is a TorchTitan trainer."""

  def __init__(self, device: str = "cpu", lr: float = 3e-3, seed: int = 0, clip_eps: float = 0.2):
    self.device = torch.device(device)
    self.policy = ToyPolicy(seed=seed).to(self.device)
    self.opt = torch.optim.AdamW(self.policy.parameters(), lr=lr, weight_decay=0.0)
    self.clip_eps = clip_eps

  def state_dict(self) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in self.policy.state_dict().items()}

  def train_step(self, prompts, answers, old_logprobs, advantages, inner_steps: int = 2) -> dict[str, float]:
    prompts, answers = prompts.to(self.device), answers.to(self.device)
    old_logprobs, advantages = old_logprobs.to(self.device), advantages.to(self.device)
    mask = torch.ones_like(old_logprobs)
    for _ in range(inner_steps):
      lp = torch.log_softmax(self.policy(prompts).float(), -1).gather(-1, answers)
      loss = grpo_policy_loss(lp, old_logprobs, advantages, mask, self.clip_eps)
      self.opt.zero_grad(set_to_none=True)
      loss.backward()
      self.opt.step()
    return {"loss": float(loss.detach())}


def window_weight_sync(flat: torch.Tensor, src_rank: int, dst_rank: int) -> None:
  """EXPERIMENTAL device-to-device weight push with TorchTPU's c10d Window.

  Uses the API exercised in torch_tpu/tests/distributed/window_tpu_test.py:
  dist._new_window(tensor), win.put(src, dst_rank=, target_offset_nelems=0,
  async_op=True), win.wait_signal(peer_rank=, async_op=True). Both ranks must
  be in the same tpu_dist process group. Per window_tpu.h, ICI peer transfers
  are currently emulated with two-sided send/recv and non-zero offsets are not
  supported for peers. Not used by default; the pipeline syncs through Ray's
  object store, as torchtitan/experiments/tpu/rl_nc_ray does.
  """
  win = dist._new_window(flat)  # pylint: disable=protected-access
  rank = dist.get_rank()
  work = None
  if rank == src_rank:
    work = win.put(flat, dst_rank=dst_rank, target_offset_nelems=0, async_op=True)
  elif rank == dst_rank:
    work = win.wait_signal(peer_rank=src_rank, async_op=True)
  if work is not None:
    work.wait()
  win.tensor_deregister()


@dataclasses.dataclass
class GrpoConfig:
  iterations: int = 40
  prompts_per_iter: int = 16
  group_size: int = 8
  lr: float = 3e-3
  clip_eps: float = 0.2
  std_normalize: bool = True
  sync_every: int = 1  # weight sync every N updates (Miles: every step or every few)
  seed: int = 0


class RayTpuGrpoPipeline:
  """rollout -> reward -> group-relative advantage -> update -> weight sync.

  With Ray (`use_ray=True`), the rollout and trainer run as actors. On TPU each
  actor requests one device with resources={"TPU": 1}; Ray isolates it through
  TPU_VISIBLE_CHIPS (Anyscale's Ray + TorchTPU announcement). The rollout and
  trainer hold separate devices, as in the non-colocated layout of
  torchtitan/experiments/tpu/rl_nc_ray: training state and the KV cache never
  compete for the same HBM. Weights travel through the Ray object store and
  the ObjectRef is wrapped in a list so Ray does not resolve it on the driver
  (the same trick rl_nc_ray's pull_model_state_dict uses).

  Without Ray the same worker classes run in-process, which is the CPU smoke
  path and the unit-test path.
  """

  def __init__(self, config: GrpoConfig | None = None, *, use_ray: bool = False,
               on_tpu: bool = False):
    self.cfg = config or GrpoConfig()
    self.use_ray = use_ray
    device = "tpu" if on_tpu else "cpu"
    if use_ray:
      import ray  # pylint: disable=g-import-not-at-top
      if not ray.is_initialized():
        ray.init(ignore_reinit_error=True)
      res = {"resources": {"TPU": 1}} if on_tpu else {"num_cpus": 1}
      self._ray = ray
      self.rollout = ray.remote(**res)(RolloutWorker).remote(device, self.cfg.seed)
      self.trainer = ray.remote(**res)(TrainerWorker).remote(
          device, self.cfg.lr, self.cfg.seed, self.cfg.clip_eps)
    else:
      self._ray = None
      self.rollout = RolloutWorker(device, self.cfg.seed)
      self.trainer = TrainerWorker(device, self.cfg.lr, self.cfg.seed, self.cfg.clip_eps)
    self.gen = torch.Generator().manual_seed(self.cfg.seed + 7)
    self.history: list[dict[str, float]] = []

  def _call(self, actor, method, *args):
    if self._ray is None:
      return getattr(actor, method)(*args)
    return self._ray.get(getattr(actor, method).remote(*args))

  def sync_weights(self, version: int) -> None:
    state = self._call(self.trainer, "state_dict")
    payload = [self._ray.put(state)] if self._ray is not None else [state]
    self._call(self.rollout, "load_state_dict", version, payload)

  def sample_prompts(self) -> tuple[torch.Tensor, torch.Tensor]:
    prompts = torch.randint(0, 10, (self.cfg.prompts_per_iter, 2), generator=self.gen)
    return prompts, prompts.sum(dim=-1)

  def run(self, iterations: int | None = None) -> list[dict[str, float]]:
    self.sync_weights(0)
    for it in range(iterations or self.cfg.iterations):
      prompts, expected = self.sample_prompts()
      roll = self._call(self.rollout, "generate", prompts, self.cfg.group_size)
      answers = roll["answers"]
      rewards = (answers == expected[:, None]).float()  # math_reward, vectorized
      adv = group_relative_advantages(rewards, self.cfg.std_normalize)
      metrics = self._call(self.trainer, "train_step", prompts, answers,
                           roll["old_logprobs"], adv)
      if (it + 1) % self.cfg.sync_every == 0:
        self.sync_weights(it + 1)
      self.history.append({
          "iter": it, "mean_reward": float(rewards.mean()),
          "loss": metrics["loss"],
          "groups_with_signal": float(((rewards.std(-1) > 0).float()).mean()),
          "rollout_version": int(roll["version"]),
      })
    return self.history


# ---------------------------------------------------------------------------
# 8. Multi-process CPU parity check for SimpleFSDPLinear (gloo)
# ---------------------------------------------------------------------------


def _gloo_parity_worker(rank: int, world: int, port: int, result_path: str) -> None:
  os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port),
                    RANK=str(rank), WORLD_SIZE=str(world))
  ctx = setup_torchtpu_distributed()
  try:
    torch.manual_seed(0)
    full = torch.randn(8, 6)
    x_all = torch.randn(world * 3, 6)
    layer = SimpleFSDPLinear(6, 8, group=ctx.group, param_dtype=torch.float32, full_weight=full)
    x = x_all[rank * 3:(rank + 1) * 3]
    # Loss normalized by the GLOBAL batch, gradients summed by reduce-scatter.
    loss = layer(x).pow(2).sum() / x_all.shape[0]
    loss.backward()
    ref_w = full.clone().requires_grad_(True)
    (F.linear(x_all, ref_w).pow(2).sum() / x_all.shape[0]).backward()
    ok_fwd = torch.allclose(layer(x), F.linear(x, full), atol=1e-6)
    ok_grad = torch.allclose(layer.weight_shard.grad, ref_w.grad.chunk(world, 0)[rank], atol=1e-6)
    with open(f"{result_path}.{rank}", "w", encoding="utf-8") as fh:
      fh.write(f"{int(ok_fwd)} {int(ok_grad)} {tuple(layer.weight_shard.shape)}")
  finally:
    dist.destroy_process_group()


def run_gloo_parity(world: int = 2, port: int = 29617) -> list[str]:
  """Spawns `world` CPU processes and checks shard grads against a dense ref."""
  import tempfile  # pylint: disable=g-import-not-at-top
  import torch.multiprocessing as mp  # pylint: disable=g-import-not-at-top
  saved = {k: os.environ.get(k) for k in ("MASTER_ADDR", "MASTER_PORT", "RANK", "WORLD_SIZE")}
  with tempfile.TemporaryDirectory() as tmp:
    path = os.path.join(tmp, "res")
    mp.spawn(_gloo_parity_worker, args=(world, port, path), nprocs=world, join=True)
    out = [open(f"{path}.{r}", encoding="utf-8").read() for r in range(world)]
  for k, v in saved.items():
    if v is None:
      os.environ.pop(k, None)
    else:
      os.environ[k] = v
  return out


# ---------------------------------------------------------------------------
# 9. Entry points
# ---------------------------------------------------------------------------


def cpu_smoke() -> int:
  torch.manual_seed(0)
  print("== 1. setup_torchtpu_distributed (CPU degrades to one process)")
  ctx = setup_torchtpu_distributed()
  print(f"   rank={ctx.rank} world={ctx.world_size} device={ctx.device} on_tpu={ctx.on_tpu}")
  print("   LIBTPU_INIT_ARGS a 4x4x4 v7x recipe would export:")
  print("   " + render_flags(MUSE_GLIMMER_4X4X4_LIBTPU_FLAGS))

  print("== 2. Chunkwise soft-capped CE vs naive full-logits CE")
  n, d, v = 96, 32, 1000
  h = torch.randn(n, d, dtype=torch.float64, requires_grad=True)
  w = (torch.randn(v, d, dtype=torch.float64) * 0.5).requires_grad_(True)
  t = torch.randint(0, v, (n,))
  t[::7] = -100
  ref = naive_softcap_cross_entropy(h.double(), w.double(), t, cap=20.0, alpha=0.2)
  gh_ref, gw_ref = torch.autograd.grad(ref, (h, w))
  fused = ChunkwiseFusedSoftcapCrossEntropyLoss(cap=20.0, alpha=0.2, chunk_size=16)(h, w, t)
  gh, gw = torch.autograd.grad(fused, (h, w))
  print(f"   loss naive={ref.item():.10f} chunked={fused.item():.10f}")
  print(f"   max|dh| diff={(gh - gh_ref).abs().max().item():.2e}  max|dW| diff={(gw - gw_ref).abs().max().item():.2e}")
  tok = 8 * 5120
  print(f"   Muse Glimmer [8, 5120, 202048] bf16 logits = {logits_hbm_bytes(tok, 202048) / 2**30:.1f} GiB;"
        f" one 1024-token chunk = {logits_hbm_bytes(1024, 202048) / 2**20:.0f} MiB")

  print("== 3. MuseGlimmerDecoderLayer fwd/bwd with SimpleFSDPLinear (1 rank, AC on)")
  cfg = MuseGlimmerConfig()
  layer = MuseGlimmerDecoderLayer(cfg, 3, param_dtype=torch.bfloat16)
  x = torch.randn(2, 32, cfg.dim, requires_grad=True)
  cos, sin = rope_cos_sin(32, cfg.head_dim, cfg.rope_theta)
  y = layer(x, cos, sin)
  y.float().pow(2).mean().backward()
  g = layer.q_proj.weight_shard.grad
  print(f"   layer 3: window={layer.window} rope={layer.use_rope}  out={tuple(y.shape)} {y.dtype}")
  print(f"   q_proj shard {tuple(layer.q_proj.weight_shard.shape)} {layer.q_proj.weight_shard.dtype}, grad {g.dtype} finite={bool(torch.isfinite(g).all())}")
  print("   2-process gloo parity (shard grads == dense grads):", run_gloo_parity())

  print("== 4. Whole-step trace: forward + fused CE + backward + AdamW in ONE graph")
  model = ToyMuseGlimmer(cfg, param_dtype=torch.float32, seq_len=32)
  tokens = torch.randint(0, cfg.vocab_size, (2, 32))
  targets = torch.roll(tokens, -1, dims=1)
  res = run_single_trace_training_step(model, tokens, targets, steps=6, lr=3e-3,
                                       chips=1, peak_flops_per_chip=PEAK_BF16_FLOPS_PER_CHIP["v6e"])
  print(f"   graph: {res['graph']}")
  print("   losses: " + " ".join(f"{x:.4f}" for x in res["losses"]))
  print(f"   step {res['step_time_s'] * 1e3:.1f} ms, {res['tokens_per_sec']:.0f} tok/s,"
        f" {res['achieved_tflops'] * 1e3:.3f} GFLOP/s (CPU; MFU vs a v6e chip is meaningless here)")

  print("== 5. Scan over layers vs unrolled (forward trace size)")
  for nl in (4, 16, 64):
    print(f"   layers={nl:3d}  unrolled nodes={traced_forward_nodes(nl, False):4d}"
          f"  scan nodes={traced_forward_nodes(nl, True):3d}")

  print("== 6. GRPO: group-relative advantages and a short RL run")
  r = torch.tensor([[1.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 0.0]])
  print("   rewards", r.tolist())
  print("   GRPO adv", [[round(a, 3) for a in row] for row in group_relative_advantages(r).tolist()])
  print("   Dr.GRPO ", group_relative_advantages(r, std_normalize=False).tolist())
  pipe = RayTpuGrpoPipeline(GrpoConfig(iterations=40))
  hist = pipe.run()
  first = statistics.mean(hh["mean_reward"] for hh in hist[:5])
  last = statistics.mean(hh["mean_reward"] for hh in hist[-5:])
  print(f"   mean reward first 5 iters={first:.3f}  last 5 iters={last:.3f}")

  print("== 7. MFU arithmetic vs published numbers")
  mg = MUSE_GLIMMER_30B
  p = decoder_active_params(mg)
  attn = attention_flops_per_token(mg, 16384)
  mfu = compute_mfu(5848 * 64, p, 64, PEAK_BF16_FLOPS_PER_CHIP["v7x"], attn)
  print(f"   Muse Glimmer 30B: active params={p / 1e9:.2f}B, flops/token={(6 * p + attn) / 1e9:.1f} GFLOP")
  print(f"   5,848 tok/s/chip on 64 v7x chips -> MFU {mfu * 100:.2f}% (published: 43.98%)")
  mfu_r = compute_mfu(3245 * 128, p, 64, PEAK_BF16_FLOPS_PER_CHIP["v7x"], attn)
  print(f"   recipe README 3,245 tok/s/device x 128 devices -> MFU {mfu_r * 100:.2f}% (README: ~48.8%)")
  gib = fsdp_bytes_per_step(p, 128) / 2**30
  print(f"   FSDP traffic estimate per device per step at degree 128: {gib:.0f} GiB")
  print("CPU smoke OK")
  return 0


def _tpu_worker_main() -> int:
  ctx = setup_torchtpu_distributed()
  cfg = MuseGlimmerConfig(vocab_size=8192, dim=1024, n_layers=4, n_heads=8, n_kv_heads=2,
                          head_dim=128, ffn_dim=3072, window_pattern=(512, 512, 512, 0))
  seq = 2048
  model = ToyMuseGlimmer(cfg, group=ctx.group, seq_len=seq, chunk_size=1024,
                         seed=0).to(ctx.device)
  torch.manual_seed(1234 + ctx.rank)
  tokens = torch.randint(0, cfg.vocab_size, (1, seq), device=ctx.device)
  targets = torch.roll(tokens, -1, dims=1)
  chips = max(ctx.world_size // 2, 1)  # v7x: two devices per chip; use world_size on v6e
  res = run_single_trace_training_step(model, tokens, targets, steps=10, on_tpu=True,
                                       chips=chips, world_size=ctx.world_size,
                                       peak_flops_per_chip=PEAK_BF16_FLOPS_PER_CHIP["v7x"])
  if ctx.rank == 0:
    print({k: v for k, v in res.items() if k != "losses"}, res["losses"][-3:])
  dist.destroy_process_group()
  return 0


def _spawned_tpu_worker(local_rank: int, world: int) -> None:
  os.environ.update(RANK=str(local_rank), LOCAL_RANK=str(local_rank), WORLD_SIZE=str(world))
  os.environ.setdefault("MASTER_ADDR", "localhost")
  os.environ.setdefault("MASTER_PORT", "29500")
  _tpu_worker_main()


def tpu_launch(nproc_per_node: int | None) -> int:
  """Parent launcher: flags + set_tpu_launch_env() BEFORE spawning workers."""
  import torch.multiprocessing as mp  # pylint: disable=g-import-not-at-top
  apply_tpu_init_flags(MUSE_GLIMMER_4X4X4_LIBTPU_FLAGS, GRAPH_TRAINER_XLA_FLAGS)
  torch.tpu.distributed.set_tpu_launch_env(nproc_per_node=nproc_per_node)
  world = nproc_per_node or torch.accelerator.device_count()
  mp.spawn(_spawned_tpu_worker, args=(world,), nprocs=world, join=True)
  return 0


def main(argv: Sequence[str] | None = None) -> int:
  ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  mode = ap.add_mutually_exclusive_group()
  mode.add_argument("--cpu-smoke", action="store_true", help="run every CPU path")
  mode.add_argument("--tpu", action="store_true", help="single-host launcher (spawns workers)")
  mode.add_argument("--tpu-worker", action="store_true", help="worker under torchrun")
  mode.add_argument("--ray-grpo", action="store_true", help="GRPO with Ray actors")
  ap.add_argument("--nproc-per-node", type=int, default=None)
  ap.add_argument("--iterations", type=int, default=40)
  args = ap.parse_args(argv)
  if args.tpu:
    return tpu_launch(args.nproc_per_node)
  if args.tpu_worker:
    return _tpu_worker_main()
  if args.ray_grpo:
    hist = RayTpuGrpoPipeline(GrpoConfig(iterations=args.iterations), use_ray=True,
                              on_tpu=tpu_available()).run()
    for row in hist[:: max(len(hist) // 8, 1)]:
      print(row)
    return 0
  return cpu_smoke()


if __name__ == "__main__":
  sys.exit(main())
