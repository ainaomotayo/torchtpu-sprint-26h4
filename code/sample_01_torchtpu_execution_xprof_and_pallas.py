"""TorchTPU execution modes, XProf diagnostics and a verified Pallas op.

Companion code for Part 1 of the Dev.to series "TorchTPU in Production: From
First Tensor to Pod Scale":

    posts/blog-01-torchtpu-execution-modes-xprof-pallas.md

Part 2 (Hugging Face) reuses `StaticCacheAutoregressiveDecoder` and
`cpu_vs_tpu_parity`, and Part 5 (TPU Agent Suite) reuses
`inspect_tpu_environment`, `cpu_vs_tpu_parity` and
`register_and_verify_pallas_kernel`, so their names and signatures are stable.

What is in here (one function or class per section of the post):

  inspect_tpu_environment()                  device, HBM, roofline ridge points
  tile_padding_report()                      (8, 128) tile padding arithmetic
  benchmark_execution_and_precision_modes()  Strict Eager / DeferAndFuse /
                                             Debug Eager / torch.compile x
                                             Precision.DEFAULT/HIGH/HIGHEST
  FluxDoubleStreamBlockReference / ...Optimized
                                             FLUX milestones 1 and 2 with exact
                                             forward and backward parity
  register_and_verify_pallas_kernel()        fused residual RMSNorm + SwiGLU
                                             Pallas kernel via jax_op + verifier
  StaticCacheAutoregressiveDecoder           zero-recompile decode loop
  run_xprof_trace()                          torch.profiler + TpuProfilerConfig
  cpu_vs_tpu_parity()                        reusable numerical parity check

Part 2 section ("Part 2: Hugging Face on TorchTPU", additive, for
posts/blog-02-huggingface-transformers-v5-diffusers-on-torchtpu.md):

  load_hf_causal_lm_on_tpu()                 from_pretrained(device_map="tpu")
  generate_with_static_cache()               generate(cache_implementation=
                                             "static")
  count_hf_decode_compilations()             StaticCache vs DynamicCache
                                             recompiles under torch.compile
  register_tokamax_ragged_dot_experts()      Kernels Hub MoE kernel
  ragged_dot_experts_reference()             its pure-PyTorch twin (CPU)
  moe_decode_weight_bytes()                  MoE decode weight-traffic model
  tensor_parallel_linear_parity()            colwise + rowwise sharding math
  build_tp_diffusers_pipeline()              TensorParallelConfig on TPU

  python code/sample_01_torchtpu_execution_xprof_and_pallas.py --hf-cpu-smoke
  python code/sample_01_torchtpu_execution_xprof_and_pallas.py \
    --hf-generate Qwen/Qwen3.5-9B                         # on a TPU VM

How to run:

  # Laptop, no TPU: exercises every pure-PyTorch path on CPU in a few seconds.
  python code/sample_01_torchtpu_execution_xprof_and_pallas.py --cpu-smoke

  # TPU VM (v6e or v7x) with TorchTPU installed: run everything.
  LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libtcmalloc_minimal.so.4 \
    python code/sample_01_torchtpu_execution_xprof_and_pallas.py --all

  # One section at a time, with a persistent Tier-3 compilation cache.
  python code/sample_01_torchtpu_execution_xprof_and_pallas.py \
    --section modes --tier3-cache=/tmp/tpu_tier3_cache

The Pallas section additionally needs `jax` (Pallas ships inside it). JAX is
only used at trace time to export the kernel; it does not run at runtime.

Every TorchTPU API used here was checked against torch_tpu 0.2.0 sources:
  torch.tpu.EagerMode            src/torch_tpu/_internal/execution_mode/__init__.py
  TORCH_TPU_* env vars           csrc/common/env_vars.h, csrc/eager/eager_mode.cc
  torch.tpu.Precision/precision  src/torch_tpu/_internal/precision/precision.py
  TpuProfilerConfig              src/torch_tpu/_internal/profiler/profiler_config.py
  torch.tpu.pallas.jax_op        src/torch_tpu/_internal/pallas/pallas.py
  torch.tpu.pallas.verifier      src/torch_tpu/_internal/pallas/verify/verifier.py
  get_device_properties fields   src/torch_tpu/_internal/device/_device_module.py
  per-generation chip specs      csrc/common/tpu_hardware.cc
"""

# NOTE: no `from __future__ import annotations` on purpose. torch.tpu.pallas
# .jax_op calls inspect.signature(fn, eval_str=True) on the JAX function, and
# the kernel below imports jax lazily inside a factory, so its annotations must
# be real objects at definition time rather than strings.

import os
import sys


def _preconfigure_env(argv: list[str]) -> None:
  """Applies TorchTPU env-var flags BEFORE `import torch`.

  TorchTPU reads TORCH_TPU_* variables once, when the backend initializes
  (usually during `import torch`), and locks them for the life of the process.
  Setting them later has no effect, so this runs at the very top of the file.
  """
  flags = {
      "--defer-and-fuse": ("TORCH_TPU_DEFER_AND_FUSE", "1"),
      "--launch-blocking": ("TORCH_TPU_LAUNCH_BLOCKING", "1"),
  }
  for arg in argv:
    if arg in flags:
      key, value = flags[arg]
      os.environ[key] = value
    elif arg.startswith("--tier2-cache="):
      # A directory NAME; TorchTPU places it under /dev/shm/torch_tpu_cache/.
      os.environ["TORCH_TPU_TIER2_COMPILATION_CACHE"] = arg.split("=", 1)[1]
    elif arg.startswith("--tier3-cache="):
      # A local path or a gs:// URI shared across hosts and restarts.
      root = arg.split("=", 1)[1]
      os.environ["TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT"] = root
      if not root.startswith("gs://"):
        os.makedirs(root, exist_ok=True)


if __name__ == "__main__":
  _preconfigure_env(sys.argv[1:])

# pylint: disable=g-import-not-at-top,wrong-import-position
import argparse
import contextlib
import copy
import dataclasses
import functools
import math
import pathlib
import tempfile
import time
from typing import Any, Callable, Iterator, Sequence

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils import _pytree as pytree

# ==============================================================================
# 0. Device helpers
# ==============================================================================


def tpu_available() -> bool:
  """True when TorchTPU is installed and a TPU is the current accelerator."""
  try:
    acc = torch.accelerator.current_accelerator()
  except (AttributeError, RuntimeError):
    return False
  return acc is not None and acc.type == "tpu" and hasattr(torch, "tpu")


def default_device() -> torch.device:
  return torch.device("tpu") if tpu_available() else torch.device("cpu")


def synchronize(device: torch.device | str | None = None) -> None:
  """Blocks until queued device work finishes (no-op on CPU)."""
  device = torch.device(device) if device is not None else default_device()
  if device.type != "cpu":
    torch.accelerator.synchronize()


def _section(title: str) -> None:
  print(f"\n{'=' * 78}\n{title}\n{'=' * 78}", flush=True)


# ==============================================================================
# 1. inspect_tpu_environment(): hardware, HBM and roofline ridge points
# ==============================================================================


@dataclasses.dataclass(frozen=True)
class ChipSpec:
  """Per-chip constants. TorchTPU exposes all but bandwidth at runtime.

  name / devices_per_chip / hbm_bytes_per_chip / bf16_flops_per_chip mirror
  `TpuSpec` in torch_tpu/csrc/common/tpu_hardware.cc. HBM bandwidth and fp8
  peak are not exposed by `torch.tpu.get_device_properties()`, so they come
  from Google's published per-generation figures (v6e: 1,638 GB/s; v7x: 7.38
  TB/s per chip and 4,614 fp8 TFLOP/s per chip, i.e. 2x the bf16 rate).
  """

  name: str
  devices_per_chip: int
  hbm_bytes_per_chip: int
  bf16_flops_per_chip: float
  hbm_bytes_per_s_per_chip: float
  fp8_flops_per_chip: float | None = None

  @property
  def hbm_bytes_per_device(self) -> int:
    return self.hbm_bytes_per_chip // self.devices_per_chip

  @property
  def bf16_flops_per_device(self) -> float:
    return self.bf16_flops_per_chip / self.devices_per_chip

  @property
  def hbm_bytes_per_s_per_device(self) -> float:
    return self.hbm_bytes_per_s_per_chip / self.devices_per_chip

  @property
  def fp8_flops_per_device(self) -> float | None:
    if self.fp8_flops_per_chip is None:
      return None
    return self.fp8_flops_per_chip / self.devices_per_chip


GIB = 1024**3
CHIP_SPECS: dict[str, ChipSpec] = {
    "TPU v5e": ChipSpec("TPU v5e", 1, 16 * GIB, 197e12, 819e9),
    "TPU v5p": ChipSpec("TPU v5p", 1, 95 * GIB, 459e12, 2765e9),
    "TPU v6e": ChipSpec("TPU v6e", 1, 32 * GIB, 918e12, 1638e9),
    "TPU v7": ChipSpec("TPU v7", 2, 192 * GIB, 2307e12, 7380e9, 4614e12),
}


def roofline_ridge_point(peak_flops: float, hbm_bytes_per_s: float) -> float:
  """I_ridge = peak / bandwidth, in FLOPs per byte of HBM traffic.

  Kernels whose arithmetic intensity is below this number are bound by HBM
  bandwidth; above it they are bound by the MXU.
  """
  return peak_flops / hbm_bytes_per_s


def matmul_arithmetic_intensity(m: int, n: int, k: int, bytes_per_el: int = 2) -> float:
  """FLOPs per HBM byte for C[m,n] = A[m,k] @ B[k,n] with one read and write."""
  flops = 2.0 * m * n * k
  bytes_moved = bytes_per_el * (m * k + k * n + m * n)
  return flops / bytes_moved


def _tcmalloc_loaded() -> bool | None:
  """True/False on Linux (reads /proc/self/maps), None elsewhere."""
  maps = pathlib.Path("/proc/self/maps")
  if not maps.exists():
    return None
  return "tcmalloc" in maps.read_text(errors="ignore")


def _spec_summary(spec: ChipSpec) -> dict[str, Any]:
  fp8 = spec.fp8_flops_per_device
  return {
      "name": spec.name,
      "devices_per_chip": spec.devices_per_chip,
      "hbm_gib_per_device": spec.hbm_bytes_per_device / GIB,
      "bf16_tflops_per_device": spec.bf16_flops_per_device / 1e12,
      "hbm_gb_per_s_per_device": spec.hbm_bytes_per_s_per_device / 1e9,
      "bf16_ridge_flops_per_byte": roofline_ridge_point(
          spec.bf16_flops_per_device, spec.hbm_bytes_per_s_per_device
      ),
      "fp8_ridge_flops_per_byte": (
          roofline_ridge_point(fp8, spec.hbm_bytes_per_s_per_device)
          if fp8
          else None
      ),
  }


def inspect_tpu_environment(verbose: bool = True) -> dict[str, Any]:
  """Reports devices, live HBM, static chip properties and ridge points.

  Uses the Stable `torch.accelerator.*` API for anything device-agnostic and
  the Experimental `torch.tpu.get_device_properties()` for TPU-only facts.
  On a machine without a TPU it reports the offline spec table instead, so
  the roofline numbers are still available for planning.
  """
  info: dict[str, Any] = {
      "torch_version": torch.__version__,
      "tpu_available": tpu_available(),
      "env": {
          k: os.environ.get(k)
          for k in (
              "TORCH_TPU_DEFER_AND_FUSE",
              "TORCH_TPU_LAUNCH_BLOCKING",
              "TORCH_TPU_TIER2_COMPILATION_CACHE",
              "TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT",
              "LD_PRELOAD",
          )
      },
      "tcmalloc_loaded": _tcmalloc_loaded(),
  }

  if info["tpu_available"]:
    device = torch.accelerator.current_accelerator()
    free_b, total_b = torch.accelerator.get_memory_info()
    props = torch.tpu.get_device_properties()
    try:
      topology = tuple(props.topology)
    except RuntimeError:  # no topology registered for this device count
      topology = None
    info.update({
        "device": str(device),
        "device_count": torch.accelerator.device_count(),
        "current_device_index": torch.accelerator.current_device_index(),
        "hbm_free_gib": free_b / GIB,
        "hbm_total_gib": total_b / GIB,
        "eager_mode": str(torch.tpu.eager_mode),
        "properties": {
            "name": props.name,
            "topology": topology,
            "devices_per_chip": props.devices_per_chip,
            "hbm_bytes_per_device": props.hbm_bytes_per_device,
            "bf16_flops_per_device": props.bf16_flops_per_device,
            "sparse_cores_per_device": props.sparse_cores_per_device,
        },
    })
    spec = CHIP_SPECS.get(props.name)
    if spec is not None:
      bw = spec.hbm_bytes_per_s_per_device
      info["roofline"] = {
          "hbm_gb_per_s_per_device": bw / 1e9,
          "bf16_ridge_flops_per_byte": roofline_ridge_point(
              props.bf16_flops_per_device, bw
          ),
          "fp8_ridge_flops_per_byte": (
              roofline_ridge_point(spec.fp8_flops_per_device, bw)
              if spec.fp8_flops_per_device
              else None
          ),
      }
  else:
    info["offline_specs"] = {n: _spec_summary(s) for n, s in CHIP_SPECS.items()}

  if verbose:
    _section("1. TPU environment")
    print(f"torch {info['torch_version']}  tpu_available={info['tpu_available']}")
    if info["tpu_available"]:
      p = info["properties"]
      print(
          f"{p['name']}: {info['device_count']} device(s), topology"
          f" {p['topology']}, {p['devices_per_chip']} device(s)/chip,"
          f" {p['sparse_cores_per_device']} SparseCore(s)/device"
      )
      print(
          f"HBM free/total: {info['hbm_free_gib']:.2f} /"
          f" {info['hbm_total_gib']:.2f} GiB   eager_mode={info['eager_mode']}"
      )
      if "roofline" in info:
        r = info["roofline"]
        print(
            f"bf16 ridge: {r['bf16_ridge_flops_per_byte']:.0f} FLOP/B"
            + (
                f"   fp8 ridge: {r['fp8_ridge_flops_per_byte']:.0f} FLOP/B"
                if r["fp8_ridge_flops_per_byte"]
                else ""
            )
        )
    else:
      print("No TPU visible. Offline spec table (per PyTorch device):")
      for s in info["offline_specs"].values():
        fp8 = s["fp8_ridge_flops_per_byte"]
        print(
            f"  {s['name']:8s} {s['hbm_gib_per_device']:6.1f} GiB"
            f" {s['bf16_tflops_per_device']:8.1f} bf16 TFLOP/s"
            f" {s['hbm_gb_per_s_per_device']:7.0f} GB/s  ridge"
            f" {s['bf16_ridge_flops_per_byte']:4.0f} FLOP/B"
            + (f" (fp8 {fp8:.0f})" if fp8 else "")
        )
    if info["tcmalloc_loaded"] is False:
      print(
          "WARNING: tcmalloc is not loaded. On TPU VMs start Python with"
          " LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libtcmalloc_minimal.so.4"
      )
  return info


def tile_padding_report(shape: Sequence[int], dtype: torch.dtype = torch.float32) -> dict[str, Any]:
  """Estimates (8, 128) tile padding for the two minor-most dims of `shape`.

  TPU memory is laid out in 2D tiles: 8 sublanes x 128 lanes of 32-bit words.
  Narrow dtypes pack 32/bits elements per word, so in VMEM a bf16 tile covers
  (16, 128) elements and an 8-bit tile (32, 128). XLA chooses the real
  physical layout; on a TPU, `torch.tpu.get_device_layout_if_materialized(t)`
  reports it for a materialized tensor.
  """
  if len(shape) < 2:
    shape = (1,) * (2 - len(shape)) + tuple(shape)
  bits = torch.finfo(dtype).bits if dtype.is_floating_point else torch.iinfo(dtype).bits
  packing = max(1, 32 // bits)
  sublanes, lanes = 8 * packing, 128
  *batch, rows, cols = shape
  padded_rows = math.ceil(rows / sublanes) * sublanes
  padded_cols = math.ceil(cols / lanes) * lanes
  batch_elems = math.prod(batch) if batch else 1
  logical = batch_elems * rows * cols
  physical = batch_elems * padded_rows * padded_cols
  return {
      "shape": tuple(shape),
      "dtype": str(dtype),
      "tile": (sublanes, lanes),
      "padded_minor_dims": (padded_rows, padded_cols),
      "utilization": logical / physical,
      "wasted_bytes": (physical - logical) * bits // 8,
  }


# ==============================================================================
# 2. benchmark_execution_and_precision_modes()
# ==============================================================================


class TinyTransformerBlock(nn.Module):
  """Pre-norm attention + MLP block used to compare execution modes."""

  def __init__(self, hidden: int = 1024, num_heads: int = 8, mlp_ratio: int = 4):
    super().__init__()
    self.num_heads, self.head_dim = num_heads, hidden // num_heads
    self.norm1 = nn.RMSNorm(hidden, eps=1e-6)
    self.qkv = nn.Linear(hidden, 3 * hidden)
    self.proj = nn.Linear(hidden, hidden)
    self.norm2 = nn.RMSNorm(hidden, eps=1e-6)
    self.fc1 = nn.Linear(hidden, mlp_ratio * hidden)
    self.fc2 = nn.Linear(mlp_ratio * hidden, hidden)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    b, l, _ = x.shape
    qkv = self.qkv(self.norm1(x)).view(b, l, 3, self.num_heads, self.head_dim)
    q, k, v = (t.transpose(1, 2) for t in torch.unbind(qkv, dim=2))
    attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    x = x + self.proj(attn.transpose(1, 2).reshape(b, l, -1))
    return x + self.fc2(F.gelu(self.fc1(self.norm2(x)), approximate="tanh"))


@dataclasses.dataclass
class ModeResult:
  mode: str
  precision: str
  first_call_ms: float
  steady_step_ms: float
  max_abs_err: float


def _eager_mode_ctx(name: str) -> contextlib.AbstractContextManager:
  """Maps a mode name to torch.tpu.set_eager_mode(...) (no-op off TPU)."""
  if not tpu_available() or name == "compiled":
    return contextlib.nullcontext()
  modes = {
      "strict_eager": torch.tpu.EagerMode.DEFER_NEVER,
      "defer_and_fuse": torch.tpu.EagerMode.DEFER_AND_FUSE,
      "debug_eager": torch.tpu.EagerMode.DEFER_NEVER_AND_LAUNCH_BLOCKING,
  }
  return torch.tpu.set_eager_mode(modes[name])


def _precision_ctx(name: str) -> contextlib.AbstractContextManager:
  """Maps DEFAULT/HIGH/HIGHEST to torch.tpu.precision(...) (no-op off TPU)."""
  if not tpu_available():
    return contextlib.nullcontext()
  return torch.tpu.precision(getattr(torch.tpu.Precision, name))


def _timed(fn: Callable[[], torch.Tensor], device: torch.device, warmup: int,
           steps: int) -> tuple[float, float, torch.Tensor]:
  """Returns (first_call_ms, steady_step_ms, last_output).

  Mirrors the FLUX case-study methodology: warm up, dispatch the timed steps
  back to back, then synchronize once so device time is included.
  """
  t0 = time.perf_counter()
  out = fn()
  synchronize(device)
  first_ms = (time.perf_counter() - t0) * 1e3
  for _ in range(max(0, warmup - 1)):
    fn()
  synchronize(device)
  t0 = time.perf_counter()
  for _ in range(steps):
    out = fn()
  synchronize(device)
  return first_ms, (time.perf_counter() - t0) * 1e3 / steps, out


def benchmark_execution_and_precision_modes(
    batch: int = 8,
    seq_len: int = 512,
    hidden: int = 1024,
    num_heads: int = 8,
    modes: Sequence[str] = ("strict_eager", "defer_and_fuse", "compiled"),
    precisions: Sequence[str] = ("DEFAULT", "HIGH", "HIGHEST"),
    warmup: int = 3,
    steps: int = 10,
    device: torch.device | None = None,
    verbose: bool = True,
) -> list[ModeResult]:
  """Times a float32 transformer block across execution and precision modes.

  Modes: "strict_eager" (EagerMode.DEFER_NEVER, the default), "defer_and_fuse"
  (EagerMode.DEFER_AND_FUSE), "debug_eager"
  (EagerMode.DEFER_NEVER_AND_LAUNCH_BLOCKING, debugging only) and "compiled"
  (torch.compile(backend="tpu", dynamic=False, fullgraph=True)).

  Precision only changes float32 matmuls/convolutions on the MXU: DEFAULT is
  1 bf16 pass, HIGH 3 passes, HIGHEST 6 passes. `torch.tpu.precision` is a
  graph break inside a compiled region, so it wraps the compiled call from
  the outside here.

  Off TPU, the same harness runs plain CPU eager and torch.compile with the
  "eager" backend so the code path is testable on a laptop.
  """
  device = device or default_device()
  on_tpu = device.type == "tpu"
  torch.manual_seed(0)
  block_cpu = TinyTransformerBlock(hidden, num_heads).eval()
  x_cpu = torch.randn(batch, seq_len, hidden)
  with torch.no_grad():
    reference = block_cpu(x_cpu)  # CPU float32 reference
  block = copy.deepcopy(block_cpu).to(device)
  x = x_cpu.to(device)

  results: list[ModeResult] = []
  for mode in modes:
    for prec in precisions:
      torch._dynamo.reset()  # fresh trace per config: no cross-config reuse
      if mode == "compiled":
        backend = "tpu" if on_tpu else "eager"
        fn = torch.compile(block, backend=backend, dynamic=False, fullgraph=True)
      else:
        fn = block

      def run(fn=fn) -> torch.Tensor:
        with torch.no_grad():
          return fn(x)

      with _precision_ctx(prec), _eager_mode_ctx(mode):
        first, steady, out = _timed(run, device, warmup, steps)
      err = (out.detach().cpu() - reference).abs().max().item()
      results.append(ModeResult(mode, prec, first, steady, err))

  if verbose:
    _section("2. Execution modes x MXU precision")
    print(f"device={device} block: B={batch} S={seq_len} hidden={hidden} float32")
    print(f"{'mode':16s} {'precision':9s} {'first call':>12s} {'steady':>10s} {'max|err|':>10s}")
    for r in results:
      print(
          f"{r.mode:16s} {r.precision:9s} {r.first_call_ms:10.1f}ms"
          f" {r.steady_step_ms:8.2f}ms {r.max_abs_err:10.2e}"
      )
  return results


# ==============================================================================
# 3. FLUX DoubleStreamBlock: reference vs optimized (milestones 1 and 2)
# ==============================================================================


def flux_rope_reference(ids: torch.Tensor, axes_dim: Sequence[int],
                        theta: int = 10000) -> torch.Tensor:
  """BEFORE: 2x2 rotation matrices, shape (B, S, 1, D/2, 2, 2).

  Stores [[cos, -sin], [sin, cos]] for every frequency pair: four values where
  two would do, plus extra stack/reshape work that shows up as copies in XProf.
  """
  parts = []
  for i, dim in enumerate(axes_dim):
    pos = ids[..., i].float()
    scale = torch.arange(0, dim, 2, dtype=pos.dtype, device=pos.device) / dim
    angles = torch.einsum("...n,d->...nd", pos, 1.0 / theta**scale)
    mats = torch.stack(
        [torch.cos(angles), -torch.sin(angles), torch.sin(angles), torch.cos(angles)],
        dim=-1,
    )
    parts.append(mats.reshape(*mats.shape[:-1], 2, 2).float())
  return torch.cat(parts, dim=-3).unsqueeze(2)


def flux_rope_compact(ids: torch.Tensor, axes_dim: Sequence[int],
                      theta: int = 10000) -> torch.Tensor:
  """AFTER: compact [cos, sin] pairs, shape (B, S, 1, D/2, 2). Half the bytes."""
  parts = []
  for i, dim in enumerate(axes_dim):
    pos = ids[..., i].float()
    scale = torch.arange(0, dim, 2, dtype=pos.dtype, device=pos.device) / dim
    angles = torch.einsum("...n,d->...nd", pos, 1.0 / theta**scale)
    parts.append(torch.stack([torch.cos(angles).float(), torch.sin(angles).float()], dim=-1))
  return torch.cat(parts, dim=-2).unsqueeze(2)


class _FluxDoubleStreamBlockBase(nn.Module):
  """Shared parameters and forward body for the two FLUX block variants.

  A trimmed, self-contained copy of the DoubleStreamBlock used in the
  torch_tpu FLUX case study (examples/FLUX_optimization/flux.py): AdaLN-Zero
  modulation, fused QKV projections, QK RMSNorm, joint text+image attention
  with multi-axis RoPE, gated residuals and GELU MLPs. Subclasses only differ
  in how they split QKV, merge heads and apply RoPE, so they share a
  state_dict and parity can be checked exactly.
  """

  def __init__(self, hidden_size: int = 1024, num_heads: int = 8,
               mlp_ratio: float = 4.0, axes_dim: Sequence[int] = (16, 56, 56)):
    super().__init__()
    assert hidden_size % num_heads == 0
    self.num_heads, self.head_dim = num_heads, hidden_size // num_heads
    assert sum(axes_dim) == self.head_dim, "RoPE axes must sum to head_dim"
    self.axes_dim = tuple(axes_dim)
    mlp_hidden = int(hidden_size * mlp_ratio)
    self.img_mod = nn.Linear(hidden_size, 6 * hidden_size)
    self.txt_mod = nn.Linear(hidden_size, 6 * hidden_size)
    self.img_qkv = nn.Linear(hidden_size, 3 * hidden_size)
    self.txt_qkv = nn.Linear(hidden_size, 3 * hidden_size)
    self.img_q_norm = nn.RMSNorm(self.head_dim, eps=1e-6)
    self.img_k_norm = nn.RMSNorm(self.head_dim, eps=1e-6)
    self.txt_q_norm = nn.RMSNorm(self.head_dim, eps=1e-6)
    self.txt_k_norm = nn.RMSNorm(self.head_dim, eps=1e-6)
    self.img_proj = nn.Linear(hidden_size, hidden_size)
    self.txt_proj = nn.Linear(hidden_size, hidden_size)
    self.img_mlp = nn.Sequential(
        nn.Linear(hidden_size, mlp_hidden), nn.GELU(approximate="tanh"),
        nn.Linear(mlp_hidden, hidden_size))
    self.txt_mlp = nn.Sequential(
        nn.Linear(hidden_size, mlp_hidden), nn.GELU(approximate="tanh"),
        nn.Linear(mlp_hidden, hidden_size))
    self.attention_fn: Callable[..., torch.Tensor] = functools.partial(
        F.scaled_dot_product_attention, is_causal=False)

  # Hooks the two variants implement differently.
  def make_pe(self, ids: torch.Tensor) -> torch.Tensor:
    raise NotImplementedError

  def split_qkv(self, qkv: torch.Tensor) -> tuple[torch.Tensor, ...]:
    raise NotImplementedError

  def apply_rope(self, q: torch.Tensor, k: torch.Tensor,
                 pe: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    raise NotImplementedError

  def merge_heads(self, attn: torch.Tensor) -> torch.Tensor:
    raise NotImplementedError

  def forward(self, img: torch.Tensor, txt: torch.Tensor, vec: torch.Tensor,
              pe: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    hidden = img.shape[-1]
    img_mod = self.img_mod(F.silu(vec))[:, None, :].chunk(6, dim=-1)
    txt_mod = self.txt_mod(F.silu(vec))[:, None, :].chunk(6, dim=-1)
    i_shift1, i_scale1, i_gate1, i_shift2, i_scale2, i_gate2 = img_mod
    t_shift1, t_scale1, t_gate1, t_shift2, t_scale2, t_gate2 = txt_mod

    img_in = (1 + i_scale1) * F.layer_norm(img, (hidden,), eps=1e-6) + i_shift1
    img_q, img_k, img_v = self.split_qkv(self.img_qkv(img_in))
    img_q, img_k = self.img_q_norm(img_q).to(img_v), self.img_k_norm(img_k).to(img_v)

    txt_in = (1 + t_scale1) * F.layer_norm(txt, (hidden,), eps=1e-6) + t_shift1
    txt_q, txt_k, txt_v = self.split_qkv(self.txt_qkv(txt_in))
    txt_q, txt_k = self.txt_q_norm(txt_q).to(txt_v), self.txt_k_norm(txt_k).to(txt_v)

    q = torch.cat((txt_q, img_q), dim=1)  # (B, L_txt + L_img, H, D)
    k = torch.cat((txt_k, img_k), dim=1)
    v = torch.cat((txt_v, img_v), dim=1)
    q, k = self.apply_rope(q, k, pe)
    attn = self.attention_fn(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
    attn = self.merge_heads(attn)

    txt_len = txt.shape[1]
    txt_attn, img_attn = attn[:, :txt_len], attn[:, txt_len:]
    img = img + i_gate1 * self.img_proj(img_attn)
    img = img + i_gate2 * self.img_mlp(
        (1 + i_scale2) * F.layer_norm(img, (hidden,), eps=1e-6) + i_shift2)
    txt = txt + t_gate1 * self.txt_proj(txt_attn)
    txt = txt + t_gate2 * self.txt_mlp(
        (1 + t_scale2) * F.layer_norm(txt, (hidden,), eps=1e-6) + t_shift2)
    return img, txt


class FluxDoubleStreamBlockReference(_FluxDoubleStreamBlockBase):
  """BEFORE: einops-style K-first permute and 2x2 rotation-matrix RoPE.

  `split_qkv` is exactly what `einops.rearrange(qkv, "B L (K H D) -> K B L H
  D", K=3, H=H)` lowers to (a reshape then a permute), without the einops
  dependency. The forward pass only builds strided views; the cost appears in
  backward, where autograd materializes the K-first gradient in a new buffer
  (a `copy` op in XProf, named tt_jit_copy__as_strided_inverse in the FLUX
  traces).
  """

  def make_pe(self, ids: torch.Tensor) -> torch.Tensor:
    return flux_rope_reference(ids, self.axes_dim)

  def split_qkv(self, qkv):
    b, l, _ = qkv.shape
    return qkv.view(b, l, 3, self.num_heads, self.head_dim).permute(2, 0, 1, 3, 4).unbind(0)

  def apply_rope(self, q, k, pe):
    q_ = q.float().reshape(*q.shape[:-1], -1, 1, 2)
    k_ = k.float().reshape(*k.shape[:-1], -1, 1, 2)
    q_out = pe[..., 0] * q_[..., 0] + pe[..., 1] * q_[..., 1]
    k_out = pe[..., 0] * k_[..., 0] + pe[..., 1] * k_[..., 1]
    return q_out.reshape(*q.shape).type_as(q), k_out.reshape(*k.shape).type_as(k)

  def merge_heads(self, attn):
    b, h, l, d = attn.shape  # einops "B H L D -> B L (H D)"
    return attn.permute(0, 2, 1, 3).reshape(b, l, h * d)


class FluxDoubleStreamBlockOptimized(_FluxDoubleStreamBlockBase):
  """AFTER: zero-copy view + unbind, compact elementwise RoPE.

  Keeping the size-3 axis next to (H, D) means Q, K and V are slices of the
  projection buffer, and the backward pass writes their gradients straight
  back into the original layout. RoPE becomes four multiply-adds that XLA
  fuses with the surrounding ops under torch.compile.

  Set `use_splash_attention=True` on a TPU to swap SDPA for the Pallas
  SplashAttention op `torch.tpu.ops.splash_sdpa` (FLUX milestone 4, with the
  2048-token blocks the case study used).
  """

  def __init__(self, *args, use_splash_attention: bool = False,
               splash_block: int = 2048, **kwargs):
    super().__init__(*args, **kwargs)
    if use_splash_attention:
      if not tpu_available():
        raise RuntimeError("splash_sdpa needs a TPU and TorchTPU")

      def _splash(q, k, v):
        blk = min(splash_block, q.shape[-2])
        return torch.tpu.ops.splash_sdpa(
            q, k, v, is_causal=False, block_q=blk, block_kv=blk,
            block_q_dkv=blk, block_kv_dkv=blk)

      self.attention_fn = _splash

  def make_pe(self, ids: torch.Tensor) -> torch.Tensor:
    return flux_rope_compact(ids, self.axes_dim)

  def split_qkv(self, qkv):
    b, l, _ = qkv.shape
    return torch.unbind(qkv.view(b, l, 3, self.num_heads, self.head_dim), dim=2)

  def apply_rope(self, q, k, pe):
    cos, sin = pe[..., 0], pe[..., 1]
    b, s, h, d = q.shape
    q_ = q.float().view(b, s, h, d // 2, 2)
    k_ = k.float().view(b, s, h, d // 2, 2)
    q0, q1 = q_[..., 0], q_[..., 1]
    k0, k1 = k_[..., 0], k_[..., 1]
    q_out = torch.stack([q0 * cos - q1 * sin, q0 * sin + q1 * cos], dim=-1).view(b, s, h, d)
    k_out = torch.stack([k0 * cos - k1 * sin, k0 * sin + k1 * cos], dim=-1).view(b, s, h, d)
    return q_out.type_as(q), k_out.type_as(k)

  def merge_heads(self, attn):
    b, _, l, _ = attn.shape
    return attn.transpose(1, 2).reshape(b, l, -1)


def make_flux_inputs(batch: int = 2, img_len: int = 256, txt_len: int = 64,
                     hidden: int = 1024, axes_dim: Sequence[int] = (16, 56, 56),
                     device: torch.device | str = "cpu",
                     dtype: torch.dtype = torch.float32, seed: int = 0):
  """Returns (img, txt, vec, ids) for a FLUX block; RoPE ids are integer coords."""
  g = torch.Generator().manual_seed(seed)
  img = torch.randn(batch, img_len, hidden, generator=g, dtype=dtype)
  txt = torch.randn(batch, txt_len, hidden, generator=g, dtype=dtype)
  vec = torch.randn(batch, hidden, generator=g, dtype=dtype)
  ids = torch.randint(0, 64, (batch, img_len + txt_len, len(axes_dim)), generator=g)
  return tuple(t.to(device) for t in (img, txt, vec, ids))


def check_flux_parity(hidden: int = 256, num_heads: int = 2, img_len: int = 64,
                      txt_len: int = 16, axes_dim: Sequence[int] = (16, 56, 56),
                      device: torch.device | None = None,
                      dtype: torch.dtype = torch.float32,
                      atol: float = 1e-5, rtol: float = 1.3e-6,
                      verbose: bool = True) -> dict[str, float]:
  """Asserts forward AND backward parity between the two FLUX blocks.

  Same weights, same inputs; compares (img, txt) outputs plus every
  parameter gradient and the input gradients. Raises AssertionError on drift.
  """
  device = device or default_device()
  torch.manual_seed(0)
  ref = FluxDoubleStreamBlockReference(hidden, num_heads, axes_dim=axes_dim).to(device, dtype)
  opt = FluxDoubleStreamBlockOptimized(hidden, num_heads, axes_dim=axes_dim).to(device, dtype)
  opt.load_state_dict(ref.state_dict())

  img, txt, vec, ids = make_flux_inputs(2, img_len, txt_len, hidden, axes_dim, device, dtype)
  outs, grads = [], []
  for block in (ref, opt):
    block.zero_grad(set_to_none=True)
    i, t, v = (x.detach().clone().requires_grad_(True) for x in (img, txt, vec))
    o_img, o_txt = block(i, t, v, block.make_pe(ids).to(dtype))
    loss = o_img.float().square().mean() + o_txt.float().square().mean()
    loss.backward()
    outs.append((o_img.detach(), o_txt.detach()))
    grads.append([i.grad, t.grad, v.grad] + [p.grad for p in block.parameters()])

  max_out = max((a - b).abs().max().item() for a, b in zip(outs[0], outs[1]))
  for a, b in zip(outs[0], outs[1]):
    torch.testing.assert_close(b.cpu(), a.cpu(), atol=atol, rtol=rtol)
  max_grad = 0.0
  for a, b in zip(grads[0], grads[1]):
    torch.testing.assert_close(b.cpu(), a.cpu(), atol=atol, rtol=rtol)
    max_grad = max(max_grad, (a - b).abs().max().item())
  pe_ref, pe_new = ref.make_pe(ids), opt.make_pe(ids)
  report = {
      "max_abs_output_diff": max_out,
      "max_abs_grad_diff": max_grad,
      "pe_bytes_reference": pe_ref.numel() * pe_ref.element_size(),
      "pe_bytes_compact": pe_new.numel() * pe_new.element_size(),
  }
  if verbose:
    _section("3. FLUX DoubleStreamBlock: reference vs optimized")
    print(f"forward max|diff| = {max_out:.3e}   backward max|diff| = {max_grad:.3e}")
    print(
        f"RoPE table: {report['pe_bytes_reference']:,} B (2x2 matrices) ->"
        f" {report['pe_bytes_compact']:,} B (cos, sin)"
    )
  return report


# ==============================================================================
# 4. register_and_verify_pallas_kernel(): fused residual RMSNorm + SwiGLU
# ==============================================================================


def fused_rmsnorm_swiglu_reference(x: torch.Tensor, residual: torch.Tensor,
                                   norm_weight: torch.Tensor, w_gate: torch.Tensor,
                                   w_up: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
  """Pure-PyTorch reference: silu(rmsnorm(x + res) @ Wg) * (rmsnorm(x + res) @ Wu).

  `norm_weight` has shape (1, hidden) so the Pallas block for it is a legal
  2D tile. Accumulates in float32 like the MXU does.
  """
  h = x.float() + residual.float()
  y = h * torch.rsqrt(h.square().mean(-1, keepdim=True) + eps) * norm_weight.float()
  y = y.to(w_gate.dtype)
  g = torch.matmul(y.float(), w_gate.float())
  u = torch.matmul(y.float(), w_up.float())
  return (F.silu(g) * u).to(x.dtype)


@dataclasses.dataclass
class PallasTilePlan:
  rows: int
  hidden: int
  inter: int
  block_rows: int
  dtype_bytes: int
  aligned: bool
  problems: list[str]
  vmem_bytes: int

  @property
  def vmem_mib(self) -> float:
    return self.vmem_bytes / 2**20


def plan_pallas_tiles(rows: int, hidden: int, inter: int, dtype: torch.dtype = torch.bfloat16,
                      block_rows: int = 256) -> PallasTilePlan:
  """Checks (8, 128) alignment and estimates the kernel's VMEM footprint.

  Pallas double-buffers every BlockSpec input and output (DMA of block i+1
  overlaps compute on block i), so each block counts twice. The float32
  intermediates (h, g, u) are counted once.
  """
  nbytes = torch.tensor([], dtype=dtype).element_size()
  sublane = 8 * max(1, 4 // nbytes)  # 8 for f32, 16 for bf16 (packed)
  block_rows = min(block_rows, rows)
  problems = []
  if rows % block_rows:
    problems.append(f"rows={rows} is not a multiple of block_rows={block_rows}")
  if block_rows % sublane:
    problems.append(f"block_rows={block_rows} is not a multiple of {sublane} sublanes")
  for name, dim in (("hidden", hidden), ("inter", inter)):
    if dim % 128:
      problems.append(f"{name}={dim} is not a multiple of 128 lanes")
  in_blocks = (2 * block_rows * hidden + hidden + 2 * hidden * inter) * nbytes
  out_block = block_rows * inter * nbytes
  f32_scratch = (block_rows * hidden + 2 * block_rows * inter) * 4
  vmem = 2 * (in_blocks + out_block) + f32_scratch
  return PallasTilePlan(rows, hidden, inter, block_rows, nbytes, not problems, problems, vmem)


_PALLAS_OPS: dict[str, Any] = {}


def build_pallas_fused_rmsnorm_swiglu(block_rows: int = 256, eps: float = 1e-6,
                                      interpret: bool = False):
  """Returns the JAX function wrapping the Pallas kernel (needs `jax`).

  `interpret=True` runs the kernel body with the Pallas interpreter on CPU,
  which is how the --cpu-smoke path checks the kernel math without a TPU.

  The kernel grid walks the rows in `block_rows` tiles. Each grid step DMAs
  one (block_rows, hidden) tile of x and residual plus the full weights into
  VMEM, does the residual add + RMSNorm on the VPU in float32, runs both
  projections on the MXU with float32 accumulation, and writes one
  (block_rows, inter) output tile. The normalized activations never touch
  HBM, which is the whole point of fusing.
  """
  import jax
  import jax.numpy as jnp
  from jax.experimental import pallas as pl

  def kernel(x_ref, res_ref, w_ref, wg_ref, wu_ref, o_ref):
    h = x_ref[...].astype(jnp.float32) + res_ref[...].astype(jnp.float32)
    y = h * jax.lax.rsqrt(jnp.mean(h * h, axis=-1, keepdims=True) + eps)
    y = (y * w_ref[...].astype(jnp.float32)).astype(wg_ref.dtype)
    g = jnp.dot(y, wg_ref[...], preferred_element_type=jnp.float32)
    u = jnp.dot(y, wu_ref[...], preferred_element_type=jnp.float32)
    o_ref[...] = (jax.nn.silu(g) * u).astype(o_ref.dtype)

  # jax_op reads these jax.Array annotations to infer the torch op schema.
  def fused_rmsnorm_swiglu(x: jax.Array, residual: jax.Array, norm_weight: jax.Array,
                           w_gate: jax.Array, w_up: jax.Array) -> jax.Array:
    rows, hidden = x.shape
    inter = w_gate.shape[1]
    br = min(block_rows, rows)
    row_tile = pl.BlockSpec((br, hidden), lambda i: (i, 0))
    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((rows, inter), x.dtype),
        grid=(rows // br,),
        in_specs=[
            row_tile,
            row_tile,
            pl.BlockSpec((1, hidden), lambda i: (0, 0)),
            pl.BlockSpec((hidden, inter), lambda i: (0, 0)),
            pl.BlockSpec((hidden, inter), lambda i: (0, 0)),
        ],
        out_specs=pl.BlockSpec((br, inter), lambda i: (i, 0)),
        interpret=interpret,
    )(x, residual, norm_weight, w_gate, w_up)

  return fused_rmsnorm_swiglu


def _jax_installed() -> bool:
  try:
    import jax  # noqa: F401  pylint: disable=unused-import
    from jax.experimental import pallas  # noqa: F401  pylint: disable=unused-import
  except ImportError:
    return False
  return True


def register_and_verify_pallas_kernel(
    rows: int = 1024,
    hidden: int = 512,
    inter: int = 1024,
    dtype: torch.dtype = torch.bfloat16,
    block_rows: int = 256,
    verification_mode: str = "STATIC",
    op_name: str = "sprint01::fused_rmsnorm_swiglu",
    atol: float = 2e-2,
    rtol: float = 2e-2,
    verbose: bool = True,
) -> dict[str, Any]:
  """Plans, registers, verifies and runs the fused Pallas op.

  1. plan_pallas_tiles(): (8, 128) alignment and VMEM budget, on any machine.
  2. torch.tpu.pallas.jax_op(op_name, fn): registers a torch custom op whose
     fake kernel lets Dynamo trace it.
  3. torch.tpu.pallas.verifier.verify(op, args, mode=...): STATIC never
     executes the kernel and needs no JAX devices, so it is safe inside a
     process that already owns the TPU through TorchTPU. FULL adds CPU
     interpret-mode runs and autograd parity; it initializes JAX backends, so
     run it in its own process (see `--verify-pallas-full`).
  4. Runs the op eagerly and inside torch.compile(backend="tpu",
     fullgraph=True), and checks both against the PyTorch reference.

  Without a TPU (or without jax) only steps 1 and the reference math run.
  """
  plan = plan_pallas_tiles(rows, hidden, inter, dtype, block_rows)
  torch.manual_seed(0)
  x = torch.randn(rows, hidden, dtype=dtype)
  res = torch.randn(rows, hidden, dtype=dtype)
  w = torch.ones(1, hidden, dtype=dtype) + 0.1 * torch.randn(1, hidden, dtype=dtype)
  wg = (torch.randn(hidden, inter) / math.sqrt(hidden)).to(dtype)
  wu = (torch.randn(hidden, inter) / math.sqrt(hidden)).to(dtype)
  cpu_args = (x, res, w, wg, wu)
  ref = fused_rmsnorm_swiglu_reference(*cpu_args)
  report: dict[str, Any] = {"plan": dataclasses.asdict(plan), "vmem_mib": plan.vmem_mib,
                            "reference_shape": tuple(ref.shape), "pallas": "skipped"}

  if verbose:
    _section("4. Pallas: fused residual RMSNorm + SwiGLU")
    print(
        f"rows={rows} hidden={hidden} inter={inter} {dtype} block_rows={plan.block_rows}:"
        f" aligned={plan.aligned}, VMEM ~{plan.vmem_mib:.1f} MiB (double-buffered)"
    )
    for p in plan.problems:
      print("  alignment problem:", p)
  if not plan.aligned:
    raise ValueError("fix tile alignment before writing the kernel: " + "; ".join(plan.problems))

  if not _jax_installed():
    if verbose:
      print(f"jax not installed: ran the PyTorch reference only (output {tuple(ref.shape)}).")
    return report
  if not tpu_available():
    # No TPU: run the same kernel body in the Pallas CPU interpreter.
    import jax.numpy as jnp
    import numpy as np

    fn = build_pallas_fused_rmsnorm_swiglu(block_rows, interpret=True)
    jdt = jnp.bfloat16 if dtype == torch.bfloat16 else jnp.float32
    out = fn(*(jnp.asarray(t.float().numpy(), dtype=jdt) for t in cpu_args))
    out_t = torch.from_numpy(np.array(out, dtype=np.float32))
    torch.testing.assert_close(out_t, ref.float(), atol=atol, rtol=rtol)
    report.update({"pallas": "interpret",
                   "max_abs_err_interpret": (out_t - ref.float()).abs().max().item()})
    if verbose:
      print(f"Pallas interpret mode on CPU: grid={rows // plan.block_rows},"
            f" max|err| vs PyTorch reference {report['max_abs_err_interpret']:.3e}")
    return report

  verifier = torch.tpu.pallas.verifier
  if op_name not in _PALLAS_OPS:
    _PALLAS_OPS[op_name] = torch.tpu.pallas.jax_op(
        op_name, build_pallas_fused_rmsnorm_swiglu(block_rows))
  op = _PALLAS_OPS[op_name]

  device = default_device()
  dev_args = tuple(t.to(device) for t in cpu_args)
  vreport = verifier.verify(op, dev_args, mode=getattr(verifier.VerificationMode, verification_mode))
  if verbose:
    print(vreport.summary())
  vreport.raise_for_errors()

  eager_out = op(*dev_args)
  compiled = torch.compile(lambda *a: op(*a), backend="tpu", dynamic=False, fullgraph=True)
  compiled_out = compiled(*dev_args)
  synchronize(device)
  for name, out in (("eager", eager_out), ("compiled", compiled_out)):
    torch.testing.assert_close(out.cpu().float(), ref.float(), atol=atol, rtol=rtol)
  report.update({
      "pallas": "ran",
      "verification_passed": vreport.passed,
      "checked_phases": [p.value for p in vreport.checked_phases],
      "max_abs_err_eager": (eager_out.cpu().float() - ref.float()).abs().max().item(),
      "max_abs_err_compiled": (compiled_out.cpu().float() - ref.float()).abs().max().item(),
  })
  if verbose:
    print(f"eager max|err| {report['max_abs_err_eager']:.3e}   compiled max|err|"
          f" {report['max_abs_err_compiled']:.3e}")
  return report


def verify_pallas_full_in_isolation(rows: int = 256, hidden: int = 512, inter: int = 1024) -> None:
  """FULL verification on CPU interpret mode, for a process that owns no TPU.

  Run as:  JAX_PLATFORMS=cpu python <this file> --verify-pallas-full
  """
  if not _jax_installed() or not hasattr(torch, "tpu"):
    print("FULL verification needs jax and TorchTPU installed.")
    return
  verifier = torch.tpu.pallas.verifier
  op = torch.tpu.pallas.jax_op("sprint01::fused_rmsnorm_swiglu_full",
                               build_pallas_fused_rmsnorm_swiglu())
  args = (torch.randn(rows, hidden, dtype=torch.bfloat16),
          torch.randn(rows, hidden, dtype=torch.bfloat16),
          torch.ones(1, hidden, dtype=torch.bfloat16),
          torch.randn(hidden, inter, dtype=torch.bfloat16),
          torch.randn(hidden, inter, dtype=torch.bfloat16))
  report = verifier.verify(op, args, mode=verifier.VerificationMode.FULL)
  print(report.summary())
  report.raise_for_errors()


# ==============================================================================
# 5. StaticCacheAutoregressiveDecoder: decode without recompiling
# ==============================================================================


class StaticCacheAutoregressiveDecoder(nn.Module):
  """A tiny causal LM whose KV cache never changes shape.

  The pattern Hugging Face's StaticCache uses, reduced to its three rules:

  1. Preallocate. `k_cache` / `v_cache` are buffers of shape
     (layers, batch, heads, max_cache_len, head_dim), allocated once.
  2. Keep the write position on the device. `cache_len` is a 0-D int64
     tensor buffer, never a Python int, so reading it never forces a host
     sync and it never becomes a Dynamo guard or a compile-time constant.
  3. Write in place. New keys/values land via `index_copy_` at positions
     `cache_len + arange(T)`. Inside a graph TorchTPU lowers this to
     `stablehlo.dynamic_update_slice` and can donate the old buffer.

  Interface (stable; Part 2 of the series builds on it):

    reset_cache()                 zero the cache and set cache_len to 0
    prefill(input_ids)  (B, S)    -> logits (B, S, vocab); writes S slots
    decode(input_ids)   (B, 1)    -> logits (B, 1, vocab); writes 1 slot
    generate(prompt, n, ...)      greedy loop: 1 prefill + n decode calls
    cache_len                     0-D device tensor, number of filled slots

  Every prefill call with the same prompt length has identical input shapes,
  and so does every decode call. Under torch.compile(dynamic=False) that is
  exactly one graph for prefill and one for decode, however many tokens you
  generate. Attention masks padded slots with a position comparison instead
  of slicing the cache to its live length (slicing would change shapes).
  """

  def __init__(self, vocab_size: int = 256, hidden: int = 256, num_heads: int = 4,
               num_layers: int = 2, max_cache_len: int = 128, batch_size: int = 1,
               dtype: torch.dtype = torch.float32):
    super().__init__()
    self.num_heads, self.head_dim = num_heads, hidden // num_heads
    self.max_cache_len, self.num_layers = max_cache_len, num_layers
    self.embed = nn.Embedding(vocab_size, hidden)
    self.pos_embed = nn.Embedding(max_cache_len, hidden)
    self.layers = nn.ModuleList()
    for _ in range(num_layers):
      self.layers.append(nn.ModuleDict({
          "norm1": nn.RMSNorm(hidden, eps=1e-6),
          "qkv": nn.Linear(hidden, 3 * hidden, bias=False),
          "proj": nn.Linear(hidden, hidden, bias=False),
          "norm2": nn.RMSNorm(hidden, eps=1e-6),
          "up": nn.Linear(hidden, 4 * hidden, bias=False),
          "down": nn.Linear(4 * hidden, hidden, bias=False),
      }))
    self.norm_f = nn.RMSNorm(hidden, eps=1e-6)
    self.lm_head = nn.Linear(hidden, vocab_size, bias=False)
    cache_shape = (num_layers, batch_size, num_heads, max_cache_len, self.head_dim)
    self.register_buffer("k_cache", torch.zeros(cache_shape, dtype=dtype), persistent=False)
    self.register_buffer("v_cache", torch.zeros(cache_shape, dtype=dtype), persistent=False)
    self.register_buffer("cache_len", torch.zeros((), dtype=torch.long), persistent=False)
    self.register_buffer("slot_ids", torch.arange(max_cache_len), persistent=False)

  @torch.no_grad()
  def reset_cache(self) -> None:
    self.k_cache.zero_()
    self.v_cache.zero_()
    self.cache_len.zero_()

  def _forward_with_cache(self, input_ids: torch.Tensor) -> torch.Tensor:
    b, t = input_ids.shape
    positions = self.cache_len + torch.arange(t, device=input_ids.device)  # (T,), on device
    x = self.embed(input_ids) + self.pos_embed(positions)[None]
    # (T, max_cache_len): query at absolute position p sees slots <= p.
    # Unfilled slots are always > p, so the mask also hides them.
    mask = self.slot_ids[None, :] <= positions[:, None]
    for i, layer in enumerate(self.layers):
      qkv = layer["qkv"](layer["norm1"](x)).view(b, t, 3, self.num_heads, self.head_dim)
      q, k, v = (z.transpose(1, 2) for z in torch.unbind(qkv, dim=2))  # (B, H, T, D)
      self.k_cache[i].index_copy_(2, positions, k.to(self.k_cache.dtype))
      self.v_cache[i].index_copy_(2, positions, v.to(self.v_cache.dtype))
      attn = F.scaled_dot_product_attention(
          q, self.k_cache[i].to(q.dtype), self.v_cache[i].to(q.dtype), attn_mask=mask)
      x = x + layer["proj"](attn.transpose(1, 2).reshape(b, t, -1))
      x = x + layer["down"](F.silu(layer["up"](layer["norm2"](x))))
    self.cache_len.add_(t)  # in place, stays on device
    return self.lm_head(self.norm_f(x))

  def prefill(self, input_ids: torch.Tensor) -> torch.Tensor:
    """Writes the whole prompt into the cache. input_ids: (B, S) -> (B, S, V)."""
    return self._forward_with_cache(input_ids)

  def decode(self, input_ids: torch.Tensor) -> torch.Tensor:
    """Writes one token. input_ids: (B, 1) -> logits (B, 1, V)."""
    return self._forward_with_cache(input_ids)

  def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
    """Cache-free full-sequence forward, used as the parity reference."""
    self.reset_cache()
    out = self._forward_with_cache(input_ids)
    self.reset_cache()
    return out

  @torch.no_grad()
  def generate(self, prompt_ids: torch.Tensor, max_new_tokens: int = 20,
               prefill_fn: Callable | None = None,
               decode_fn: Callable | None = None) -> torch.Tensor:
    """Greedy decoding. Pass compiled prefill/decode callables to compile.

    The next token is picked with argmax on the device; the loop never calls
    .item(), so no step forces a device-to-host transfer.
    """
    prefill_fn, decode_fn = prefill_fn or self.prefill, decode_fn or self.decode
    if prompt_ids.shape[1] + max_new_tokens > self.max_cache_len:
      raise ValueError("prompt + max_new_tokens exceeds max_cache_len")
    self.reset_cache()
    logits = prefill_fn(prompt_ids)
    token = logits[:, -1:].argmax(-1)
    out = [token]
    for _ in range(max_new_tokens - 1):
      token = decode_fn(token)[:, -1:].argmax(-1)
      out.append(token)
    return torch.cat(out, dim=1)


class CompileCounter:
  """A torch.compile backend that counts graph compilations, then delegates.

  Each call is one Dynamo frame compile: a first trace or a recompile after a
  guard failure. Wraps "tpu" on TPU and "eager" elsewhere.
  """

  def __init__(self, backend: str | None = None):
    self.backend_name = backend or ("tpu" if tpu_available() else "eager")
    self.frame_count = 0

  def __call__(self, gm: torch.fx.GraphModule, example_inputs: list[Any]):
    self.frame_count += 1
    return torch._dynamo.lookup_backend(self.backend_name)(gm, example_inputs)


def count_decode_recompilations(prompt_len: int = 16, decode_steps: int = 20,
                                device: torch.device | None = None,
                                verbose: bool = True) -> dict[str, int]:
  """Predict, then check: compilations for a static cache vs a growing cat.

  Static cache: 1 prefill + `decode_steps` decode calls, compiled with
  dynamic=False. Expect 2 compilations total (one per phase).

  Growing cache: the dynamic_shapes doc example, torch.cat appends to the
  cache every step, compiled with dynamic=False. Every step has a new shape,
  so every step recompiles.
  """
  device = device or default_device()
  torch.manual_seed(0)
  model = StaticCacheAutoregressiveDecoder(max_cache_len=prompt_len + decode_steps + 8).to(device)
  model.eval()
  prompt = torch.randint(0, 256, (1, prompt_len), device=device)

  torch._dynamo.reset()
  static_counter = CompileCounter()
  prefill_c = torch.compile(model.prefill, backend=static_counter, dynamic=False, fullgraph=True)
  decode_c = torch.compile(model.decode, backend=static_counter, dynamic=False, fullgraph=True)
  tokens = model.generate(prompt, decode_steps + 1, prefill_fn=prefill_c, decode_fn=decode_c)
  synchronize(device)

  torch._dynamo.reset()
  growing_counter = CompileCounter()

  def decode_step(kv_cache: torch.Tensor, new_token: torch.Tensor) -> torch.Tensor:
    return torch.cat([kv_cache, new_token], dim=2)

  with torch._dynamo.config.patch(recompile_limit=64):
    step = torch.compile(decode_step, backend=growing_counter, dynamic=False)
    kv = torch.ones((1, 8, prompt_len, 128), device=device)
    new = torch.ones((1, 8, 1, 128), device=device)
    for _ in range(decode_steps):
      kv = step(kv, new)
  synchronize(device)

  result = {
      "generated_tokens": int(tokens.shape[1]),
      "static_cache_compilations": static_counter.frame_count,
      "growing_cat_compilations": growing_counter.frame_count,
  }
  if verbose:
    _section("5. Recompilations: static cache vs growing torch.cat")
    print(f"static cache : 1 prefill + {decode_steps} decode steps ->"
          f" {result['static_cache_compilations']} compilation(s)")
    print(f"growing cat  : {decode_steps} decode steps ->"
          f" {result['growing_cat_compilations']} compilation(s)")
  return result


# ==============================================================================
# 6. run_xprof_trace(): torch.profiler + TpuProfilerConfig + named scopes
# ==============================================================================


def step_with_host_sync(x: torch.Tensor) -> torch.Tensor:
  """ANTI-PATTERN: Python control flow on a device value.

  `if x.sum() > 0` converts a device boolean to a Python bool, which drains
  the stream and copies the value to the host. Under DeferAndFuse or
  torch.compile it also splits the graph at that point.
  """
  y = x @ x.transpose(-1, -2)
  if y.sum() > 0:
    y = y * 0.5
  return F.gelu(y)


def step_sync_free(x: torch.Tensor) -> torch.Tensor:
  """FIX: the same math with torch.where, so the decision stays on device."""
  y = x @ x.transpose(-1, -2)
  y = torch.where(y.sum() > 0, y * 0.5, y)
  return F.gelu(y)


@contextlib.contextmanager
def named_scope(name: str) -> Iterator[None]:
  """Labels a region so it is findable in XProf (TPU) or the CPU trace.

  On TPU this uses torch_tpu's named_scope, which tags the TPU ops themselves
  in eager, compiled and exported execution. That helper lives in
  torch_tpu._internal.profiler.named_scope and is not part of the public
  torch.tpu namespace in 0.2.0, so it is imported defensively; everywhere
  else torch.profiler.record_function marks the host-side range.
  """
  scope = None
  if tpu_available():
    try:
      from torch_tpu._internal.profiler import named_scope as _ns  # internal API
      scope = _ns.named_scope(name)
    except ImportError:
      scope = None
  with torch.profiler.record_function(name), (scope or contextlib.nullcontext()):
    yield


def run_xprof_trace(
    log_dir: str | os.PathLike[str] | None = None,
    steps: int = 5,
    size: int = 1024,
    enable_v7x_counters: bool = False,
    verbose: bool = True,
) -> dict[str, Any]:
  """Captures a host+device trace of the sync anti-pattern vs the fix.

  On TPU: torch.profiler with CPU and TPU activities and a TpuProfilerConfig
  (host_tracer_level=2, device_tracer_level=1, python_tracer_level=0,
  run_dir=log_dir). The .xplane.pb files open in XProf:

      pip install "setuptools<81" xprof tensorboard tensorboard-plugin-profile
      xprof --logdir=<log_dir> --port=6006

  `enable_v7x_counters=True` adds the Ironwood-only TensorCore performance
  counter sampling at 1 us intervals (experimental_options). Off TPU it
  records a CPU-only trace so the code path still runs.
  """
  log_dir = pathlib.Path(log_dir or tempfile.mkdtemp(prefix="xprof_sample01_"))
  log_dir.mkdir(parents=True, exist_ok=True)
  device = default_device()
  on_tpu = device.type == "tpu"
  x = torch.randn(size, size, device=device, dtype=torch.bfloat16 if on_tpu else torch.float32)

  activities = [torch.profiler.ProfilerActivity.CPU]
  kwargs: dict[str, Any] = {}
  if on_tpu:
    from torch.tpu.profiler import TpuProfilerConfig

    activities.append(torch.profiler.ProfilerActivity.TPU)
    experimental = None
    if enable_v7x_counters:
      experimental = {
          "tpu_enable_periodic_counter_sampling": True,
          "tpu_tc_perf_counter_sampling_options": (
              "interval_us:1 scaling:0 counter_size_bits:1 indices:10"
              " indices:11 indices:56 indices:57 indices:58"),
      }
    kwargs["experimental_config"] = TpuProfilerConfig(
        host_tracer_level=2, device_tracer_level=1, python_tracer_level=0,
        run_dir=log_dir, experimental_options=experimental)

  # Warm up outside the profiler so compilation does not pollute the trace.
  for fn in (step_with_host_sync, step_sync_free):
    fn(x)
  synchronize(device)

  with torch.profiler.profile(
      activities=activities,
      on_trace_ready=torch.profiler.tensorboard_trace_handler(str(log_dir)),
      **kwargs,
  ) as prof:
    for _ in range(steps):
      with named_scope("with_host_sync"):
        step_with_host_sync(x)
      with named_scope("sync_free"):
        step_sync_free(x)
      synchronize(device)
      prof.step()

  sort_key = "self_device_time_total" if on_tpu else "self_cpu_time_total"
  table = prof.key_averages().table(sort_by=sort_key, row_limit=8)
  files = sorted(str(p.relative_to(log_dir)) for p in log_dir.rglob("*") if p.is_file())
  if verbose:
    _section("6. Profiler trace")
    print(f"trace dir: {log_dir}")
    for f in files[:6]:
      print("  ", f)
    print(table)
  return {"log_dir": str(log_dir), "files": files, "table": table}


# ==============================================================================
# 7. cpu_vs_tpu_parity(): reusable numerical parity helper
# ==============================================================================


@dataclasses.dataclass
class ParityReport:
  passed: bool
  device: str
  num_tensors_compared: int
  max_abs_diff: float
  max_rel_diff: float
  message: str = ""

  def __bool__(self) -> bool:
    return self.passed


def _to(obj: Any, device: torch.device, requires_grad: bool = False) -> Any:
  def move(t):
    if not isinstance(t, torch.Tensor):
      return t
    out = t.detach().to(device).clone()
    if t.is_floating_point():
      out.requires_grad_(requires_grad or t.requires_grad)
    return out

  return pytree.tree_map(move, obj)


def cpu_vs_tpu_parity(fn: Callable[..., Any], *inputs: Any, atol: float = 1e-5,
                      rtol: float = 1.3e-6, device: torch.device | str | None = None,
                      check_grads: bool = False) -> ParityReport:
  """Runs `fn` on CPU and on `device` (default: the TPU) and compares outputs.

  `fn` may be a function or an nn.Module (deep-copied to each device so the
  weights are identical). Outputs may be any pytree of tensors. With
  `check_grads=True`, the sum of all floating outputs is backpropagated on
  both devices and input and parameter gradients are compared too.

  Pick tolerances that match the comparison: bf16 vs bf16 or float32 under
  Precision.HIGHEST vs CPU float32. Comparing bf16 against float32 measures
  quantization, not hardware drift.
  """
  device = torch.device(device) if device is not None else default_device()
  sides = []
  for dev in (torch.device("cpu"), device):
    f = copy.deepcopy(fn).to(dev) if isinstance(fn, nn.Module) else fn
    args = _to(inputs, dev, requires_grad=check_grads)
    out = f(*args)
    grads = []
    if check_grads:
      leaves = [o for o in pytree.tree_leaves(out)
                if isinstance(o, torch.Tensor) and o.is_floating_point() and o.requires_grad]
      if leaves:
        sum(o.float().sum() for o in leaves).backward()
      grads = [a.grad for a in pytree.tree_leaves(args)
               if isinstance(a, torch.Tensor) and a.grad is not None]
      if isinstance(f, nn.Module):
        grads += [p.grad for p in f.parameters() if p.grad is not None]
    synchronize(dev)
    sides.append([t for t in pytree.tree_leaves(out) if isinstance(t, torch.Tensor)] + grads)

  cpu_side, dev_side = sides
  if len(cpu_side) != len(dev_side):
    return ParityReport(False, str(device), 0, math.inf, math.inf,
                        f"output count mismatch: {len(cpu_side)} vs {len(dev_side)}")
  max_abs = max_rel = 0.0
  messages = []
  for a, b in zip(cpu_side, dev_side):
    b = b.detach().cpu()
    a = a.detach()
    if a.is_floating_point():
      diff = (a.double() - b.double()).abs()
      max_abs = max(max_abs, diff.max().item() if diff.numel() else 0.0)
      rel = diff / (a.double().abs() + 1e-12)
      max_rel = max(max_rel, rel.max().item() if rel.numel() else 0.0)
    try:
      torch.testing.assert_close(b, a, atol=atol, rtol=rtol)
    except AssertionError as e:
      messages.append(str(e).splitlines()[0])
  return ParityReport(not messages, str(device), len(cpu_side), max_abs, max_rel,
                      "; ".join(messages))


# ==============================================================================
# Part 2: Hugging Face on TorchTPU
# ==============================================================================
#
# Companion code for posts/blog-02-huggingface-transformers-v5-diffusers-on-
# torchtpu.md. Everything in this section is additive: nothing above it
# changed. `transformers`, `diffusers` and `kernels` are imported lazily inside
# each function, so this file still imports (and --cpu-smoke still runs)
# without them.
#
#   hf_libraries_available()            which optional HF libraries import
#   load_hf_causal_lm_on_tpu()          from_pretrained(..., device_map="tpu")
#   generate_with_static_cache()        generate(cache_implementation="static")
#   count_hf_decode_compilations()      predict, then check: StaticCache vs
#                                       DynamicCache under torch.compile
#   ragged_dot_reference()              CPU reference for a grouped matmul
#   ragged_dot_experts_reference()      PyTorch twin of the Hub kernel's
#                                       experts_forward
#   register_reference_ragged_dot_experts()
#   register_tokamax_ragged_dot_experts()
#                                       Kernels Hub tengomucho/ragged-dot-tpu
#   moe_decode_weight_bytes()           why the MoE gap grows with batch
#   tensor_parallel_linear_parity()     colwise + rowwise == full matmul
#   build_tp_diffusers_pipeline()       TensorParallelConfig on a TPU host
#
# Versions checked: transformers 5.16.1 (torch_tpu's pinned version), diffusers
# 0.43.0 (first release in this check with diffusers.TensorParallelConfig),
# kernels 0.19.1, and the v1 branch of the Hub kernel tengomucho/ragged-dot-tpu.

HF_KERNEL_REPO = "tengomucho/ragged-dot-tpu"
HF_KERNEL_EXPERTS_NAME = "tokamax_ragged_dot"
REFERENCE_EXPERTS_NAME = "sprint_ragged_dot_reference"


def hf_libraries_available() -> dict[str, bool]:
  """Reports which optional Hugging Face libraries are importable.

  Uses importlib.util.find_spec, so nothing heavy is imported here.
  """
  import importlib.util

  return {name: importlib.util.find_spec(name) is not None
          for name in ("transformers", "diffusers", "kernels")}


def _require(name: str) -> None:
  if not hf_libraries_available().get(name, False):
    raise ImportError(
        f"`{name}` is not installed. On a TPU VM: pip install torch-tpu"
        f" {name} --extra-index-url https://download.pytorch.org/whl/cpu")


def load_hf_causal_lm_on_tpu(
    model_id: str,
    *,
    dtype: torch.dtype = torch.bfloat16,
    device_map: str | None = None,
    experts_implementation: str | None = None,
    load_tokenizer: bool = True,
    **from_pretrained_kwargs: Any,
) -> tuple[nn.Module, Any]:
  """Loads an unmodified Transformers v5 causal LM straight onto the TPU.

  This is the whole port: `device_map="tpu"` makes from_pretrained place the
  weights on the TorchTPU device as they load (hf-torchtpu.md). Off TPU the
  default becomes "cpu", so the same call runs in tests.

  `experts_implementation` selects the MoE experts kernel by name, for example
  "tokamax_ragged_dot" after register_tokamax_ragged_dot_experts(). Leave it
  None for the library default ("grouped_mm" when it can dispatch).

  Returns (model, tokenizer); tokenizer is None when load_tokenizer=False.
  """
  _require("transformers")
  from transformers import AutoModelForCausalLM, AutoTokenizer

  if device_map is None:
    device_map = "tpu" if tpu_available() else "cpu"
  kwargs = dict(from_pretrained_kwargs)
  kwargs.update(dtype=dtype, device_map=device_map)
  if experts_implementation is not None:
    kwargs["experts_implementation"] = experts_implementation
  model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs).eval()
  tokenizer = AutoTokenizer.from_pretrained(model_id) if load_tokenizer else None
  return model, tokenizer


@torch.no_grad()
def generate_with_static_cache(model: nn.Module, input_ids: torch.Tensor,
                               max_new_tokens: int = 32,
                               attention_mask: torch.Tensor | None = None,
                               **generate_kwargs: Any) -> torch.Tensor:
  """Greedy generate() with a preallocated StaticCache.

  In transformers 5.16.1, `cache_implementation="static"` builds a
  StaticCache sized to the final length. When the model sits on a "tpu"
  device, generate() then compiles the decode step by itself with
  CompileConfig(backend="tpu", dynamic=False, mode="default")
  (PreTrainedModel._default_compile_config) and runs prefill eagerly. On CPU
  the same call runs uncompiled, which is what the tests use.
  """
  kwargs = dict(do_sample=False, cache_implementation="static")
  kwargs.update(generate_kwargs)
  if attention_mask is not None:
    kwargs["attention_mask"] = attention_mask
  return model.generate(input_ids, max_new_tokens=max_new_tokens, **kwargs)


def count_hf_decode_compilations(
    model: nn.Module,
    input_ids: torch.Tensor,
    decode_steps: int = 12,
    cache: str = "static",
    dynamic: bool | None = False,
    backend: str | None = None,
) -> dict[str, Any]:
  """Predict, then check: compiled decode steps for an HF model.

  Mirrors what generate() and torch_tpu's perflab DecodeStepper do: prefill
  runs eagerly once, then a compiled single-token step runs `decode_steps - 1`
  times with an explicit `cache_position`, `position_ids` and attention mask.

  cache="static":  StaticCache(config, max_cache_len=prompt + decode_steps).
                   Fixed shapes and a 0-D `cumulative_length` tensor, so the
                   attention mask is also a fixed (B, max_cache_len) tensor.
  cache="dynamic": DynamicCache. torch.cat grows keys/values by one slot per
                   step and the mask grows with it.

  The compile counter wraps "tpu" on a TPU and "eager" elsewhere (see
  CompileCounter in Part 1's section); Dynamo's shape guards behave the same.
  Returns the frame-compile count and the generated ids (prompt included).
  """
  _require("transformers")
  from transformers.cache_utils import DynamicCache, StaticCache

  if cache not in ("static", "dynamic"):
    raise ValueError("cache must be 'static' or 'dynamic'")
  device = input_ids.device
  batch, prompt_len = input_ids.shape
  total = prompt_len + decode_steps
  config = model.config
  torch._dynamo.reset()
  counter = CompileCounter(backend)
  if cache == "static":
    kv = StaticCache(config=config, max_cache_len=total)
  else:
    kv = DynamicCache(config=config)

  with torch.no_grad():
    out = model(input_ids=input_ids, past_key_values=kv, use_cache=True)
  token = out.logits[:, -1:].argmax(-1)

  def decode_step(tok, cache_position, attention_mask):
    return model(input_ids=tok, past_key_values=kv, cache_position=cache_position,
                 position_ids=cache_position[None].expand(tok.shape[0], -1),
                 attention_mask=attention_mask, use_cache=True).logits

  step = torch.compile(decode_step, backend=counter, dynamic=dynamic)
  tokens = [token]
  # Preallocate one contiguous position tensor per step up front, like
  # perflab's DecodeStepper. Not `arange(...)[i]`: on TPU a view passed into a
  # compiled function costs an eager copy (Part 1, Part C).
  positions = [torch.tensor([p], device=device) for p in range(prompt_len, total)]
  full_mask = torch.ones(batch, total, dtype=torch.long, device=device)
  with torch.no_grad(), torch._dynamo.config.patch(recompile_limit=max(64, decode_steps)):
    for i in range(decode_steps - 1):
      mask = full_mask if cache == "static" else full_mask[:, :prompt_len + i + 1]
      token = step(token, positions[i], mask)[:, -1:].argmax(-1)
      tokens.append(token)
  synchronize(device)
  return {
      "cache": cache,
      "dynamic": dynamic,
      "decode_calls": decode_steps - 1,
      "compilations": counter.frame_count,
      "sequence": torch.cat([input_ids] + tokens, dim=1),
  }


def ragged_dot_reference(lhs: torch.Tensor, rhs: torch.Tensor,
                         group_sizes: torch.Tensor) -> torch.Tensor:
  """Grouped matmul reference: rows sorted by group, weights stored [G, N, K].

  out[start_g:end_g] = lhs[start_g:end_g] @ rhs[g].T, the layout the Hub
  kernel uses (HF experts store [num_experts, out_features, in_features], so
  no transposed copy is made). Rows past group_sizes.sum() are zero here; the
  TPU kernel leaves them uninitialized. Shapes never depend on the routing,
  so this is safe under torch.compile, but it gathers one weight slab per row
  and is only meant as a CPU correctness reference.
  """
  num_groups = rhs.shape[0]
  ends = torch.cumsum(group_sizes, dim=0)
  rows = torch.arange(lhs.shape[0], device=lhs.device)
  group_of_row = torch.searchsorted(ends, rows, right=True)
  valid = group_of_row < num_groups
  w = rhs[group_of_row.clamp(max=num_groups - 1)]  # (M, N, K)
  acc = torch.promote_types(lhs.dtype, torch.float32)  # accumulate in >= f32
  out = torch.einsum("mk,mnk->mn", lhs.to(acc), w.to(acc)).to(lhs.dtype)
  return torch.where(valid[:, None], out, torch.zeros_like(out))


def ragged_dot_experts_reference(self: nn.Module, hidden_states: torch.Tensor,
                                 top_k_index: torch.Tensor,
                                 top_k_weights: torch.Tensor) -> torch.Tensor:
  """PyTorch twin of tengomucho/ragged-dot-tpu's `experts_forward` (v1).

  Same signature as transformers' grouped_mm_experts_forward, and the same
  algorithm the Hub kernel runs inside one jax_op: sort (token, expert) pairs
  by expert, count group sizes, one grouped matmul for gate+up, the gate
  activation in float32, a second grouped matmul for down, routing weights,
  then an inverse-permutation gather (not a scatter-add) and a float32 sum
  over each token's top-k experts. Gated experts without bias only, weights
  stored [E, N, K] with gate and up concatenated, as in Qwen3-MoE.
  """
  if getattr(self, "has_bias", False) or getattr(self, "is_transposed", False):
    raise NotImplementedError("reference supports gated, bias-free [E, N, K] experts")
  top_k = top_k_index.shape[-1]
  num_experts = self.gate_up_proj.shape[0]
  expert_ids = top_k_index.reshape(-1)
  perm = torch.argsort(expert_ids, stable=True)
  expert_ids = expert_ids[perm]
  group_sizes = (expert_ids[:, None] == torch.arange(
      num_experts, device=expert_ids.device)).sum(0)
  token_ids = perm // top_k
  gate_up = ragged_dot_reference(hidden_states[token_ids], self.gate_up_proj, group_sizes)
  gate, up = gate_up.chunk(2, dim=-1)
  act = self.act_fn(gate.float()).to(gate.dtype) * up
  out = ragged_dot_reference(act, self.down_proj, group_sizes)
  out = out * top_k_weights.reshape(-1)[perm][:, None].to(out.dtype)
  out = out[torch.argsort(perm)].float()
  return out.view(hidden_states.shape[0], top_k, -1).sum(dim=1).to(hidden_states.dtype)


def register_reference_ragged_dot_experts(name: str = REFERENCE_EXPERTS_NAME) -> str:
  """Registers ragged_dot_experts_reference in ALL_EXPERTS_FUNCTIONS.

  Exactly the registration path the Hub kernel uses, so you can exercise
  `experts_implementation=<name>` on a laptop. Returns the registered name.
  """
  _require("transformers")
  from transformers.integrations.moe import ALL_EXPERTS_FUNCTIONS

  ALL_EXPERTS_FUNCTIONS.register(name, ragged_dot_experts_reference)
  return name


def register_tokamax_ragged_dot_experts(repo_id: str = HF_KERNEL_REPO, version: int = 1,
                                        name: str = HF_KERNEL_EXPERTS_NAME,
                                        require_tpu: bool = True) -> str:
  """Loads the Tokamax ragged-dot kernel from the Kernels Hub and registers it.

  The recipe from hf-torchtpu.md and the kernel's README:

      kernel = get_kernel(repo_id, version=1, trust_remote_code=[repo_id])
      ALL_EXPERTS_FUNCTIONS.register("tokamax_ragged_dot", kernel.experts_forward)

  `trust_remote_code=[repo_id]` allow-lists exactly this repo instead of
  trusting all remote code. The kernel module imports torch_tpu, jax and
  tokamax at import time (tokamax.ragged_dot_general with
  implementation="mosaic_tpu_v2", wrapped by torch_tpu's jax_op), so it only
  loads on a TPU VM; off TPU this raises unless require_tpu=False.
  Then load the model with experts_implementation=<returned name>.
  """
  if require_tpu and not tpu_available():
    raise RuntimeError(
        f"{repo_id} is a TPU kernel (Pallas Mosaic via torch_tpu jax_op); run it on"
        " a TPU VM with torch_tpu, jax and tokamax installed, or use"
        " register_reference_ragged_dot_experts() on CPU.")
  _require("kernels")
  _require("transformers")
  from kernels import get_kernel
  from transformers.integrations.moe import ALL_EXPERTS_FUNCTIONS

  kernel = get_kernel(repo_id, version=version, trust_remote_code=[repo_id])
  ALL_EXPERTS_FUNCTIONS.register(name, kernel.experts_forward)
  return name


def moe_decode_weight_bytes(batch: int, top_k: int, num_experts: int, hidden: int,
                            moe_inter: int, dtype_bytes: int = 2) -> dict[str, float]:
  """Expert-weight bytes one MoE layer touches in one decode step.

  A back-of-envelope model, not a measurement. S = batch * top_k
  (token, expert) pairs; one gated expert holds 3 * hidden * moe_inter
  weights (gate, up, down).

  gathered_bytes: transformers' "batched_mm" path indexes
      gate_up_proj[expert_ids] and down_proj[expert_ids], so it materializes
      S weight slabs per layer, duplicates included. generate() switches
      "grouped_mm" to "batched_mm" for decode on every non-CPU device
      (GenerationMixin._optimize_model_for_decode, transformers 5.16.1).
  grouped_bytes: a grouped matmul (grouped_mm or a ragged dot) reads each
      ACTIVE expert once. With uniform routing the expected number of active
      experts is E * (1 - (1 - k/E) ** batch).
  """
  per_expert = 3 * hidden * moe_inter * dtype_bytes
  pairs = batch * top_k
  active = num_experts * (1.0 - (1.0 - top_k / num_experts) ** batch)
  return {
      "pairs": float(pairs),
      "expected_active_experts": active,
      "bytes_per_expert": float(per_expert),
      "gathered_bytes": float(pairs * per_expert),
      "grouped_bytes": active * per_expert,
      "ratio": pairs / active,
  }


def tensor_parallel_linear_parity(hidden: int = 64, inter: int = 256, tp_degree: int = 4,
                                  tokens: int = 8, seed: int = 0) -> dict[str, float]:
  """Shows why a colwise layer followed by a rowwise layer needs one all-reduce.

  Diffusers' _tp_plan marks Q/K/V and the first MLP projection "colwise" and
  the output projections "rowwise". Colwise splits a weight's output
  features, so each rank computes a slice of the activations with no
  communication; rowwise splits the next weight's input features to match,
  so each rank produces a partial sum of the full output, and one all-reduce
  (simulated here by a sum) recovers it. Pure PyTorch, any device.
  """
  if inter % tp_degree:
    raise ValueError(f"tp_degree={tp_degree} must divide inter={inter}")
  g = torch.Generator().manual_seed(seed)
  x = torch.randn(tokens, hidden, generator=g, dtype=torch.float64)
  w_up = torch.randn(inter, hidden, generator=g, dtype=torch.float64)    # nn.Linear layout
  w_down = torch.randn(hidden, inter, generator=g, dtype=torch.float64)
  full = F.gelu(x @ w_up.T) @ w_down.T
  shard = inter // tp_degree
  partials = []
  for r in range(tp_degree):
    up_r = w_up[r * shard:(r + 1) * shard]          # colwise: rows of W = out features
    down_r = w_down[:, r * shard:(r + 1) * shard]   # rowwise: cols of W = in features
    partials.append(F.gelu(x @ up_r.T) @ down_r.T)  # elementwise GELU is shard-local
  reduced = torch.stack(partials).sum(0)            # the one all-reduce
  return {
      "tp_degree": float(tp_degree),
      "max_abs_diff": (reduced - full).abs().max().item(),
      "weight_fraction_per_rank": 1.0 / tp_degree,
  }


def build_tp_diffusers_pipeline(
    model_id: str,
    transformer_class: str,
    *,
    dtype: torch.dtype = torch.bfloat16,
    compile_transformer: bool = True,
    pipeline_class: str = "DiffusionPipeline",
) -> Any:
  """Loads a Diffusers pipeline with its transformer sharded across the host's chips.

  Run one process per chip under torchrun (see the post for the launch
  lines). The recipe follows the Diffusers TPU guide and torch_tpu's
  distributed docs:

    1. dist.init_process_group(backend="tpu_dist")
    2. mesh = DeviceMesh("tpu", list(range(world_size)))
    3. <TransformerClass>.from_pretrained(..., subfolder="transformer",
       parallel_config=TensorParallelConfig(mesh=mesh)): each rank reads only
       its own slice of every sharded weight, as listed in the class's
       `_tp_plan`. Requirements enforced by diffusers: torch.distributed is
       initialized, no `device_map`, safetensors weights, and the TP degree
       divides the number of attention heads.
    4. Build the pipeline around the sharded transformer and move the other
       components (text encoder, VAE) to the local TPU.
    5. Optionally compile the transformer with backend="tpu", fullgraph=True,
       dynamic=False.

  `transformer_class` is the diffusers class name, for example
  "QwenImage21Transformer2DModel", "MiniMaxH3Transformer3DModel" or
  "FluxTransformer2DModel" (all ship a `_tp_plan` in diffusers 0.43.0).
  """
  _require("diffusers")
  import diffusers
  import torch.distributed as dist
  from torch.distributed.device_mesh import DeviceMesh

  if not tpu_available():
    raise RuntimeError("build_tp_diffusers_pipeline needs TPU chips and torchrun")
  if not hasattr(diffusers, "TensorParallelConfig"):
    raise ImportError("this diffusers has no TensorParallelConfig; upgrade diffusers")
  if not dist.is_initialized():
    dist.init_process_group(backend="tpu_dist")
  mesh = DeviceMesh("tpu", list(range(dist.get_world_size())))
  transformer = getattr(diffusers, transformer_class).from_pretrained(
      model_id, subfolder="transformer", dtype=dtype,
      parallel_config=diffusers.TensorParallelConfig(mesh=mesh))
  pipe = getattr(diffusers, pipeline_class).from_pretrained(
      model_id, transformer=transformer, dtype=dtype)
  for comp_name, comp in pipe.components.items():
    if comp_name != "transformer" and isinstance(comp, nn.Module):
      comp.to("tpu")
  if compile_transformer:
    pipe.transformer.compile(backend="tpu", fullgraph=True, dynamic=False)
  return pipe


def _hf_tiny_llama(seed: int = 0) -> nn.Module:
  """A randomly initialised 2-layer Llama; no download, a few hundred KB."""
  from transformers import LlamaConfig, LlamaForCausalLM

  torch.manual_seed(seed)
  cfg = LlamaConfig(vocab_size=128, hidden_size=64, intermediate_size=128,
                    num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                    max_position_embeddings=128)
  return LlamaForCausalLM(cfg).eval()


def _hf_cpu_smoke() -> None:
  """Part 2 CPU paths. Needs transformers for the HF parts; skips them otherwise."""
  _section("Part 2. Hugging Face on TorchTPU (CPU smoke)")
  libs = hf_libraries_available()
  print("optional libraries:", libs)
  tp = tensor_parallel_linear_parity()
  print(f"colwise + rowwise over {int(tp['tp_degree'])} shards, one all-reduce:"
        f" max|diff| vs full matmul = {tp['max_abs_diff']:.2e}")
  for b in (1, 8, 64):
    r = moe_decode_weight_bytes(b, 8, 128, 2048, 768)
    print(f"Qwen3-30B-A3B-shaped MoE layer, batch {b:2d}: batched_mm gathers"
          f" {r['gathered_bytes'] / 1e9:5.2f} GB, grouped reads"
          f" {r['grouped_bytes'] / 1e9:4.2f} GB ({r['ratio']:.1f}x)")
  if not libs["transformers"]:
    print("transformers not installed: skipped the Transformers checks.")
    return
  model = _hf_tiny_llama()
  ids = torch.randint(0, 128, (1, 8), generator=torch.Generator().manual_seed(0))
  dyn = model.generate(ids, max_new_tokens=12, do_sample=False)
  sta = generate_with_static_cache(model, ids, max_new_tokens=12)
  print("generate(): StaticCache tokens == DynamicCache tokens:", torch.equal(dyn, sta))
  for cache, dyn_flag in (("static", False), ("dynamic", False), ("dynamic", None)):
    r = count_hf_decode_compilations(model, ids, decode_steps=12, cache=cache,
                                     dynamic=dyn_flag)
    print(f"{cache:7s} cache, dynamic={str(dyn_flag):5s}: {r['decode_calls']} decode"
          f" calls -> {r['compilations']} compilation(s)")
  print("\nhf-cpu-smoke OK")


# ==============================================================================
# CLI
# ==============================================================================


def _cpu_smoke(log_dir: str | None) -> None:
  """Every pure-PyTorch path at laptop sizes. Finishes in seconds on CPU."""
  info = inspect_tpu_environment()
  print("tile padding, (20, 200) float32:", tile_padding_report((20, 200), torch.float32))
  print("tile padding, (20, 200) bfloat16:", tile_padding_report((20, 200), torch.bfloat16))
  benchmark_execution_and_precision_modes(
      batch=2, seq_len=32, hidden=128, num_heads=2, modes=("strict_eager", "compiled"),
      precisions=("DEFAULT",), warmup=1, steps=2)
  check_flux_parity(hidden=256, num_heads=2, img_len=32, txt_len=8)
  register_and_verify_pallas_kernel(rows=256, hidden=256, inter=512, block_rows=128)
  count_decode_recompilations(prompt_len=8, decode_steps=12)
  run_xprof_trace(log_dir=log_dir, steps=2, size=64)
  parity = cpu_vs_tpu_parity(TinyTransformerBlock(128, 2), torch.randn(2, 16, 128),
                             check_grads=True)
  _section("7. cpu_vs_tpu_parity")
  print(parity)
  assert parity.passed and info is not None
  print("\ncpu-smoke OK")


def main(argv: Sequence[str] | None = None) -> None:
  ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  ap.add_argument("--cpu-smoke", action="store_true", help="run every CPU-safe path")
  ap.add_argument("--all", action="store_true", help="run every section (TPU)")
  ap.add_argument("--section", action="append", default=[],
                  choices=["env", "modes", "flux", "pallas", "decoder", "xprof"])
  ap.add_argument("--log-dir", default=None, help="profiler output directory")
  ap.add_argument("--verify-pallas-full", action="store_true",
                  help="FULL Pallas verification in this process (use JAX_PLATFORMS=cpu)")
  ap.add_argument("--v7x-counters", action="store_true",
                  help="enable Ironwood TensorCore perf counter sampling in XProf")
  # Consumed by _preconfigure_env() before `import torch`; listed for --help.
  ap.add_argument("--defer-and-fuse", action="store_true", help="sets TORCH_TPU_DEFER_AND_FUSE=1")
  ap.add_argument("--launch-blocking", action="store_true", help="sets TORCH_TPU_LAUNCH_BLOCKING=1")
  ap.add_argument("--tier2-cache", default=None, help="TORCH_TPU_TIER2_COMPILATION_CACHE name")
  ap.add_argument("--tier3-cache", default=None, help="TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT")
  # Part 2 (Hugging Face) additions; nothing above changed.
  ap.add_argument("--hf-cpu-smoke", action="store_true",
                  help="Part 2: run the Hugging Face CPU paths")
  ap.add_argument("--hf-generate", default=None, metavar="MODEL_ID",
                  help="Part 2: load MODEL_ID with device_map='tpu' and generate"
                       " with a StaticCache")
  ap.add_argument("--hf-tokamax-moe", action="store_true",
                  help="Part 2: with --hf-generate, register the Kernels Hub"
                       " tengomucho/ragged-dot-tpu experts kernel first")
  args = ap.parse_args(argv)

  if args.hf_cpu_smoke:
    _hf_cpu_smoke()
    return
  if args.hf_generate:
    impl = register_tokamax_ragged_dot_experts() if args.hf_tokamax_moe else None
    model, tok = load_hf_causal_lm_on_tpu(args.hf_generate, experts_implementation=impl)
    inputs = tok("The future of AI is", return_tensors="pt").to(model.device)
    for label in ("first call (compiles decode)", "second call (cached graph)"):
      t0 = time.perf_counter()
      out = generate_with_static_cache(model, inputs["input_ids"], max_new_tokens=64,
                                       attention_mask=inputs["attention_mask"])
      synchronize(model.device)
      print(f"{label}: {time.perf_counter() - t0:.2f} s")
    print(tok.decode(out[0], skip_special_tokens=True))
    return

  if args.verify_pallas_full:
    verify_pallas_full_in_isolation()
    return
  if args.cpu_smoke:
    _cpu_smoke(args.log_dir)
    return
  sections = set(args.section) or ({"env", "modes", "flux", "pallas", "decoder", "xprof"}
                                    if args.all else {"env"})
  if "env" in sections:
    inspect_tpu_environment()
  if "modes" in sections:
    benchmark_execution_and_precision_modes(
        modes=("strict_eager", "defer_and_fuse", "debug_eager", "compiled"))
  if "flux" in sections:
    check_flux_parity(hidden=1024, num_heads=8, img_len=512, txt_len=128,
                      dtype=torch.float32, atol=1e-4, rtol=1e-4)
  if "pallas" in sections:
    register_and_verify_pallas_kernel()
  if "decoder" in sections:
    count_decode_recompilations()
  if "xprof" in sections:
    run_xprof_trace(log_dir=args.log_dir, enable_v7x_counters=args.v7x_counters)


if __name__ == "__main__":
  main()
