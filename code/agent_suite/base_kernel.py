"""Base kernel for the Part 5 kernel request: fused residual RMSNorm + SwiGLU.

`requests/05-kernel-request.json` names this file as `base_kernel_path`. It has
the shape tpu-model-onboarding's `extract_kernel_reference.py` writes for an
op XLA generated itself (no custom call, so no kernel file exists): an
importable module with a `computation(*args, **kwargs)` entry point and a
`get_dummy_inputs()` fixture. tpu-kernel-development converts it to Pallas
and checks every iteration against values captured from it
(`capture_torch_golden.py`).

The math is the Part 1 reference, imported from
`code/sample_01_torchtpu_execution_xprof_and_pallas.py`
(`fused_rmsnorm_swiglu_reference`), so the kernel the agent tunes and the
kernel you wrote by hand in Part 1 are checked against the same function.

    python code/agent_suite/base_kernel.py      # runs the reference on CPU
"""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import torch

_CODE = Path(__file__).resolve().parents[1]
_SAMPLE_01 = _CODE / "sample_01_torchtpu_execution_xprof_and_pallas.py"

# The prefill case from served_calls in 05-kernel-request.json.
ROWS, HIDDEN, INTER = 2048, 1024, 2048
DTYPE = torch.bfloat16


def _sample_01():
  name = "sample_01_torchtpu_execution_xprof_and_pallas"
  if name not in sys.modules:
    spec = importlib.util.spec_from_file_location(name, _SAMPLE_01)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
  return sys.modules[name]


def computation(x: torch.Tensor, residual: torch.Tensor, norm_weight: torch.Tensor,
                w_gate: torch.Tensor, w_up: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
  """silu(rmsnorm(x + residual) @ w_gate) * (rmsnorm(x + residual) @ w_up)."""
  return _sample_01().fused_rmsnorm_swiglu_reference(x, residual, norm_weight, w_gate, w_up, eps)


def get_dummy_inputs(rows: int = ROWS, hidden: int = HIDDEN, inter: int = INTER,
                     dtype: torch.dtype = DTYPE, seed: int = 0) -> tuple[torch.Tensor, ...]:
  """Seeded inputs at the served call shapes (norm_weight is (1, hidden), a legal 2D tile)."""
  g = torch.Generator().manual_seed(seed)
  x = torch.randn(rows, hidden, generator=g).to(dtype)
  res = torch.randn(rows, hidden, generator=g).to(dtype)
  w = (1.0 + 0.1 * torch.randn(1, hidden, generator=g)).to(dtype)
  wg = (torch.randn(hidden, inter, generator=g) / math.sqrt(hidden)).to(dtype)
  wu = (torch.randn(hidden, inter, generator=g) / math.sqrt(hidden)).to(dtype)
  return x, res, w, wg, wu


if __name__ == "__main__":
  out = computation(*get_dummy_inputs())
  print("computation ->", tuple(out.shape), out.dtype, f"mean |y| = {out.float().abs().mean():.4f}")
