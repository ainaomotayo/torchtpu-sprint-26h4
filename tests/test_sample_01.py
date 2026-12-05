"""CPU-only tests for code/sample_01_torchtpu_execution_xprof_and_pallas.py.

Run:  python -m pytest tests/test_sample_01.py -q

These cover every pure-PyTorch path the post relies on. TPU-only calls
(torch.tpu.*, the jax_op registration, the TPU profiler activity) are guarded
in the sample and are exercised on a TPU VM with `--all`. If `jax` is
importable, the Pallas kernel itself is also checked in interpret mode.
"""

import importlib.util
import os
import pathlib
import sys

import pytest
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "sample_01", ROOT / "code" / "sample_01_torchtpu_execution_xprof_and_pallas.py")
s01 = importlib.util.module_from_spec(SPEC)
sys.modules["sample_01"] = s01
SPEC.loader.exec_module(s01)


def test_public_names_used_by_later_parts_exist():
  for name in ("inspect_tpu_environment", "benchmark_execution_and_precision_modes",
               "FluxDoubleStreamBlockReference", "FluxDoubleStreamBlockOptimized",
               "register_and_verify_pallas_kernel", "StaticCacheAutoregressiveDecoder",
               "run_xprof_trace", "cpu_vs_tpu_parity"):
    assert hasattr(s01, name), name


def test_no_tpu_on_ci():
  assert s01.tpu_available() is False
  assert s01.default_device().type == "cpu"


def test_env_flags_are_set_before_torch_import(monkeypatch, tmp_path):
  for k in ("TORCH_TPU_DEFER_AND_FUSE", "TORCH_TPU_LAUNCH_BLOCKING",
            "TORCH_TPU_TIER2_COMPILATION_CACHE", "TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT"):
    monkeypatch.delenv(k, raising=False)
  s01._preconfigure_env(["--defer-and-fuse", "--tier2-cache=my_cache",
                         f"--tier3-cache={tmp_path / 't3'}"])
  assert os.environ["TORCH_TPU_DEFER_AND_FUSE"] == "1"
  assert os.environ["TORCH_TPU_TIER2_COMPILATION_CACHE"] == "my_cache"
  assert (tmp_path / "t3").is_dir()


def test_offline_specs_match_torch_tpu_hardware_table():
  info = s01.inspect_tpu_environment(verbose=False)
  specs = info["offline_specs"]
  v7 = specs["TPU v7"]
  assert v7["devices_per_chip"] == 2
  assert v7["hbm_gib_per_device"] == pytest.approx(96.0)
  assert v7["bf16_tflops_per_device"] == pytest.approx(1153.5)
  assert specs["TPU v6e"]["bf16_ridge_flops_per_byte"] == pytest.approx(918e12 / 1638e9)
  assert specs["TPU v6e"]["fp8_ridge_flops_per_byte"] is None
  assert v7["fp8_ridge_flops_per_byte"] == pytest.approx(2 * v7["bf16_ridge_flops_per_byte"])


def test_matmul_intensity_crosses_ridge():
  # A (1 x 4096) @ (4096 x 4096) decode GEMV is deep in memory-bound territory,
  # a 4096^3 GEMM is compute bound on v6e.
  ridge = s01.roofline_ridge_point(918e12, 1638e9)
  assert s01.matmul_arithmetic_intensity(1, 4096, 4096) < 2
  assert s01.matmul_arithmetic_intensity(4096, 4096, 4096) > ridge


@pytest.mark.parametrize("shape,dtype,tile,util", [
    ((20, 200), torch.float32, (8, 128), 4000 / (24 * 256)),
    ((4096, 4096), torch.float32, (8, 128), 1.0),
    ((1024, 1, 1), torch.float32, (8, 128), 1 / 1024),
    ((20, 200), torch.bfloat16, (16, 128), 4000 / (32 * 256)),
])
def test_tile_padding(shape, dtype, tile, util):
  r = s01.tile_padding_report(shape, dtype)
  assert r["tile"] == tile
  assert r["utilization"] == pytest.approx(util)


def test_benchmark_harness_runs_every_config():
  res = s01.benchmark_execution_and_precision_modes(
      batch=1, seq_len=16, hidden=64, num_heads=2, modes=("strict_eager", "compiled"),
      precisions=("DEFAULT", "HIGHEST"), warmup=1, steps=1, verbose=False)
  assert [(r.mode, r.precision) for r in res] == [
      ("strict_eager", "DEFAULT"), ("strict_eager", "HIGHEST"),
      ("compiled", "DEFAULT"), ("compiled", "HIGHEST")]
  assert all(r.max_abs_err < 1e-5 for r in res)


def test_flux_forward_and_backward_parity():
  rep = s01.check_flux_parity(hidden=256, num_heads=2, img_len=24, txt_len=8, verbose=False)
  assert rep["max_abs_output_diff"] <= 1e-6
  assert rep["max_abs_grad_diff"] <= 1e-5
  assert rep["pe_bytes_compact"] * 2 == rep["pe_bytes_reference"]


def test_flux_split_is_zero_copy_vs_permuted():
  ref = s01.FluxDoubleStreamBlockReference(256, 2)
  opt = s01.FluxDoubleStreamBlockOptimized(256, 2)
  qkv = torch.randn(2, 10, 3 * 256)
  q_ref, _, _ = ref.split_qkv(qkv)
  q_opt, k_opt, _ = opt.split_qkv(qkv)
  torch.testing.assert_close(q_ref, q_opt, rtol=0, atol=0)
  # Both are views of the projection buffer in forward...
  assert q_opt.untyped_storage().data_ptr() == qkv.untyped_storage().data_ptr()
  assert k_opt.storage_offset() == 256
  # ...but only the reference walks the K axis first (stride over K is HxD,
  # the leading dim of the permuted 5D view), which is what backward copies.
  permuted = qkv.view(2, 10, 3, 2, 128).permute(2, 0, 1, 3, 4)
  assert not permuted.is_contiguous()


def test_rope_variants_agree_exactly():
  ids = torch.randint(0, 64, (2, 12, 3))
  ref = s01.FluxDoubleStreamBlockReference(256, 2)
  opt = s01.FluxDoubleStreamBlockOptimized(256, 2)
  q, k = torch.randn(2, 12, 2, 128), torch.randn(2, 12, 2, 128)
  a = ref.apply_rope(q, k, ref.make_pe(ids))
  b = opt.apply_rope(q, k, opt.make_pe(ids))
  for x, y in zip(a, b):
    torch.testing.assert_close(x, y, rtol=0, atol=0)


def test_pallas_tile_plan_flags_misalignment():
  ok = s01.plan_pallas_tiles(1024, 512, 1024, torch.bfloat16, 256)
  assert ok.aligned and ok.vmem_mib < 16
  bad = s01.plan_pallas_tiles(1000, 500, 1024, torch.bfloat16, 200)
  assert not bad.aligned
  assert any("128 lanes" in p for p in bad.problems)
  assert any("16 sublanes" in p for p in bad.problems)
  with pytest.raises(ValueError):
    s01.register_and_verify_pallas_kernel(rows=1000, hidden=500, verbose=False)


def test_fused_reference_matches_unfused_math():
  torch.manual_seed(0)
  x, r = torch.randn(32, 128), torch.randn(32, 128)
  w = torch.rand(1, 128) + 0.5
  wg, wu = torch.randn(128, 256), torch.randn(128, 256)
  h = x + r
  y = torch.nn.functional.rms_norm(h, (128,), eps=1e-6) * w
  expected = torch.nn.functional.silu(y @ wg) * (y @ wu)
  torch.testing.assert_close(s01.fused_rmsnorm_swiglu_reference(x, r, w, wg, wu), expected,
                             atol=1e-4, rtol=1e-4)


def test_pallas_kernel_interpret_mode_matches_reference():
  pytest.importorskip("jax")
  rep = s01.register_and_verify_pallas_kernel(
      rows=256, hidden=256, inter=384, dtype=torch.float32, block_rows=64,
      atol=1e-4, rtol=1e-4, verbose=False)
  assert rep["pallas"] == "interpret"
  assert rep["max_abs_err_interpret"] < 1e-4


def test_static_cache_decoder_matches_full_recompute():
  torch.manual_seed(0)
  m = s01.StaticCacheAutoregressiveDecoder(max_cache_len=40).eval()
  prompt = torch.randint(0, 256, (1, 7))
  with torch.no_grad():
    tokens = m.generate(prompt, max_new_tokens=6)
    assert m.cache_len.dim() == 0 and int(m.cache_len) == 7 + 5
    # Recompute every step from scratch with no cache and compare greedy picks.
    seq = prompt
    for t in range(6):
      nxt = m(seq)[:, -1:].argmax(-1)
      assert torch.equal(nxt, tokens[:, t:t + 1])
      seq = torch.cat([seq, nxt], dim=1)


def test_static_cache_logits_match_full_recompute():
  torch.manual_seed(1)
  m = s01.StaticCacheAutoregressiveDecoder(max_cache_len=32).eval()
  ids = torch.randint(0, 256, (1, 10))
  with torch.no_grad():
    full = m(ids)
    m.reset_cache()
    pre = m.prefill(ids[:, :6])
    steps = [m.decode(ids[:, i:i + 1]) for i in range(6, 10)]
  torch.testing.assert_close(pre, full[:, :6], atol=1e-5, rtol=1e-5)
  torch.testing.assert_close(torch.cat(steps, 1), full[:, 6:], atol=1e-5, rtol=1e-5)


def test_generate_rejects_overflow():
  m = s01.StaticCacheAutoregressiveDecoder(max_cache_len=8)
  with pytest.raises(ValueError):
    m.generate(torch.zeros(1, 6, dtype=torch.long), max_new_tokens=4)


def test_static_cache_compiles_twice_growing_cat_every_step():
  res = s01.count_decode_recompilations(prompt_len=8, decode_steps=20, verbose=False)
  assert res["generated_tokens"] == 21
  assert res["static_cache_compilations"] == 2
  assert res["growing_cat_compilations"] == 20


def test_host_sync_fix_is_numerically_identical():
  x = torch.randn(16, 16)
  torch.testing.assert_close(s01.step_with_host_sync(x), s01.step_sync_free(x))
  x = -torch.ones(16, 16)  # exercise the other branch too
  torch.testing.assert_close(s01.step_with_host_sync(x), s01.step_sync_free(x))


def test_xprof_trace_writes_a_trace(tmp_path):
  out = s01.run_xprof_trace(log_dir=tmp_path, steps=1, size=32, verbose=False)
  assert any(f.endswith(".json") for f in out["files"])
  assert "with_host_sync" in out["table"] and "sync_free" in out["table"]


def test_parity_helper_module_and_function():
  block = s01.TinyTransformerBlock(64, 2)
  rep = s01.cpu_vs_tpu_parity(block, torch.randn(1, 8, 64), atol=1e-6, rtol=1e-6,
                              check_grads=True)
  assert rep.passed and bool(rep) and rep.num_tensors_compared > 1
  rep2 = s01.cpu_vs_tpu_parity(lambda a, b: (a @ b, a + 1), torch.randn(4, 4),
                               torch.randn(4, 4))
  assert rep2.passed and rep2.num_tensors_compared == 2 and rep2.max_abs_diff == 0.0
