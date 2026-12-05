"""CPU-only tests for the "Part 2: Hugging Face on TorchTPU" section of
code/sample_01_torchtpu_execution_xprof_and_pallas.py (Part 2 of the series).

Run:  python -m pytest tests/test_sample_01_hf.py -q

Pure-PyTorch helpers are always tested. Tests that need `transformers` skip
cleanly when it is not installed; they build tiny randomly initialised models
from a config, so nothing is downloaded. TPU-only paths (device_map="tpu",
the Kernels Hub kernel, TensorParallelConfig under torchrun) must refuse to run
on CPU, which is tested too.
"""

import importlib.util
import pathlib
import sys

import pytest
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "sample_01_hf", ROOT / "code" / "sample_01_torchtpu_execution_xprof_and_pallas.py")
s01 = importlib.util.module_from_spec(SPEC)
sys.modules["sample_01_hf"] = s01
SPEC.loader.exec_module(s01)

HAS_TRANSFORMERS = importlib.util.find_spec("transformers") is not None
needs_transformers = pytest.mark.skipif(not HAS_TRANSFORMERS,
                                        reason="transformers not installed")


# ----------------------------------------------------------- always run
def test_part2_names_exist_and_part1_names_unchanged():
  for name in ("hf_libraries_available", "load_hf_causal_lm_on_tpu",
               "generate_with_static_cache", "count_hf_decode_compilations",
               "ragged_dot_reference", "ragged_dot_experts_reference",
               "register_reference_ragged_dot_experts",
               "register_tokamax_ragged_dot_experts", "moe_decode_weight_bytes",
               "tensor_parallel_linear_parity", "build_tp_diffusers_pipeline"):
    assert callable(getattr(s01, name)), name
  for name in ("StaticCacheAutoregressiveDecoder", "cpu_vs_tpu_parity",
               "count_decode_recompilations", "CompileCounter"):
    assert hasattr(s01, name), name
  assert s01.HF_KERNEL_REPO == "tengomucho/ragged-dot-tpu"
  assert s01.HF_KERNEL_EXPERTS_NAME == "tokamax_ragged_dot"


def test_hf_libraries_available_reports_bools():
  libs = s01.hf_libraries_available()
  assert set(libs) == {"transformers", "diffusers", "kernels"}
  assert all(isinstance(v, bool) for v in libs.values())


@pytest.mark.parametrize("tp", [1, 2, 4, 8])
def test_colwise_then_rowwise_needs_one_all_reduce(tp):
  r = s01.tensor_parallel_linear_parity(hidden=32, inter=128, tp_degree=tp)
  assert r["max_abs_diff"] < 1e-9
  assert r["weight_fraction_per_rank"] == pytest.approx(1 / tp)


def test_tp_degree_must_divide_the_sharded_dim():
  with pytest.raises(ValueError):
    s01.tensor_parallel_linear_parity(inter=100, tp_degree=8)


def test_moe_weight_traffic_model():
  # Qwen3-30B-A3B shapes (perflab model_configs): hidden 2048, moe_inter 768,
  # 128 experts, 8 active per token.
  b1 = s01.moe_decode_weight_bytes(1, 8, 128, 2048, 768)
  assert b1["bytes_per_expert"] == 3 * 2048 * 768 * 2 == 9_437_184
  assert b1["ratio"] == pytest.approx(1.0)  # one token: 8 distinct experts
  ratios = [s01.moe_decode_weight_bytes(b, 8, 128, 2048, 768)["ratio"]
            for b in (1, 2, 4, 8, 16, 32, 64)]
  assert ratios == sorted(ratios)          # the gap only grows with batch
  b64 = s01.moe_decode_weight_bytes(64, 8, 128, 2048, 768)
  assert 4.0 < b64["ratio"] < 4.2
  assert b64["expected_active_experts"] < 128


def _ragged_dot_loop(lhs, rhs, group_sizes):
  out = torch.zeros(lhs.shape[0], rhs.shape[1], dtype=lhs.dtype)
  start = 0
  for g, n in enumerate(group_sizes.tolist()):
    out[start:start + n] = lhs[start:start + n] @ rhs[g].T
    start += n
  return out


@pytest.mark.parametrize("sizes", [[3, 0, 5, 2], [0, 0, 10, 0], [1, 1, 1, 1], [2, 2, 0, 1]])
def test_ragged_dot_reference_matches_a_python_loop(sizes):
  torch.manual_seed(0)
  m = 10
  lhs = torch.randn(m, 16, dtype=torch.float64)
  rhs = torch.randn(len(sizes), 24, 16, dtype=torch.float64)  # [G, N, K]
  gs = torch.tensor(sizes)
  got = s01.ragged_dot_reference(lhs, rhs, gs)
  torch.testing.assert_close(got, _ragged_dot_loop(lhs, rhs, gs))
  # Rows past sum(group_sizes) belong to no group and come back as zeros.
  assert torch.all(got[int(gs.sum()):] == 0)


def test_ragged_dot_reference_compiles_without_graph_breaks():
  torch._dynamo.reset()
  lhs, rhs = torch.randn(12, 8), torch.randn(4, 6, 8)
  gs = torch.tensor([5, 0, 4, 3])
  fn = torch.compile(s01.ragged_dot_reference, backend="eager", fullgraph=True, dynamic=False)
  torch.testing.assert_close(fn(lhs, rhs, gs), s01.ragged_dot_reference(lhs, rhs, gs))
  # New routing, same shapes: the same graph serves every decode step.
  torch.testing.assert_close(fn(lhs, rhs, torch.tensor([0, 12, 0, 0])),
                             _ragged_dot_loop(lhs, rhs, torch.tensor([0, 12, 0, 0])))


def test_tpu_only_helpers_refuse_cpu():
  with pytest.raises(RuntimeError, match="TPU"):
    s01.register_tokamax_ragged_dot_experts()
  with pytest.raises((RuntimeError, ImportError)):
    s01.build_tp_diffusers_pipeline("Qwen/Qwen-Image-2.1", "QwenImage21Transformer2DModel")


def test_hf_cpu_smoke_cli_runs(capsys):
  s01.main(["--hf-cpu-smoke"])
  out = capsys.readouterr().out
  assert "colwise + rowwise over 4 shards" in out
  if HAS_TRANSFORMERS:
    assert "hf-cpu-smoke OK" in out
  else:
    assert "transformers not installed" in out


# ------------------------------------------------- needs transformers
def _tiny_qwen3_moe(seed=0):
  from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

  cfg = Qwen3MoeConfig(vocab_size=128, hidden_size=64, intermediate_size=128,
                       moe_intermediate_size=32, num_hidden_layers=2,
                       num_attention_heads=4, num_key_value_heads=2, num_experts=8,
                       num_experts_per_tok=2, max_position_embeddings=128,
                       decoder_sparse_step=1, mlp_only_layers=[])
  torch.manual_seed(seed)
  model = Qwen3MoeForCausalLM(cfg).eval()
  for name, p in model.named_parameters():
    if p.dim() == 3:  # stacked expert weights are allocated with torch.empty
      torch.nn.init.normal_(p, std=0.05)
  return model


@needs_transformers
def test_static_cache_generate_matches_dynamic_cache():
  model = s01._hf_tiny_llama()
  ids = torch.randint(0, 128, (2, 8), generator=torch.Generator().manual_seed(1))
  dyn = model.generate(ids, max_new_tokens=10, do_sample=False)
  sta = s01.generate_with_static_cache(model, ids, max_new_tokens=10)
  assert torch.equal(dyn, sta)


@needs_transformers
def test_hf_static_cache_compiles_once_dynamic_cache_every_step():
  model = s01._hf_tiny_llama()
  ids = torch.randint(0, 128, (1, 8), generator=torch.Generator().manual_seed(0))
  ref = model.generate(ids, max_new_tokens=12, do_sample=False)
  static = s01.count_hf_decode_compilations(model, ids, 12, cache="static", dynamic=False)
  growing = s01.count_hf_decode_compilations(model, ids, 12, cache="dynamic", dynamic=False)
  bounded = s01.count_hf_decode_compilations(model, ids, 12, cache="dynamic", dynamic=None)
  assert static["compilations"] == 1                       # prefill is eager
  assert growing["compilations"] == growing["decode_calls"] == 11
  assert 1 < bounded["compilations"] <= 3                   # automatic dynamic
  for r in (static, growing, bounded):
    assert torch.equal(r["sequence"], ref)                  # same greedy tokens


@needs_transformers
def test_static_cache_length_is_a_0d_tensor():
  from transformers.cache_utils import StaticCache

  model = s01._hf_tiny_llama()
  cache = StaticCache(config=model.config, max_cache_len=16)
  with torch.no_grad():
    model(input_ids=torch.randint(0, 128, (1, 5)), past_key_values=cache, use_cache=True)
  layer = cache.layers[0]
  assert layer.cumulative_length.dim() == 0
  assert int(layer.cumulative_length) == 5
  assert layer.keys.shape[2] == 16                          # [B, H_kv, max_cache_len, D]


@needs_transformers
def test_reference_experts_kernel_registers_and_matches_eager():
  name = s01.register_reference_ragged_dot_experts()
  model = _tiny_qwen3_moe()
  ids = torch.randint(0, 128, (2, 10), generator=torch.Generator().manual_seed(0))
  outs = {}
  for impl in ("eager", "grouped_mm", name):
    model.set_experts_implementation(impl)
    with torch.no_grad():
      outs[impl] = model(ids).logits
  torch.testing.assert_close(outs[name], outs["eager"], atol=1e-5, rtol=1e-5)
  torch.testing.assert_close(outs["grouped_mm"], outs["eager"], atol=1e-5, rtol=1e-5)


@needs_transformers
def test_load_with_experts_implementation_through_from_pretrained(tmp_path):
  name = s01.register_reference_ragged_dot_experts()
  model = _tiny_qwen3_moe()
  model.save_pretrained(tmp_path)
  loaded, tok = s01.load_hf_causal_lm_on_tpu(
      str(tmp_path), dtype=torch.float32, device_map="cpu",
      experts_implementation=name, load_tokenizer=False)
  assert tok is None
  assert loaded.config._experts_implementation == name
  ids = torch.randint(0, 128, (1, 6))
  with torch.no_grad():
    torch.testing.assert_close(loaded(ids).logits, model(ids).logits, atol=1e-5, rtol=1e-5)
