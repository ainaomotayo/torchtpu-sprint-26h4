"""CPU tests for code/sample_03_torchtitan_simple_fsdp_scan_and_ray_grpo.py (Part 4).

Run: python -m pytest tests/test_sample_03.py -q
"""

import importlib.util
import os
import statistics
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
_spec = importlib.util.spec_from_file_location(
    "sample_03_torchtitan_simple_fsdp_scan_and_ray_grpo",
    ROOT / "code" / "sample_03_torchtitan_simple_fsdp_scan_and_ray_grpo.py",
)
s3 = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = s3
_spec.loader.exec_module(s3)


# ---------------------------------------------------------------- fused loss


@pytest.mark.parametrize("chunk", [1, 7, 16, 96, 500])
@pytest.mark.parametrize("cap,alpha", [(20.0, 0.19611613513), (30.0, 1.0), (None, 1.0)])
def test_chunkwise_softcap_ce_matches_naive_forward_and_grad(chunk, cap, alpha):
  torch.manual_seed(0)
  n, d, v = 96, 24, 300
  h = torch.randn(n, d, dtype=torch.float64, requires_grad=True)
  w = (torch.randn(v, d, dtype=torch.float64) * 0.7).requires_grad_(True)
  t = torch.randint(0, v, (n,))
  t[::5] = -100  # ignored tokens must not count in loss or denominator
  ref = s3.naive_softcap_cross_entropy(h, w, t, cap=cap, alpha=alpha)
  gh_ref, gw_ref = torch.autograd.grad(ref, (h, w))
  loss = s3.ChunkwiseFusedSoftcapCrossEntropyLoss(cap=cap, alpha=alpha, chunk_size=chunk)(h, w, t)
  gh, gw = torch.autograd.grad(loss, (h, w))
  torch.testing.assert_close(loss, ref, rtol=1e-10, atol=1e-10)
  torch.testing.assert_close(gh, gh_ref, rtol=1e-8, atol=1e-10)
  torch.testing.assert_close(gw, gw_ref, rtol=1e-8, atol=1e-10)


def test_chunkwise_ce_accepts_bsd_shapes_and_scales_with_upstream_grad():
  torch.manual_seed(1)
  h = torch.randn(2, 8, 16, dtype=torch.float64, requires_grad=True)
  w = torch.randn(50, 16, dtype=torch.float64, requires_grad=True)
  t = torch.randint(0, 50, (2, 8))
  loss_fn = s3.ChunkwiseFusedSoftcapCrossEntropyLoss(cap=20.0, chunk_size=5)
  (3.0 * loss_fn(h, w, t)).backward()
  h2 = h.detach().clone().requires_grad_(True)
  w2 = w.detach().clone().requires_grad_(True)
  (3.0 * s3.naive_softcap_cross_entropy(h2, w2, t, 20.0, 1.0)).backward()
  torch.testing.assert_close(h.grad, h2.grad)
  torch.testing.assert_close(w.grad, w2.grad)


def test_softcap_bounds_logits():
  z = torch.linspace(-1e4, 1e4, 101)
  capped = s3.softcap_logits(z, cap=20.0, alpha=1.0)
  assert capped.abs().max() <= 20.0
  # Near zero the transform is ~ identity times alpha.
  torch.testing.assert_close(s3.softcap_logits(torch.tensor(1e-3), 20.0, 0.5), torch.tensor(5e-4), rtol=1e-4, atol=0)


def test_logits_memory_matches_case_study_order_of_magnitude():
  # case_studies_muse_glimmer_30b_training.md: [8, 5120, 202048] in bf16 is
  # "about 16 GiB".
  gib = s3.logits_hbm_bytes(8 * 5120, 202048, 2) / 2**30
  assert 15.0 < gib < 16.5


# ---------------------------------------------------------------- SimpleFSDP


def test_simplefsdp_linear_single_process_is_plain_linear_with_mixed_precision():
  torch.manual_seed(0)
  full = torch.randn(12, 8)
  lin = s3.SimpleFSDPLinear(8, 12, param_dtype=torch.bfloat16, full_weight=full)
  assert lin.world_size == 1 and lin.weight_shard.dtype == torch.float32
  x = torch.randn(3, 8)
  y = lin(x)
  assert y.dtype == torch.bfloat16
  torch.testing.assert_close(y, F.linear(x.bfloat16(), full.bfloat16()))
  y.float().sum().backward()
  assert lin.weight_shard.grad.dtype == torch.float32  # reduce_dtype path


def test_simplefsdp_two_process_gloo_parity():
  # Real collectives on 2 CPU processes: shard grads must equal the dense
  # gradient rows (reduce-scatter SUM over ranks with a global-batch loss).
  results = s3.run_gloo_parity(world=2, port=29641)
  assert results == ["1 1 (4, 6)", "1 1 (4, 6)"]


# ---------------------------------------------------------------- decoder layer


def test_muse_glimmer_30b_layer_pattern():
  cfg = s3.MUSE_GLIMMER_30B
  windows = [s3.layer_window_size(i, cfg) for i in range(cfg.n_layers)]
  rope = [s3.layer_uses_rope(i, cfg) for i in range(cfg.n_layers)]
  assert windows.count(None) == 13 and windows.count(2048) == 39
  # Global layers are exactly the NoPE layers, every 4th from the end.
  assert [w is None for w in windows] == [not r for r in rope]
  assert windows[-1] is None


def test_decoder_layer_forward_backward_and_checkpoint_equivalence():
  torch.manual_seed(0)
  cfg = s3.MuseGlimmerConfig()
  cos, sin = s3.rope_cos_sin(32, cfg.head_dim, cfg.rope_theta)
  outs, grads = [], []
  for ac in (True, False):
    layer = s3.MuseGlimmerDecoderLayer(cfg, 0, param_dtype=torch.float32, activation_checkpoint=ac)
    x = torch.randn(2, 32, cfg.dim, generator=torch.Generator().manual_seed(3), requires_grad=True)
    y = layer(x, cos, sin)
    y.pow(2).mean().backward()
    outs.append(y.detach())
    grads.append((x.grad, layer.q_proj.weight_shard.grad, layer.down_proj.weight_shard.grad))
  torch.testing.assert_close(outs[0], outs[1])
  for a, b in zip(grads[0], grads[1]):
    torch.testing.assert_close(a, b)
  assert all(torch.isfinite(g).all() for g in grads[0])


def test_sliding_window_mask_is_causal_and_banded():
  cfg = s3.MuseGlimmerConfig(window_pattern=(4, 4, 4, 0))
  layer = s3.MuseGlimmerDecoderLayer(cfg, 0, param_dtype=torch.float32)
  m = layer.attention_mask(8, torch.device("cpu"))
  assert m[7, 7] and m[7, 4] and not m[7, 3] and not m[2, 3]


# ---------------------------------------------------------------- whole step


def _eager_reference_losses(cfg, tokens, targets, steps, lr):
  model = s3.ToyMuseGlimmer(cfg, param_dtype=torch.float32, activation_checkpoint=False, seq_len=16, chunk_size=8)
  opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1)
  losses = []
  for _ in range(steps):
    loss = model(tokens, targets)
    opt.zero_grad()
    loss.backward()
    opt.step()
    losses.append(loss.detach())
  return losses, dict(model.named_parameters())


def test_whole_step_trace_matches_eager_adamw():
  cfg = s3.MuseGlimmerConfig(vocab_size=64, dim=32, n_layers=2, n_heads=2, n_kv_heads=1,
                             head_dim=16, ffn_dim=64, window_pattern=(8, 0))
  tokens = torch.randint(0, cfg.vocab_size, (2, 16), generator=torch.Generator().manual_seed(5))
  targets = torch.roll(tokens, -1, 1)
  ref_losses, ref_params = _eager_reference_losses(cfg, tokens, targets, 3, 1e-2)
  model = s3.ToyMuseGlimmer(cfg, param_dtype=torch.float32, activation_checkpoint=False, seq_len=16, chunk_size=8)
  trainer = s3.CpuWholeStepTrainer(model, lr=1e-2)
  losses = [trainer(tokens, targets) for _ in range(3)]
  for a, b in zip(losses, ref_losses):
    torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)
  for k, p in trainer.params.items():
    torch.testing.assert_close(p, ref_params[k].detach(), rtol=1e-4, atol=1e-6)
  summary = trainer.graph_summary()
  # One graph holds the matmuls of forward+backward and the AdamW sqrt per param.
  assert summary["adamw_sqrt"] == len(trainer.params) + 1  # + one bias-correction sqrt
  assert summary["matmul_like"] > 0


def test_run_single_trace_training_step_cpu_reports_metrics():
  cfg = s3.MuseGlimmerConfig(vocab_size=64, dim=32, n_layers=2, n_heads=2, n_kv_heads=1,
                             head_dim=16, ffn_dim=64, window_pattern=(8, 0))
  model = s3.ToyMuseGlimmer(cfg, param_dtype=torch.float32, seq_len=16, chunk_size=8)
  tokens = torch.randint(0, 64, (2, 16))
  res = s3.run_single_trace_training_step(model, tokens, torch.roll(tokens, -1, 1), steps=3, lr=1e-2)
  assert res["losses"][-1] < res["losses"][0]
  assert res["tokens_per_sec"] > 0 and 0 < res["mfu"] < 1
  assert all(not layer.activation_checkpoint for layer in model.layers)


def test_scan_trace_is_flat_while_unrolled_grows():
  a, b = s3.traced_forward_nodes(4, False), s3.traced_forward_nodes(32, False)
  c, d = s3.traced_forward_nodes(4, True), s3.traced_forward_nodes(32, True)
  assert b > 6 * a / 2 and c == d


# ---------------------------------------------------------------- MFU


def test_compute_mfu_arithmetic():
  # 1,000 tok/s on a 1B model = 6 TFLOP/s; on 2 chips of 6 TFLOP/s peak = 50%.
  assert s3.compute_mfu(1000, 1e9, 2, 6e12) == pytest.approx(0.5)
  assert s3.compute_mfu(1000, 1e9, 1, 12e12, attention_flops_per_token=6e9) == pytest.approx(1.0)


def test_mfu_matches_published_muse_glimmer_numbers():
  cfg = s3.MUSE_GLIMMER_30B
  p = s3.decoder_active_params(cfg)
  attn = s3.attention_flops_per_token(cfg, 16384)
  peak = s3.PEAK_BF16_FLOPS_PER_CHIP["v7x"]
  # Google's TorchTitan post: 5,848 TPS/chip at 43.98% MFU on 64 v7x chips.
  assert s3.compute_mfu(5848 * 64, p, 64, peak, attn) == pytest.approx(0.4398, abs=0.001)
  # Same table, 8 chips: 6,096 TPS/chip at 45.84%.
  assert s3.compute_mfu(6096 * 8, p, 8, peak, attn) == pytest.approx(0.4584, abs=0.001)
  # Recipe README: ~3,245 TPS per device (128 devices on 64 chips), ~48.8% MFU,
  # ~562.8 TFLOPS per device.
  assert s3.compute_mfu(3245 * 128, p, 64, peak, attn) == pytest.approx(0.488, abs=0.001)
  assert 3245 * s3.decoder_training_flops_per_token(cfg, 16384) / 1e12 == pytest.approx(562.8, rel=0.002)


# ---------------------------------------------------------------- GRPO


def test_group_relative_advantages_match_torchtitan_formula():
  rewards = [[1.0, 0.0, 0.0, 1.0, 1.0], [0.2, 0.2, 0.2, 0.2, 0.2], [0.0, 3.0, 1.0, 2.0, 4.0]]
  adv = s3.group_relative_advantages(torch.tensor(rewards, dtype=torch.float64))
  for row, out in zip(rewards, adv.tolist()):
    mean = sum(row) / len(row)
    denom = statistics.pstdev(row) + 1e-6
    assert out == pytest.approx([(r - mean) / denom for r in row], abs=1e-9)
  assert adv[1].abs().max() == 0  # no signal when every sample scores the same
  dr = s3.group_relative_advantages(torch.tensor(rewards), std_normalize=False)
  torch.testing.assert_close(dr.sum(-1), torch.zeros(3), atol=1e-6, rtol=0)


def test_grpo_loss_clips_large_positive_ratio():
  lp = torch.tensor([[0.0]], requires_grad=True)
  old = torch.tensor([[-1.0]])  # ratio e^1 ~ 2.7 > 1.2
  loss = s3.grpo_policy_loss(lp, old, torch.tensor([[1.0]]), torch.ones(1, 1), clip_eps=0.2)
  loss.backward()
  assert loss.item() == pytest.approx(-1.2)
  assert lp.grad.abs().item() == 0.0  # clipped branch carries no gradient


def test_grpo_pipeline_in_process_learns():
  pipe = s3.RayTpuGrpoPipeline(s3.GrpoConfig(iterations=40, seed=0))
  hist = pipe.run()
  first = statistics.mean(h["mean_reward"] for h in hist[:5])
  last = statistics.mean(h["mean_reward"] for h in hist[-5:])
  assert last > first + 0.1
  # Weight sync every step: rollout runs one version behind the trainer.
  assert [h["rollout_version"] for h in hist[:3]] == [0, 1, 2]


# ---------------------------------------------------------------- setup and flags


def test_apply_tpu_init_flags_environment_wins():
  env = {"LIBTPU_INIT_ARGS": "--xla_tpu_dvfs_p_state=5"}
  out = s3.apply_tpu_init_flags(s3.MUSE_GLIMMER_4X4X4_LIBTPU_FLAGS, {"xla_enable_hlo_sharding_v3": "false"}, env)
  assert "--xla_tpu_dvfs_p_state=5" in out["LIBTPU_INIT_ARGS"]
  assert "--xla_tpu_dvfs_p_state=7" not in out["LIBTPU_INIT_ARGS"]
  assert "--xla_tpu_enable_latency_hiding_layer_scheduler=true" in out["LIBTPU_INIT_ARGS"]
  assert out["XLA_FLAGS"] == "--xla_enable_hlo_sharding_v3=false"


def test_setup_torchtpu_distributed_degrades_to_single_process(monkeypatch):
  monkeypatch.delenv("WORLD_SIZE", raising=False)
  ctx = s3.setup_torchtpu_distributed()
  assert ctx.world_size == 1 and ctx.group is None and ctx.device.type == "cpu"
  assert not ctx.on_tpu
