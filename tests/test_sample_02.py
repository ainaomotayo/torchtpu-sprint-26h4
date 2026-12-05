"""CPU tests for code/sample_02_vllm_sglang_agentic_serving_and_raiden.py (Part 3).

Run: python -m pytest tests/test_sample_02.py -q
"""
import importlib.util
import json
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "sample_02", ROOT / "code" / "sample_02_vllm_sglang_agentic_serving_and_raiden.py")
s2 = importlib.util.module_from_spec(_spec)
sys.modules["sample_02"] = s2
_spec.loader.exec_module(s2)


# -- engine arithmetic -------------------------------------------------------

def test_token_buckets_match_vllm_torchtpu_ladder():
    assert s2.token_buckets(1024) == [16, 32, 64, 128, 256, 512, 1024]
    # Last bucket is exactly max_num_batched_tokens, not the next power of two.
    assert s2.token_buckets(5000)[-2:] == [4096, 5000]
    assert s2.token_buckets(1024, extra=[96, 4096]) == [16, 32, 64, 96, 128, 256, 512, 1024]
    assert s2.padded_len(s2.token_buckets(1024), 17) == 32
    with pytest.raises(ValueError):
        s2.padded_len([16, 32], 33)


def test_request_buckets():
    assert s2.request_buckets(64) == [8, 16, 32, 64]
    assert s2.request_buckets(48) == [8, 16, 32, 48]


def test_snake_deal_biggest_first_and_complete():
    buckets = s2.token_buckets(8192)
    deal = s2.snake_deal(buckets, 8)
    assert deal[0][0] == 8192                      # rank 0 gets the longest compile
    assert sorted(b for v in deal.values() for b in v) == sorted(buckets)
    # Snake: the 9th-biggest bucket goes back to the last rank.
    assert deal[7] == [64, 32]


@pytest.mark.parametrize("layout,heads,dtype,expected", [
    ("token_major", 1, "fp8", 512), ("seq_along_lane", 1, "fp8", 256),
    ("token_major", 1, "bf16", 512), ("seq_along_lane", 1, "bf16", 512),
    ("token_major", 2, "fp8", 512), ("seq_along_lane", 2, "fp8", 512),
    ("token_major", 8, "bf16", 4096),
])
def test_kv_bytes_per_token(layout, heads, dtype, expected):
    assert s2.kv_bytes_per_token_per_layer(layout, heads, 128, dtype) == expected


# -- decisions ---------------------------------------------------------------

def test_recommend_layout_reproduces_documented_recipes():
    m = s2.MODELS["qwen3.5-397b-a17b-fp8"]
    assert s2.recommend_layout(m, "v7x-8", "throughput").layout == s2.ParallelLayout(tp=1, dp=8, ep=True)
    assert s2.recommend_layout(m, "v7x-8", "interactive").layout == s2.ParallelLayout(tp=2, dp=4, ep=True)
    assert s2.recommend_layout(m, "v7x-8", "prefill_pool").layout == s2.ParallelLayout(tp=2, pcp=4, ep=True)
    with pytest.raises(ValueError):
        s2.recommend_layout(m, "v6e-8")             # 397 GB of FP8 weights does not fit 256 GB
    assert s2.recommend_layout(s2.MODELS["llama-3.3-70b"], "v6e-8", "interactive").layout.tp == 8


def test_roofline_decode_is_memory_bound():
    m = s2.MODELS["qwen3.5-397b-a17b-fp8"]
    dec = s2.phase_roofline(m, "v7x-8", s2.ParallelLayout(dp=8, ep=True), "decode", batch=64, context=16384)
    assert dec.bound == "memory"
    assert s2.crossover_tokens(m, "v7x-8", s2.ParallelLayout(tp=2, pcp=4, ep=True)) > \
        s2.crossover_tokens(s2.MODELS["llama-3.3-70b"], "v6e-8", s2.ParallelLayout(tp=8))


# -- profiles ----------------------------------------------------------------

@pytest.mark.parametrize("engine", ["vllm", "sglang"])
def test_build_all_profiles_validate(engine):
    profs = s2.TpuServingProfileBuilder(engine, "v7x-8", "qwen3.5-397b-a17b-fp8").build_all()
    assert len(profs) == 5
    for p in profs:
        assert p.validate("v7x-8") == []
        assert p.to_shell().count("\\\n") >= 3


def test_profile_a_vllm_env():
    p = s2.TpuServingProfileBuilder("vllm").profile_a()
    for k in ("TPU_PARALLEL_PRECOMPILE", "TPU_PRECOMPILE_PEER_REPLAY", "USE_MOE_FUSED_EP_KERNEL"):
        assert p.env[k] == "1"
    assert p.env["MOE_FUSED_EP_KERNEL_IMPL"] == "v2"
    assert "TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT" in p.env
    assert p.arg("--data-parallel-size") == "8" and p.arg("--enable-expert-parallel") == ""


def test_profile_d_vllm_connectors():
    pf, dc = s2.TpuServingProfileBuilder("vllm").profile_d()
    p_kv = json.loads(pf.arg("--kv-transfer-config"))
    d_kv = json.loads(dc.arg("--kv-transfer-config"))
    assert p_kv["kv_role"] == "kv_producer" and d_kv["kv_role"] == "kv_consumer"
    names = [c["kv_connector"] for c in p_kv["kv_connector_extra_config"]["connectors"]]
    assert names == ["TPURaidenConnector", "TPURaidenOffloadingConnector"]
    assert d_kv["kv_connector"] == "TPURaidenConnector"
    assert d_kv["kv_connector_module_path"] == "vllm_torchtpu.distributed.kv_transfer.tpu_connector"
    assert pf.layout == s2.ParallelLayout(tp=2, pcp=4, ep=True)
    assert dc.layout == s2.ParallelLayout(tp=1, dp=8, ep=True)
    assert pf.env["TPU_RAIDEN_JOB_NAME"] == "prefill" and dc.env["TPU_RAIDEN_JOB_NAME"] == "decode"


def test_profile_c_fused_draft_loop_only_for_mtp():
    b = s2.TpuServingProfileBuilder("vllm")
    assert b.profile_c("mtp").env.get("VLLM_TPU_FUSED_DRAFT_LOOP") == "1"
    assert "VLLM_TPU_FUSED_DRAFT_LOOP" not in b.profile_c("dflash").env
    cfg = json.loads(b.profile_c("dflash").arg("--speculative-config"))
    assert cfg["method"] == "dflash" and cfg["num_speculative_tokens"] == 15


@pytest.mark.parametrize("env,args,needle", [
    ({"SGLANG_TPU_USE_SEQ_ALONG_LANE_KV": "1"}, ["--attention-backend", "pallas_tpu_rpa_v3"], "pallas_tpu_rpa_batched"),
    ({"SGLANG_TPU_USE_SEQ_ALONG_LANE_KV": "1"}, ["--attention-backend", "pallas_tpu_rpa_batched", "--page-size", "64"], "256"),
    ({"SGLANG_TPU_USE_BLOCK_MAJOR_KV": "1"}, ["--speculative-algorithm", "DFLASH"], "speculative"),
])
def test_sglang_profile_rejections(env, args, needle):
    p = s2.ServingProfile("x", "sglang", "unified", "m", s2.ParallelLayout(tp=8), env, args)
    probs = p.validate()
    assert probs and any(needle in x for x in probs)


@pytest.mark.parametrize("env,args,needle", [
    ({"TPU_PRECOMPILE_PEER_REPLAY": "1"}, [], "TPU_PARALLEL_PRECOMPILE"),
    ({"TPU_RAIDEN_RESHARD_IMPL": "host"}, [], "controller or store"),
    ({"TPU_KV_RESHARD_TRANSPORT": "tcp"}, [], "zmq or raiden"),
    ({"VLLM_TPU_FUSED_DRAFT_LOOP": "1"}, ["--speculative-config", '{"method":"dflash","num_speculative_tokens":4}'], "mtp"),
    ({}, ["--kv-transfer-config", '{"kv_connector":"TpuRaidenConnector","kv_role":"kv_producer"}'], "TPURaidenConnector"),
    ({"TPU_USE_RAIDEN_KV_CACHE_MANAGER": "1"}, ["--kv-transfer-config", '{"kv_connector":"TPURaidenConnector","kv_role":"producer"}'], "kv_role"),
])
def test_vllm_profile_rejections(env, args, needle):
    p = s2.ServingProfile("x", "vllm", "unified", "m", s2.ParallelLayout(tp=8), env, args)
    probs = p.validate()
    assert probs and any(needle in x for x in probs), probs


def test_layout_must_fit_slice():
    p = s2.ServingProfile("x", "vllm", "unified", "m", s2.ParallelLayout(tp=2, dp=8), {}, [])
    assert any("devices" in x for x in p.validate("v7x-8"))


# -- manifests ---------------------------------------------------------------

def test_manifests_parse_and_cross_reference():
    files = s2.generate_llmd_gke_manifests()
    seen = s2.validate_manifests(files)
    kinds = {k for _, _, k in seen}
    assert {"DisaggregatedSet", "LeaderWorkerSet", "InferencePool", "InferenceObjective",
            "ConfigMap"} <= kinds
    ds = yaml.safe_load(files["00-disaggregatedset.yaml"])
    assert ds["apiVersion"] == "disaggregatedset.x-k8s.io/v1"
    pod = ds["spec"]["roles"][0]["spec"]["leaderWorkerTemplate"]["workerTemplate"]["spec"]
    assert pod["nodeSelector"] == {"cloud.google.com/gke-tpu-accelerator": "tpu7x",
                                   "cloud.google.com/gke-tpu-topology": "2x2x1"}
    assert pod["containers"][0]["resources"]["limits"]["google.com/tpu"] == "4"
    objs = list(yaml.safe_load_all(files["03-inferenceobjectives.yaml"]))
    assert sorted(o["spec"]["priority"] for o in objs) == [-10, 100]
    epp = yaml.safe_load(yaml.safe_load(files["04-epp-config.yaml"])["data"]["epp-config.yaml"])
    assert epp["apiVersion"] == "llm-d.ai/v1"
    assert "disagg-profile-handler" in {p["type"] for p in epp["plugins"]}
    assert "prefix-cache-scorer" in {p["type"] for p in epp["plugins"]}


def test_manifest_validation_catches_dangling_pool_ref():
    files = s2.generate_llmd_gke_manifests()
    files["03-inferenceobjectives.yaml"] = files["03-inferenceobjectives.yaml"].replace(
        "qwen35-tpu-pool", "missing-pool")
    with pytest.raises(ValueError):
        s2.validate_manifests(files)


# -- agent client against the mock server -------------------------------------

def test_agent_workflow_tools_json_headers_and_prefix_cache():
    state = s2.MockServingState(prefill_ms_per_token=0.1, decode_ms_per_token=0.5)
    with s2.MockOpenAIServer(state) as srv:
        client = s2.MultiTurnAgenticClient(srv.url, "mock", objective="interactive-agent",
                                           fairness_id="tenant-a", slo_ttft_ms=500, slo_tpot_ms=20)
        rep = client.run_planning_workflow()
    assert rep["schema_errors"] == []
    assert rep["plan"]["slice"] == "v7x-8" and rep["plan"]["bytes_per_token_per_layer"] == 256
    kinds = [m.kind for m in rep["metrics"]]
    assert kinds.count("tool_call") == 3 and kinds[-1] == "json"
    # Tool results were executed locally and fed back.
    assert sum(1 for m in client.messages if m["role"] == "tool") == 3
    # Every request carried the llm-d headers.
    for r in state.requests:
        assert r["headers"]["x-llm-d-inference-objective"] == "interactive-agent"
        assert r["headers"]["x-llm-d-inference-fairness-id"] == "tenant-a"
        assert r["headers"]["x-llm-d-slo-ttft-ms"] == "500"
        assert r["headers"]["x-llm-d-slo-tpot-ms"] == "20"
    m = rep["metrics"]
    assert m[0].cached_tokens == 0
    assert all(x.cached_tokens > 0 for x in m[1:])          # prefix reused on every later request
    assert all(x.ttft_ms > 0 and x.e2e_ms >= x.ttft_ms for x in m)
    first = {}
    for x in m:
        first.setdefault(x.turn, x)
    assert min(first[t].ttft_ms for t in range(2, 6)) < first[1].ttft_ms
    assert any(x.tpot_ms > 0 for x in m)


def test_json_schema_validator():
    sch = s2.PLAN_SCHEMA
    assert s2.validate_json_schema({"slice": "a", "layout": "b", "kv_layout": "token_major",
                                    "bytes_per_token_per_layer": 1}, sch) == []
    assert s2.validate_json_schema({"slice": "a"}, sch)
    assert s2.validate_json_schema({"slice": "a", "layout": "b", "kv_layout": "nope",
                                    "bytes_per_token_per_layer": 1}, sch)


# -- parity gate ---------------------------------------------------------------

def test_parity_pass_and_fail():
    lm = s2.build_tiny_lm()
    state = s2.MockServingState(candidate=s2.tiny_lm_reference(lm, "bfloat16"))
    with s2.MockOpenAIServer(state) as srv:
        ok = s2.verify_cpu_vs_tpu_serving_parity(srv.url, "mock", s2.tiny_lm_reference(lm, "float32"))
        assert ok.verdict == "PASS", ok.details
        assert ok.compared_tokens > 20
        state.candidate = s2.tiny_lm_reference(lm, "bfloat16", logit_bias_bug=0.10)
        bad = s2.verify_cpu_vs_tpu_serving_parity(srv.url, "mock", s2.tiny_lm_reference(lm, "float32"))
        assert bad.verdict == "FAIL"


def test_cpu_smoke_runs():
    out = s2.cpu_smoke(verbose=False)
    assert out["parity_ok"].verdict == "PASS" and out["parity_bad"].verdict == "FAIL"
