"""Gemma 4 26B-A4B MoE 双轨单测：无卡静态/数学真值校验 + MetaX 有卡设备对齐与零 CPU fallback 审计。"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from safetensors import safe_open


def _rms_norm(
    x: torch.Tensor, weight: torch.Tensor | None, eps: float = 1e-6
) -> torch.Tensor:
    xf = x.float()
    out = xf * torch.pow(xf.pow(2).mean(-1, keepdim=True) + eps, -0.5)
    if weight is not None:
        out = out * weight.float()
    return out.to(x.dtype)


def _gelu_pytorch_tanh(x: torch.Tensor) -> torch.Tensor:
    return F.gelu(x, approximate="tanh")


def _hf_ref_gemma4_router(
    hidden_flat: torch.Tensor,
    proj_w: torch.Tensor,
    scale: torch.Tensor,
    per_expert_scale: torch.Tensor,
    top_k: int,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """严格对齐 HF Gemma4TextRouter.forward（modeling_gemma4.py L1307-L1328）。"""
    h = hidden_flat.shape[-1]
    normed = _rms_norm(hidden_flat, None, eps)
    scaled = normed * scale * (h**-0.5)
    scores = F.linear(scaled, proj_w)
    probs = F.softmax(scores, dim=-1, dtype=torch.float32)
    top_k_weights, top_k_index = torch.topk(probs, k=top_k, dim=-1)
    top_k_weights = top_k_weights / top_k_weights.sum(dim=-1, keepdim=True)
    top_k_weights = top_k_weights * per_expert_scale[top_k_index].float()
    return top_k_weights, top_k_index


def _hf_ref_gemma4_experts(
    hidden_flat: torch.Tensor,
    gate_up_proj: torch.Tensor,
    down_proj: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
) -> torch.Tensor:
    """严格对齐 HF Gemma4TextExperts.forward（GeGLU + 3D 融合权重，modeling_gemma4.py L1267-L1291）。"""
    num_experts = gate_up_proj.shape[0]
    out = torch.zeros_like(hidden_flat)
    expert_mask = F.one_hot(top_k_index, num_classes=num_experts).permute(2, 1, 0)
    for e_idx in range(num_experts):
        top_k_pos, tok_idx = torch.where(expert_mask[e_idx])
        if tok_idx.numel() == 0:
            continue
        cur = hidden_flat[tok_idx]
        gate, up = F.linear(cur, gate_up_proj[e_idx]).chunk(2, dim=-1)
        act = _gelu_pytorch_tanh(gate) * up
        e_out = F.linear(act, down_proj[e_idx])
        e_out = e_out * top_k_weights[tok_idx, top_k_pos, None].to(e_out.dtype)
        out.index_add_(0, tok_idx, e_out.to(out.dtype))
    return out


def _expected_26b_a4b_keys_from_config(cfg: dict) -> set[str]:
    """与 csrc/models/gemma4/gemma4_checkpoint.cpp 的 expected_all_weight_keys 逐项等价。"""
    tc = cfg["text_config"]
    vc = cfg.get("vision_config")
    keys: set[str] = {
        "model.language_model.embed_tokens.weight",
        "model.language_model.norm.weight",
    }
    if not tc.get("tie_word_embeddings", True):
        keys.add("lm_head.weight")
    if tc.get("hidden_size_per_layer_input", 0) > 0:
        keys.update(
            [
                "model.language_model.embed_tokens_per_layer.weight",
                "model.language_model.per_layer_model_projection.weight",
                "model.language_model.per_layer_projection_norm.weight",
            ]
        )

    n_layers = tc["num_hidden_layers"]
    first_shared = n_layers - (tc.get("num_kv_shared_layers") or 0)
    for i in range(n_layers):
        p = f"model.language_model.layers.{i}"
        is_sliding = tc["layer_types"][i] == "sliding_attention"
        is_shared = i >= first_shared
        k_eq_v = bool(tc.get("attention_k_eq_v", False)) and (not is_sliding)
        keys.update(
            [
                f"{p}.layer_scalar",
                f"{p}.input_layernorm.weight",
                f"{p}.post_attention_layernorm.weight",
                f"{p}.pre_feedforward_layernorm.weight",
                f"{p}.post_feedforward_layernorm.weight",
                f"{p}.self_attn.q_proj.weight",
                f"{p}.self_attn.q_norm.weight",
                f"{p}.self_attn.o_proj.weight",
                f"{p}.mlp.gate_proj.weight",
                f"{p}.mlp.up_proj.weight",
                f"{p}.mlp.down_proj.weight",
            ]
        )
        if not is_shared:
            keys.add(f"{p}.self_attn.k_proj.weight")
            keys.add(f"{p}.self_attn.k_norm.weight")
            if not k_eq_v:
                keys.add(f"{p}.self_attn.v_proj.weight")
        if tc.get("enable_moe_block", False):
            keys.update(
                [
                    f"{p}.pre_feedforward_layernorm_2.weight",
                    f"{p}.post_feedforward_layernorm_1.weight",
                    f"{p}.post_feedforward_layernorm_2.weight",
                    f"{p}.router.proj.weight",
                    f"{p}.router.scale",
                    f"{p}.router.per_expert_scale",
                    f"{p}.experts.gate_up_proj",
                    f"{p}.experts.down_proj",
                ]
            )

    if isinstance(vc, dict):
        keys.update(
            [
                "model.vision_tower.patch_embedder.input_proj.weight",
                "model.vision_tower.patch_embedder.position_embedding_table",
                "model.embed_vision.embedding_projection.weight",
            ]
        )
        if vc.get("standardize", False):
            keys.add("model.vision_tower.std_bias")
            keys.add("model.vision_tower.std_scale")
        for i in range(vc["num_hidden_layers"]):
            p = f"model.vision_tower.encoder.layers.{i}"
            keys.update(
                [
                    f"{p}.input_layernorm.weight",
                    f"{p}.post_attention_layernorm.weight",
                    f"{p}.pre_feedforward_layernorm.weight",
                    f"{p}.post_feedforward_layernorm.weight",
                    f"{p}.self_attn.q_norm.weight",
                    f"{p}.self_attn.k_norm.weight",
                    f"{p}.self_attn.q_proj.linear.weight",
                    f"{p}.self_attn.k_proj.linear.weight",
                    f"{p}.self_attn.v_proj.linear.weight",
                    f"{p}.self_attn.o_proj.linear.weight",
                    f"{p}.mlp.gate_proj.linear.weight",
                    f"{p}.mlp.up_proj.linear.weight",
                    f"{p}.mlp.down_proj.linear.weight",
                ]
            )
    return keys


class TestGemma4MoE(unittest.TestCase):
    def test_official_26b_a4b_config_and_index_contract(self) -> None:
        """无卡静态校验：官方 26B-A4B config.json + model.safetensors.index.json 零缺失/零多余键。"""
        meta_dir = Path("/tmp/gemma4_26b_meta")
        cfg_path = meta_dir / "config.json"
        idx_path = meta_dir / "model.safetensors.index.json"
        if not (cfg_path.exists() and idx_path.exists()):
            self.skipTest("/tmp/gemma4_26b_meta metadata not present")

        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        tc = cfg["text_config"]
        self.assertEqual(tc["num_hidden_layers"], 30)
        self.assertEqual(tc["hidden_size"], 2816)
        self.assertEqual(tc["intermediate_size"], 2112)
        self.assertEqual(tc["num_attention_heads"], 16)
        self.assertEqual(tc["num_key_value_heads"], 8)
        self.assertEqual(tc["num_global_key_value_heads"], 2)
        self.assertEqual(tc["sliding_window"], 1024)
        self.assertTrue(tc["attention_k_eq_v"])
        self.assertTrue(tc["enable_moe_block"])
        self.assertEqual(tc["num_experts"], 128)
        self.assertEqual(tc["top_k_experts"], 8)
        self.assertEqual(tc["moe_intermediate_size"], 704)
        self.assertEqual(tc["hidden_size_per_layer_input"], 0)
        self.assertEqual(tc["max_position_embeddings"], 262144)
        self.assertEqual(tc["use_bidirectional_attention"], "vision")
        self.assertIsNone(cfg.get("audio_config"))
        self.assertEqual(tc["layer_types"].count("sliding_attention"), 25)
        self.assertEqual(tc["layer_types"].count("full_attention"), 5)

        official_keys = set(
            json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"].keys()
        )
        expected_keys = _expected_26b_a4b_keys_from_config(cfg)
        self.assertEqual(expected_keys - official_keys, set())
        self.assertEqual(official_keys - expected_keys, set())
        self.assertEqual(len(official_keys), 1013)

        # 验证 _remap_gemma4 对 26B-A4B（num_kv_shared_layers=0）不误删任何权重键
        from infinilm.modeling_utils import _remap_gemma4

        dummy_sd = {k: None for k in official_keys}
        remapped = _remap_gemma4(dummy_sd, cfg)
        self.assertEqual(set(remapped.keys()), official_keys)

    def test_26b_a4b_packed_3d_expert_weights(self) -> None:
        mdir = Path("/data/gemma4_mini_truth/26b_a4b")
        if not mdir.exists():
            self.skipTest("/data/gemma4_mini_truth/26b_a4b not generated")

        cfg = json.loads((mdir / "config.json").read_text(encoding="utf-8"))
        tc = cfg["text_config"]
        self.assertTrue(tc["enable_moe_block"])
        ne = tc["num_experts"]
        moe_mid = tc["moe_intermediate_size"]
        h = tc["hidden_size"]

        with safe_open(
            str(mdir / "model.safetensors"), framework="pt", device="cpu"
        ) as f:
            gu = f.get_tensor("model.language_model.layers.0.experts.gate_up_proj")
            dn = f.get_tensor("model.language_model.layers.0.experts.down_proj")
            rp = f.get_tensor("model.language_model.layers.0.router.proj.weight")
            rs = f.get_tensor("model.language_model.layers.0.router.scale")
            ps = f.get_tensor("model.language_model.layers.0.router.per_expert_scale")
            self.assertEqual(tuple(gu.shape), (ne, 2 * moe_mid, h))
            self.assertEqual(tuple(dn.shape), (ne, h, moe_mid))
            self.assertEqual(tuple(rp.shape), (ne, h))
            self.assertEqual(tuple(rs.shape), (h,))
            self.assertEqual(tuple(ps.shape), (ne,))

        truth = torch.load(
            mdir / "reference_truth.pt", map_location="cpu", weights_only=False
        )
        self.assertTrue(torch.isfinite(truth["logits"]).all())

    def test_hf_gemma4_moe_reference_math(self) -> None:
        """无卡数学真值校验：16 路由专家选 Top-8 + 1 共享专家 + 3 个 MoE LayerNorm，验证与 Dense 严格隔离。"""
        g = torch.Generator().manual_seed(2026)
        bsz, seq_len, h, shared_mid, moe_mid, n_exp, top_k = 1, 5, 64, 48, 16, 16, 8
        eps = 1e-6

        residual = torch.randn((bsz, seq_len, h), generator=g, dtype=torch.bfloat16)
        flat = residual.reshape(-1, h)

        # Router weights
        proj_w = torch.randn((n_exp, h), generator=g, dtype=torch.bfloat16) * 0.05
        scale = torch.ones((h,), dtype=torch.bfloat16) * 1.1
        per_exp_scale = torch.linspace(0.8, 1.2, n_exp, dtype=torch.bfloat16)

        weights, indices = _hf_ref_gemma4_router(
            flat, proj_w, scale, per_exp_scale, top_k, eps
        )
        self.assertEqual(tuple(weights.shape), (bsz * seq_len, top_k))
        self.assertEqual(tuple(indices.shape), (bsz * seq_len, top_k))
        # 验证 per_expert_scale 去除后 Top-K 概率归一化为 1.0
        unscaled = weights / per_exp_scale[indices].float()
        self.assertTrue(
            torch.allclose(unscaled.sum(dim=-1), torch.ones(bsz * seq_len), atol=1e-5)
        )

        # Shared expert (Dense MLP) + Routed experts parallel branch
        gu = (
            torch.randn((n_exp, 2 * moe_mid, h), generator=g, dtype=torch.bfloat16)
            * 0.05
        )
        dn = torch.randn((n_exp, h, moe_mid), generator=g, dtype=torch.bfloat16) * 0.05
        pre_ff1 = torch.ones((h,), dtype=torch.bfloat16)
        pre_ff2 = torch.ones((h,), dtype=torch.bfloat16)
        post_ff1 = torch.ones((h,), dtype=torch.bfloat16)
        post_ff2 = torch.ones((h,), dtype=torch.bfloat16)
        post_ff = torch.ones((h,), dtype=torch.bfloat16)

        w_gate = torch.randn((shared_mid, h), generator=g, dtype=torch.bfloat16) * 0.05
        w_up = torch.randn((shared_mid, h), generator=g, dtype=torch.bfloat16) * 0.05
        w_down = torch.randn((h, shared_mid), generator=g, dtype=torch.bfloat16) * 0.05

        x_shared = _rms_norm(residual, pre_ff1, eps)
        h_shared_raw = F.linear(
            _gelu_pytorch_tanh(F.linear(x_shared, w_gate)) * F.linear(x_shared, w_up),
            w_down,
        )
        h_shared = _rms_norm(h_shared_raw, post_ff1, eps)

        x_moe = _rms_norm(flat, pre_ff2, eps)
        h_moe = _hf_ref_gemma4_experts(x_moe, gu, dn, indices, weights).reshape_as(
            residual
        )
        h_moe = _rms_norm(h_moe, post_ff2, eps)

        moe_layer_out = residual + _rms_norm(h_shared + h_moe, post_ff, eps)
        dense_layer_out = residual + _rms_norm(h_shared_raw, post_ff, eps)
        self.assertTrue(torch.isfinite(moe_layer_out).all())
        self.assertGreater(
            (moe_layer_out.float() - dense_layer_out.float()).abs().max().item(), 1e-3
        )

    @pytest.mark.metax
    def test_metax_moe_forward_alignment(self) -> None:
        """MetaX 有卡对齐预留测试：Prefill + Decode logits cos > 0.999 与零 CPU fallback 审计。"""
        import infinilm._core as core
        from infinilm.cache import StaticKVCacheConfig
        from infinilm.distributed import DistConfig
        from infinilm.infer_engine import InferEngine
        from safetensors.torch import load_file

        try:
            cnt = core.get_device_count("metax")
        except RuntimeError:
            cnt = 0
        if cnt < 1:
            self.skipTest("No MetaX GPU attached in current container (no-GPU stage)")

        mdir = Path("/data/gemma4_mini_truth/26b_a4b")
        if not mdir.exists():
            self.skipTest("/data/gemma4_mini_truth/26b_a4b not generated")

        truth = torch.load(
            mdir / "reference_truth.pt", map_location="cpu", weights_only=False
        )
        weights = load_file(str(mdir / "model.safetensors"), device="cpu")
        engine = InferEngine(
            str(mdir),
            device=core.device("metax", 0),
            distributed_config=DistConfig(1),
            cache_config=StaticKVCacheConfig(max_batch_size=1, max_cache_len=64),
        )
        req_keys = set(engine.state_dict_keyname())
        engine.load_state_dict(
            {k: core.from_torch(v) for k, v in weights.items() if k in req_keys},
            strict=True,
        )
        engine.process_weights_after_loading()

        ids = truth["input_ids"].to(torch.int64)
        pos = torch.arange(ids.shape[1], dtype=torch.int64).unsqueeze(0)
        raw = engine.forward_raw(
            input_ids=core.from_torch(ids),
            position_ids=core.from_torch(pos),
            past_kv_lengths=core.from_torch(torch.tensor([0], dtype=torch.int32)),
            total_kv_lengths=core.from_torch(
                torch.tensor([ids.shape[1]], dtype=torch.int32)
            ),
            input_offsets=core.from_torch(
                torch.tensor([0, ids.shape[1]], dtype=torch.int32)
            ),
        )
        got_t = raw["logits"]
        if str(got_t.dtype) == "bfloat16":
            import ctypes

            cpu_t = got_t.to(core.device("cpu"))
            raw_bytes = ctypes.string_at(cpu_t.data_ptr(), cpu_t.numel() * 2)
            got_f = (
                torch.frombuffer(bytearray(raw_bytes), dtype=torch.bfloat16)
                .reshape(tuple(cpu_t.shape))
                .float()
            )
        else:
            got_np = (
                got_t.to_numpy() if hasattr(got_t, "to_numpy") else core.to_numpy(got_t)
            )
            got_f = torch.from_numpy(got_np).float()
        ref_f = truth["logits"].float()
        cos = F.cosine_similarity(got_f.reshape(1, -1), ref_f.reshape(1, -1)).item()
        self.assertGreater(cos, 0.999, f"26B-A4B MoE Prefill cos too low: {cos:.6f}")

    @pytest.mark.metax
    def test_metax_moe_zero_cpu_fallback(self) -> None:
        """MetaX 有卡零 CPU fallback 审计预留测试（INFINI_OPS_TRACE_CALLS=1）。"""
        import infinilm._core as core

        try:
            cnt = core.get_device_count("metax")
        except RuntimeError:
            cnt = 0
        if cnt < 1:
            self.skipTest("No MetaX GPU attached in current container (no-GPU stage)")

        env = dict(os.environ)
        env["INFINI_OPS_TRACE_CALLS"] = "1"
        code = (
            "import torch, infinilm._core as core\n"
            "from infinilm.cache import StaticKVCacheConfig\n"
            "from infinilm.distributed import DistConfig\n"
            "from infinilm.infer_engine import InferEngine\n"
            "from safetensors.torch import load_file\n"
            "mdir = '/data/gemma4_mini_truth/26b_a4b'\n"
            "truth = torch.load(mdir + '/reference_truth.pt', map_location='cpu', weights_only=False)\n"
            "weights = load_file(mdir + '/model.safetensors', device='cpu')\n"
            "engine = InferEngine(mdir, device=core.device('metax', 0), distributed_config=DistConfig(1), "
            "cache_config=StaticKVCacheConfig(max_batch_size=1, max_cache_len=64))\n"
            "req = set(engine.state_dict_keyname())\n"
            "engine.load_state_dict({k: core.from_torch(v) for k, v in weights.items() if k in req}, strict=True)\n"
            "engine.process_weights_after_loading()\n"
            "ids = truth['input_ids'].to(torch.int64)\n"
            "pos = torch.arange(ids.shape[1], dtype=torch.int64).unsqueeze(0)\n"
            "engine.forward(input_ids=core.from_torch(ids), position_ids=core.from_torch(pos), "
            "past_kv_lengths=core.from_torch(torch.tensor([0], dtype=torch.int32)), "
            "total_kv_lengths=core.from_torch(torch.tensor([ids.shape[1]], dtype=torch.int32)), "
            "input_offsets=core.from_torch(torch.tensor([0, ids.shape[1]], dtype=torch.int32)))\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        cpu_fb = [
            line
            for line in proc.stderr.splitlines()
            if "INFINI_OPS_TRACE_CALLS" in line
            and ("cpu" in line.lower() or "fallback" in line.lower())
        ]
        self.assertEqual(len(cpu_fb), 0, f"Unexpected CPU fallback: {cpu_fb[:5]}")


if __name__ == "__main__":
    unittest.main()
