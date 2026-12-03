"""Gemma 4 音文推理单测：验证 WAV 解码、HF/fallback 兼容、E2B/E4B 音文全量 logits 对齐、变长音频、31B 严格隔离及零 CPU fallback。"""

from __future__ import annotations

import base64
import ctypes
import io
import json
import math
import os
import re
import subprocess
import sys
import unittest
import wave

import numpy as np
import torch
import torch.nn.functional as F
from infinilm.multimodal.multimodal import (
    has_multimodal_inputs,
    resolve_multimodal_inputs,
)
from infinilm.processors.processor import get_processor_class


def _make_wav_data_url(num_samples: int = 1600, sample_rate: int = 16000) -> str:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(np.zeros(num_samples, dtype=np.int16).tobytes())
    return "data:audio/wav;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _to_f32_torch(t) -> torch.Tensor:
    import infinilm._core as core

    t_cpu = t.to(core.device("cpu", 0))
    shape = tuple(t_cpu.shape)
    raw = ctypes.string_at(int(t_cpu.data_ptr()), math.prod(shape) * 2)
    return torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).reshape(shape).float()


def _rms_norm(
    x: torch.Tensor, w: torch.Tensor | None, eps: float = 1e-6
) -> torch.Tensor:
    xf = x.float()
    out = xf * torch.pow(xf.pow(2).mean(-1, keepdim=True) + eps, -0.5)
    if w is not None:
        out = out * w.float()
    return out.to(x.dtype)


def _clippable_linear(
    x: torch.Tensor, weights: dict[str, torch.Tensor], prefix: str, clipped: bool
) -> torch.Tensor:
    if clipped:
        x = torch.clamp(
            x, weights[f"{prefix}.input_min"], weights[f"{prefix}.input_max"]
        )
    x = F.linear(x, weights[f"{prefix}.linear.weight"])
    if clipped:
        x = torch.clamp(
            x, weights[f"{prefix}.output_min"], weights[f"{prefix}.output_max"]
        )
    return x


def _hf_ref_audio_encode(
    cfg: dict, weights: dict[str, torch.Tensor], mel: torch.Tensor
) -> torch.Tensor:
    """对齐 HF Gemma4AudioModel + Gemma4MultimodalEmbedder 的纯 PyTorch 参考前向。"""
    ac = cfg["audio_config"]
    h_dim = int(ac["hidden_size"])
    nh = int(ac["num_attention_heads"])
    hd = h_dim // nh
    eps = float(ac["rms_norm_eps"])
    clipped = bool(ac.get("use_clipped_linears", True))
    grad_clip = min(
        float(ac.get("gradient_clipping", 1e10)), torch.finfo(mel.dtype).max
    )
    res_w = float(ac.get("residual_weight", 0.5))
    chunk = int(ac["attention_chunk_size"])
    max_past = int(ac["attention_context_left"]) - 1
    max_future = int(ac["attention_context_right"])
    ctx = chunk + max_past + max_future
    softcap = float(ac["attention_logit_cap"])
    inv_logit = float(ac.get("attention_invalid_logits_value", -1e9))
    k_conv = int(ac["conv_kernel_size"])

    # 1. SubSampleConvProjection
    x = mel.unsqueeze(0).unsqueeze(0)  # [1, 1, T, M]
    for li in (0, 1):
        cw = weights[
            f"model.audio_tower.subsample_conv_projection.layer{li}.conv.weight"
        ]
        nw = weights[
            f"model.audio_tower.subsample_conv_projection.layer{li}.norm.weight"
        ]
        x = F.conv2d(x, cw, stride=(2, 2), padding=1)
        x = x.permute(0, 2, 3, 1).contiguous()
        x = F.layer_norm(x.float(), (x.shape[-1],), nw.float(), None, eps).to(mel.dtype)
        x = F.relu(x).permute(0, 3, 1, 2).contiguous()
    t_out = x.shape[2]
    h = x.permute(0, 2, 3, 1).contiguous().reshape(t_out, -1)
    h = F.linear(
        h,
        weights["model.audio_tower.subsample_conv_projection.input_proj_linear.weight"],
    )

    # 2. RelPositionalEncoding
    num_ts = h_dim // 2
    log_inc = math.log(10000.0) / max(num_ts - 1, 1)
    inv_ts = torch.exp(torch.arange(num_ts, dtype=torch.float32) * -log_inc)
    pos_ids = torch.arange(ctx // 2, -1, -1, dtype=torch.float32)[:, None]
    scaled = pos_ids * inv_ts[None, :]
    pos_embed = torch.cat([torch.sin(scaled), torch.cos(scaled)], dim=-1).to(mel.dtype)

    q_scale = (hd**-0.5) / math.log(2.0)
    k_scale = math.log(1.0 + math.e) / math.log(2.0)

    def run_ffn(inp: torch.Tensor, pfx: str) -> torch.Tensor:
        y = torch.clamp(inp, -grad_clip, grad_clip)
        y = _rms_norm(y, weights[f"{pfx}.pre_layer_norm.weight"], eps)
        y = _clippable_linear(y, weights, f"{pfx}.ffw_layer_1", clipped)
        y = F.silu(y)
        y = _clippable_linear(y, weights, f"{pfx}.ffw_layer_2", clipped)
        y = torch.clamp(y, -grad_clip, grad_clip)
        y = _rms_norm(y, weights[f"{pfx}.post_layer_norm.weight"], eps)
        return inp + y * res_w

    # 3. Conformer Layers
    for i in range(int(ac["num_hidden_layers"])):
        p = f"model.audio_tower.layers.{i}"
        h = run_ffn(h, f"{p}.feed_forward1")

        # Self-Attention
        res = h
        x = _rms_norm(
            torch.clamp(h, -grad_clip, grad_clip),
            weights[f"{p}.norm_pre_attn.weight"],
            eps,
        )
        q = (
            _clippable_linear(x, weights, f"{p}.self_attn.q_proj", clipped)
            .float()
            .view(t_out, nh, hd)
        )
        k = (
            _clippable_linear(x, weights, f"{p}.self_attn.k_proj", clipped)
            .float()
            .view(t_out, nh, hd)
        )
        v = (
            _clippable_linear(x, weights, f"{p}.self_attn.v_proj", clipped)
            .float()
            .view(t_out, nh, hd)
        )
        q = q * q_scale * F.softplus(weights[f"{p}.self_attn.per_dim_scale"].float())
        k = k * k_scale

        nblk = (t_out + chunk - 1) // chunk
        pad_q = nblk * chunk - t_out
        q_blk = (
            F.pad(q, (0, 0, 0, 0, 0, pad_q))
            .view(nblk, chunk, nh, hd)
            .permute(2, 0, 1, 3)
        )
        k_pad = F.pad(k, (0, 0, 0, 0, max_past, max_future + chunk - 1))
        v_pad = F.pad(v, (0, 0, 0, 0, max_past, max_future + chunk - 1))
        k_ctx = (
            k_pad.unfold(0, ctx, chunk).movedim(-1, 1).permute(2, 0, 1, 3).contiguous()
        )
        v_ctx = (
            v_pad.unfold(0, ctx, chunk).movedim(-1, 1).permute(2, 0, 1, 3).contiguous()
        )

        ac_mat = q_blk @ k_ctx.transpose(-2, -1)
        rel_k = (
            F.linear(pos_embed, weights[f"{p}.self_attn.relative_k_proj.weight"])
            .float()
            .view(-1, nh, hd)
        )
        bd = (q_blk.reshape(nh, -1, hd) @ rel_k.permute(1, 2, 0)).view(
            nh, nblk, chunk, -1
        )
        bd = (
            F.pad(bd, (0, ctx + 1 - bd.shape[-1]))
            .view(nh, nblk, chunk * (ctx + 1))[..., : chunk * ctx]
            .view(nh, nblk, chunk, ctx)
        )
        attn = softcap * torch.tanh((ac_mat + bd) / softcap)

        mask = torch.zeros((nblk, chunk, ctx), dtype=torch.float32)
        for b in range(nblk):
            for qi in range(chunk):
                qp = b * chunk + qi
                for kj in range(ctx):
                    kp = b * chunk + kj - max_past
                    if not (
                        qp < t_out
                        and 0 <= kp < t_out
                        and -max_future <= qp - kp <= max_past
                    ):
                        mask[b, qi, kj] = inv_logit
        probs = F.softmax(attn + mask[None], dim=-1)
        ao = (
            (probs @ v_ctx)
            .permute(1, 2, 0, 3)
            .contiguous()
            .view(nblk * chunk, h_dim)[:t_out]
        )
        ao = _clippable_linear(
            ao.to(mel.dtype), weights, f"{p}.self_attn.post", clipped
        )
        h = res + _rms_norm(
            torch.clamp(ao, -grad_clip, grad_clip),
            weights[f"{p}.norm_post_attn.weight"],
            eps,
        )

        # LightConv1d
        res = h
        xl = _rms_norm(h, weights[f"{p}.lconv1d.pre_layer_norm.weight"], eps)
        xl = _clippable_linear(xl, weights, f"{p}.lconv1d.linear_start", clipped)
        xl = F.glu(xl, dim=-1)
        xl = F.pad(xl.transpose(0, 1).unsqueeze(0), (k_conv - 1, 0))
        xl = (
            F.conv1d(xl, weights[f"{p}.lconv1d.depthwise_conv1d.weight"], groups=h_dim)
            .squeeze(0)
            .transpose(0, 1)
        )
        xl = _rms_norm(
            torch.clamp(xl, -grad_clip, grad_clip),
            weights[f"{p}.lconv1d.conv_norm.weight"],
            eps,
        )
        xl = _clippable_linear(F.silu(xl), weights, f"{p}.lconv1d.linear_end", clipped)
        h = res + xl

        h = run_ffn(h, f"{p}.feed_forward2")
        h = _rms_norm(
            torch.clamp(h, -grad_clip, grad_clip), weights[f"{p}.norm_out.weight"], eps
        )

    # 4. output_proj + embed_audio
    h = F.linear(
        h,
        weights["model.audio_tower.output_proj.weight"],
        weights["model.audio_tower.output_proj.bias"],
    )
    h = _rms_norm(h, None, eps)
    return F.linear(h, weights["model.embed_audio.embedding_projection.weight"])


def _hf_ref_gemma4_audio_text_logits(
    cfg: dict,
    weights: dict[str, torch.Tensor],
    input_ids: torch.Tensor,
    mels: list[torch.Tensor],
    audio_bounds: list[tuple[int, int]],
) -> torch.Tensor:
    from export_mini_truth import apply_rope, compute_rope_cos_sin, gelu_pytorch_tanh

    tc = cfg["text_config"]
    h_dim = tc["hidden_size"]
    n_layers = tc["num_hidden_layers"]
    n_q = tc["num_attention_heads"]
    eps = tc["rms_norm_eps"]
    first_kv_shared = n_layers - tc.get("num_kv_shared_layers", 0)

    llm_ids = input_ids.clone()
    aud_tok = int(cfg["audio_token_id"])
    llm_ids[llm_ids == aud_tok] = 0

    embed_w = weights["model.language_model.embed_tokens.weight"]
    hidden = F.embedding(llm_ids, embed_w) * math.sqrt(h_dim)

    for mel, (st, en) in zip(mels, audio_bounds):
        aud_emb = _hf_ref_audio_encode(cfg, weights, mel)
        assert aud_emb.shape[0] == en - st
        hidden[0, st:en, :] = aud_emb

    ple_dim = tc.get("hidden_size_per_layer_input", 0) or 0
    per_layer_inputs = None
    if ple_dim > 0:
        ple_tok = F.embedding(
            llm_ids, weights["model.language_model.embed_tokens_per_layer.weight"]
        ) * math.sqrt(ple_dim)
        ple_tok = ple_tok.view(1, llm_ids.shape[1], n_layers, ple_dim)
        proj = F.linear(
            hidden, weights["model.language_model.per_layer_model_projection.weight"]
        ) * (h_dim**-0.5)
        proj = _rms_norm(
            proj.view(1, llm_ids.shape[1], n_layers, ple_dim),
            weights["model.language_model.per_layer_projection_norm.weight"],
            eps,
        )
        per_layer_inputs = (proj + ple_tok) * (2.0**-0.5)

    seq_len = input_ids.shape[1]
    kv_cache: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for i in range(n_layers):
        p = f"model.language_model.layers.{i}"
        lt = tc["layer_types"][i]
        is_sliding = lt == "sliding_attention"
        dim = tc["head_dim"] if is_sliding else tc["global_head_dim"]
        kv_heads = (
            tc["num_key_value_heads"]
            if is_sliding
            else (tc.get("num_global_key_value_heads") or tc["num_key_value_heads"])
        )
        is_kv_shared = i >= first_kv_shared
        k_eq_v = bool(tc.get("attention_k_eq_v", False)) and not is_sliding

        res = hidden
        x = _rms_norm(hidden, weights[f"{p}.input_layernorm.weight"], eps)
        q = F.linear(x, weights[f"{p}.self_attn.q_proj.weight"]).view(
            1, seq_len, n_q, dim
        )
        q = _rms_norm(q, weights[f"{p}.self_attn.q_norm.weight"], eps)
        cos, sin = compute_rope_cos_sin(
            seq_len, dim, tc["rope_parameters"][lt], hidden.dtype
        )
        q = apply_rope(q, cos, sin).transpose(1, 2)

        if is_kv_shared:
            k, v = kv_cache[lt]
        else:
            k_raw = F.linear(x, weights[f"{p}.self_attn.k_proj.weight"])
            v_raw = (
                k_raw
                if k_eq_v
                else F.linear(x, weights[f"{p}.self_attn.v_proj.weight"])
            )
            k = _rms_norm(
                k_raw.view(1, seq_len, kv_heads, dim),
                weights[f"{p}.self_attn.k_norm.weight"],
                eps,
            )
            k = apply_rope(k, cos, sin).transpose(1, 2)
            v = _rms_norm(v_raw.view(1, seq_len, kv_heads, dim), None, eps).transpose(
                1, 2
            )
            kv_cache[lt] = (k, v)

        rep = n_q // kv_heads
        scores = torch.matmul(q, k.repeat_interleave(rep, dim=1).transpose(-2, -1))
        mask = torch.triu(
            torch.full((seq_len, seq_len), float("-inf"), dtype=scores.dtype),
            diagonal=1,
        )
        if is_sliding and seq_len > tc["sliding_window"]:
            mask = mask + torch.tril(
                torch.full((seq_len, seq_len), float("-inf"), dtype=scores.dtype),
                diagonal=-tc["sliding_window"] - 1,
            )
        probs = F.softmax((scores + mask).float(), dim=-1).to(scores.dtype)
        attn = (
            torch.matmul(probs, v.repeat_interleave(rep, dim=1))
            .transpose(1, 2)
            .contiguous()
            .view(1, seq_len, n_q * dim)
        )
        attn = F.linear(attn, weights[f"{p}.self_attn.o_proj.weight"])
        hidden = res + _rms_norm(
            attn, weights[f"{p}.post_attention_layernorm.weight"], eps
        )

        res = hidden
        xff = _rms_norm(hidden, weights[f"{p}.pre_feedforward_layernorm.weight"], eps)
        mlp = F.linear(
            gelu_pytorch_tanh(F.linear(xff, weights[f"{p}.mlp.gate_proj.weight"]))
            * F.linear(xff, weights[f"{p}.mlp.up_proj.weight"]),
            weights[f"{p}.mlp.down_proj.weight"],
        )
        hidden = res + _rms_norm(
            mlp, weights[f"{p}.post_feedforward_layernorm.weight"], eps
        )

        if per_layer_inputs is not None:
            res = hidden
            g = gelu_pytorch_tanh(
                F.linear(hidden, weights[f"{p}.per_layer_input_gate.weight"])
            )
            g = g * per_layer_inputs[:, :, i, :]
            g = F.linear(g, weights[f"{p}.per_layer_projection.weight"])
            hidden = res + _rms_norm(
                g, weights[f"{p}.post_per_layer_input_norm.weight"], eps
            )

        hidden = hidden * weights[f"{p}.layer_scalar"]

    hidden = _rms_norm(hidden, weights["model.language_model.norm.weight"], eps)
    logits = F.linear(hidden, embed_w)
    cap = float(tc.get("final_logit_softcapping") or 0.0)
    if cap > 0.0:
        logits = (cap * torch.tanh(logits.float() / cap)).to(logits.dtype)
    return logits


class TestGemma4AudioInfer(unittest.TestCase):
    def test_audio_resolution_and_mel_extraction(self) -> None:
        msgs = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "audio_url",
                        "audio_url": {"url": _make_wav_data_url(1600)},
                    },
                    {"type": "text", "text": "Transcribe this clip."},
                ],
            }
        ]
        self.assertTrue(has_multimodal_inputs(msgs))
        resolved = resolve_multimodal_inputs(msgs)
        self.assertEqual(len(resolved["audios"]), 1)

        proc_cls = get_processor_class("gemma4")
        proc = proc_cls("/data/gemma4_mini_truth/e2b")
        self.assertTrue(proc.has_audio)
        mels = proc._preprocess_audios_fallback(resolved["audios"])
        self.assertEqual(len(mels), 1)
        self.assertEqual(mels[0].ndim, 2)
        self.assertEqual(mels[0].shape[1], 128)

        # 验证兼容原始 1D numpy 波形输入（HF AutoProcessor 风格）
        mels_1d = proc._preprocess_audios_fallback([np.zeros(1600, dtype=np.float32)])
        self.assertEqual(mels_1d[0].shape, mels[0].shape)

    def test_31b_rejects_audio_input(self) -> None:
        proc_cls = get_processor_class("gemma4")
        proc_31b = proc_cls("/data/gemma4_mini_truth/31b")
        self.assertFalse(proc_31b.has_audio)
        with self.assertRaises(ValueError):
            proc_31b("hello", audios=[(np.zeros((1, 1600), dtype=np.float32), 16000)])

    def test_audio_tensor_normalization_and_engine_passthrough(self) -> None:
        from infinilm.processors.gemma4_processor import (
            _has_value,
            _normalize_audio_tensors,
        )

        batched = torch.zeros((2, 16, 128), dtype=torch.float32)
        self.assertTrue(_has_value(batched))
        afs = _normalize_audio_tensors(batched, torch.bfloat16)
        self.assertEqual(len(afs), 2)
        for af in afs:
            self.assertEqual(tuple(af.shape), (16, 128))
            self.assertEqual(af.dtype, torch.bfloat16)

    def test_metax_audio_forward_alignment(self) -> None:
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

        sys.path.insert(0, os.path.dirname(__file__))
        g = torch.Generator().manual_seed(456)

        # 1. 验证 E2B / E4B 变长音频（T=12 -> 3 soft tokens, T=20 -> 5 soft tokens）全量 logits 与 HF 对齐
        for name in ("e2b", "e4b"):
            with self.subTest(model=name):
                mdir = f"/data/gemma4_mini_truth/{name}"
                with open(f"{mdir}/config.json", "r", encoding="utf-8") as f:
                    cfg = json.load(f)
                weights = load_file(f"{mdir}/model.safetensors", device="cpu")
                aud_tok = int(cfg["audio_token_id"])

                engine = InferEngine(
                    mdir,
                    device=core.device("metax", 0),
                    distributed_config=DistConfig(1),
                    cache_config=StaticKVCacheConfig(
                        max_batch_size=1, max_cache_len=64
                    ),
                )
                req_keys = set(engine.state_dict_keyname())
                engine.load_state_dict(
                    {
                        k: core.from_torch(v)
                        for k, v in weights.items()
                        if k in req_keys
                    },
                    strict=True,
                )
                engine.process_weights_after_loading()

                # 变长音频测试：短音频 (12, 32) -> 3 tokens；长音频 (20, 32) -> 5 tokens
                for t_mel, t_soft in ((12, 3), (20, 5)):
                    mel = (
                        torch.randn((t_mel, 32), generator=g, dtype=torch.float32) * 0.5
                    ).to(torch.bfloat16)
                    ids = torch.tensor(
                        [[2, 5] + [aud_tok] * t_soft + [7, 9]], dtype=torch.int64
                    )
                    pos = torch.arange(ids.shape[1], dtype=torch.int64).unsqueeze(0)
                    ref_f = _hf_ref_gemma4_audio_text_logits(
                        cfg, weights, ids, [mel], [(2, 2 + t_soft)]
                    ).float()

                    raw = engine.forward_raw(
                        input_ids=core.from_torch(ids),
                        position_ids=core.from_torch(pos),
                        past_kv_lengths=core.from_torch(
                            torch.tensor([0], dtype=torch.int32)
                        ),
                        total_kv_lengths=core.from_torch(
                            torch.tensor([ids.shape[1]], dtype=torch.int32)
                        ),
                        input_offsets=core.from_torch(
                            torch.tensor([0, ids.shape[1]], dtype=torch.int32)
                        ),
                        audio_features=[core.from_torch(mel)],
                        audio_bound=[
                            core.from_torch(
                                torch.tensor([[2, 2 + t_soft]], dtype=torch.int64)
                            )
                        ],
                        audio_req_ids=[0],
                    )
                    got_f = _to_f32_torch(raw["logits"])
                    cos = F.cosine_similarity(
                        got_f.reshape(1, -1), ref_f.reshape(1, -1)
                    ).item()
                    mad = (got_f - ref_f).abs().max().item()
                    self.assertGreater(
                        cos,
                        0.995,
                        f"{name} audio(T={t_mel}) full-logits cos too low: {cos:.6f}",
                    )
                    self.assertLess(
                        mad,
                        0.20,
                        f"{name} audio(T={t_mel}) max_abs too high: {mad:.5f}",
                    )
                    got_tok = int(got_f[0, -1].argmax().item())
                    ref_top2 = torch.topk(ref_f[0, -1], k=2).indices.tolist()
                    self.assertIn(
                        got_tok,
                        ref_top2,
                        f"{name} audio(T={t_mel}) mismatch: got={got_tok}, ref_top2={ref_top2}",
                    )
                del engine

        # 2. 验证 31B 严格隔离（无 audio 权重且收到 audio_features 显式拒绝）
        mdir = "/data/gemma4_mini_truth/31b"
        engine = InferEngine(
            mdir,
            device=core.device("metax", 0),
            distributed_config=DistConfig(1),
            cache_config=StaticKVCacheConfig(max_batch_size=1, max_cache_len=32),
        )
        weights = load_file(f"{mdir}/model.safetensors", device="cpu")
        req_keys = set(engine.state_dict_keyname())
        self.assertFalse(
            [k for k in req_keys if "audio" in k], "31B must not bind any audio weights"
        )
        engine.load_state_dict(
            {k: core.from_torch(v) for k, v in weights.items() if k in req_keys},
            strict=True,
        )
        engine.process_weights_after_loading()
        with self.assertRaises(Exception):
            engine.forward(
                input_ids=core.from_torch(torch.tensor([[2, 10]], dtype=torch.int64)),
                position_ids=core.from_torch(torch.tensor([[0, 1]], dtype=torch.int64)),
                past_kv_lengths=core.from_torch(torch.tensor([0], dtype=torch.int32)),
                total_kv_lengths=core.from_torch(torch.tensor([2], dtype=torch.int32)),
                input_offsets=core.from_torch(torch.tensor([0, 2], dtype=torch.int32)),
                audio_features=[
                    core.from_torch(torch.zeros((8, 32), dtype=torch.bfloat16))
                ],
                audio_bound=[
                    core.from_torch(torch.tensor([[0, 2]], dtype=torch.int64))
                ],
                audio_req_ids=[0],
            )
        del engine

    def test_metax_audio_zero_cpu_fallback(self) -> None:
        import infinilm._core as core

        try:
            cnt = core.get_device_count("metax")
        except RuntimeError:
            cnt = 0
        if cnt < 1:
            self.skipTest("No MetaX GPU attached in current container (no-GPU stage)")

        env = os.environ.copy()
        env["INFINI_OPS_TRACE_CALLS"] = "1"
        code = """
import json, torch
from safetensors.torch import load_file
import infinilm._core as core
from infinilm.cache import StaticKVCacheConfig
from infinilm.distributed import DistConfig
from infinilm.infer_engine import InferEngine
mdir = "/data/gemma4_mini_truth/e2b"
cfg = json.load(open(f"{mdir}/config.json"))
aud_tok = int(cfg["audio_token_id"])
engine = InferEngine(mdir, device=core.device("metax", 0), distributed_config=DistConfig(1),
                     cache_config=StaticKVCacheConfig(max_batch_size=1, max_cache_len=32))
weights = load_file(f"{mdir}/model.safetensors", device="cpu")
req = set(engine.state_dict_keyname())
engine.load_state_dict({k: core.from_torch(v) for k, v in weights.items() if k in req}, strict=True)
engine.process_weights_after_loading()
mel = torch.randn((12, 32), dtype=torch.float32).to(torch.bfloat16)
ids = torch.tensor([[2, aud_tok, aud_tok, aud_tok, 7]], dtype=torch.int64)
pos = torch.arange(ids.shape[1], dtype=torch.int64).unsqueeze(0)
engine.forward_raw(
    input_ids=core.from_torch(ids), position_ids=core.from_torch(pos),
    past_kv_lengths=core.from_torch(torch.tensor([0], dtype=torch.int32)),
    total_kv_lengths=core.from_torch(torch.tensor([ids.shape[1]], dtype=torch.int32)),
    input_offsets=core.from_torch(torch.tensor([0, ids.shape[1]], dtype=torch.int32)),
    audio_features=[core.from_torch(mel)],
    audio_bound=[core.from_torch(torch.tensor([[1, 4]], dtype=torch.int64))],
    audio_req_ids=[0])
"""
        proc = subprocess.run(
            [sys.executable, "-c", code],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        trace = proc.stdout + proc.stderr
        cpu_ops = re.findall(
            r'(?i)(?:.*"device_type"\s*:\s*"cpu".*|.*device\s*=\s*cpu.*)', trace
        )
        metax_ops = re.findall(r"(?i)(?:device_type.*metax|device\s*=\s*metax)", trace)
        self.assertEqual(len(cpu_ops), 0, f"Detected CPU fallback ops: {cpu_ops[:5]}")
        self.assertGreater(len(metax_ops), 0, "Expected MetaX ops in trace output")


if __name__ == "__main__":
    unittest.main()
