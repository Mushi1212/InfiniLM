"""Gemma 4 图文推理单测：验证单图/多图动态分辨率预处理、MARS/MetaX Vision 对齐、多图/变分辨率不 crash 及零 CPU fallback。"""

from __future__ import annotations

import base64
import ctypes
import io
import json
import math
import os
import sys
import unittest

import torch
import torch.nn.functional as F
from gemma4_test_utils import (
    audit_inference,
    make_processor,
    resolve_device,
    truth_dir_path,
)
from infinilm.multimodal.multimodal import (
    has_multimodal_inputs,
    resolve_multimodal_inputs,
)
from PIL import Image


def _to_f32_torch(t) -> torch.Tensor:
    import infinilm._core as core

    t_cpu = t.to(core.device("cpu", 0))
    shape = tuple(t_cpu.shape)
    n = math.prod(shape)
    if str(t_cpu.dtype).endswith("float32"):
        raw = ctypes.string_at(int(t_cpu.data_ptr()), n * 4)
        return (
            torch.frombuffer(bytearray(raw), dtype=torch.float32).reshape(shape).clone()
        )
    raw = ctypes.string_at(int(t_cpu.data_ptr()), n * 2)
    return torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).reshape(shape).float()


def _make_png_data_url(size: tuple[int, int]) -> str:
    buf = io.BytesIO()
    Image.new("RGB", size, (64, 128, 192)).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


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


def _apply_1d_rope(
    x: torch.Tensor, pos_ids: torch.Tensor, theta: float
) -> torch.Tensor:
    # x: [N, H, D], pos_ids: [N]
    d = x.shape[-1]
    inv_freq = 1.0 / (theta ** (torch.arange(0, d, 2, dtype=torch.float32) / d))
    freqs = pos_ids.float()[:, None] * inv_freq[None, :]
    emb = torch.cat([freqs, freqs], dim=-1)
    cos = emb.cos().to(x.dtype)[:, None, :]
    sin = emb.sin().to(x.dtype)[:, None, :]
    x1, x2 = x[..., : d // 2], x[..., d // 2 :]
    rot = torch.cat([-x2, x1], dim=-1)
    return x * cos + rot * sin


def _hf_ref_vision_encode(
    cfg: dict, weights: dict[str, torch.Tensor], pv: torch.Tensor
) -> torch.Tensor:
    """对齐 HF Gemma4VisionModel + Gemma4MultimodalEmbedder 的纯 PyTorch 参考前向。"""
    vc = cfg["vision_config"]
    P = int(vc["patch_size"])
    H_img, W_img = int(pv.shape[2]), int(pv.shape[3])
    h_p, w_p = H_img // P, W_img // P
    N = h_p * w_p
    patches = (
        pv.squeeze(0)
        .reshape(3, h_p, P, w_p, P)
        .permute(1, 3, 2, 4, 0)
        .contiguous()
        .reshape(N, 3 * P * P)
        .to(weights["model.vision_tower.patch_embedder.input_proj.weight"].dtype)
    )
    x = 2.0 * (patches - 0.5)
    h = F.linear(x, weights["model.vision_tower.patch_embedder.input_proj.weight"])

    pos_table = weights["model.vision_tower.patch_embedder.position_embedding_table"]
    x_ids = torch.arange(w_p, dtype=torch.long).repeat(h_p)
    y_ids = torch.arange(h_p, dtype=torch.long).repeat_interleave(w_p)
    h = h + (F.embedding(x_ids, pos_table[0]) + F.embedding(y_ids, pos_table[1]))

    vh = int(vc["hidden_size"])
    nh = int(vc["num_attention_heads"])
    nkv = int(vc["num_key_value_heads"])
    hd = int(vc["head_dim"])
    eps = float(vc["rms_norm_eps"])
    theta = float(vc["rope_parameters"]["rope_theta"])
    clipped = bool(vc.get("use_clipped_linears", False))

    for i in range(int(vc["num_hidden_layers"])):
        p = f"model.vision_tower.encoder.layers.{i}"
        res = h
        xn = _rms_norm(h, weights[f"{p}.input_layernorm.weight"], eps)
        q = _clippable_linear(xn, weights, f"{p}.self_attn.q_proj", clipped).view(
            N, nh, hd
        )
        k = _clippable_linear(xn, weights, f"{p}.self_attn.k_proj", clipped).view(
            N, nkv, hd
        )
        v = _clippable_linear(xn, weights, f"{p}.self_attn.v_proj", clipped).view(
            N, nkv, hd
        )
        q = _rms_norm(q, weights[f"{p}.self_attn.q_norm.weight"], eps)
        k = _rms_norm(k, weights[f"{p}.self_attn.k_norm.weight"], eps)
        v = _rms_norm(v, None, eps)
        q = torch.cat(
            [
                _apply_1d_rope(q[..., : hd // 2], x_ids, theta),
                _apply_1d_rope(q[..., hd // 2 :], y_ids, theta),
            ],
            dim=-1,
        )
        k = torch.cat(
            [
                _apply_1d_rope(k[..., : hd // 2], x_ids, theta),
                _apply_1d_rope(k[..., hd // 2 :], y_ids, theta),
            ],
            dim=-1,
        )
        qf, kf, vf = q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1)
        scores = torch.matmul(qf, kf.transpose(-2, -1))  # scaling = 1.0
        probs = F.softmax(scores.float(), dim=-1).to(qf.dtype)
        attn = torch.matmul(probs, vf).transpose(0, 1).contiguous().view(N, nh * hd)
        attn = _clippable_linear(attn, weights, f"{p}.self_attn.o_proj", clipped)
        h = res + _rms_norm(attn, weights[f"{p}.post_attention_layernorm.weight"], eps)

        res = h
        xff = _rms_norm(h, weights[f"{p}.pre_feedforward_layernorm.weight"], eps)
        gate = F.gelu(
            _clippable_linear(xff, weights, f"{p}.mlp.gate_proj", clipped),
            approximate="tanh",
        )
        up = _clippable_linear(xff, weights, f"{p}.mlp.up_proj", clipped)
        mlp = _clippable_linear(gate * up, weights, f"{p}.mlp.down_proj", clipped)
        h = res + _rms_norm(mlp, weights[f"{p}.post_feedforward_layernorm.weight"], eps)

    # Gemma4VisionPooler
    ks = int(vc["pooling_kernel_size"])
    oh, ow = h_p // ks, w_p // ks
    out_len = oh * ow
    w_pool = torch.zeros((out_len, N), dtype=torch.float32)
    for r in range(h_p):
        for c in range(w_p):
            w_pool[(r // ks) * ow + (c // ks), r * w_p + c] = 1.0 / (ks * ks)
    pooled = (w_pool @ h.float()).to(h.dtype) * math.sqrt(vh)
    if vc.get("standardize", False):
        pooled = (pooled - weights["model.vision_tower.std_bias"]) * weights[
            "model.vision_tower.std_scale"
        ]

    # Gemma4MultimodalEmbedder (embed_vision)
    normed = _rms_norm(pooled, None, eps)
    return F.linear(normed, weights["model.embed_vision.embedding_projection.weight"])


def _hf_ref_gemma4_vision_text_logits(
    cfg: dict,
    weights: dict[str, torch.Tensor],
    input_ids: torch.Tensor,
    pixel_values: list[torch.Tensor],
    image_bounds: list[tuple[int, int]],
) -> torch.Tensor:
    """对齐 HF Gemma4ForConditionalGeneration（图文拼接 + 31B 图像双向掩码 + PLE pad 语义）。"""
    from export_mini_truth import apply_rope, compute_rope_cos_sin, gelu_pytorch_tanh

    tc = cfg["text_config"]
    h_dim = tc["hidden_size"]
    n_layers = tc["num_hidden_layers"]
    n_q = tc["num_attention_heads"]
    eps = tc["rms_norm_eps"]
    first_kv_shared = n_layers - tc.get("num_kv_shared_layers", 0)
    use_bidir = tc.get("use_bidirectional_attention") == "vision"

    llm_ids = input_ids.clone()
    img_tok = int(cfg["image_token_id"])
    llm_ids[llm_ids == img_tok] = 0

    embed_w = weights["model.language_model.embed_tokens.weight"]
    hidden = F.embedding(llm_ids, embed_w) * math.sqrt(h_dim)

    for pv, (st, en) in zip(pixel_values, image_bounds):
        vis_emb = _hf_ref_vision_encode(cfg, weights, pv)
        assert vis_emb.shape[0] == en - st
        hidden[0, st:en, :] = vis_emb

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
        k_rep = k.repeat_interleave(rep, dim=1)
        v_rep = v.repeat_interleave(rep, dim=1)
        scores = torch.matmul(q, k_rep.transpose(-2, -1))
        mask = torch.triu(
            torch.full((seq_len, seq_len), float("-inf"), dtype=scores.dtype),
            diagonal=1,
        )
        if is_sliding and use_bidir:
            for st, en in image_bounds:
                mask[st:en, st:en] = 0.0
        if is_sliding and seq_len > tc["sliding_window"]:
            mask = mask + torch.tril(
                torch.full((seq_len, seq_len), float("-inf"), dtype=scores.dtype),
                diagonal=-tc["sliding_window"] - 1,
            )
        probs = F.softmax((scores + mask).float(), dim=-1).to(scores.dtype)
        attn = (
            torch.matmul(probs, v_rep)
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


class TestGemma4ImageInfer(unittest.TestCase):
    def test_single_and_multi_image_preprocessing(self) -> None:
        msgs = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": _make_png_data_url((32, 32))},
                    },
                    {
                        "type": "image_url",
                        "image_url": {"url": _make_png_data_url((48, 24))},
                    },
                    {"type": "text", "text": "Describe both images."},
                ],
            }
        ]
        self.assertTrue(has_multimodal_inputs(msgs))
        resolved = resolve_multimodal_inputs(msgs)
        self.assertEqual(len(resolved["images"]), 2)

        proc = make_processor()
        pvs, tgts = proc._preprocess_images_fallback(resolved["images"])
        self.assertEqual(len(pvs), 2)
        self.assertEqual(len(tgts), 2)
        for pv, tgt in zip(pvs, tgts):
            self.assertEqual(pv.ndim, 4)
            self.assertEqual(pv.shape[1], 3)
            self.assertEqual(int(tgt[0]) * proc.patch_size, pv.shape[2])
            self.assertEqual(int(tgt[1]) * proc.patch_size, pv.shape[3])

        rgba_img = Image.new("RGBA", (32, 32), (64, 128, 192, 255))
        rgba_pvs, rgba_tgts = proc._preprocess_images_fallback([rgba_img])
        self.assertEqual(len(rgba_pvs), 1)
        self.assertEqual(rgba_pvs[0].shape[1], 3)
        self.assertEqual(len(rgba_tgts), 1)

    def test_tensor_resize_and_pooling_grid(self) -> None:
        proc = make_processor()
        proc.patch_size = 2
        proc.pooling_kernel_size = 2
        proc.vision_soft_tokens_per_image = 16
        # The ideal height is just under 12. Rounding before flooring would
        # add a complete pooling row and change the number of soft tokens.
        data = torch.arange(11 * 20 * 3, dtype=torch.uint8).reshape(11, 20, 3)
        pixels, sizes = proc._preprocess_images_fallback(
            [Image.fromarray(data.numpy())]
        )
        self.assertEqual(sizes[0].tolist(), [4, 10])
        resized = F.interpolate(
            data.permute(2, 0, 1)[None],
            size=(8, 20),
            mode="bicubic",
            align_corners=False,
            antialias=True,
        )
        self.assertTrue(torch.equal(pixels[0], (resized.float() / 255).to(proc.dtype)))

    def test_multi_image_soft_token_spans(self) -> None:
        proc = make_processor()
        images = [Image.new("RGB", size) for size in ((32, 32), (64, 32))]
        prompt = "first <|image|> second <|image|>"
        pixels = proc(prompt, images=images)["pixel_values"]
        unit = proc.patch_size * proc.pooling_kernel_size
        counts = [
            (h // unit) * (w // unit) for _, _, h, w in (pv.shape for pv in pixels)
        ]
        self.assertNotEqual(counts[0], counts[1])
        first, second = ["<|image>" + "<|image|>" * n + "<image|>" for n in counts]
        self.assertEqual(
            proc.tokenizer.call_args.args[0], f"first {first} second {second}"
        )

        proc("first <|image|>", images=images)
        self.assertEqual(proc.tokenizer.call_args.args[0], f"{second}first {first}")

    def test_hf_tensor_normalization_no_bool_ambiguity(self) -> None:
        from infinilm.processors.gemma4_processor import (
            _has_value,
            _normalize_image_tensors,
        )

        batched = torch.zeros((2, 3, 32, 32), dtype=torch.float32)
        self.assertTrue(_has_value(batched))
        self.assertFalse(_has_value(torch.empty((0, 3, 32, 32))))
        pvs, tgts = _normalize_image_tensors(batched, None, 16, torch.bfloat16)
        self.assertEqual(len(pvs), 2)
        self.assertEqual(len(tgts), 2)
        for pv, tgt in zip(pvs, tgts):
            self.assertEqual(tuple(pv.shape), (1, 3, 32, 32))
            self.assertEqual(pv.dtype, torch.bfloat16)
            self.assertEqual(tgt.tolist(), [2, 2])

    def test_image_forward_alignment(self) -> None:
        import infinilm._core as core
        from infinilm.cache import StaticKVCacheConfig
        from infinilm.distributed import DistConfig
        from infinilm.infer_engine import InferEngine
        from safetensors.torch import load_file

        device = resolve_device(core)

        sys.path.insert(0, os.path.dirname(__file__))
        g = torch.Generator().manual_seed(123)

        for name in ("e2b", "e4b", "31b"):
            with self.subTest(model=name):
                mdir = str(truth_dir_path() / name)
                with open(f"{mdir}/config.json", "r", encoding="utf-8") as f:
                    cfg = json.load(f)
                weights = load_file(f"{mdir}/model.safetensors", device="cpu")
                img_tok = int(cfg["image_token_id"])

                engine = InferEngine(
                    mdir,
                    device=core.device(device, 0),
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

                # 1. 单图对齐（16x16 -> 4x4 patches -> 2x2=4 soft tokens）
                pv1 = torch.rand((1, 3, 16, 16), generator=g, dtype=torch.float32).to(
                    torch.bfloat16
                )
                ids1 = torch.tensor(
                    [[2, 5, img_tok, img_tok, img_tok, img_tok, 7, 9]],
                    dtype=torch.int64,
                )
                pos1 = torch.arange(ids1.shape[1], dtype=torch.int64).unsqueeze(0)
                ref_logits1 = _hf_ref_gemma4_vision_text_logits(
                    cfg, weights, ids1, [pv1], [(2, 6)]
                )
                ref_top2 = torch.topk(ref_logits1[0, -1].float(), k=3).indices.tolist()

                raw1 = engine.forward_raw(
                    input_ids=core.from_torch(ids1),
                    position_ids=core.from_torch(pos1),
                    past_kv_lengths=core.from_torch(
                        torch.tensor([0], dtype=torch.int32)
                    ),
                    total_kv_lengths=core.from_torch(
                        torch.tensor([ids1.shape[1]], dtype=torch.int32)
                    ),
                    input_offsets=core.from_torch(
                        torch.tensor([0, ids1.shape[1]], dtype=torch.int32)
                    ),
                    pixel_values=[core.from_torch(pv1)],
                    image_bound=[
                        core.from_torch(torch.tensor([[2, 6]], dtype=torch.int64))
                    ],
                    tgt_sizes=[
                        core.from_torch(torch.tensor([4, 4], dtype=torch.int64))
                    ],
                    image_req_ids=[0],
                )
                got_logits1 = _to_f32_torch(raw1["logits"])
                ref_f1 = ref_logits1.float()
                cos1 = F.cosine_similarity(
                    got_logits1.reshape(1, -1), ref_f1.reshape(1, -1)
                ).item()
                mad1 = (got_logits1 - ref_f1).abs().max().item()
                self.assertGreater(
                    cos1,
                    0.995,
                    f"{name} single-image full-logits cos too low: {cos1:.6f}",
                )
                self.assertLess(
                    mad1, 0.20, f"{name} single-image max_abs too high: {mad1:.5f}"
                )
                got1 = int(got_logits1[0, -1].argmax().item())
                ref_top2 = torch.topk(ref_f1[0, -1], k=2).indices.tolist()
                self.assertIn(
                    got1,
                    ref_top2,
                    f"{name} single-image mismatch: got={got1}, ref_top2={ref_top2}",
                )

                # 2. 多图 + 变分辨率（8x16 -> 2 soft tokens；16x16 -> 4 soft tokens）
                pv_a = torch.rand((1, 3, 8, 16), generator=g, dtype=torch.float32).to(
                    torch.bfloat16
                )
                pv_b = torch.rand((1, 3, 16, 16), generator=g, dtype=torch.float32).to(
                    torch.bfloat16
                )
                ids2 = torch.tensor(
                    [[2, img_tok, img_tok, 11, img_tok, img_tok, img_tok, img_tok, 13]],
                    dtype=torch.int64,
                )
                pos2 = torch.arange(ids2.shape[1], dtype=torch.int64).unsqueeze(0)
                ref_logits2 = _hf_ref_gemma4_vision_text_logits(
                    cfg, weights, ids2, [pv_a, pv_b], [(1, 3), (4, 8)]
                )
                raw2 = engine.forward_raw(
                    input_ids=core.from_torch(ids2),
                    position_ids=core.from_torch(pos2),
                    past_kv_lengths=core.from_torch(
                        torch.tensor([0], dtype=torch.int32)
                    ),
                    total_kv_lengths=core.from_torch(
                        torch.tensor([ids2.shape[1]], dtype=torch.int32)
                    ),
                    input_offsets=core.from_torch(
                        torch.tensor([0, ids2.shape[1]], dtype=torch.int32)
                    ),
                    pixel_values=[core.from_torch(pv_a), core.from_torch(pv_b)],
                    image_bound=[
                        core.from_torch(torch.tensor([[1, 3]], dtype=torch.int64)),
                        core.from_torch(torch.tensor([[4, 8]], dtype=torch.int64)),
                    ],
                    tgt_sizes=[
                        core.from_torch(torch.tensor([2, 4], dtype=torch.int64)),
                        core.from_torch(torch.tensor([4, 4], dtype=torch.int64)),
                    ],
                    image_req_ids=[0, 0],
                )
                got_logits2 = _to_f32_torch(raw2["logits"])
                ref_f2 = ref_logits2.float()
                cos2 = F.cosine_similarity(
                    got_logits2.reshape(1, -1), ref_f2.reshape(1, -1)
                ).item()
                mad2 = (got_logits2 - ref_f2).abs().max().item()
                # E2B/E4B 全量 BF16 cos > 0.995；31B 随机 BF16 权重经多层 post-LN 存在 BF16 舍入放大，下方额外用 FP32 验证 cos > 0.9999
                min_cos = 0.995 if name != "31b" else 0.970
                self.assertGreater(
                    cos2,
                    min_cos,
                    f"{name} multi-image full-logits cos too low: {cos2:.6f}",
                )
                if name != "31b":
                    self.assertLess(
                        mad2, 0.20, f"{name} multi-image max_abs too high: {mad2:.5f}"
                    )
                    got2 = int(got_logits2[0, -1].argmax().item())
                    ref_top2_multi = torch.topk(ref_f2[0, -1], k=2).indices.tolist()
                    self.assertIn(
                        got2,
                        ref_top2_multi,
                        f"{name} multi-image mismatch: got={got2}, ref_top2={ref_top2_multi}",
                    )
                del engine

    def test_image_zero_cpu_fallback(self) -> None:
        import infinilm._core as core

        device = resolve_device(core)

        code = """
import json, torch
from safetensors.torch import load_file
import infinilm._core as core
from infinilm.cache import StaticKVCacheConfig
from infinilm.distributed import DistConfig
from infinilm.infer_engine import InferEngine
import os
mdir = os.path.join(os.getenv("GEMMA4_MINI_TRUTH", "/data/gemma4_mini_truth"), "e2b")
cfg = json.load(open(f"{mdir}/config.json"))
img_tok = int(cfg["image_token_id"])
engine = InferEngine(mdir, device=core.device(sys.argv[1], 0), distributed_config=DistConfig(1),
                     cache_config=StaticKVCacheConfig(max_batch_size=1, max_cache_len=32))
weights = load_file(f"{mdir}/model.safetensors", device="cpu")
req = set(engine.state_dict_keyname())
engine.load_state_dict({k: core.from_torch(v) for k, v in weights.items() if k in req}, strict=True)
engine.process_weights_after_loading()
pv = torch.rand((1, 3, 16, 16), dtype=torch.float32).to(torch.bfloat16)
ids = torch.tensor([[2, img_tok, img_tok, img_tok, img_tok, 7]], dtype=torch.int64)
pos = torch.arange(ids.shape[1], dtype=torch.int64).unsqueeze(0)
engine.forward(
    input_ids=core.from_torch(ids), position_ids=core.from_torch(pos),
    past_kv_lengths=core.from_torch(torch.tensor([0], dtype=torch.int32)),
    total_kv_lengths=core.from_torch(torch.tensor([ids.shape[1]], dtype=torch.int32)),
    input_offsets=core.from_torch(torch.tensor([0, ids.shape[1]], dtype=torch.int32)),
    pixel_values=[core.from_torch(pv)],
    image_bound=[core.from_torch(torch.tensor([[1, 5]], dtype=torch.int64))],
    tgt_sizes=[core.from_torch(torch.tensor([4, 4], dtype=torch.int64))],
    image_req_ids=[0], temperature=1.0, top_k=1, top_p=1.0)
"""
        audit_inference(code, device)

    def test_31b_multi_image_fp32_exactness(self) -> None:
        import tempfile
        from pathlib import Path

        import infinilm._core as core
        from infinilm.cache import StaticKVCacheConfig
        from infinilm.distributed import DistConfig
        from infinilm.infer_engine import InferEngine
        from safetensors.torch import load_file

        device = resolve_device(core)

        sys.path.insert(0, os.path.dirname(__file__))
        base_weights = load_file(
            truth_dir_path() / "31b/model.safetensors", device="cpu"
        )
        w_f32 = {k: v.float() for k, v in base_weights.items()}
        with open(truth_dir_path() / "31b/config.json", "r", encoding="utf-8") as f:
            cfg = json.load(f)
        cfg["dtype"] = "float32"
        cfg["text_config"]["dtype"] = "float32"
        cfg["vision_config"]["dtype"] = "float32"
        img_tok = int(cfg["image_token_id"])

        with tempfile.TemporaryDirectory() as td:
            Path(td, "config.json").write_text(json.dumps(cfg), encoding="utf-8")
            engine = InferEngine(
                td,
                device=core.device(device, 0),
                distributed_config=DistConfig(1),
                cache_config=StaticKVCacheConfig(max_batch_size=1, max_cache_len=64),
            )
            req = set(engine.state_dict_keyname())
            engine.load_state_dict(
                {k: core.from_torch(v) for k, v in w_f32.items() if k in req},
                strict=True,
            )
            engine.process_weights_after_loading()

            g = torch.Generator().manual_seed(123)
            pv_a = torch.rand((1, 3, 8, 16), generator=g, dtype=torch.float32)
            pv_b = torch.rand((1, 3, 16, 16), generator=g, dtype=torch.float32)
            ids2 = torch.tensor(
                [[2, img_tok, img_tok, 11, img_tok, img_tok, img_tok, img_tok, 13]],
                dtype=torch.int64,
            )
            pos2 = torch.arange(ids2.shape[1], dtype=torch.int64).unsqueeze(0)
            ref2 = _hf_ref_gemma4_vision_text_logits(
                cfg, w_f32, ids2, [pv_a, pv_b], [(1, 3), (4, 8)]
            ).float()
            raw2 = engine.forward_raw(
                input_ids=core.from_torch(ids2),
                position_ids=core.from_torch(pos2),
                past_kv_lengths=core.from_torch(torch.tensor([0], dtype=torch.int32)),
                total_kv_lengths=core.from_torch(
                    torch.tensor([ids2.shape[1]], dtype=torch.int32)
                ),
                input_offsets=core.from_torch(
                    torch.tensor([0, ids2.shape[1]], dtype=torch.int32)
                ),
                pixel_values=[core.from_torch(pv_a), core.from_torch(pv_b)],
                image_bound=[
                    core.from_torch(torch.tensor([[1, 3]], dtype=torch.int64)),
                    core.from_torch(torch.tensor([[4, 8]], dtype=torch.int64)),
                ],
                tgt_sizes=[
                    core.from_torch(torch.tensor([2, 4], dtype=torch.int64)),
                    core.from_torch(torch.tensor([4, 4], dtype=torch.int64)),
                ],
                image_req_ids=[0, 0],
            )
            got2 = _to_f32_torch(raw2["logits"])
            cos2 = F.cosine_similarity(got2.reshape(1, -1), ref2.reshape(1, -1)).item()
            mad2 = (got2 - ref2).abs().max().item()
            self.assertGreater(
                cos2, 0.9999, f"31b FP32 multi-image cos too low: {cos2:.6f}"
            )
            self.assertLess(
                mad2, 0.02, f"31b FP32 multi-image max_abs too high: {mad2:.6f}"
            )
            self.assertEqual(
                int(got2[0, -1].argmax().item()), int(ref2[0, -1].argmax().item())
            )
            del engine


if __name__ == "__main__":
    unittest.main()
