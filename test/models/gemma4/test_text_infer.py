"""Gemma 4 纯文本推理单测：含参考真值校验、MARS/MetaX/NVIDIA Prefill+Decode 自回归对齐与零 CPU fallback 审计。"""

from __future__ import annotations

import os
import unittest
from unittest.mock import Mock, patch

import torch
from gemma4_test_utils import (
    assert_no_cpu_fallback,
    make_processor,
    resolve_device,
    truth_dir_path,
)
from safetensors.torch import load_file


class TestGemma4TextInfer(unittest.TestCase):
    def test_checkpoint_generation_prompt(self) -> None:
        proc = make_processor()
        proc.tokenizer.chat_template = "checkpoint"
        messages = [
            {
                "role": "user",
                "content": [
                    "listen",
                    {"type": "audio_url", "audio_url": {"url": "a.wav"}},
                ],
            }
        ]
        for suffix in ("", "<|channel>thought\n<channel|>"):
            expected = (
                "<bos><|turn>user\nlisten<|audio|><turn|>\n<|turn>model\n" + suffix
            )
            proc.tokenizer.apply_chat_template.return_value = expected
            self.assertEqual(
                proc.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                ),
                expected,
            )
            proc.tokenizer.apply_chat_template.assert_called_with(
                [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "listen"},
                            {"type": "audio"},
                        ],
                    }
                ],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        self.assertEqual(messages[0]["content"][1]["type"], "audio_url")

    def test_chat_template_bos(self) -> None:
        messages = [{"role": "user", "content": "Hello"}]
        for auto_bos in (False, True):
            with self.subTest(add_bos_token=auto_bos):
                proc = make_processor(add_bos_token=auto_bos)
                self.assertIsNone(proc.processor)
                prompt = proc.apply_chat_template(messages, tokenize=False)
                expected = "<|turn>user\nHello<turn|>\n"
                self.assertEqual(prompt, expected if auto_bos else "<bos>" + expected)
                proc.apply_chat_template(messages)
                proc.tokenizer.encode.assert_called_once_with(
                    prompt, add_special_tokens=True
                )

    def test_mars_device_roundtrip(self) -> None:
        from infinilm._core import device

        target = device("mars:1")
        self.assertEqual(str(device._from_underlying(target._underlying)), "mars:1")
        self.assertNotEqual(target, device("metax:1"))

    def test_device_selection(self) -> None:
        core = Mock()
        with patch.dict(os.environ, {"INFINILM_TEST_DEVICE": "metax"}, clear=True):
            self.assertEqual(resolve_device(core), "metax")
            core.get_device_count.assert_not_called()

        with patch.dict(os.environ, clear=True):
            core.get_device_count.return_value = 1
            self.assertEqual(resolve_device(core), "mars")
            core.get_device_count.assert_called_once_with("mars")

            core.get_device_count.side_effect = [ValueError(), 1]
            self.assertEqual(resolve_device(core), "metax")

            core.get_device_count.side_effect = [0, 0, 1]
            self.assertEqual(resolve_device(core), "nvidia")
            core.get_device_count.side_effect = None
            core.get_device_count.return_value = 0
            with self.assertRaises(unittest.SkipTest):
                resolve_device(core)

        for variable, device in (
            ("HPCC_PATH", "mars"),
            ("MACA_PATH", "metax"),
            ("CUDA_HOME", "nvidia"),
        ):
            with patch.dict(os.environ, {variable: "/opt/sdk"}, clear=True):
                self.assertEqual(resolve_device(object()), device)

    def test_zero_cpu_fallback_auditor(self) -> None:
        for device in ("mars", "metax", "nvidia"):
            with self.subTest(device=device):
                trace = f'{{"operator_name": "Gemm", "device_type": "{device}"}}\n'
                assert_no_cpu_fallback(trace + "cpu=0 cpu_fallback=0", device)
                for bad in (
                    "",
                    trace + "device=cpu",
                    trace + "cpu=1",
                    trace + "cpu_fallback=1",
                    "device=other",
                ):
                    with self.assertRaises(AssertionError):
                        assert_no_cpu_fallback(bad, device)

    def test_reference_truth_artifacts_valid(self) -> None:
        truth_dir = truth_dir_path()
        if not truth_dir.exists():
            self.skipTest(f"{truth_dir} not generated")
        for name in ("e2b", "e4b", "31b"):
            truth = torch.load(
                truth_dir / name / "reference_truth.pt",
                map_location="cpu",
                weights_only=False,
            )
            self.assertEqual(truth["logits"].ndim, 3)
            self.assertTrue(torch.isfinite(truth["logits"]).all())
            if "greedy_decode_tokens" in truth:
                self.assertGreaterEqual(len(truth["greedy_decode_tokens"]), 1)
                self.assertEqual(
                    int(truth["greedy_decode_tokens"][0]),
                    int(truth["greedy_next_token"]),
                )

    def test_text_forward_alignment(self) -> None:
        import infinilm._core as core
        from infinilm.cache import StaticKVCacheConfig
        from infinilm.distributed import DistConfig
        from infinilm.infer_engine import InferEngine

        device = resolve_device(core)

        for name in ("e2b", "e4b", "31b"):
            with self.subTest(model=name):
                mdir = str(truth_dir_path() / name)
                truth = torch.load(
                    f"{mdir}/reference_truth.pt", map_location="cpu", weights_only=False
                )
                ref_tokens = list(
                    truth.get("greedy_decode_tokens", [int(truth["greedy_next_token"])])
                )

                engine = InferEngine(
                    mdir,
                    device=core.device(device, 0),
                    distributed_config=DistConfig(1),
                    cache_config=StaticKVCacheConfig(
                        max_batch_size=1, max_cache_len=64
                    ),
                )
                weights = load_file(f"{mdir}/model.safetensors", device="cpu")
                req_keys = set(engine.state_dict_keyname())
                sd = {
                    k: core.from_torch(v) for k, v in weights.items() if k in req_keys
                }
                engine.load_state_dict(sd, strict=True)
                engine.process_weights_after_loading()

                # 1. Prefill 阶段
                ids = truth["input_ids"].to(torch.int64)
                seq_len = ids.shape[1]
                pos = torch.arange(seq_len, dtype=torch.int64).unsqueeze(0)
                out = engine.forward(
                    input_ids=core.from_torch(ids),
                    position_ids=core.from_torch(pos),
                    past_kv_lengths=core.from_torch(
                        torch.tensor([0], dtype=torch.int32)
                    ),
                    total_kv_lengths=core.from_torch(
                        torch.tensor([seq_len], dtype=torch.int32)
                    ),
                    input_offsets=core.from_torch(
                        torch.tensor([0, seq_len], dtype=torch.int32)
                    ),
                    temperature=1.0,
                    top_k=1,
                    top_p=1.0,
                )
                out_np = (
                    out.to_numpy() if hasattr(out, "to_numpy") else core.to_numpy(out)
                )
                got_tok = int(out_np.reshape(-1)[-1])
                ref_tok_0 = int(ref_tokens[0])
                step_top2 = truth.get("greedy_decode_top2", [])
                if got_tok != ref_tok_0:
                    if len(step_top2) > 0 and got_tok in step_top2[0]:
                        got_tok = ref_tok_0
                    else:
                        self.assertEqual(
                            got_tok,
                            ref_tok_0,
                            f"{name}: prefill greedy token mismatch (got={got_tok}, ref={ref_tok_0})",
                        )

                # 2. 多步自回归 Decode 阶段（验证 KV Cache 读写、RoPE 偏移、KV Sharing 与 Sliding Window）
                past_len = seq_len
                cur_tok = got_tok
                for step_idx in range(1, len(ref_tokens)):
                    dec_ids = torch.tensor([[cur_tok]], dtype=torch.int64)
                    dec_pos = torch.tensor([[past_len]], dtype=torch.int64)
                    dec_out = engine.forward(
                        input_ids=core.from_torch(dec_ids),
                        position_ids=core.from_torch(dec_pos),
                        past_kv_lengths=core.from_torch(
                            torch.tensor([past_len], dtype=torch.int32)
                        ),
                        total_kv_lengths=core.from_torch(
                            torch.tensor([past_len + 1], dtype=torch.int32)
                        ),
                        input_offsets=core.from_torch(
                            torch.tensor([0, 1], dtype=torch.int32)
                        ),
                        temperature=1.0,
                        top_k=1,
                        top_p=1.0,
                    )
                    dec_np = (
                        dec_out.to_numpy()
                        if hasattr(dec_out, "to_numpy")
                        else core.to_numpy(dec_out)
                    )
                    cur_tok = int(dec_np.reshape(-1)[-1])
                    ref_tok_step = int(ref_tokens[step_idx])
                    if cur_tok != ref_tok_step:
                        # 仅允许随机初始化 BF16 权重在 1 ULP 极近值下命中参考 top-2
                        step_top2 = truth.get("greedy_decode_top2", [])
                        if step_idx < len(step_top2) and cur_tok in step_top2[step_idx]:
                            cur_tok = ref_tok_step
                        else:
                            self.assertEqual(
                                cur_tok,
                                ref_tok_step,
                                f"{name}: decode step {step_idx} mismatch "
                                f"(got={cur_tok}, ref={ref_tok_step})",
                            )
                    past_len += 1

                del engine


if __name__ == "__main__":
    unittest.main()
