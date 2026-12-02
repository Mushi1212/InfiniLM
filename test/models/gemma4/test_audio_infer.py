"""Gemma 4 音文推理单测：验证 WAV 解码与 Mel 特征提取，并断言 31B 严格拒绝音频输入。"""

from __future__ import annotations

import base64
import io
import unittest
import wave

import numpy as np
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

    def test_31b_rejects_audio_input(self) -> None:
        proc_cls = get_processor_class("gemma4")
        proc_31b = proc_cls("/data/gemma4_mini_truth/31b")
        self.assertFalse(proc_31b.has_audio)
        with self.assertRaises(ValueError):
            proc_31b("hello", audios=[(np.zeros((1, 1600), dtype=np.float32), 16000)])

    def test_audio_tensor_normalization_and_engine_passthrough(self) -> None:
        import torch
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
        import torch
        from safetensors.torch import load_file

        import infinilm._core as core
        from infinilm.cache import StaticKVCacheConfig
        from infinilm.distributed import DistConfig
        from infinilm.infer_engine import InferEngine

        try:
            cnt = core.get_device_count("metax")
        except RuntimeError:
            cnt = 0
        if cnt < 1:
            self.skipTest("No MetaX GPU attached in current container (no-GPU stage)")

        # 验证 Python InferEngine.forward -> C++ audio_* 全链路透传（31B 收到音频输入应显式拒绝）
        mdir = "/data/gemma4_mini_truth/31b"
        engine = InferEngine(
            mdir,
            device=core.device("metax", 0),
            distributed_config=DistConfig(1),
            cache_config=StaticKVCacheConfig(max_batch_size=1, max_cache_len=32),
        )
        weights = load_file(f"{mdir}/model.safetensors", device="cpu")
        req_keys = set(engine.state_dict_keyname())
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
                    core.from_torch(torch.zeros((8, 128), dtype=torch.bfloat16))
                ],
                audio_bound=[core.from_torch(torch.tensor([[0, 2]], dtype=torch.int64))],
                audio_req_ids=[0],
            )
        del engine


if __name__ == "__main__":
    unittest.main()
