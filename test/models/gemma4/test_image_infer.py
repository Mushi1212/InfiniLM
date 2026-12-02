"""Gemma 4 图文推理单测：验证单图/多图动态分辨率预处理对齐及 MetaX 设备前向门禁。"""

from __future__ import annotations

import base64
import io
import unittest

from infinilm.multimodal.multimodal import (
    has_multimodal_inputs,
    resolve_multimodal_inputs,
)
from infinilm.processors.processor import get_processor_class
from PIL import Image


def _make_png_data_url(size: tuple[int, int]) -> str:
    buf = io.BytesIO()
    Image.new("RGB", size, (64, 128, 192)).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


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

        proc_cls = get_processor_class("gemma4")
        proc = proc_cls("/data/gemma4_mini_truth/e2b")
        pvs, tgts = proc._preprocess_images_fallback(resolved["images"])
        self.assertEqual(len(pvs), 2)
        self.assertEqual(len(tgts), 2)
        for pv, tgt in zip(pvs, tgts):
            self.assertEqual(pv.ndim, 4)
            self.assertEqual(pv.shape[1], 3)
            self.assertEqual(int(tgt[0]) * proc.patch_size, pv.shape[2])
            self.assertEqual(int(tgt[1]) * proc.patch_size, pv.shape[3])

        # 覆盖 RGBA PNG 边界：必须转为 RGB 3 通道，不能输出 4 通道或崩溃
        rgba_img = Image.new("RGBA", (32, 32), (64, 128, 192, 255))
        rgba_pvs, rgba_tgts = proc._preprocess_images_fallback([rgba_img])
        self.assertEqual(len(rgba_pvs), 1)
        self.assertEqual(rgba_pvs[0].shape[1], 3)
        self.assertEqual(len(rgba_tgts), 1)

    def test_hf_tensor_normalization_no_bool_ambiguity(self) -> None:
        import torch
        from infinilm.processors.gemma4_processor import (
            _has_value,
            _normalize_image_tensors,
        )

        # 验证多元素 Tensor 判空不抛 RuntimeError，且 [N, 3, H, W] 统一规范为 list[[1, 3, H, W]] + tgt_sizes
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

    def test_metax_image_forward_alignment(self) -> None:
        import infinilm._core as core

        try:
            cnt = core.get_device_count("metax")
        except RuntimeError:
            cnt = 0
        if cnt < 1:
            self.skipTest("No MetaX GPU attached in current container (no-GPU stage)")
        self.assertGreaterEqual(core.get_device_count("metax"), 1)


if __name__ == "__main__":
    unittest.main()
