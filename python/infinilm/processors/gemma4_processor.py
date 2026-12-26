"""Gemma 4 multimodal processor (Text + Image + Audio) for InfiniLM."""

from __future__ import annotations

import json
import math
import os
import re
from typing import Any

import numpy as np
import torch
from transformers import AutoProcessor, AutoTokenizer
from typing_extensions import override

from ..llm.scheduler import SchedulerOutput
from ..llm.static_scheduler import StaticSchedulerOutput
from .basic_llm_processor import BasicLLMProcessor


def _expand_placeholders(prompt: str, token: str, replacements: list[str]) -> str:
    # Match only original placeholders, never soft tokens inside a replacement.
    pending = iter(replacements)
    expanded = re.sub(re.escape(token), lambda _: next(pending, token), prompt)
    return "".join(pending) + expanded


def _find_token_bounds(token_ids: list[int], target_token_id: int) -> list[list[int]]:
    """Find contiguous [start, end) spans of `target_token_id` in `token_ids`."""
    bounds: list[list[int]] = []
    i = 0
    n = len(token_ids)
    while i < n:
        if token_ids[i] == target_token_id:
            start = i
            while i < n and token_ids[i] == target_token_id:
                i += 1
            bounds.append([start, i])
        else:
            i += 1
    return bounds


def _has_value(val: Any) -> bool:
    """安全判空：避免对多元素 torch.Tensor / np.ndarray 直接布尔求值抛出 RuntimeError。"""
    if val is None:
        return False
    if isinstance(val, torch.Tensor):
        return val.numel() > 0
    if isinstance(val, np.ndarray):
        return val.size > 0
    return len(val) > 0


def _normalize_image_tensors(
    pvs: Any, tgts: Any, patch_size: int, dtype: torch.dtype
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """统一 HF AutoProcessor 与 fallback 路径的图像格式：每项为 [1, 3, H, W] 与 [H_p, W_p]。"""
    pv_out: list[torch.Tensor] = []
    if isinstance(pvs, torch.Tensor):
        if pvs.ndim == 4:
            pv_out = [pvs[i : i + 1].to(dtype) for i in range(pvs.shape[0])]
        elif pvs.ndim == 3:
            pv_out = [pvs.unsqueeze(0).to(dtype)]
        else:
            raise ValueError(f"Unsupported pixel_values tensor ndim={pvs.ndim}")
    else:
        for pv in pvs:
            t = pv if isinstance(pv, torch.Tensor) else torch.as_tensor(pv)
            if t.ndim == 3:
                t = t.unsqueeze(0)
            pv_out.append(t.to(dtype))

    tgt_out: list[torch.Tensor] = []
    if _has_value(tgts):
        if isinstance(tgts, torch.Tensor):
            if tgts.ndim == 2:
                tgt_out = [tgts[i].to(torch.int64) for i in range(tgts.shape[0])]
            elif tgts.ndim == 1:
                tgt_out = [tgts.to(torch.int64)]
        else:
            tgt_out = [
                (x if isinstance(x, torch.Tensor) else torch.as_tensor(x)).to(
                    torch.int64
                )
                for x in tgts
            ]
    if len(tgt_out) < len(pv_out):
        for pv in pv_out[len(tgt_out) :]:
            h, w = int(pv.shape[-2]), int(pv.shape[-1])
            tgt_out.append(
                torch.tensor([h // patch_size, w // patch_size], dtype=torch.int64)
            )
    return pv_out, tgt_out


def _normalize_audio_tensors(afs: Any, dtype: torch.dtype) -> list[torch.Tensor]:
    """统一 HF AutoProcessor 与 fallback 路径的音频特征：每项为 2D [T, C] Tensor。"""
    af_out: list[torch.Tensor] = []
    if isinstance(afs, torch.Tensor):
        if afs.ndim == 3:
            af_out = [afs[i].to(dtype) for i in range(afs.shape[0])]
        elif afs.ndim == 2:
            af_out = [afs.to(dtype)]
        else:
            raise ValueError(f"Unsupported input_features tensor ndim={afs.ndim}")
    else:
        for af in afs:
            t = af if isinstance(af, torch.Tensor) else torch.as_tensor(af)
            if t.ndim == 3 and t.shape[0] == 1:
                t = t.squeeze(0)
            af_out.append(t.to(dtype))
    return af_out


class _Gemma4FallbackTokenizer:
    """当 transformers 版本未内置 gemma4 时，基于 tokenizers.Tokenizer(tokenizer.json) 的轻量兼容包装器。"""

    def __init__(
        self,
        tokenizer_json_path: str,
        bos_token_id: int = 2,
        eos_token_id: int | list[int] = (1, 106),
        pad_token_id: int = 0,
    ):
        from tokenizers import Tokenizer

        self._tok = Tokenizer.from_file(tokenizer_json_path)
        self.bos_token_id = int(bos_token_id)
        self.eos_token_id = (
            list(eos_token_id)
            if isinstance(eos_token_id, (list, tuple))
            else int(eos_token_id)
        )
        self.pad_token_id = int(pad_token_id)

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        ids = list(self._tok.encode(text, add_special_tokens=False).ids)
        if add_special_tokens and (not ids or ids[0] != self.bos_token_id):
            ids = [self.bos_token_id] + ids
        return ids

    def decode(
        self, token_ids: int | list[int], skip_special_tokens: bool = True
    ) -> str:
        if isinstance(token_ids, int):
            token_ids = [token_ids]
        return self._tok.decode(
            list(token_ids), skip_special_tokens=skip_special_tokens
        )

    def __call__(
        self,
        text: str,
        return_tensors: str | None = None,
        add_special_tokens: bool = True,
        **kwargs,
    ) -> dict[str, Any]:
        ids = self.encode(text, add_special_tokens=add_special_tokens)
        if return_tensors == "pt":
            return {"input_ids": torch.tensor([ids], dtype=torch.int64)}
        if return_tensors == "np":
            return {"input_ids": np.asarray([ids], dtype=np.int64)}
        return {"input_ids": ids}


def _format_gemma4_chat_template(
    conversation: list[dict[str, Any]],
    add_generation_prompt: bool = True,
    enable_thinking: bool = False,
) -> str:
    """按 Gemma 4 官方对话模板格式化消息（默认关闭思考，保留 <|image|> / <|audio|> 占位符）。"""
    chunks: list[str] = []
    has_system = False
    for msg in conversation:
        role = str(msg.get("role", "user"))
        if role == "assistant":
            role = "model"
        content = msg.get("content", "")
        if isinstance(content, list):
            parts: list[str] = []
            for item in content:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict):
                    ptype = item.get("type", "")
                    if ptype == "text":
                        parts.append(str(item.get("text", "")))
                    elif ptype in ("image_url", "image"):
                        parts.append("<|image|>")
                    elif ptype in ("audio_url", "audio"):
                        parts.append("<|audio|>")
            text_body = "".join(parts)
        else:
            text_body = str(content or "")

        if role == "system":
            has_system = True
            if enable_thinking and "<|think|>" not in text_body:
                text_body = "<|think|>\n" + text_body
        chunks.append(f"<|turn>{role}\n{text_body}<turn|>\n")

    if enable_thinking and not has_system:
        chunks.insert(0, "<|turn>system\n<|think|><turn|>\n")
    if add_generation_prompt:
        if not enable_thinking:
            chunks.append("<|turn>model\n<|channel>thought\n<channel|>")
        else:
            chunks.append("<|turn>model\n")
    return "".join(chunks)


class Gemma4Processor(BasicLLMProcessor):
    """Gemma 4 多模态处理器：兼容 transformers 4.x/5.x，统一处理文本、动态分辨率图像与变长音频。"""

    def __init__(self, model_dir_path: str):
        self.model_dir_path = model_dir_path
        self.dtype = torch.bfloat16
        self.bos_token_id = 2
        self.eos_token_id: int | list[int] = [1, 106]
        self.pad_token_id = 0
        self.boi_token_id = 255999
        self.boa_token_id = 256000
        self.image_token_id = 258880
        self.audio_token_id = 258881
        self.eoi_token_id = 258882
        self.eoa_token_id = 258883
        self.patch_size = 16
        self.pooling_kernel_size = 3
        self.vision_soft_tokens_per_image = 280
        self.has_audio = False

        config_path = os.path.join(model_dir_path, "config.json")
        if os.path.exists(config_path):
            with open(config_path, "r", encoding="utf-8") as f:
                cfg = json.load(f)
            dtype_name = cfg.get("dtype") or cfg.get("torch_dtype") or "bfloat16"
            self.dtype = getattr(torch, str(dtype_name), torch.bfloat16)
            self.bos_token_id = int(cfg.get("bos_token_id", 2))
            self.eos_token_id = cfg.get("eos_token_id", [1, 106])
            self.pad_token_id = int(cfg.get("pad_token_id", 0))
            self.boi_token_id = int(cfg.get("boi_token_id", 255999))
            self.boa_token_id = int(cfg.get("boa_token_id", 256000))
            self.image_token_id = int(cfg.get("image_token_id", 258880))
            self.audio_token_id = int(cfg.get("audio_token_id", 258881))
            self.eoi_token_id = int(cfg.get("eoi_token_id", 258882))
            self.eoa_token_id = int(cfg.get("eoa_token_id", 258883))
            self.vision_soft_tokens_per_image = int(
                cfg.get("vision_soft_tokens_per_image", 280)
            )
            vc = cfg.get("vision_config") or {}
            self.patch_size = int(vc.get("patch_size", 16))
            self.pooling_kernel_size = int(vc.get("pooling_kernel_size", 3))
            self.has_audio = isinstance(cfg.get("audio_config"), dict)

        # 读取 processor_config.json 中的 Gemma4AudioFeatureExtractor 参数
        self.audio_feature_size = 128
        self.audio_sampling_rate = 16000
        self.audio_frame_length = 320
        self.audio_hop_length = 160
        self.audio_fft_length = 512
        self.audio_min_frequency = 0.0
        self.audio_max_frequency = 8000.0
        self.audio_mel_floor = 1e-3
        self.audio_preemphasis = 0.0
        self.audio_preemphasis_htk_flavor = True
        self.audio_input_scale_factor = 1.0
        self.audio_per_bin_mean = None
        self.audio_per_bin_stddev = None

        proc_cfg_path = os.path.join(model_dir_path, "processor_config.json")
        if os.path.exists(proc_cfg_path):
            with open(proc_cfg_path, "r", encoding="utf-8") as f:
                proc_cfg = json.load(f)
            fe = proc_cfg.get("feature_extractor") or {}
            self.audio_feature_size = int(fe.get("feature_size", 128))
            self.audio_sampling_rate = int(fe.get("sampling_rate", 16000))
            self.audio_frame_length = int(fe.get("frame_length", 320))
            self.audio_hop_length = int(fe.get("hop_length", 160))
            self.audio_fft_length = int(fe.get("fft_length", 512))
            self.audio_min_frequency = float(fe.get("min_frequency", 0.0))
            self.audio_max_frequency = float(fe.get("max_frequency", 8000.0))
            self.audio_mel_floor = float(fe.get("mel_floor", 1e-3))
            self.audio_preemphasis = float(fe.get("preemphasis", 0.0))
            self.audio_preemphasis_htk_flavor = bool(
                fe.get("preemphasis_htk_flavor", True)
            )
            self.audio_input_scale_factor = float(fe.get("input_scale_factor", 1.0))
            if fe.get("per_bin_mean") is not None:
                self.audio_per_bin_mean = np.asarray(
                    fe["per_bin_mean"], dtype=np.float64
                ).reshape(1, 1, self.audio_feature_size)
            if fe.get("per_bin_stddev") is not None:
                self.audio_per_bin_stddev = np.asarray(
                    fe["per_bin_stddev"], dtype=np.float64
                ).reshape(1, 1, self.audio_feature_size)

        # Transformers 5.x pre-patches images into [B, N, 768] and its chat
        # template expects audio instead of audio_url. Keep the checkpoint
        # template and preprocess raw [1, 3, H, W] RGB inputs separately.
        self.processor = None
        try:
            _hf_proc = AutoProcessor.from_pretrained(
                model_dir_path, trust_remote_code=True
            )
            self.tokenizer = _hf_proc.tokenizer
        except Exception:
            try:
                self.tokenizer = AutoTokenizer.from_pretrained(
                    model_dir_path, trust_remote_code=True
                )
            except Exception:
                tok_json = os.path.join(model_dir_path, "tokenizer.json")
                if os.path.exists(tok_json):
                    self.tokenizer = _Gemma4FallbackTokenizer(
                        tok_json,
                        bos_token_id=self.bos_token_id,
                        eos_token_id=self.eos_token_id,
                        pad_token_id=self.pad_token_id,
                    )
                else:
                    self.tokenizer = None

    def _preprocess_images_fallback(
        self, images: list[Any]
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        """Standalone image patchifier matching Gemma4 aspect-ratio preserving resize."""
        pixel_values_list: list[torch.Tensor] = []
        tgt_sizes_list: list[torch.Tensor] = []
        max_patches = self.vision_soft_tokens_per_image * (self.pooling_kernel_size**2)
        side_unit = self.patch_size * self.pooling_kernel_size

        for img in images:
            if getattr(img, "mode", None) != "RGB":
                img = img.convert("RGB")
            w, h = img.size
            target_px = max_patches * (self.patch_size**2)
            scale = math.sqrt(target_px / max(1, w * h))
            # Fit whole pooling cells before quantizing either image dimension.
            rows = int(h * scale / side_unit)
            cols = int(w * scale / side_unit)
            if not rows:
                rows, cols = 1, min(w // h, self.vision_soft_tokens_per_image)
            elif not cols:
                rows, cols = min(h // w, self.vision_soft_tokens_per_image), 1
            new_h, new_w = rows * side_unit, cols * side_unit

            # Match the tensor image processor's uint8 bicubic rounding.
            pixels = torch.from_numpy(np.array(img)).permute(2, 0, 1).unsqueeze(0)
            if (h, w) != (new_h, new_w):
                pixels = torch.nn.functional.interpolate(
                    pixels,
                    size=(new_h, new_w),
                    mode="bicubic",
                    align_corners=False,
                    antialias=True,
                )
            pixel_values_list.append((pixels.float() / 255.0).to(self.dtype))
            tgt_sizes_list.append(
                torch.tensor(
                    [new_h // self.patch_size, new_w // self.patch_size],
                    dtype=torch.int64,
                )
            )
        return pixel_values_list, tgt_sizes_list

    @staticmethod
    def _normalize_raw_audio(item: Any, target_sr: int = 16000) -> torch.Tensor:
        """统一音频原始输入（(waveform, sr) 元组或 1D/2D Tensor/ndarray）为目标采样率的单声道 [1, N] float32 Tensor。"""
        if isinstance(item, tuple) and len(item) == 2:
            waveform, sr = item
        else:
            waveform, sr = item, target_sr
        if isinstance(waveform, np.ndarray):
            waveform = torch.from_numpy(waveform)
        elif not isinstance(waveform, torch.Tensor):
            waveform = torch.as_tensor(waveform)
        if int(sr) <= 0 or target_sr <= 0:
            raise ValueError("Audio sample rates must be positive")
        if waveform.ndim not in (1, 2) or waveform.numel() == 0:
            raise ValueError(
                "Expected nonempty audio with shape [samples] or [channels, samples]"
            )
        if not waveform.is_floating_point():
            info = torch.iinfo(waveform.dtype)
            waveform = waveform.to(torch.float32) / float(max(abs(info.min), info.max))
        else:
            waveform = waveform.to(torch.float32)
        if waveform.ndim == 1:
            waveform = waveform.unsqueeze(0)
        elif waveform.ndim == 2 and waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        waveform = waveform.clamp(-1.0, 1.0)
        if int(sr) != target_sr:
            import torchaudio

            waveform = torchaudio.functional.resample(waveform, int(sr), target_sr)
        return waveform.contiguous()

    def _get_audio_mel_basis(self) -> tuple[np.ndarray, np.ndarray]:
        """构造与 HF Gemma4AudioFeatureExtractor 一致的周期 Hann 窗与 HTK Mel 滤波器组。"""
        if not hasattr(self, "_cached_audio_window"):
            import warnings

            from transformers.audio_utils import mel_filter_bank, window_function

            self._cached_audio_window = window_function(self.audio_frame_length).astype(
                np.float32
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                self._cached_audio_mel_filters = mel_filter_bank(
                    num_frequency_bins=self.audio_fft_length // 2 + 1,
                    num_mel_filters=self.audio_feature_size,
                    min_frequency=self.audio_min_frequency,
                    max_frequency=self.audio_max_frequency,
                    sampling_rate=self.audio_sampling_rate,
                    norm=None,
                    mel_scale="htk",
                )
        return self._cached_audio_window, self._cached_audio_mel_filters

    def _extract_gemma4_log_mel_np(self, waveform_1d: np.ndarray) -> np.ndarray:
        """严格对齐 HF Gemma4AudioFeatureExtractor._extract_spectrogram（幅值谱 + semicausal padding + HTK Mel + ln(mel + mel_floor)）。"""
        window, mel_filters = self._get_audio_mel_basis()
        wav = np.asarray(waveform_1d, dtype=np.float32)
        if wav.ndim == 1:
            wav = wav[None, :]
        if self.audio_input_scale_factor != 1.0:
            wav = wav * self.audio_input_scale_factor

        pad_left = self.audio_frame_length // 2
        wav = np.pad(wav, ((0, 0), (pad_left, 0)), mode="constant")

        frame_size_for_unfold = self.audio_frame_length + 1
        batch_size, orig_len = wav.shape
        num_frames = (orig_len - frame_size_for_unfold) // self.audio_hop_length + 1
        if num_frames <= 0:
            return np.zeros((0, self.audio_feature_size), dtype=np.float32)

        frames_to_process = np.lib.stride_tricks.as_strided(
            wav,
            shape=(batch_size, num_frames, frame_size_for_unfold),
            strides=(
                wav.strides[0],
                wav.strides[1] * self.audio_hop_length,
                wav.strides[1],
            ),
        )

        if self.audio_preemphasis > 0.0:
            if self.audio_preemphasis_htk_flavor:
                first_in_frame = frames_to_process[..., :1] * (
                    1.0 - self.audio_preemphasis
                )
                rest_in_frame = (
                    frames_to_process[..., 1:-1]
                    - self.audio_preemphasis * frames_to_process[..., :-2]
                )
                frames = np.concatenate([first_in_frame, rest_in_frame], axis=-1)
            else:
                frames = (
                    frames_to_process[..., 1:]
                    - self.audio_preemphasis * frames_to_process[..., :-1]
                )
        else:
            frames = frames_to_process[..., :-1]

        frames = frames * window
        stft = np.fft.rfft(frames, n=self.audio_fft_length, axis=-1)
        magnitude_spec = np.abs(stft)
        mel_spec = np.matmul(magnitude_spec, mel_filters)
        log_mel_spec = np.log(mel_spec + np.float64(self.audio_mel_floor))

        if self.audio_per_bin_mean is not None:
            log_mel_spec = log_mel_spec - self.audio_per_bin_mean
        if self.audio_per_bin_stddev is not None:
            log_mel_spec = log_mel_spec / self.audio_per_bin_stddev

        return log_mel_spec.squeeze(0).astype(np.float32)

    def _preprocess_audios_fallback(self, audios: list[Any]) -> list[torch.Tensor]:
        """Standalone Gemma 4 log-mel spectrogram extractor aligned with processor_config.json."""
        feats: list[torch.Tensor] = []
        for item in audios:
            waveform = self._normalize_raw_audio(
                item, target_sr=self.audio_sampling_rate
            )
            wav_np = waveform.squeeze(0).cpu().numpy()
            mel_np = self._extract_gemma4_log_mel_np(wav_np)
            feats.append(torch.from_numpy(mel_np).to(self.dtype))
        return feats

    @override
    def apply_chat_template(
        self,
        conversation,
        add_generation_prompt: bool = False,
        tokenize: bool = True,
        **kwargs,
    ):
        enable_thinking = bool(
            (kwargs.get("chat_template_kwargs") or {}).get("enable_thinking", False)
            or kwargs.get("enable_thinking", False)
        )
        # Checkpoints differ in how they open the model turn when thinking
        # is disabled. Preserve that choice without changing the API messages.
        template = getattr(self.tokenizer, "chat_template", None)
        if isinstance(template, str) and template:
            messages = []
            for message in conversation:
                content = message.get("content")
                if isinstance(content, list):
                    parts = []
                    for part in content:
                        if isinstance(part, str):
                            part = {"type": "text", "text": part}
                        elif isinstance(part, dict) and part.get("type") == "audio_url":
                            part = {"type": "audio"}
                        parts.append(part)
                    message = {**message, "content": parts}
                messages.append(message)
            prompt = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=add_generation_prompt,
                enable_thinking=enable_thinking,
            )
            if prompt.startswith("<bos>") and getattr(
                self.tokenizer, "add_bos_token", False
            ):
                prompt = prompt.removeprefix("<bos>")
        else:
            prompt = _format_gemma4_chat_template(
                conversation,
                add_generation_prompt=add_generation_prompt,
                enable_thinking=enable_thinking,
            )
        if not prompt.startswith("<bos>") and not getattr(
            self.tokenizer, "add_bos_token", False
        ):
            prompt = "<bos>" + prompt
        if not tokenize:
            return prompt
        if self.tokenizer is None:
            raise RuntimeError("Gemma4Processor: tokenizer is not loaded")
        return self.tokenizer.encode(prompt, add_special_tokens=True)

    @override
    def __call__(
        self,
        prompt,
        images=None,
        videos=None,
        audios=None,
        return_tensors: str = None,
        **kwargs,
    ) -> dict:
        if videos:
            raise NotImplementedError("Gemma4Processor: video input is not supported")
        if audios and not self.has_audio:
            raise ValueError(
                "Audio input provided to a Gemma 4 model without audio_config"
            )

        if not images and not audios:
            if self.tokenizer is None:
                raise RuntimeError("Gemma4Processor: tokenizer is not loaded")
            enc = self.tokenizer(
                prompt,
                return_tensors=return_tensors or "pt",
                add_special_tokens=True,
            )
            return dict(enc)

        if self.tokenizer is None:
            raise RuntimeError(
                "Gemma4Processor: neither AutoProcessor nor AutoTokenizer is available"
            )

        out: dict[str, Any] = {}
        expanded_prompt = prompt
        if images:
            pv, tgt = self._preprocess_images_fallback(images)
            out["pixel_values"] = pv
            out["tgt_sizes"] = tgt
            unit = self.patch_size * self.pooling_kernel_size
            replacements = []
            for pv_t in pv:
                _, _, h, w = pv_t.shape
                n_soft = (h // unit) * (w // unit)
                replacements.append("<|image>" + ("<|image|>" * n_soft) + "<image|>")
            expanded_prompt = _expand_placeholders(
                expanded_prompt, "<|image|>", replacements
            )
        if audios:
            afs = self._preprocess_audios_fallback(audios)
            out["input_features"] = afs
            replacements = []
            for af_t in afs:
                t_frames = af_t.shape[0] if af_t.ndim == 2 else af_t.shape[1]
                n_soft = ((t_frames + 1) // 2 + 1) // 2
                replacements.append("<|audio>" + ("<|audio|>" * n_soft) + "<audio|>")
            expanded_prompt = _expand_placeholders(
                expanded_prompt, "<|audio|>", replacements
            )

        enc = self.tokenizer(
            expanded_prompt,
            return_tensors=return_tensors or "pt",
            add_special_tokens=True,
        )
        out["input_ids"] = enc["input_ids"]
        return out

    @override
    def build_model_inputs(
        self,
        scheduler_output,
        temperature: float = 1.0,
        top_p: float = 0.8,
        top_k: int = 1,
        **kwargs,
    ) -> dict:
        if temperature == 0.0:
            temperature = 1.0
            top_k = 1
        if isinstance(scheduler_output, StaticSchedulerOutput):
            model_inputs = super().build_model_inputs(
                scheduler_output, temperature, top_p, top_k, **kwargs
            )
            is_prefill = bool(getattr(scheduler_output, "is_prefill", False))
            if not is_prefill:
                return model_inputs

            import infinilm._core as _core

            # Attach multimodal tensors on prefill
            pv_list, ib_list, tgt_list, img_req_ids = [], [], [], []
            af_list, ab_list, aud_req_ids = [], [], []
            reqs = getattr(scheduler_output, "scheduled_requests", None) or getattr(
                scheduler_output, "requests", []
            )
            for req_idx, req in enumerate(reqs):
                proc = getattr(req, "processed_inputs", None) or {}
                toks = list(
                    getattr(req, "prompt_token_ids", None)
                    or getattr(req, "input_ids", [])
                )
                if _has_value(proc.get("pixel_values")):
                    bounds = _find_token_bounds(toks, self.image_token_id)
                    pvs, tgts = _normalize_image_tensors(
                        proc["pixel_values"],
                        proc.get("tgt_sizes"),
                        self.patch_size,
                        self.dtype,
                    )
                    for idx, pv in enumerate(pvs):
                        pv_list.append(pv)
                        if idx < len(tgts):
                            tgt_list.append(tgts[idx])
                        if idx < len(bounds):
                            ib_list.append(
                                torch.tensor([bounds[idx]], dtype=torch.int64)
                            )
                        img_req_ids.append(req_idx)
                if _has_value(proc.get("input_features")):
                    abounds = _find_token_bounds(toks, self.audio_token_id)
                    afs = _normalize_audio_tensors(proc["input_features"], self.dtype)
                    for idx, af in enumerate(afs):
                        af_list.append(af)
                        if idx < len(abounds):
                            ab_list.append(
                                torch.tensor([abounds[idx]], dtype=torch.int64)
                            )
                        aud_req_ids.append(req_idx)

            if pv_list:
                model_inputs["pixel_values"] = [
                    _core.from_torch(t.contiguous()) for t in pv_list
                ]
                if ib_list:
                    model_inputs["image_bound"] = [
                        _core.from_torch(t.contiguous()) for t in ib_list
                    ]
                if tgt_list:
                    model_inputs["tgt_sizes"] = [
                        _core.from_torch(t.contiguous()) for t in tgt_list
                    ]
                model_inputs["image_req_ids"] = img_req_ids
            if af_list:
                model_inputs["audio_features"] = [
                    _core.from_torch(t.contiguous()) for t in af_list
                ]
                if ab_list:
                    model_inputs["audio_bound"] = [
                        _core.from_torch(t.contiguous()) for t in ab_list
                    ]
                model_inputs["audio_req_ids"] = aud_req_ids
            return model_inputs

        if isinstance(scheduler_output, SchedulerOutput):
            # TODO(M2/Paged): 当前 Gemma 4 仅走 StaticSchedulerOutput；若后续接入动态调度多模态，需在此同步透传 pixel_values / audio_features
            return super().build_model_inputs(
                scheduler_output, temperature, top_p, top_k, **kwargs
            )

        raise TypeError(f"Unsupported scheduler_output type: {type(scheduler_output)}")
