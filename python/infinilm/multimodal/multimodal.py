import base64
import binascii
import hashlib
from io import BytesIO
from typing import List, Union

from PIL import Image


def _load_image(image_url):
    if isinstance(image_url, str) and image_url.startswith("data:image/"):
        try:
            _, encoded = image_url.split(",", 1)
        except ValueError as exc:
            raise ValueError("Invalid data image URL.") from exc

        try:
            image_data = base64.b64decode(encoded, validate=True)
        except binascii.Error as exc:
            raise ValueError("Invalid base64 image data.") from exc

        image_id = f"data:image:{hashlib.sha256(image_data).hexdigest()}"
        return Image.open(BytesIO(image_data)).convert("RGB"), image_id

    return Image.open(image_url).convert("RGB"), image_url


def _load_wav_bytes(audio_data: bytes):
    """纯标准库 WAV 字节流解码，避免无 soundfile/sox 后端时 BytesIO 加载失败。"""
    import wave

    import numpy as np
    import torch

    with wave.open(BytesIO(audio_data), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        frames = wf.readframes(wf.getnframes())
    dtype = {1: np.uint8, 2: np.int16, 4: np.int32}.get(sw)
    if dtype is None:
        raise ValueError(f"Unsupported WAV sample width: {sw}")
    arr = np.frombuffer(frames, dtype=dtype).astype(np.float32)
    if sw == 1:
        arr = (arr - 128.0) / 128.0
    else:
        arr = arr / float(1 << (8 * sw - 1))
    arr = arr.reshape(-1, ch).T
    return torch.from_numpy(arr.copy()), sr


def _decode_audio_generic(source, fmt=None):
    """通用音频解码（支持 MP3/WAV/FLAC 等）：优先 PyAV，依次回退 soundfile 与 torchaudio。"""
    import numpy as np
    import torch

    # 1. PyAV（内置 FFmpeg 解码器，支持 MP3/WAV/FLAC/OGG 等全部常见格式）
    try:
        import av

        if isinstance(source, BytesIO):
            source.seek(0)
        with av.open(source, format=fmt) as container:
            stream = next((s for s in container.streams if s.type == "audio"), None)
            if stream is None:
                raise ValueError("No audio stream found in input")
            sample_rate = int(stream.rate)
            resampler = av.audio.resampler.AudioResampler(format="fltp")
            chunks = []
            for frame in container.decode(stream):
                for rf in resampler.resample(frame):
                    arr = rf.to_ndarray()  # [C, N] float32 in [-1, 1]
                    if arr.ndim == 1:
                        arr = arr[None, :]
                    chunks.append(arr)
            if not chunks:
                return torch.zeros((1, 0), dtype=torch.float32), sample_rate
            wav = np.concatenate(chunks, axis=1).astype(np.float32, copy=False)
            return torch.from_numpy(wav.copy()), sample_rate
    except ImportError:
        pass

    # 2. soundfile
    try:
        import soundfile as sf

        if isinstance(source, BytesIO):
            source.seek(0)
        data, sample_rate = sf.read(source, dtype="float32", always_2d=True)
        return torch.from_numpy(data.T.copy()), int(sample_rate)
    except Exception:
        pass

    # 3. torchaudio
    import torchaudio

    if isinstance(source, BytesIO):
        source.seek(0)
    waveform, sample_rate = torchaudio.load(source, format=fmt)
    return waveform, int(sample_rate)


def _standardize_audio_waveform(waveform, sample_rate: int, target_sr: int = 16000):
    """按 Gemma 4 标准预处理音频：float32 归一化到 [-1, 1] → 转单声道（取均值）→ 重采样至 16 kHz。"""
    import numpy as np
    import torch

    if isinstance(waveform, np.ndarray):
        orig_dtype = waveform.dtype
        wav = torch.from_numpy(waveform)
        if np.issubdtype(orig_dtype, np.integer):
            info = np.iinfo(orig_dtype)
            wav = wav.to(torch.float32) / float(max(abs(info.min), info.max))
        else:
            wav = wav.to(torch.float32)
    elif isinstance(waveform, torch.Tensor):
        if not waveform.is_floating_point():
            info = torch.iinfo(waveform.dtype)
            wav = waveform.to(torch.float32) / float(max(abs(info.min), info.max))
        else:
            wav = waveform.to(torch.float32)
    else:
        wav = torch.as_tensor(waveform, dtype=torch.float32)

    if wav.ndim == 1:
        wav = wav.unsqueeze(0)
    elif wav.ndim == 2 and wav.shape[0] > 1:
        wav = wav.mean(dim=0, keepdim=True)

    wav = wav.clamp(-1.0, 1.0)
    sr = int(sample_rate)
    if sr != target_sr and wav.shape[-1] > 0:
        import torchaudio

        wav = torchaudio.functional.resample(wav, sr, target_sr)
        sr = target_sr
    return wav.contiguous(), sr


def _load_audio(audio_url):
    """加载本地路径、预解码元组/数组或 data:audio base64 音频输入，统一标准化为 16 kHz 单声道 float32。"""
    if isinstance(audio_url, str) and audio_url.startswith("data:audio/"):
        try:
            header, encoded = audio_url.split(",", 1)
        except ValueError as exc:
            raise ValueError("Invalid data audio URL.") from exc

        try:
            audio_data = base64.b64decode(encoded, validate=True)
        except binascii.Error as exc:
            raise ValueError("Invalid base64 audio data.") from exc

        audio_id = f"data:audio:{hashlib.sha256(audio_data).hexdigest()}"
        if audio_data[:4] == b"RIFF":
            wav, sr = _load_wav_bytes(audio_data)
        else:
            fmt = header.split(";", 1)[0].split("/", 1)[-1] or None
            wav, sr = _decode_audio_generic(BytesIO(audio_data), fmt=fmt)
        return _standardize_audio_waveform(wav, sr, target_sr=16000), audio_id

    if isinstance(audio_url, tuple) and len(audio_url) == 2:
        wav, sr = audio_url
        return _standardize_audio_waveform(
            wav, sr, target_sr=16000
        ), f"preloaded_audio:{id(audio_url)}"

    if not isinstance(audio_url, str):
        return _standardize_audio_waveform(
            audio_url, 16000, target_sr=16000
        ), f"preloaded_audio:{id(audio_url)}"

    with open(audio_url, "rb") as f:
        head = f.read(4)
    if head == b"RIFF":
        with open(audio_url, "rb") as f:
            wav, sr = _load_wav_bytes(f.read())
    else:
        wav, sr = _decode_audio_generic(audio_url)
    return _standardize_audio_waveform(wav, sr, target_sr=16000), audio_url


def has_multimodal_inputs(messages: Union[List[dict], dict]) -> bool:
    """Check if the input messages contain any multimodal inputs."""
    if isinstance(messages, dict):
        messages = [messages]

    for msg in messages:
        content = msg.get("content", [])
        if not isinstance(content, list):
            return False

        for item in content:
            if item.get("type") in ["image_url", "video_url", "audio_url"]:
                return True

    return False


def resolve_multimodal_inputs(messages: Union[List[dict], dict]):
    """Get images, videos, audios from the messages."""
    if isinstance(messages, dict):
        messages = [messages]

    images = []
    image_urls = []
    videos = []
    video_urls = []
    audios = []
    audio_urls = []

    for msg in messages:
        content = msg.get("content", [])
        if not isinstance(content, list):
            continue

        for item in content:
            if item.get("type") == "text":
                pass
            elif item.get("type") == "image_url":
                image, image_id = _load_image(item["image_url"]["url"])
                images.append(image)
                image_urls.append(image_id)
            elif item.get("type") == "video_url":
                video = item["video_url"]["url"]
                videos.append(video)
                if isinstance(video, str):
                    video_urls.append(video)
                else:
                    video_urls.append(
                        f"predecoded_video:{len(video_urls)}:{len(video)}"
                    )
            elif item.get("type") == "audio_url":
                audio, audio_id = _load_audio(item["audio_url"]["url"])
                audios.append(audio)
                audio_urls.append(audio_id)
            else:
                raise NotImplementedError(
                    f"Unsupported multimodal input type: {item.get('type')}"
                )

    return {
        "images": images,
        "image_urls": image_urls,
        "videos": videos,
        "video_urls": video_urls,
        "audios": audios,
        "audio_urls": audio_urls,
    }
