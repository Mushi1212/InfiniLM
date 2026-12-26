"""Shared helpers for Gemma 4 processor and accelerator tests."""

import json
import os
import re
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from mini_configs import get_mini_configs


def truth_dir_path() -> Path:
    return Path(os.getenv("GEMMA4_MINI_TRUTH", "/data/gemma4_mini_truth"))


def make_processor(model="e2b", *, add_bos_token=False):
    from infinilm.processors.processor import get_processor_class

    tokenizer = Mock(add_bos_token=add_bos_token, return_value={"input_ids": []})
    with (
        TemporaryDirectory() as directory,
        patch(
            "infinilm.processors.gemma4_processor.AutoProcessor.from_pretrained"
        ) as load,
    ):
        Path(directory, "config.json").write_text(
            json.dumps(get_mini_configs()[model]), encoding="utf-8"
        )
        load.return_value.tokenizer = tokenizer
        return get_processor_class("gemma4")(directory)


def resolve_device(core) -> str:
    backends = {"mars": "HPCC_PATH", "metax": "MACA_PATH", "nvidia": "CUDA_HOME"}
    requested = os.getenv("INFINILM_TEST_DEVICE", "").strip().lower()
    if requested:
        if requested not in backends:
            raise ValueError(f"Unsupported INFINILM_TEST_DEVICE: {requested}")
        return requested

    for device, path_var in backends.items():
        try:
            if core.get_device_count(device) > 0:
                return device
        except (AttributeError, RuntimeError, ValueError):
            if os.getenv(path_var):
                return device
    raise unittest.SkipTest("No MARS, MetaX or NVIDIA device available")


def assert_no_cpu_fallback(trace: str, device: str) -> None:
    devices = re.findall(r'\bdevice(?:_type)?"?\s*[:=]\s*"?([\w]+)', trace.lower())
    if device not in devices:
        raise AssertionError(f"No {device} operators in trace")
    unexpected = set(devices) - {device}
    if unexpected:
        raise AssertionError(f"Unexpected operator devices: {unexpected}")
    if re.search(r'\bcpu(?:_fallback)?"?\s*[:=]\s*"?(?:true|[1-9])', trace, re.I):
        raise AssertionError("Detected CPU execution or fallback in trace")


def audit_inference(code: str, device: str) -> None:
    proc = subprocess.run(
        [sys.executable, "-c", "import sys\n" + code, device],
        env={**os.environ, "INFINI_OPS_TRACE_CALLS": "1"},
        capture_output=True,
        text=True,
        check=True,
    )
    assert_no_cpu_fallback(proc.stdout + proc.stderr, device)
