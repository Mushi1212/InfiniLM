"""Gemma 4 完整权重纯文本 Prefill + Decode 自回归推理脚本（支持 E2B / E4B / 31B）。

示例：
    INFINI_OPS_TRACE_CALLS=1 python examples/gemma4_generate.py \
        --model-path /data/models/gemma-4-E2B-it \
        --prompt "请用一句话介绍人工智能。" \
        --max-new-tokens 64
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from safetensors.torch import load_file


def load_model_weights_filtered(
    model_dir: Path, required_keys: set[str]
) -> dict[str, torch.Tensor]:
    """按引擎所需权重集合加载单文件或多 shard safetensors，安全跳过未启用的多模态塔权重。"""
    index_file = model_dir / "model.safetensors.index.json"
    if index_file.exists():
        index_data = json.loads(index_file.read_text(encoding="utf-8"))
        weight_map: dict[str, str] = index_data["weight_map"]
        shard_to_keys: dict[str, set[str]] = {}
        for k, shard_name in weight_map.items():
            if k in required_keys:
                shard_to_keys.setdefault(shard_name, set()).add(k)
        loaded: dict[str, torch.Tensor] = {}
        for shard_name, want_keys in sorted(shard_to_keys.items()):
            shard_tensors = load_file(str(model_dir / shard_name), device="cpu")
            for k in want_keys:
                loaded[k] = shard_tensors[k]
    else:
        safetensor_files = sorted(model_dir.glob("*.safetensors"))
        if not safetensor_files:
            raise FileNotFoundError(f"No .safetensors files found in {model_dir}")
        loaded = {}
        for sf in safetensor_files:
            shard_tensors = load_file(str(sf), device="cpu")
            for k, v in shard_tensors.items():
                if k in required_keys:
                    loaded[k] = v

    missing = required_keys - set(loaded.keys())
    if missing:
        sample = sorted(missing)[:10]
        raise KeyError(
            f"Missing {len(missing)} required text weights in {model_dir}: {sample}"
        )
    return loaded


def main() -> None:
    parser = argparse.ArgumentParser(description="Gemma 4 Text Prefill+Decode Runner")
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument(
        "--prompt", type=str, default="Hello, introduce yourself briefly."
    )
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--max-cache-len", type=int, default=2048)
    parser.add_argument("--device", type=str, default="metax")
    parser.add_argument("--device-id", type=int, default=0)
    parser.add_argument("--no-chat-template", action="store_true")
    args = parser.parse_args()

    import infinilm._core as core
    from infinilm.cache import StaticKVCacheConfig
    from infinilm.distributed import DistConfig
    from infinilm.infer_engine import InferEngine
    from transformers import AutoTokenizer

    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(str(args.model_path))
    if not args.no_chat_template and hasattr(tokenizer, "apply_chat_template"):
        messages = [{"role": "user", "content": args.prompt}]
        prompt_text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        input_ids_list = tokenizer.encode(prompt_text, add_special_tokens=False)
    else:
        input_ids_list = tokenizer.encode(args.prompt, add_special_tokens=True)

    eos_ids = set()
    if tokenizer.eos_token_id is not None:
        if isinstance(tokenizer.eos_token_id, int):
            eos_ids.add(tokenizer.eos_token_id)
        else:
            eos_ids.update(int(x) for x in tokenizer.eos_token_id)
    for tok_str in ("<end_of_turn>", "<eos>"):
        tid = tokenizer.convert_tokens_to_ids(tok_str)
        if isinstance(tid, int) and tid >= 0:
            eos_ids.add(tid)

    engine = InferEngine(
        str(args.model_path),
        device=core.device(args.device, args.device_id),
        distributed_config=DistConfig(1),
        cache_config=StaticKVCacheConfig(
            max_batch_size=1, max_cache_len=args.max_cache_len
        ),
    )
    req_keys = set(engine.state_dict_keyname())
    weights_torch = load_model_weights_filtered(args.model_path, req_keys)
    sd = {k: core.from_torch(v) for k, v in weights_torch.items()}
    del weights_torch
    engine.load_state_dict(sd, strict=True)
    del sd
    engine.process_weights_after_loading()
    load_sec = time.perf_counter() - t0
    print(
        f"[Loaded] {args.model_path.name} ({len(req_keys)} tensors) in {load_sec:.2f}s"
    )

    # 1. Prefill
    ids = torch.tensor([input_ids_list], dtype=torch.int64)
    seq_len = ids.shape[1]
    pos = torch.arange(seq_len, dtype=torch.int64).unsqueeze(0)
    t_prefill_start = time.perf_counter()
    out = engine.forward(
        input_ids=core.from_torch(ids),
        position_ids=core.from_torch(pos),
        past_kv_lengths=core.from_torch(torch.tensor([0], dtype=torch.int32)),
        total_kv_lengths=core.from_torch(torch.tensor([seq_len], dtype=torch.int32)),
        input_offsets=core.from_torch(torch.tensor([0, seq_len], dtype=torch.int32)),
        temperature=1.0,
        top_k=1,
        top_p=1.0,
    )
    ttft = time.perf_counter() - t_prefill_start
    out_np = out.to_numpy() if hasattr(out, "to_numpy") else core.to_numpy(out)
    next_tok = int(out_np.reshape(-1)[-1])

    generated: list[int] = []
    if next_tok not in eos_ids:
        generated.append(next_tok)

    # 2. Autoregressive Decode
    past_len = seq_len
    t_dec_start = time.perf_counter()
    decode_steps = 0
    while len(generated) < args.max_new_tokens and next_tok not in eos_ids:
        dec_ids = torch.tensor([[next_tok]], dtype=torch.int64)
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
            input_offsets=core.from_torch(torch.tensor([0, 1], dtype=torch.int32)),
            temperature=1.0,
            top_k=1,
            top_p=1.0,
        )
        dec_np = (
            dec_out.to_numpy()
            if hasattr(dec_out, "to_numpy")
            else core.to_numpy(dec_out)
        )
        next_tok = int(dec_np.reshape(-1)[-1])
        past_len += 1
        decode_steps += 1
        if next_tok in eos_ids:
            break
        generated.append(next_tok)

    dec_sec = time.perf_counter() - t_dec_start
    text = tokenizer.decode(generated, skip_special_tokens=True)
    tps = (decode_steps / dec_sec) if dec_sec > 0 and decode_steps > 0 else 0.0
    print(f"[Prompt tokens={seq_len}, Generated tokens={len(generated)}]")
    print(
        f"[Perf] TTFT={ttft * 1000:.1f} ms | Decode={tps:.2f} tok/s ({decode_steps} steps in {dec_sec:.2f}s)"
    )
    print("=== Output ===")
    print(text)


if __name__ == "__main__":
    main()
