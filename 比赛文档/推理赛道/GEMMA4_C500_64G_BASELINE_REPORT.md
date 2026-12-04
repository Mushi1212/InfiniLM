# Gemma 4 全系列（E2B / E4B / 31B / 26B-A4B MoE）MetaX C500 64GB 官方评测与吞吐基线报告

> 本文档完整归档了在独享 **64GB MetaX C500** 节点上、基于最新统一代码基线完成的 **Gemma 4 全系列 4 款模型**（3 款必选 + 1 款 MoE 加分项）官方评测、零 CPU Fallback 审计与官方 Benchmark 吞吐基线，供中期报告与后续性能优化 PR 前后对比直接引用。

---

## 1. 测试环境与代码版本

| 项目 | 配置 / 版本 |
| --- | --- |
| **GPU 硬件** | 1 × MetaX C500 64GB（独享，`sGPU-M: Disabled`，总显存 `65,536 MiB`，空闲 `826 MiB`） |
| **驱动与工具链** | MACA `3.3.0.15`，Driver `3.8.30`，PyTorch `2.8.0+metax3.3.0.2`（`CXX11_ABI=1`），Python `3.10.10` |
| **InfiniLM 主仓版本** | `Mushi1212/InfiniLM@feat-gemma4-moe` — **`b6f5033`**（已合入 `fb-0` @ `181f93c`，含末位 `lm_head` 切片、滑动层 Ring Buffer KV Cache 裁剪、长序列 `Q_CHUNK=512` 分块 Prefill、MLP 原地 GeLU/Mul 及 26B-A4B 全设备侧 MoE） |
| **InfiniOps 子模块版本** | `Mushi1212/InfiniOps@feat/metax-gemma4-ops` — **`93d5e7d`**（含 MetaX 原生 slot-0 `cast`/`cat`/`clamp`/`conv1d`/`conv2d`/`pad`/`softplus`/`tanh`/`topk_softmax`/`moe_align_block_size` 及支持 vLLM 标准 `activation="gelu_pytorch_tanh"` 的 `moe_fused_dense`） |
| **服务启动参数** | `python -m infinilm.server.inference_server --dev metax --dtype bfloat16 --attn default --max-cache-len 4096 --max-batch-size 1` |
| **官方评测脚本** | `gemma4_eval_package.zip` 原样脚本（`run_text_correctness.py`、`run_image_inference.py`、`run_audio_inference.py`、`run_benchmark.py`，1 warmup + 3 measured，`output_tokens=128`，`temperature=0.0`，`ignore_eos=true`） |

---

## 2. 全系列 4 模型官方 Benchmark 吞吐基线总表（`--max-cache-len 4096`, `INFINI_OPS_TRACE_CALLS=0`）

| 模型 | 参数 / 架构特征 | 显存占用（总 / Python） | Text (`2048 -> 128`) 中位耗时 / 吞吐 | Image (`image-001 -> 128`) 中位耗时 / 吞吐 | Audio (`audio-001 -> 128`) 中位耗时 / 吞吐 |
| --- | --- | --- | --- | --- | --- |
| **`gemma-4-E2B-it`** | 35 层 Dense + PLE + Vision + Audio（KV 共享 20 层，sliding=512） | `10,788 / 9,962 MiB` | `1.552s` / **`82.50 tok/s`** | `1.914s` / **`66.87 tok/s`** | `1.955s` / **`65.47 tok/s`** |
| **`gemma-4-E4B-it`** | 42 层 Dense + PLE + Vision + Audio（KV 共享 18 层，sliding=512） | `16,380 / 15,554 MiB` | `2.357s` / **`54.31 tok/s`** | `2.761s` / **`46.36 tok/s`** | `2.737s` / **`46.77 tok/s`** |
| **`gemma-4-31B-it`** | 60 层 Dense + Vision（无 PLE/Audio，`k_eq_v=true`，sliding=1024） | `64,519 / 63,692 MiB` | `7.998s` / **`16.00 tok/s`** | `8.751s` / **`14.63 tok/s`** | N/A（`audio_config=null`，规范拒绝） |
| **`gemma-4-26B-A4B-it`** | 30 层 MoE（128 专家 top-8 + 1 Shared，GeGLU）+ Vision（无 PLE/Audio，`k_eq_v=true`，sliding=1024） | `50,689 / 49,862 MiB` | `5.011s` / **`25.54 tok/s`** | `5.505s` / **`23.25 tok/s`** | N/A（`audio_config=null`，规范拒绝） |

---

## 3. 各模型 3 次实测原始明细（`run_benchmark.py`）

### 3.1 `gemma-4-E2B-it`
- **Text (`2048 -> 128`)**：Run1 `1.554s (82.37 tok/s)` | Run2 `1.552s (82.50 tok/s)` | Run3 `1.551s (82.54 tok/s)` → 中位 **`82.50 tok/s`**
- **Image (`image-001 -> 128`)**：Run1 `1.914s (66.87 tok/s)` | Run2 `1.909s (67.06 tok/s)` | Run3 `2.584s (49.55 tok/s)` → 中位 **`66.87 tok/s`**
- **Audio (`audio-001 -> 128`)**：Run1 `1.959s (65.32 tok/s)` | Run2 `1.955s (65.47 tok/s)` | Run3 `1.895s (67.53 tok/s)` → 中位 **`65.47 tok/s`**

### 3.2 `gemma-4-E4B-it`
- **Text (`2048 -> 128`)**：Run1 `2.353s (54.39 tok/s)` | Run2 `2.357s (54.31 tok/s)` | Run3 `2.369s (54.02 tok/s)` → 中位 **`54.31 tok/s`**
- **Image (`image-001 -> 128`)**：Run1 `2.783s (45.99 tok/s)` | Run2 `2.751s (46.52 tok/s)` | Run3 `2.761s (46.36 tok/s)` → 中位 **`46.36 tok/s`**
- **Audio (`audio-001 -> 128`)**：Run1 `2.827s (45.28 tok/s)` | Run2 `2.699s (47.43 tok/s)` | Run3 `2.737s (46.77 tok/s)` → 中位 **`46.77 tok/s`**

### 3.3 `gemma-4-31B-it`
- **Text (`2048 -> 128`)**：Run1 `7.998s (16.00 tok/s)` | Run2 `8.062s (15.88 tok/s)` | Run3 `7.996s (16.01 tok/s)` → 中位 **`16.00 tok/s`**
- **Image (`image-001 -> 128`)**：Run1 `8.751s (14.63 tok/s)` | Run2 `8.668s (14.77 tok/s)` | Run3 `8.793s (14.56 tok/s)` → 中位 **`14.63 tok/s`**

### 3.4 `gemma-4-26B-A4B-it`（MoE）
- **Text (`2048 -> 128`)**：Run1 `5.016s (25.52 tok/s)` | Run2 `5.011s (25.54 tok/s)` | Run3 `5.007s (25.56 tok/s)` → 中位 **`25.54 tok/s`**
- **Image (`image-001 -> 128`)**：Run1 `5.513s (23.22 tok/s)` | Run2 `5.446s (23.50 tok/s)` | Run3 `5.505s (23.25 tok/s)` → 中位 **`23.25 tok/s`**

---

## 4. 全系列 4 模型功能正确性及零 CPU Fallback 审计记录（`b6f5033`，`--max-cache-len 4096`，`INFINI_OPS_TRACE_CALLS=1`）

| 模型 | 严格权重加载 (`strict=True`) | Text 20 题 | Image 3 图 | Audio 2 音频 / 负向拒绝 | MetaX 算子调用总数 | `cpu_fallback` |
| --- | --- | --- | --- | --- | --- | --- |
| **`gemma-4-E2B-it`** | **PASS**（0 missing / 0 unexpected） | **20 / 20 PASS** | **3 / 3 PASS**（`2.01s–2.38s`） | **2 / 2 PASS**（WAV+MP3，`2.12s–2.40s`） | `1,933,814`（25 种算子，100% `metax`） | **`0`** |
| **`gemma-4-E4B-it`** | **PASS**（0 missing / 0 unexpected） | **20 / 20 PASS** | **3 / 3 PASS**（`3.03s–3.19s`） | **2 / 2 PASS**（WAV+MP3，`2.86s–3.32s`） | `2,650,787`（25 种算子，100% `metax`） | **`0`** |
| **`gemma-4-31B-it`** | **1188 / 1188**（0 missing / 0 unexpected，总耗时 `17.02s`） | **20 / 20 PASS** | **3 / 3 PASS**（皮卡丘 / 城市高速 / 翼龙化石） | **PASS**（`HTTP 500`，服务存活 200） | `839,029`（16 种算子，100% `metax`） | **`0`** |
| **`gemma-4-26B-A4B-it`** | **1013 / 1013**（0 missing / 0 unexpected） | **20 / 20 PASS** | **3 / 3 PASS**（皮卡丘 / 城市高速 / 化石骨架） | **PASS**（`HTTP 500`，服务存活 200） | `605,489`（19 种算子，100% `metax`，含 `TopkSoftmax`/`MoeAlignBlockSize`/`MoeFusedDense` 各 13,020 次） | **`0`** |

---

## 5. `pytest test/models/gemma4/` 全量单测与既有模型（Qwen3-0.6B）回归验证

- **`pytest -v test/models/gemma4/`**：**`22 passed, 1 skipped, 0 failed, 0 warnings in 43.45s`**（涵盖 Text/Image/Audio/MoE 全部 MetaX 数值对齐与零 CPU Fallback 审计，1 项 skipped 为离线静态元数据目录 `/tmp/gemma4_26b_meta` 缺省跳过）。
- **既有模型回归（`Qwen3-0.6B`）**：
  - 命令：`python examples/test_infer.py --device=metax --model=/mnt/moark-models/Qwen3-0.6B --backend=cpp --prompt=Hello --attn=default --max-new-tokens=16`
  - 结果：**PASS**，权重加载 `316.06 ms`，生成 `<think>\nOkay, the user just said "Hello". I need to respond appropriately`，总耗时 **`638.67 ms`**（优于参考基准 `1007.7 ms`），退出后显存完全释放回 `826 MiB`，证明本轮改动对既有模型零回归。

---

## 6. 新增 / 扩展 MetaX 原生 MoE 算子接口对齐表（`InfiniOps@93d5e7d`）

| InfiniOps 算子 | 对齐 vLLM 参考接口 | 输入 / 输出签名 | 语义说明 |
| --- | --- | --- | --- |
| `MoeAlignBlockSize`（MetaX slot-0） | `vllm/model_executor/layers/fused_moe/moe_align_block_size.py` → `moe_align_block_size` | `topk_ids [T,K] (int32)`, `expert_map (opt)`, `num_experts`, `block_size` → `sorted_token_ids`, `experts_ids`, `num_tokens_post_pad` | 全设备侧按专家分桶与块对齐，原生 `<mcr/mc_runtime.h>`，零 linked-torch、零 `throw` |
| `MoeFusedDense`（GeGLU 扩展） | `vllm/model_executor/layers/fused_moe/fused_moe.py` → `fused_experts(..., activation="silu")` | `output`, `hidden`, `w13 [E,2I,H]`, `w2 [E,H,I]`, `topk_weights`, `topk_ids`, `sorted`, `experts`, `total`, `block_size`, `bias1 (opt)`, `bias2 (opt)`, `activation="silu"` | 默认保持 `"silu"`（SwiGLU）向后兼容，新增 `"gelu_pytorch_tanh"` / `"geglu"`（GeGLU FP32 核 `GegluTanhKernel`） |
