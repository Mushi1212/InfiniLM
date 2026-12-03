# Gemma 4（题目 1）开发进度核对清单

> **分支**：`feat-gemma4-decode-kvcache` + `feat-gemma4-m2-multimodal` → `fb-0`（阶段性代码与文档同步分支；最终交付前需 rebase 至主办方指定最新主干并合入 `2026-fall-Mushi1212-1`）  
> **配套算子分支**：`Mushi1212/InfiniOps@feat/metax-gemma4-ops`（`4192b49`）  
> **验证环境**：MoArk MetaX C500（`sGPU` 50% Compute / 32 GB VRAM，MACA 3.3.0，PyTorch ABI=1）  
> **最后更新**：2026-12-03

---

## 一、已完成任务（✅）

### M0：环境基线、调研与架构定稿
- ✅ **官方 4 款模型配置与权重全量盘点**：拉取 `E2B-it`、`E4B-it`、`31B-it`、`26B-A4B-it` 官方 `config.json` 与 `safetensors` 元数据，定稿 `比赛文档/推理赛道/计划书/gemma4_config_and_weights_spec.md`。
- ✅ **C500 全栈编译工具链打通**：完成 `InfiniRT`（CPU+MetaX）、`InfiniOps`（MetaX native slot 0，`ops-config-c500.json`）、`InfiniCCL`、`infinilm_runtime`、`_infinilm` 编译与零缺失校验。
- ✅ **Level 1 迷你模型真值与标准测试集**：生成 `/data/gemma4_mini_truth/`（`e2b`、`e4b`、`31b`、`26b_a4b`）及 `test/models/gemma4/{test_config,test_checkpoint,test_text_infer,test_image_infer,test_audio_infer,test_moe}.py`。

### M1：纯文本主干与配置驱动核心（MetaX C500 已验证对齐）
- ✅ **统一配置驱动解析与权重契约（`gemma4_config.{hpp,cpp}` & `gemma4_checkpoint.{hpp,cpp}`）**：覆盖 `layer_types`、异构 `head_dim`（256/512）、`num_global_key_value_heads`、`attention_k_eq_v`、`num_kv_shared_layers`、`use_double_wide_mlp`、PLE、MoE、Vision/Audio 开关；补齐 `!tc.tie_word_embeddings` 时的 `lm_head.weight` 校验。
- ✅ **MetaX 设备侧文本模块化前向（`gemma4_attention` / `gemma4_text` / `gemma4_for_conditional_generation`）**：
  - Scaled Embedding、Hybrid Sliding/Full Attention（设备侧掩码）、`p-RoPE`、Unified `K=V`、KV 跨层共享、双倍宽 MLP、PLE 门控残差、`layer_scalar`、异构分层 `reset_cache` 与共享 `lm_head`。
  - **原生 FP32 `final_logit_softcapping`**：已使用 MetaX slot-0 `Cast` + `Tanh` 完整恢复 `cap * tanh(logits_f32 / cap)`。
  - **官方加载器权重映射（`python/infinilm/modeling_utils.py`）**：注册 `_remap_gemma4`，自动过滤官方 E2B/E4B 权重中 KV-shared 层未使用的 60 个 `k_proj`/`k_norm`/`v_proj` 键。

### M2：视觉、音频多模态与 OpenAI 服务端全链打通（MetaX C500 实测通过）
- ✅ **`InfiniOps` 沐曦算子补齐与《算子接口对齐表》**：
  - 在 `Mushi1212/InfiniOps@feat/metax-gemma4-ops`（`4192b49`）补齐 MetaX slot-0 的 `cast`、`cat`、`clamp`、`pad`、`softplus`、`tanh`（均通过 `clang-format` 与 `assert` 合规检查），同步落地 `比赛文档/推理赛道/计划书/gemma4_ops_alignment.md`。
- ✅ **`gemma4_vision` C++ 编码器与图文拼接（`gemma4_vision.{hpp,cpp}` & `gemma4_for_conditional_generation.cpp`）**：
  - 实现设备侧 patchify（`permute(1,3,2,4,0)`）、`2*(x-0.5)`、2D `position_embedding_table`、Axial 2D RoPE、QK-Norm + 无权重 V-Norm、`Gemma4ClippableLinear`、FP32 `Gemma4VisionPooler`、31B `standardize`、`use_bidirectional_attention="vision"` 块级掩码，以及设备侧软 Token `Copy` 拼接。
  - 修复 PLE `per_layer_model_projection` 顺序为**多模态软 Token 拼接后投影**（对齐 HF `Gemma4Model.forward`），真实 `E2B-it` 数值对齐达到 `cos = 0.999972`、`max_abs_diff = 0.5000`、Top-5 完全一致；31B 迷你模型 FP32 精确对齐 `cos = 0.999986`。
- ✅ **`gemma4_audio` C++ Conformer 编码器与音文拼接（`gemma4_audio.{hpp,cpp}`）**：
  - 实现 2 层 3×3 stride-2 `Conv2d` + `LayerNorm(bias=None)` + `ReLU`、12 层 Conformer（Macaron 双 FFN + chunked local rel-pos FP32 Attention + `Tanh` softcap + 因果深度可分离 `Conv1d` `lconv1d`）、设备侧 `per_dim_scale` `Softplus`（零 D2H）与 `embed_audio`，以及 31B 无音频严格隔离。
- ✅ **Python 多模态解码、特征提取与 Processor 兼容（`multimodal.py` & `gemma4_processor.py`）**：
  - `multimodal.py` 接入 PyAV / `soundfile` / `torchaudio` 通用 WAV/MP3 解码，并统一预处理为 float32 `[-1, 1]`、单声道、16 kHz。
  - `gemma4_processor.py` 严格对齐 `processor_config.json`：图像 `BICUBIC` 缩放与无 ImageNet 归一化；音频幅值谱 + 周期 Hann 窗 + semicausal padding + HTK Mel + `ln(mel + 0.001)`（与 HF `Gemma4AudioFeatureExtractor` 误差 **`max_abs_diff = 0.00e+00`**）。
  - 补齐 `_Gemma4FallbackTokenizer`（`tokenizer.json` + 自动 `<bos>`）、对齐官方 `enable_thinking=False` Chat Template（`<|turn>model\n<|channel>thought\n<channel|>`）及 `build_model_inputs` 对 `StaticSchedulerOutput` 的透传。
- ✅ **OpenAI 兼容服务端与官方评测包 `gemma4_eval_package.zip` 实测验收**：
  - `python/infinilm/server/inference_server.py` 在 `_normalize_messages` 中向后兼容保留 `image_url` / `audio_url` 分片。
  - 通过 `inference_server.py` 原样跑通官方评测脚本（`INFINI_OPS_TRACE_CALLS=1` 审计均为 **`cpu_fallback = 0`**）：
    - `gemma-4-E2B-it`：`run_text_correctness.py` **20/20 PASS**，`run_image_inference.py` **3/3 OK**，`run_audio_inference.py` **2/2 OK**（WAV + MP3），`run_benchmark.py`（Text `44.00` / Image `48.40` / Audio `39.99 tok/s`）。
    - `gemma-4-E4B-it`：`run_text_correctness.py` **20/20 PASS**，`run_image_inference.py` **3/3 OK**，`run_audio_inference.py` **2/2 OK**（WAV + MP3），`run_benchmark.py`（Text `32.64` / Image `27.49` / Audio `20.41 tok/s`）。
  - 完成 `E4B-it` 服务端三模态耗时瀑布表与单步 `decode_engine_forward_ms` 15 阶段算子级拆解（留档于 `比赛文档/推理赛道/自行测评数据/`）。

### 10.0 赛制规范与质量门禁
- ✅ **格式化与全量单测**：通过 `python scripts/format.py --check`，`pytest -q test/models/gemma4/` **20/20 PASS（0 skip）**。

---

## 二、未完成任务（❌）

### M1/M2 大卡节点补充验收
- ❌ **`gemma-4-31B-it` 全量权重真机验证**：受当前 32 GB sGPU 显存配额限制，待显存足够节点 / C550 验证 60 层 Text + Vision（当前已完成 31B 迷你模型 Text + Vision FP32 精确对齐及 Audio 严格隔离）。

### M3：性能调优、回归确认与最终交付
- ❌ **性能优化（基于 `自行测评数据/` 基线数据推进）**：FlashDecoding（支持 Sliding Window）、QKNorm/RoPE 融合、局部层 KV Ring Buffer 裁剪等（单步 `mlp_block` 24.1%、`ple_layer_block` 15.6%、`attn_q_proj_norm_rope` 9.1%、`attn_core_sliding` 8.5%）。
- ❌ **现有模型零回归复跑**：复跑 Qwen / Llama 基线模型确认无回归。
- ❌ **沐曦 C550 终验与最终 PR 合入**：rebase 至主办方最新 `main` 后合入 `2026-fall-Mushi1212-1`，补齐署名 `HONOR_CODE.md` 与 `REFERENCE.md`。
