# Gemma 4（题目 1）开发进度核对清单

> **分支**：`feat-gemma4-decode-kvcache` -> `fb-0`（文档与阶段性代码备份；最终交付前需 rebase 至主办方指定最新主干并合入 `2026-fall-Mushi1212-1`）  
> **验证环境**：MoArk MetaX C500（`xcore1000`，`metax: 1`，32 GB sGPU，MACA 3.3.0，PyTorch 2.8.0 ABI=1）  
> **最后更新**：2026-12-02

---

## 一、已完成任务（✅）

### M0：环境基线、调研与架构定稿
- ✅ **官方 4 款模型配置与权重全量盘点**：拉取 `E2B-it`、`E4B-it`、`31B-it`、`26B-A4B-it` 官方 `config.json` 与 `safetensors` 元数据，定稿 `比赛文档/推理赛道/计划书/gemma4_config_and_weights_spec.md`。
- ✅ **C500 全栈编译工具链打通**：初始化 `third_party`（`InfiniCore`/`InfiniRT`/`InfiniOps`/`InfiniCCL`/`json`/`spdlog`），完成 `InfiniRT`（CPU+MetaX）、`InfiniOps`（MetaX native slot 0，`ops-config-c500.json`）、`InfiniCCL`、`infinilm_runtime`、`_infinilm` 编译与 `ldd` 零缺失校验。
- ✅ **Level 1 迷你模型真值与 10.3 标准测试集**：
  - 生成 `/data/gemma4_mini_truth/`（`e2b`、`e4b`、`31b`、`26b_a4b`）及纯 PyTorch 参考真值。
  - 落地 10.3 要求的 6 个标准测试文件：`test/models/gemma4/{test_config,test_checkpoint,test_text_infer,test_image_infer,test_audio_infer,test_moe}.py`。

### M1：纯文本主干与配置驱动核心（MetaX C500 已验证对齐）
- ✅ **统一配置驱动解析（`csrc/models/gemma4/gemma4_config.{hpp,cpp}`）**：覆盖 `layer_types`、异构 `head_dim`（256/512）、`num_global_key_value_heads`、`attention_k_eq_v`、`num_kv_shared_layers`、`use_double_wide_mlp`、PLE、MoE、Vision/Audio 开关。
- ✅ **权重契约与严格加载（`csrc/models/gemma4/gemma4_checkpoint.{hpp,cpp}`）**：覆盖 `tie_word_embeddings` 无 `lm_head.weight`、KV 共享省 K/V、`k_eq_v` 省 `v_proj`、E2B 双倍宽 MLP 与 31B/26B-A4B 无音频隔离。
- ✅ **MetaX 设备侧文本模块化拆分与多模态/MoE 骨架（`csrc/models/gemma4/`）**：
  - 按赛题 6 节规范完成代码拆分与骨架占位：`gemma4_attention.{hpp,cpp}`、`gemma4_text.{hpp,cpp}`、`gemma4_vision.{hpp,cpp}`、`gemma4_audio.{hpp,cpp}`、`gemma4_moe.{hpp,cpp}`、`gemma4_for_conditional_generation.{hpp,cpp}`。
  - 实现 Scaled Embedding、Hybrid Sliding/Full Attention（设备侧 `Fill`/`Triu`/`Tril`/`Add` 滑动窗口掩码）、`p-RoPE`、Unified `K=V`、KV 跨层共享、双倍宽 MLP、PLE 门控残差、`layer_scalar`、异构分层 `reset_cache`（修复 `k_eq_v` V Cache 独立分配）与共享 `lm_head`。
  - **Prefill + 多步自回归 Decode KV Cache（`csrc/models/gemma4/gemma4_attention.cpp` & `gemma4_text.cpp`）**：实现 `read_past_len`、`past_len + s` RoPE 位置偏移、设备侧 `Copy` 写入 KV Cache、Decode Sliding Window 切片读取与 KV Sharing 复用，并在无卡环境完成远程编译安装与非 GPU 单测回归（10 pass, 4 MetaX tests skipped）。
  - **E2B / E4B / 31B 迷你模型 MetaX C500 Prefill + 5 步自回归 Decode 对齐已验证 PASS**：`e4b` 与 `31b` 6/6 全步精确一致，`e2b` prefill+steps 1–4 精确一致且 step 5 1-ULP BF16 tie 命中 top-2；`INFINI_OPS_TRACE_CALLS=1` 审计：**2,602 次 MetaX slot 0 调用，0 次 CPU fallback**。
- ✅ **端到端完整权重推理与全量压测（`E2B-it` & `E4B-it`）**：
  - 新增 `examples/gemma4_generate.py`（基于 `tokenizers.Tokenizer.from_file("tokenizer.json")` 绕过容器 `transformers` 兼容性问题，支持单/多 shard safetensors 过滤加载、Chat Template、Greedy Prefill + Decode 自回归与 TTFT / tok/s 统计）。
  - 扩展 `test/models/gemma4/export_mini_truth.py` 与 `test_text_infer.py`，新增 Prefill + 5 步自回归 `greedy_decode_tokens` 真值对齐用例。
  - 完成 `gemma-4-E2B-it`（540 tensors）与 `gemma-4-E4B-it`（665 tensors）16 项纯文本功能/边界压测（含跨 512 滑动窗口 `T12` ~805 tok 与 `T13` ~2191 tok 召回，实质 16/16 正确，仅 `T05` 在 256 步截断）、~2048→128 稳定性基线（3 次运行逐字一致，端到端墙钟波动 E2B `0.65%` / E4B `0.24%`）及零 CPU fallback 审计（`0 / 81,059` 次算子调用）。

### M2 前置：Python 多模态与音频透传链路
- ✅ **音频输入加载与透传**：补齐 `python/infinilm/multimodal/multimodal.py`（含零依赖 WAV 字节解析），并在 `InfinilmModel::Input`、`RankWorker::Input`、`InferEngine` 与 `pybind11` 中补齐可选 `audio_features`/`audio_bound`/`audio_req_ids` 全链路透传（含去除无意义 `audio_bound` H2D 搬运）。
- ✅ **`Gemma4Processor` 实现、注册与 Review 修复**：新增 `python/infinilm/processors/gemma4_processor.py` 并注册至 `processors/__init__.py` 与 `processor.py`；修复多元素 Tensor 判空崩溃（`_has_value`）、HF/fallback 张量格式规范化及 `_preprocess_images_fallback` 的 `convert("RGB")`，单图/多图/RGBA PNG 预处理、WAV Mel 提取与 31B/MetaX `audio_*` 拒绝单测全部 PASS。

### 10.0 赛制规范与质量门禁
- ✅ **代码结构与公共框架红线**：独立 `csrc/models/gemma4/`，`model_factory.cpp` 零改动，不修改全局 attention / KV cache 语义。
- ✅ **中文审计注释、格式化与全量回归**：已补充中文注释，通过 `python scripts/format.py --check`（`clang-format` + `ruff`）、重编 `_infinilm` 及 `test/models/gemma4/` **16/16 用例全部 PASS（0 skip）**。

---

## 二、未完成任务（❌）

> **策略对齐（2026-12-02）**：聚焦保赛题最低入围基准，**明确跳过**性能优化、`26B-A4B MoE` 加分项及其他硬件平台加分项。

### M1 增量收口（纯文本必选）
- ❌ **≥ 20 条固定 Prompt HF Greedy 逐 Token 对齐**：补齐并留档与原生 HuggingFace Greedy 输出的严格对齐记录。
- ❌ **`gemma-4-31B-it` 纯文本真机验证与 `lm_head.weight` 校验**：在显存足够节点 / C550 验证 60 层、1024 滑动窗口、全局 `K=V`、无 PLE、无 Audio，并核查 `gemma4_checkpoint.cpp` 在 `tie_word_embeddings == false` 时的 `lm_head.weight` 校验。
- ❌ **FP32 `final_logit_softcapping`**：当前为避免 BF16 下 `2*cap*sigmoid(2x/cap)-cap` 的抵消误差已旁路（不影响 greedy argmax），待在 `InfiniOps` 补齐 FP32 `Tanh` 后恢复完整 softcapping。

### M2：视觉与音频编码器 C++ 前向（最高优先级缺口）
- ❌ **`InfiniOps` 沐曦缺失算子补齐与《算子接口对齐表》**：补齐 `cat`、`pad`、`cast`、`sum`、`take`、`upsample_bilinear2d`、`fused_qk_rms_norm` 等沐曦 slot 0 实现（严禁 CPU fallback）。
- ❌ **`gemma4_vision` C++ 编码器与图文拼接**：实现 Patch Embedder（含 2D pos embed、`std_bias`/`std_scale`、clipped linears）、Vision Transformer（含 `use_bidirectional_attention="vision"`）及图文 embedding 占位符替换，完成 E2B/E4B/31B 单图对齐、多图不 crash 与变分辨率验收。
- ❌ **`gemma4_audio` C++ Conformer 编码器与音文拼接**：核对 `_load_audio` 在 HF 与 fallback 路径间返回格式兼容，实现 Subsample Conv2D + 12 层 Conformer（Macaron 双 FFN + `lconv1d` + 相对位置注意力）及音文拼接，完成 E2B/E4B 变长音文对齐与 31B 隔离验收。

### M3：测试套件与最终交付（跳过 MoE 与性能优化）
- ❌ **补全测试套件与现有模型零回归**：补全并跑通 `test/models/gemma4/{test_config,test_checkpoint,test_text_infer,test_image_infer,test_audio_infer}.py` 及零 CPU fallback 断言，复跑 Qwen / Llama 确认零回归。
- ❌ **沐曦 C550 复测与最终 PR 合入**：切换官方 C550 环境复测 E2B / E4B / 31B 全模态正确性与零 CPU fallback；全量运行 `python scripts/format.py`，rebase 至主办方最新 `main` 后合入 `2026-fall-Mushi1212-1`，补齐《算子接口对齐表》、署名 `HONOR_CODE.md` 与 `REFERENCE.md`。
