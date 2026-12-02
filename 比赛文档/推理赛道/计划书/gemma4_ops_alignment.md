# Gemma 4 算子接口对齐表（MetaX C500 / C550 零 CPU Fallback 审计）

> **对齐主参考框架**：HuggingFace `transformers` (`src/transformers/models/gemma4/modeling_gemma4.py`、`image_processing_gemma4.py`)
> **执行域红线**：全部关键张量计算路径均走 `InfiniOps` MetaX Native Slot 0（`Device::Type::kMetax`），`INFINI_OPS_TRACE_CALLS=1` 审计 `cpu_fallback == 0`。

---

## 一、`InfiniOps` 沐曦（Slot 0）新增 / 启用算子对齐表

所有新增算子均严格遵守 `InfiniOps/src/base/*.h` 的 PyTorch / ATen 标准公开签名，未创建任何与上游无法对照的私有算子接口。

| InfiniOps 算子名 | 对齐主参考框架与源文件路径 | 参考函数 / 类名 | 输入参数与 dtype / layout | 输出 shape / dtype | 语义差异及原因说明 |
|---|---|---|---|---|---|
| `Cast` (`cast`) | PyTorch ATen / `transformers/.../modeling_gemma4.py` | `Tensor.to(dtype)` (`Gemma4VisionPooler`, `Gemma4AudioAttention`, `final_logit_softcapping`) | `input` (FP32/FP16/BF16/FP64, 任意连续/步幅布局) | 同 `input` shape，目标 dtype | 无；用于 Vision Pooler / Standardize、Audio Attention 与 Text Softcap 的 FP32 精度保持 |
| `Softplus` (`softplus`) | PyTorch ATen / `transformers/.../modeling_gemma4.py` | `F.softplus(per_dim_scale)` (`Gemma4AudioAttention`) | `input` (FP32/FP16/BF16/FP64), `beta=1.0`, `threshold=20.0` | 同 `input` shape 与 dtype | 无；确保 checkpoint 加载后的 `per_dim_scale` 初始化全程在 MetaX 设备侧执行，零 D2H |
| `Tanh` (`tanh`) | PyTorch ATen / `transformers/.../modeling_gemma4.py` | `torch.tanh` (`Gemma4AudioAttention`, `Gemma4ForConditionalGeneration`) | `input` (FP32/FP16/BF16/FP64, 任意连续/步幅布局) | 同 `input` shape 与 dtype | 无；FP32 下直接调用 `tanhf`，消除 BF16 sigmoid 替代的抵消误差 |
| `Clamp` (`clamp`) | PyTorch ATen / `transformers/.../modeling_gemma4.py` | `torch.clamp` (`Gemma4ClippableLinear`, `Gemma4AudioFeedForward`, `Gemma4AudioLightConv1d`, `Gemma4AudioLayer`) | `input` + 可选标量 `double` 或标量设备 `Tensor`（`min`, `max`） | 同 `input` shape 与 dtype | 无；同时支持标量 `gradient_clipping` 与 0D 权重缓冲区 `input_min/max` / `output_min/max` |
| `Pad` (`pad`) | PyTorch ATen / `transformers/.../modeling_gemma4.py` | `F.pad(..., mode="constant", value=...)` (`Gemma4AudioCausalConv1d`, `Gemma4AudioAttention`) | `input`, `pad`（末维起成对 `(left, right)`）, `mode="constant"`, `value` | 按 `pad` 扩展后的 shape，同 dtype | 仅启用 `mode="constant"`，与 Gemma 4 Audio 因果左填充及分块填充语义完全一致 |
| `Cat` (`cat`) | PyTorch ATen / `transformers/.../modeling_gemma4.py` | `torch.cat(tensors, dim)` (`apply_multidimensional_rope`) | `std::vector<Tensor>`, `dim` | 沿 `dim` 拼接后的 shape，同 dtype | 无；用于 Vision 2D Axial RoPE 拼接及通用张量拼接 |
| `Conv1d` / `Conv2d` | PyTorch ATen / `transformers/.../modeling_gemma4.py` | `nn.Conv1d(groups=H)` / `nn.Conv2d(3x3, stride=2, pad=1)` (`Gemma4AudioSubSampleConvProjection`, `Gemma4AudioCausalConv1d`) | `input` (NCHW/NCL), `weight`, `bias=nullopt`, `stride`, `padding`, `dilation`, `groups` | 标准卷积输出 shape，同 dtype | 复用 `InfiniOps` 已有 `CudaConv` MetaX slot-0 实现，在 `ops-config-c500.json` 中显式开启 |

---

## 二、Gemma 4 复合结构拆解与上游对照表（赛题 4.7 节要求）

对于上游未以单个底层 Kernel 暴露的 Gemma 4 复合结构，均严格拆解为标准 `InfiniOps` 组合语义，不发明私有算子接口：

| Gemma 4 结构 | 对齐主参考文件与类/函数 | InfiniLM 实现文件 | 标准算子拆解组合 | 语义一致性说明 |
|---|---|---|---|---|
| **p-RoPE（全局层比例旋转）** | `modeling_gemma4.py`: `Gemma4TextRotaryEmbedding` + `apply_rotary_pos_emb` | `gemma4_attention.cpp` | `build_cos_sin_cache`（高 75% 频率置 0，cos=1, sin=0）+ `RotaryEmbedding` | 与 HF `partial_rotary_factor=0.25` 逐维一致 |
| **Hybrid Sliding / Full + Unified K=V + KV Sharing** | `modeling_gemma4.py`: `Gemma4TextAttention` + `create_masks_for_vision_model` | `gemma4_attention.cpp` | `Gemm` + `RmsNorm`（含无权重 `v_norm`）+ `Fill`/`Triu`/`Tril`/`Add` 掩码 + `Softmax` + `Copy` KV Cache | Full 层纯因果且 `k_eq_v` 省 `v_proj`（V Cache 仍独立）；Sliding 层支持 512/1024 窗口与 `use_bidirectional_attention="vision"` 块双向掩码 |
| **PLE（Per-Layer Embeddings）** | `modeling_gemma4.py`: `Gemma4TextModel.get_per_layer_inputs` + `Gemma4TextDecoderLayer` | `gemma4_text.cpp`, `gemma4_for_conditional_generation.cpp` | `Embedding` + `Gemm` + `RmsNorm` + `Gelu(tanh)` + `Mul` + `Add` | 多模态占位符位置先替换为 `pad_token_id=0` 再计算 PLE，与 HF 完全一致；31B 严格旁路 |
| **Vision PatchEmbedder + 2D Axial RoPE + Pooler + Standardize** | `modeling_gemma4.py`: `Gemma4VisionModel`, `Gemma4VisionPatchEmbedder`, `Gemma4VisionPooler`; `image_processing_gemma4.py`: `convert_image_to_patches` | `gemma4_vision.cpp` | `view`/`permute(1,3,2,4,0)` + `2*(x-0.5)` + `Embedding(x)`/`Embedding(y)` + 半维 `RotaryEmbedding` + `Cat` + `Clamp` + FP32 `Gemm` 池化缩放 + FP32 `(x-std_bias)*std_scale` + `Cast` | E2B/E4B 启用 `use_clipped_linears`；31B 启用 FP32 `standardize` |
| **Multimodal Projection (`embed_vision` / `embed_audio`)** | `modeling_gemma4.py`: `Gemma4MultimodalEmbedder` | `gemma4_attention.cpp` | 无权重 `RmsNorm(with_scale=False)` + `Gemm` | 与 HF `embedding_pre_projection_norm` + `embedding_projection` 完全一致 |
| **Audio SubSampleConv + Conformer + Chunked Rel-Pos Attention** | `modeling_gemma4.py`: `Gemma4AudioModel`, `Gemma4AudioSubSampleConvProjection`, `Gemma4AudioLayer`, `Gemma4AudioLightConv1d`, `Gemma4AudioAttention` | `gemma4_audio.cpp` | `Conv2d` + `LayerNorm(bias=None)` + `Relu` + `Clamp` + `Silu` + `Sigmoid`/`Mul`(GLU) + `Pad` + `Conv1d(groups=H)` + FP32 `Gemm`/`Tanh`/`Softmax`/`Cast` | 仅 E2B/E4B 启用；31B 完全旁路并在收到音频输入时显式报错 |
