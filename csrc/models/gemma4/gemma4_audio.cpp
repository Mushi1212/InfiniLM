#include "gemma4_audio.hpp"
#include "../../execution/submit.hpp"
#include <algorithm>
#include <base/fill.h>
#include <base/softmax.h>
#include <base/tril.h>
#include <base/triu.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace infinilm::models::gemma4 {

using infinilm::execution::RecordingPolicy;
using infinilm::layers::RMSNorm;
using infinilm::layers::linear::ReplicatedLinear;
using infinilm::runtime::DataType;
using infinilm::runtime::Device;
using infinilm::runtime::Runtime;
using infinilm::runtime::Tensor;
using infinilm::weights::Weight;

namespace {

double dtype_max_val(DataType dt) {
    if (dt == DataType::kFloat16) {
        return 65504.0;
    }
    return 3.3895313892515355e+38;
}

} // namespace

Gemma4AudioFeedForward::Gemma4AudioFeedForward(Runtime &runtime,
                                               const Gemma4AudioConfig &cfg,
                                               DataType dtype)
    : grad_clip_(std::min(cfg.gradient_clipping, dtype_max_val(dtype))) {
    const size_t h = cfg.hidden_size;
    res_weight_buf_ = detail::make_filled_tensor(runtime, {1}, dtype, cfg.residual_weight);
    pre_layer_norm_ = bind_child("pre_layer_norm", std::make_shared<RMSNorm>(runtime, h, cfg.rms_norm_eps, dtype));
    post_layer_norm_ = bind_child("post_layer_norm", std::make_shared<RMSNorm>(runtime, h, cfg.rms_norm_eps, dtype));
    ffw_layer_1_ = bind_child("ffw_layer_1", std::make_shared<Gemma4ClippableLinear>(runtime, h, 4 * h, cfg.use_clipped_linears, dtype));
    ffw_layer_2_ = bind_child("ffw_layer_2", std::make_shared<Gemma4ClippableLinear>(runtime, 4 * h, h, cfg.use_clipped_linears, dtype));
}

Tensor Gemma4AudioFeedForward::forward(Runtime &runtime, const Tensor &hidden_states) const {
    auto x = detail::run_clamp_scalar(runtime, hidden_states, -grad_clip_, grad_clip_);
    x = pre_layer_norm_->forward(runtime, x);
    x = ffw_layer_1_->forward(runtime, x);
    x = detail::run_silu(runtime, x);
    x = ffw_layer_2_->forward(runtime, x);
    x = detail::run_clamp_scalar(runtime, x, -grad_clip_, grad_clip_);
    x = post_layer_norm_->forward(runtime, x);
    x = detail::run_mul_scalar_buf(runtime, x, res_weight_buf_);
    return detail::run_add(runtime, hidden_states, x);
}

Gemma4AudioLightConv1d::Gemma4AudioLightConv1d(Runtime &runtime,
                                               const Gemma4AudioConfig &cfg,
                                               DataType dtype)
    : hidden_size_(cfg.hidden_size),
      kernel_size_(cfg.conv_kernel_size),
      grad_clip_(std::min(cfg.gradient_clipping, dtype_max_val(dtype))) {
    pre_layer_norm_ = bind_child("pre_layer_norm", std::make_shared<RMSNorm>(runtime, hidden_size_, cfg.rms_norm_eps, dtype));
    conv_norm_ = bind_child("conv_norm", std::make_shared<RMSNorm>(runtime, hidden_size_, cfg.rms_norm_eps, dtype));
    linear_start_ = bind_child("linear_start", std::make_shared<Gemma4ClippableLinear>(runtime, hidden_size_, 2 * hidden_size_, cfg.use_clipped_linears, dtype));
    linear_end_ = bind_child("linear_end", std::make_shared<Gemma4ClippableLinear>(runtime, hidden_size_, hidden_size_, cfg.use_clipped_linears, dtype));
    depthwise_conv1d_weight_ = bind_weight("depthwise_conv1d.weight", Weight(runtime, {hidden_size_, 1, kernel_size_}, dtype));
}

Tensor Gemma4AudioLightConv1d::forward(Runtime &runtime, const Tensor &hidden_states) const {
    const size_t t_len = hidden_states->size(0);
    auto x = pre_layer_norm_->forward(runtime, hidden_states);
    x = linear_start_->forward(runtime, x); // [T, 2*H]

    // GLU(x, dim=-1) = a * sigmoid(b)
    auto a = x->narrow({{1, 0, hidden_size_}})->contiguous(runtime);
    auto b = x->narrow({{1, hidden_size_, hidden_size_}})->contiguous(runtime);
    x = detail::run_mul(runtime, a, detail::run_sigmoid(runtime, b));

    // 因果深度可分离 Conv1d（左侧填充 kernel_size - 1）
    auto x_ncl = x->permute({1, 0})->contiguous(runtime)->view({1, hidden_size_, t_len});
    auto x_pad = detail::run_pad(runtime, x_ncl, {static_cast<int64_t>(kernel_size_ - 1), 0}, 0.0);
    auto conv_out = detail::run_conv1d(
        runtime, x_pad, depthwise_conv1d_weight_.tensor(),
        {1}, {0}, {1}, static_cast<int64_t>(hidden_size_));
    x = conv_out->view({hidden_size_, t_len})->permute({1, 0})->contiguous(runtime);

    x = detail::run_clamp_scalar(runtime, x, -grad_clip_, grad_clip_);
    x = conv_norm_->forward(runtime, x);
    x = detail::run_silu(runtime, x);
    x = linear_end_->forward(runtime, x);
    return detail::run_add(runtime, hidden_states, x);
}

Gemma4AudioAttention::Gemma4AudioAttention(Runtime &runtime,
                                           const Gemma4AudioConfig &cfg,
                                           DataType dtype)
    : hidden_size_(cfg.hidden_size),
      num_heads_(cfg.num_attention_heads),
      head_dim_(cfg.hidden_size / cfg.num_attention_heads),
      chunk_size_(cfg.attention_chunk_size),
      max_past_(cfg.attention_context_left > 0 ? cfg.attention_context_left - 1 : 0),
      max_future_(cfg.attention_context_right),
      context_size_(chunk_size_ + max_past_ + max_future_),
      q_scale_(1.0 / (std::sqrt(static_cast<double>(head_dim_)) * std::log(2.0))),
      k_scale_(std::log(1.0 + std::exp(1.0)) / std::log(2.0)),
      softcap_(cfg.attention_logit_cap),
      invalid_logit_(cfg.attention_invalid_logits_value) {
    const bool clip = cfg.use_clipped_linears;
    q_proj_ = bind_child("q_proj", std::make_shared<Gemma4ClippableLinear>(runtime, hidden_size_, hidden_size_, clip, dtype));
    k_proj_ = bind_child("k_proj", std::make_shared<Gemma4ClippableLinear>(runtime, hidden_size_, hidden_size_, clip, dtype));
    v_proj_ = bind_child("v_proj", std::make_shared<Gemma4ClippableLinear>(runtime, hidden_size_, hidden_size_, clip, dtype));
    post_ = bind_child("post", std::make_shared<Gemma4ClippableLinear>(runtime, hidden_size_, hidden_size_, clip, dtype));
    relative_k_proj_ = bind_child("relative_k_proj", std::make_shared<ReplicatedLinear>(runtime, hidden_size_, hidden_size_, false, dtype));
    per_dim_scale_ = bind_weight("per_dim_scale", Weight(runtime, {head_dim_}, dtype));

    // 默认初始化（per_dim_scale=0 -> softplus(0)=log(2)），process_weights_after_loading 会用真实权重刷新
    q_scale_vec_f32_ = detail::make_filled_tensor(runtime, {1, 1, head_dim_}, DataType::kFloat32, q_scale_ * std::log(2.0));
    k_scale_f32_buf_ = detail::make_filled_tensor(runtime, {1}, DataType::kFloat32, k_scale_);
    softcap_inv_f32_buf_ = detail::make_filled_tensor(runtime, {1}, DataType::kFloat32, 1.0 / softcap_);
    softcap_f32_buf_ = detail::make_filled_tensor(runtime, {1}, DataType::kFloat32, softcap_);
}

void Gemma4AudioAttention::process_weights_after_loading(Runtime &runtime, bool pre_transpose) {
    ModelWeights::process_weights_after_loading(runtime, pre_transpose);
    // 严格遵守 4.6 节设备侧初始化红线：全程在目标设备上计算 q_scale * softplus(per_dim_scale)（零 D2H / 零 CPU fallback）
    auto pds_f32 = detail::run_cast(runtime, per_dim_scale_.tensor(), DataType::kFloat32);
    auto sp_f32 = detail::run_softplus(runtime, pds_f32, 1.0, 20.0);
    auto q_scale_buf = detail::make_filled_tensor(runtime, {1}, DataType::kFloat32, q_scale_);
    q_scale_vec_f32_ = detail::run_mul_scalar_buf(runtime, sp_f32, q_scale_buf)->view({1, 1, head_dim_});
}

Tensor Gemma4AudioAttention::forward(Runtime &runtime,
                                     const Tensor &hidden_states,     // [T, H]
                                     const Tensor &pos_embed) const { // [pos_len, H]
    const size_t seq_len = hidden_states->size(0);
    const size_t num_blocks = (seq_len + chunk_size_ - 1) / chunk_size_;
    const size_t pad_q = num_blocks * chunk_size_ - seq_len;
    const auto dev_type = runtime.device().type();

    // 1. Q / K / V 投影并升至 FP32（与 HF Gemma4AudioAttention.forward 完全一致）
    auto q = detail::run_cast(runtime, q_proj_->forward(runtime, hidden_states), DataType::kFloat32)
                 ->view({seq_len, num_heads_, head_dim_});
    auto k = detail::run_cast(runtime, k_proj_->forward(runtime, hidden_states), DataType::kFloat32)
                 ->view({seq_len, num_heads_, head_dim_});
    auto v = detail::run_cast(runtime, v_proj_->forward(runtime, hidden_states), DataType::kFloat32)
                 ->view({seq_len, num_heads_, head_dim_});

    auto q_scale_bcast = q_scale_vec_f32_->as_strided({seq_len, num_heads_, head_dim_}, {0, 0, 1});
    q = detail::run_mul(runtime, q, q_scale_bcast);
    k = detail::run_mul_scalar_buf(runtime, k, k_scale_f32_buf_);

    // 2. 分块 Q: [num_heads, num_blocks, chunk_size, head_dim]
    auto q_pad = (pad_q > 0) ? detail::run_pad(runtime, q, {0, 0, 0, 0, 0, static_cast<int64_t>(pad_q)}, 0.0) : q;
    auto q_blk = q_pad->view({num_blocks, chunk_size_, num_heads_, head_dim_})
                     ->permute({2, 0, 1, 3})
                     ->contiguous(runtime);

    // 3. 滑动窗口上下文提取 K/V: [num_heads, num_blocks, context_size, head_dim]
    const int64_t pad_right_kv = static_cast<int64_t>(max_future_ + chunk_size_ - 1);
    auto k_pad = detail::run_pad(runtime, k, {0, 0, 0, 0, static_cast<int64_t>(max_past_), pad_right_kv}, 0.0);
    auto v_pad = detail::run_pad(runtime, v, {0, 0, 0, 0, static_cast<int64_t>(max_past_), pad_right_kv}, 0.0);

    const ptrdiff_t s_t = static_cast<ptrdiff_t>(num_heads_ * head_dim_);
    const ptrdiff_t s_h = static_cast<ptrdiff_t>(head_dim_);
    auto k_ctx = k_pad->as_strided({num_blocks, context_size_, num_heads_, head_dim_},
                                   {static_cast<ptrdiff_t>(chunk_size_) * s_t, s_t, s_h, 1})
                     ->permute({2, 0, 1, 3})
                     ->contiguous(runtime);
    auto v_ctx = v_pad->as_strided({num_blocks, context_size_, num_heads_, head_dim_},
                                   {static_cast<ptrdiff_t>(chunk_size_) * s_t, s_t, s_h, 1})
                     ->permute({2, 0, 1, 3})
                     ->contiguous(runtime);

    // 4. 内容注意力项 matrix_ac: [num_heads * num_blocks, chunk_size, context_size]
    auto q_3d = q_blk->view({num_heads_ * num_blocks, chunk_size_, head_dim_});
    auto k_t_3d = k_ctx->view({num_heads_ * num_blocks, context_size_, head_dim_})->permute({0, 2, 1});
    auto matrix_ac = detail::run_gemm(runtime, q_3d, k_t_3d, 1.0f);

    // 5. 相对位置项 matrix_bd + _rel_shift
    Tensor pos_mut = pos_embed;
    auto rel_k = detail::run_cast(runtime, relative_k_proj_->forward(runtime, pos_mut), DataType::kFloat32);
    const size_t pos_len = rel_k->size(0);
    auto rel_k_t = rel_k->view({pos_len, num_heads_, head_dim_})->permute({1, 2, 0})->contiguous(runtime); // [H, D, pos_len]
    auto q_flat = q_blk->view({num_heads_, num_blocks * chunk_size_, head_dim_});
    auto matrix_bd = detail::run_gemm(runtime, q_flat, rel_k_t, 1.0f)
                         ->view({num_heads_, num_blocks, chunk_size_, pos_len});

    const int64_t rel_pad = static_cast<int64_t>(context_size_ + 1) - static_cast<int64_t>(pos_len);
    auto bd_pad = detail::run_pad(runtime, matrix_bd, {0, rel_pad}, 0.0);
    auto bd_shifted = bd_pad->view({num_heads_, num_blocks, chunk_size_ * (context_size_ + 1)})
                          ->narrow({{2, 0, chunk_size_ * context_size_}})
                          ->contiguous(runtime)
                          ->view({num_heads_ * num_blocks, chunk_size_, context_size_});

    // 6. Softcap: cap * tanh((ac + bd) / cap)（FP32 MetaX slot 0）
    auto attn = detail::run_add(runtime, matrix_ac, bd_shifted);
    attn = detail::run_mul_scalar_buf(runtime, attn, softcap_inv_f32_buf_);
    attn = detail::run_tanh(runtime, attn);
    attn = detail::run_mul_scalar_buf(runtime, attn, softcap_f32_buf_);

    // 7. 局部滑动窗口与越界掩码（对齐 HF Gemma4AudioModel._convert_4d_mask_to_blocked_5d）
    // HF sliding_window_mask_function uses strict distance bounds. Column j
    // has distance i + max_past - j from query i. A zero right window
    // still allows the current key through the left side of the mask.
    const auto upper = static_cast<int64_t>(max_past_ + std::max<size_t>(1, max_future_));
    auto invalid = detail::make_filled_tensor(runtime, {num_blocks, chunk_size_, context_size_}, DataType::kFloat32, invalid_logit_);
    auto left = Tensor::empty(runtime, invalid->shape(), DataType::kFloat32);
    infinilm::execution::submit<infini::ops::Tril>(
        runtime, RecordingPolicy::DeviceOnly, infini::ops::Tril::DefaultConfig(dev_type),
        invalid, int64_t{0}, left);
    infinilm::execution::submit<infini::ops::Triu>(
        runtime, RecordingPolicy::DeviceOnly, infini::ops::Triu::DefaultConfig(dev_type),
        invalid, upper, invalid);
    auto mask_dev = detail::run_add(runtime, left, invalid);
    auto exclude = [&](const Tensor &slice) {
        infinilm::execution::submit<infini::ops::Fill>(
            runtime, RecordingPolicy::DeviceOnly, infini::ops::Fill::DefaultConfig(dev_type),
            slice, static_cast<double>(invalid_logit_), slice);
    };
    for (size_t b = 0; b < num_blocks; ++b) {
        const size_t start = b * chunk_size_;
        if (start < max_past_) {
            exclude(mask_dev->narrow({{0, b, 1}, {2, 0, max_past_ - start}}));
        }
        const size_t end = seq_len - start + max_past_;
        if (end < context_size_) {
            exclude(mask_dev->narrow({{0, b, 1}, {2, end, context_size_ - end}}));
        }
    }
    if (pad_q != 0) {
        exclude(mask_dev->narrow({{0, num_blocks - 1, 1}, {1, chunk_size_ - pad_q, pad_q}}));
    }
    auto mask_bcast = mask_dev->as_strided(
        {num_heads_, num_blocks, chunk_size_, context_size_},
        {0, static_cast<ptrdiff_t>(chunk_size_ * context_size_), static_cast<ptrdiff_t>(context_size_), 1});
    auto attn_4d = attn->view({num_heads_, num_blocks, chunk_size_, context_size_});
    attn_4d = detail::run_add(runtime, attn_4d, mask_bcast);

    auto attn_3d = attn_4d->view({num_heads_ * num_blocks, chunk_size_, context_size_});
    infinilm::execution::submit<infini::ops::Softmax>(
        runtime, RecordingPolicy::DeviceOnly, infini::ops::Softmax::DefaultConfig(dev_type),
        attn_3d, int64_t{-1}, std::optional<infini::ops::DataType>{}, attn_3d);

    auto v_3d = v_ctx->view({num_heads_ * num_blocks, context_size_, head_dim_});
    auto out_f32 = detail::run_gemm(runtime, attn_3d, v_3d, 1.0f)
                       ->view({num_heads_, num_blocks, chunk_size_, head_dim_})
                       ->permute({1, 2, 0, 3})
                       ->contiguous(runtime)
                       ->view({num_blocks * chunk_size_, hidden_size_})
                       ->narrow({{0, 0, seq_len}})
                       ->contiguous(runtime);
    auto out_cast = detail::run_cast(runtime, out_f32, hidden_states->dtype());
    return post_->forward(runtime, out_cast);
}

Gemma4AudioLayer::Gemma4AudioLayer(Runtime &runtime, const Gemma4AudioConfig &cfg, DataType dtype)
    : grad_clip_(std::min(cfg.gradient_clipping, dtype_max_val(dtype))) {
    const size_t h = cfg.hidden_size;
    feed_forward1_ = bind_child("feed_forward1", std::make_shared<Gemma4AudioFeedForward>(runtime, cfg, dtype));
    feed_forward2_ = bind_child("feed_forward2", std::make_shared<Gemma4AudioFeedForward>(runtime, cfg, dtype));
    self_attn_ = bind_child("self_attn", std::make_shared<Gemma4AudioAttention>(runtime, cfg, dtype));
    lconv1d_ = bind_child("lconv1d", std::make_shared<Gemma4AudioLightConv1d>(runtime, cfg, dtype));
    norm_pre_attn_ = bind_child("norm_pre_attn", std::make_shared<RMSNorm>(runtime, h, cfg.rms_norm_eps, dtype));
    norm_post_attn_ = bind_child("norm_post_attn", std::make_shared<RMSNorm>(runtime, h, cfg.rms_norm_eps, dtype));
    norm_out_ = bind_child("norm_out", std::make_shared<RMSNorm>(runtime, h, cfg.rms_norm_eps, dtype));
}

Tensor Gemma4AudioLayer::forward(Runtime &runtime, const Tensor &hidden_states, const Tensor &pos_embed) const {
    auto h = feed_forward1_->forward(runtime, hidden_states);
    auto residual = h;
    auto x = detail::run_clamp_scalar(runtime, h, -grad_clip_, grad_clip_);
    x = norm_pre_attn_->forward(runtime, x);
    x = self_attn_->forward(runtime, x, pos_embed);
    x = detail::run_clamp_scalar(runtime, x, -grad_clip_, grad_clip_);
    x = norm_post_attn_->forward(runtime, x);
    h = detail::run_add(runtime, residual, x);

    h = lconv1d_->forward(runtime, h);
    h = feed_forward2_->forward(runtime, h);
    h = detail::run_clamp_scalar(runtime, h, -grad_clip_, grad_clip_);
    return norm_out_->forward(runtime, h);
}

Gemma4AudioModel::Gemma4AudioModel(Runtime &runtime,
                                   const Gemma4AudioConfig &cfg,
                                   size_t text_hidden_size,
                                   DataType dtype,
                                   const engine::distributed::RankInfo &)
    : cfg_(cfg), text_hidden_size_(text_hidden_size), dtype_(dtype) {
    if (cfg.subsampling_conv_channels.size() < 2) {
        throw std::invalid_argument("Gemma4AudioModel requires at least 2 subsampling_conv_channels");
    }
    const size_t c0 = cfg.subsampling_conv_channels[0];
    const size_t c1 = cfg.subsampling_conv_channels[1];
    const size_t h = cfg.hidden_size;

    sub_conv0_w_ = bind_weight("subsample_conv_projection.layer0.conv.weight", Weight(runtime, {c0, 1, 3, 3}, dtype));
    sub_norm0_w_ = bind_weight("subsample_conv_projection.layer0.norm.weight", Weight(runtime, {c0}, dtype));
    sub_conv1_w_ = bind_weight("subsample_conv_projection.layer1.conv.weight", Weight(runtime, {c1, c0, 3, 3}, dtype));
    sub_norm1_w_ = bind_weight("subsample_conv_projection.layer1.norm.weight", Weight(runtime, {c1}, dtype));
    input_proj_linear_ = bind_child(
        "subsample_conv_projection.input_proj_linear",
        std::make_shared<ReplicatedLinear>(runtime, (c0 / 4) * c1, h, false, dtype));
    output_proj_ = bind_child(
        "output_proj",
        std::make_shared<ReplicatedLinear>(runtime, h, cfg.output_proj_dims, true, dtype));

    layers_.reserve(cfg.num_hidden_layers);
    for (size_t i = 0; i < cfg.num_hidden_layers; ++i) {
        layers_.push_back(bind_child(
            "layers." + std::to_string(i),
            std::make_shared<Gemma4AudioLayer>(runtime, cfg, dtype)));
    }

    // 预计算正弦相对位置编码（对齐 HF Gemma4AudioRelPositionalEncoding）
    const size_t context_size = cfg.attention_chunk_size + (cfg.attention_context_left > 0 ? cfg.attention_context_left - 1 : 0) + cfg.attention_context_right;
    const size_t pos_len = context_size / 2 + 1;
    const size_t num_ts = h / 2;
    const double log_inc = std::log(10000.0) / static_cast<double>(std::max<size_t>(num_ts - 1, 1));
    std::vector<float> pos_f32(pos_len * h, 0.0f);
    for (size_t p = 0; p < pos_len; ++p) {
        const double pos_id = static_cast<double>(context_size / 2 - p);
        for (size_t j = 0; j < num_ts; ++j) {
            const double inv_ts = std::exp(-static_cast<double>(j) * log_inc);
            const double angle = pos_id * inv_ts;
            pos_f32[p * h + j] = static_cast<float>(std::sin(angle));
            pos_f32[p * h + num_ts + j] = static_cast<float>(std::cos(angle));
        }
    }
    rel_pos_embed_ = detail::copy_f32_to_device(runtime, pos_f32, {pos_len, h}, dtype);
}

Tensor Gemma4AudioModel::forward(Runtime &runtime, const Tensor &audio_features) const {
    if (!cfg_.enabled) {
        throw std::invalid_argument("Gemma4AudioModel::forward called when audio_config is disabled");
    }

    // 规范化输入为 [1, 1, T, M]
    Tensor feat = audio_features;
    if (feat->dtype() != dtype_) {
        feat = detail::run_cast(runtime, feat, dtype_);
    }
    if (feat->ndim() == 2) {
        feat = feat->contiguous(runtime)->view({1, 1, feat->size(0), feat->size(1)});
    } else if (feat->ndim() == 3 && feat->size(0) == 1) {
        feat = feat->contiguous(runtime)->view({1, 1, feat->size(1), feat->size(2)});
    } else {
        throw std::invalid_argument("Gemma4AudioModel: audio_features must have shape [T, M] or [1, T, M]");
    }

    if (!feat->size(2) || !feat->size(3)) {
        throw std::invalid_argument("Gemma4 expected nonempty audio features");
    }

    // 1. SubSample Conv2D Layer 0: Conv2d(3x3, s=2, p=1) -> LayerNorm -> ReLU
    auto x = detail::run_conv2d(runtime, feat, sub_conv0_w_.tensor(), {2, 2}, {1, 1}, {1, 1}, 1);
    x = x->permute({0, 2, 3, 1})->contiguous(runtime);
    x = detail::run_layer_norm(runtime, x, sub_norm0_w_.tensor(), cfg_.rms_norm_eps);
    x = detail::run_relu(runtime, x)->permute({0, 3, 1, 2})->contiguous(runtime);

    // 2. SubSample Conv2D Layer 1: Conv2d(3x3, s=2, p=1) -> LayerNorm -> ReLU
    x = detail::run_conv2d(runtime, x, sub_conv1_w_.tensor(), {2, 2}, {1, 1}, {1, 1}, 1);
    x = x->permute({0, 2, 3, 1})->contiguous(runtime);
    x = detail::run_layer_norm(runtime, x, sub_norm1_w_.tensor(), cfg_.rms_norm_eps);
    x = detail::run_relu(runtime, x);

    const size_t t_out = x->size(1);
    const size_t feat_dim = x->size(2) * x->size(3);
    if (feat_dim != (cfg_.subsampling_conv_channels[0] / 4) * cfg_.subsampling_conv_channels[1]) {
        throw std::invalid_argument("Gemma4 audio feature width does not match the subsampling projection");
    }
    auto h = x->contiguous(runtime)->view({t_out, feat_dim});
    h = input_proj_linear_->forward(runtime, h); // [T_out, H]

    // 3. 12 层 Conformer 编码器
    for (const auto &layer : layers_) {
        h = layer->forward(runtime, h, rel_pos_embed_);
    }

    // 4. 输出线性投影（带 bias）
    return output_proj_->forward(runtime, h);
}

} // namespace infinilm::models::gemma4
