#include "gemma4_vision.hpp"
#include "../../execution/submit.hpp"
#include <base/embedding.h>
#include <base/softmax.h>
#include <cmath>
#include <cstdint>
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

// Within each axis rotate (a, b) to (-b, a). The sine table carries
// the sign so both products round to the model dtype before addition.
Tensor apply_axial_2d_rope(Runtime &runtime, const Tensor &t,
                           const Tensor &cos, const Tensor &signed_sin) {
    const auto dim = t->size(2);
    auto axes = t->view({t->size(0) * t->size(1) * 2, 2, dim / 4});
    auto swapped = detail::run_cat(runtime, {axes->narrow({{1, 1, 1}})->contiguous(runtime), axes->narrow({{1, 0, 1}})->contiguous(runtime)}, 1)->view(t->shape());
    auto broadcast = [&](const Tensor &table) {
        return table->as_strided(t->shape(), {static_cast<ptrdiff_t>(dim), 0, 1});
    };
    return detail::run_add(runtime, detail::run_mul(runtime, t, broadcast(cos)),
                           detail::run_mul(runtime, swapped, broadcast(signed_sin)));
}

} // namespace

Gemma4VisionEncoderLayer::Gemma4VisionEncoderLayer(Runtime &runtime,
                                                   const Gemma4VisionConfig &cfg,
                                                   DataType dtype)
    : num_heads_(cfg.num_attention_heads),
      kv_heads_(cfg.num_key_value_heads > 0 ? cfg.num_key_value_heads : cfg.num_attention_heads),
      head_dim_(cfg.head_dim),
      rms_norm_eps_(cfg.rms_norm_eps) {
    const size_t h = cfg.hidden_size;
    const size_t mid = cfg.intermediate_size;
    const bool clip = cfg.use_clipped_linears;

    v_norm_ones_ = detail::make_filled_tensor(runtime, {head_dim_}, dtype, 1.0);

    input_layernorm_ = bind_child("input_layernorm", std::make_shared<RMSNorm>(runtime, h, rms_norm_eps_, dtype));
    post_attention_layernorm_ = bind_child("post_attention_layernorm", std::make_shared<RMSNorm>(runtime, h, rms_norm_eps_, dtype));
    pre_feedforward_layernorm_ = bind_child("pre_feedforward_layernorm", std::make_shared<RMSNorm>(runtime, h, rms_norm_eps_, dtype));
    post_feedforward_layernorm_ = bind_child("post_feedforward_layernorm", std::make_shared<RMSNorm>(runtime, h, rms_norm_eps_, dtype));

    q_proj_ = bind_child("self_attn.q_proj", std::make_shared<Gemma4ClippableLinear>(runtime, h, num_heads_ * head_dim_, clip, dtype));
    k_proj_ = bind_child("self_attn.k_proj", std::make_shared<Gemma4ClippableLinear>(runtime, h, kv_heads_ * head_dim_, clip, dtype));
    v_proj_ = bind_child("self_attn.v_proj", std::make_shared<Gemma4ClippableLinear>(runtime, h, kv_heads_ * head_dim_, clip, dtype));
    o_proj_ = bind_child("self_attn.o_proj", std::make_shared<Gemma4ClippableLinear>(runtime, num_heads_ * head_dim_, h, clip, dtype));
    q_norm_ = bind_child("self_attn.q_norm", std::make_shared<RMSNorm>(runtime, head_dim_, rms_norm_eps_, dtype));
    k_norm_ = bind_child("self_attn.k_norm", std::make_shared<RMSNorm>(runtime, head_dim_, rms_norm_eps_, dtype));

    gate_proj_ = bind_child("mlp.gate_proj", std::make_shared<Gemma4ClippableLinear>(runtime, h, mid, clip, dtype));
    up_proj_ = bind_child("mlp.up_proj", std::make_shared<Gemma4ClippableLinear>(runtime, h, mid, clip, dtype));
    down_proj_ = bind_child("mlp.down_proj", std::make_shared<Gemma4ClippableLinear>(runtime, mid, h, clip, dtype));
}

Tensor Gemma4VisionEncoderLayer::forward(Runtime &runtime,
                                         const Tensor &hidden_states, // [N, H]
                                         const Tensor &cos, const Tensor &signed_sin) const {
    const size_t n = hidden_states->size(0);
    const size_t ng = num_heads_ / kv_heads_;
    const auto dev_type = runtime.device().type();

    // 1. 双向自注意力（scaling = 1.0，QK-Norm + 无权重 V-Norm + 2D Axial RoPE）
    auto residual = hidden_states;
    auto x = input_layernorm_->forward(runtime, hidden_states);

    auto q = q_proj_->forward(runtime, x)->view({n, num_heads_, head_dim_});
    q = detail::run_rmsnorm_with_weight(runtime, q, q_norm_->weight(), rms_norm_eps_);
    q = apply_axial_2d_rope(runtime, q, cos, signed_sin);

    auto k = k_proj_->forward(runtime, x)->view({n, kv_heads_, head_dim_});
    k = detail::run_rmsnorm_with_weight(runtime, k, k_norm_->weight(), rms_norm_eps_);
    k = apply_axial_2d_rope(runtime, k, cos, signed_sin);

    auto v = v_proj_->forward(runtime, x)->view({n, kv_heads_, head_dim_});
    v = detail::run_rmsnorm_with_weight(runtime, v, v_norm_ones_, rms_norm_eps_);

    auto q_bhsd = q->permute({1, 0, 2})->contiguous(runtime); // [num_heads, N, hd]
    auto k_bhsd = k->permute({1, 0, 2})->contiguous(runtime); // [kv_heads, N, hd]
    auto v_bhsd = v->permute({1, 0, 2})->contiguous(runtime); // [kv_heads, N, hd]

    auto Q = q_bhsd->view({kv_heads_, ng * n, head_dim_});
    auto K_t = k_bhsd->permute({0, 2, 1});
    auto scores = detail::run_gemm(runtime, Q, K_t, 1.0f); // scaling = 1.0
    auto scores_3d = scores->view({num_heads_, n, n});

    infinilm::execution::submit<infini::ops::Softmax>(
        runtime, RecordingPolicy::DeviceOnly, infini::ops::Softmax::DefaultConfig(dev_type),
        scores_3d, int64_t{-1}, std::optional<infini::ops::DataType>{}, scores_3d);

    auto attn_out = detail::run_gemm(runtime, scores, v_bhsd, 1.0f)
                        ->view({num_heads_, n, head_dim_})
                        ->permute({1, 0, 2})
                        ->contiguous(runtime)
                        ->view({n, num_heads_ * head_dim_});
    attn_out = o_proj_->forward(runtime, attn_out);
    auto h = detail::run_post_norm(runtime, *post_attention_layernorm_, attn_out, residual);

    // 2. Vision MLP（gelu_pytorch_tanh 门控）
    auto x_ff = pre_feedforward_layernorm_->forward(runtime, h);
    auto gate = gate_proj_->forward(runtime, x_ff);
    auto gated = detail::run_gated_gelu(runtime, std::move(gate), up_proj_->forward(runtime, x_ff));
    auto mlp_out = down_proj_->forward(runtime, gated);
    return detail::run_post_norm(runtime, *post_feedforward_layernorm_, mlp_out, h);
}

Gemma4VisionModel::Gemma4VisionModel(Runtime &runtime,
                                     const Gemma4VisionConfig &cfg,
                                     size_t text_hidden_size,
                                     DataType dtype,
                                     const engine::distributed::RankInfo &)
    : cfg_(cfg), text_hidden_size_(text_hidden_size), dtype_(dtype) {
    const size_t patch_dim = 3 * cfg.patch_size * cfg.patch_size;
    input_proj_ = bind_child(
        "patch_embedder.input_proj",
        std::make_shared<ReplicatedLinear>(runtime, patch_dim, cfg.hidden_size, false, dtype));
    position_embedding_table_ = bind_weight(
        "patch_embedder.position_embedding_table",
        Weight(runtime, {2, cfg.position_embedding_size, cfg.hidden_size}, dtype));

    if (cfg.standardize) {
        std_bias_ = bind_weight("std_bias", Weight(runtime, {cfg.hidden_size}, dtype));
        std_scale_ = bind_weight("std_scale", Weight(runtime, {cfg.hidden_size}, dtype));
    }

    layers_.reserve(cfg.num_hidden_layers);
    for (size_t i = 0; i < cfg.num_hidden_layers; ++i) {
        layers_.push_back(bind_child(
            "encoder.layers." + std::to_string(i),
            std::make_shared<Gemma4VisionEncoderLayer>(runtime, cfg, dtype)));
    }

    neg_half_buf_ = detail::make_filled_tensor(runtime, {1}, dtype, -0.5);
    two_buf_ = detail::make_filled_tensor(runtime, {1}, dtype, 2.0);
    neg_one_buf_ = detail::make_filled_tensor(runtime, {1}, dtype, -1.0);

    // 预计算 1D Axial RoPE 表（spatial_dim = head_dim / 2，theta = cfg.rope_theta = 100.0）
    Gemma4RopeParams axial_rp;
    axial_rp.rope_type = "default";
    axial_rp.rope_theta = cfg.rope_theta;
    axial_rp.partial_rotary_factor = 1.0;
    const size_t max_grid = cfg.position_embedding_size;
    axial_cos_sin_cache_ = detail::build_cos_sin_cache(runtime, max_grid, cfg.head_dim / 2, axial_rp, dtype);
}

Tensor Gemma4VisionModel::forward(Runtime &runtime,
                                  const Tensor &pixel_values,
                                  const std::optional<std::pair<size_t, size_t>> &tgt_grid_hw) const {
    if (!cfg_.enabled) {
        throw std::runtime_error("Gemma4VisionModel::forward called when vision_config is disabled");
    }

    const size_t P = cfg_.patch_size;
    const size_t patch_dim = 3 * P * P;
    size_t h_p = 0;
    size_t w_p = 0;
    Tensor patches; // [N, 3*P*P]

    // 1. 输入规范化与设备侧 Patchify（对齐 HF convert_image_to_patches: permute(1, 3, 2, 4, 0)）
    if (pixel_values->ndim() == 4) {
        if (pixel_values->size(0) != 1 || pixel_values->size(1) != 3) {
            throw std::invalid_argument("Gemma4VisionModel: 4D pixel_values must have shape [1, 3, H, W]");
        }
        const size_t H = pixel_values->size(2);
        const size_t W = pixel_values->size(3);
        if (H % P != 0 || W % P != 0) {
            throw std::invalid_argument("Gemma4VisionModel: H and W must be divisible by patch_size");
        }
        h_p = H / P;
        w_p = W / P;
        patches = pixel_values->contiguous(runtime)
                      ->view({3, h_p, P, w_p, P})
                      ->permute({1, 3, 2, 4, 0})
                      ->contiguous(runtime)
                      ->view({h_p * w_p, patch_dim});
    } else if (pixel_values->ndim() == 3) {
        if (pixel_values->size(0) == 3) {
            const size_t H = pixel_values->size(1);
            const size_t W = pixel_values->size(2);
            if (H % P != 0 || W % P != 0) {
                throw std::invalid_argument("Gemma4VisionModel: H and W must be divisible by patch_size");
            }
            h_p = H / P;
            w_p = W / P;
            patches = pixel_values->contiguous(runtime)
                          ->view({3, h_p, P, w_p, P})
                          ->permute({1, 3, 2, 4, 0})
                          ->contiguous(runtime)
                          ->view({h_p * w_p, patch_dim});
        } else if (pixel_values->size(0) == 1 && pixel_values->size(2) == patch_dim) {
            const size_t n = pixel_values->size(1);
            patches = pixel_values->contiguous(runtime)->view({n, patch_dim});
            if (tgt_grid_hw.has_value()) {
                h_p = tgt_grid_hw->first;
                w_p = tgt_grid_hw->second;
            } else {
                const size_t side = static_cast<size_t>(std::round(std::sqrt(static_cast<double>(n))));
                h_p = side;
                w_p = n / std::max<size_t>(1, side);
            }
        } else {
            throw std::invalid_argument("Gemma4VisionModel: unsupported 3D pixel_values shape");
        }
    } else if (pixel_values->ndim() == 2 && pixel_values->size(1) == patch_dim) {
        const size_t n = pixel_values->size(0);
        patches = pixel_values->contiguous(runtime);
        if (tgt_grid_hw.has_value()) {
            h_p = tgt_grid_hw->first;
            w_p = tgt_grid_hw->second;
        } else {
            const size_t side = static_cast<size_t>(std::round(std::sqrt(static_cast<double>(n))));
            h_p = side;
            w_p = n / std::max<size_t>(1, side);
        }
    } else {
        throw std::invalid_argument("Gemma4VisionModel: unsupported pixel_values ndim/shape");
    }

    if (!h_p || !w_p || h_p > cfg_.position_embedding_size || w_p > cfg_.position_embedding_size
        || patches->size(0) / h_p != w_p || patches->size(0) % h_p != 0) {
        throw std::invalid_argument("Gemma4 invalid patch grid or position outside the vision table");
    }
    const size_t N = h_p * w_p;
    if (patches->dtype() != dtype_) {
        patches = detail::run_cast(runtime, patches, dtype_);
    }

    // 2. Patch Embedder: 2 * (pixel_values - 0.5) -> input_proj + x_emb + y_emb
    auto scaled_px = detail::run_mul_scalar_buf(
        runtime, detail::run_add_scalar_buf(runtime, patches, neg_half_buf_), two_buf_);
    auto hidden = input_proj_->forward(runtime, scaled_px); // [N, H]

    std::vector<int64_t> x_host(N), y_host(N);
    for (size_t r = 0; r < h_p; ++r) {
        for (size_t c = 0; c < w_p; ++c) {
            x_host[r * w_p + c] = static_cast<int64_t>(c);
            y_host[r * w_p + c] = static_cast<int64_t>(r);
        }
    }
    const Device cpu_dev(Device::Type::kCpu, 0);
    auto x_ids = Tensor::empty(runtime, {N}, DataType::kInt64);
    auto y_ids = Tensor::empty(runtime, {N}, DataType::kInt64);
    x_ids->copy_from(runtime, Tensor::from_blob(x_host.data(), {N}, DataType::kInt64, cpu_dev));
    y_ids->copy_from(runtime, Tensor::from_blob(y_host.data(), {N}, DataType::kInt64, cpu_dev));
    runtime.syncStream();

    auto pos_x_table = position_embedding_table_.tensor()
                           ->narrow({{0, 0, 1}})
                           ->contiguous(runtime)
                           ->view({cfg_.position_embedding_size, cfg_.hidden_size});
    auto pos_y_table = position_embedding_table_.tensor()
                           ->narrow({{0, 1, 1}})
                           ->contiguous(runtime)
                           ->view({cfg_.position_embedding_size, cfg_.hidden_size});

    auto x_emb = Tensor::empty(runtime, {N, cfg_.hidden_size}, dtype_);
    auto y_emb = Tensor::empty(runtime, {N, cfg_.hidden_size}, dtype_);
    const auto dev_type = runtime.device().type();
    infinilm::execution::submit<infini::ops::Embedding>(
        runtime, RecordingPolicy::DeviceOnly, infini::ops::Embedding::DefaultConfig(dev_type),
        x_ids, pos_x_table, x_emb);
    infinilm::execution::submit<infini::ops::Embedding>(
        runtime, RecordingPolicy::DeviceOnly, infini::ops::Embedding::DefaultConfig(dev_type),
        y_ids, pos_y_table, y_emb);
    hidden = detail::run_add(runtime, hidden, detail::run_add(runtime, x_emb, y_emb));

    // Share the two spatial phase tables across all vision layers.
    const size_t quarter = cfg_.head_dim / 4;
    auto phases = [&](const Tensor &ids) {
        auto table = Tensor::empty(runtime, {N, 2 * quarter}, dtype_);
        infinilm::execution::submit<infini::ops::Embedding>(
            runtime, RecordingPolicy::DeviceOnly, infini::ops::Embedding::DefaultConfig(dev_type),
            ids, axial_cos_sin_cache_, table);
        return std::make_pair(table->narrow({{1, 0, quarter}})->contiguous(runtime),
                              table->narrow({{1, quarter, quarter}})->contiguous(runtime));
    };
    auto [cx, sx] = phases(x_ids);
    auto [cy, sy] = phases(y_ids);
    auto cos = detail::run_cat(runtime, {cx, cx, cy, cy}, 1);
    auto signed_sin = detail::run_cat(runtime, {detail::run_mul_scalar_buf(runtime, sx, neg_one_buf_), sx, detail::run_mul_scalar_buf(runtime, sy, neg_one_buf_), sy}, 1);

    // 3. Vision Transformer Encoder Layers
    for (const auto &layer : layers_) {
        hidden = layer->forward(runtime, hidden, cos, signed_sin);
    }

    // 4. Gemma4VisionPooler（FP32 空间 k*k 平均池化 + sqrt(hidden_size) 缩放）
    const size_t k = cfg_.pooling_kernel_size;
    auto hidden_f32 = detail::run_cast(runtime, hidden, DataType::kFloat32);
    const float root_h = std::sqrt(static_cast<float>(cfg_.hidden_size));
    auto pooled_f32 = hidden_f32;
    if (k > 1 && (h_p % k == 0) && (w_p % k == 0)) {
        const size_t out_h = h_p / k;
        const size_t out_w = w_p / k;
        const size_t out_len = out_h * out_w;
        const float w_val = 1.0f / static_cast<float>(k * k);
        // Group patch offsets along K, keeping each output bin in raster order.
        auto patches_by_offset = hidden_f32->view({out_h, k, out_w, k, cfg_.hidden_size})
                                     ->permute({1, 3, 0, 2, 4})
                                     ->contiguous(runtime)
                                     ->view({k * k, out_len * cfg_.hidden_size});
        auto weights = detail::make_filled_tensor(runtime, {1, k * k}, DataType::kFloat32, w_val);
        auto mean = detail::run_gemm(runtime, weights, patches_by_offset, 1.0f)
                        ->view({out_len, cfg_.hidden_size});
        // Gemma4VisionPooler rounds the mean before applying sqrt(hidden_size).
        pooled_f32 = detail::run_cast(runtime, detail::run_cast(runtime, mean, dtype_), DataType::kFloat32);
    }
    auto scale_buf = detail::make_filled_tensor(runtime, {1}, DataType::kFloat32, root_h);
    auto pooled = detail::run_cast(runtime, detail::run_mul_scalar_buf(runtime, pooled_f32, scale_buf), dtype_);

    if (cfg_.standardize) {
        const size_t out_len = pooled->size(0);
        auto neg_bias = detail::run_mul_scalar_buf(runtime, std_bias_.tensor(), neg_one_buf_);
        auto neg_bias_bcast = neg_bias->as_strided({out_len, cfg_.hidden_size}, {0, 1});
        auto scale_bcast = std_scale_.tensor()->as_strided({out_len, cfg_.hidden_size}, {0, 1});
        pooled = detail::run_mul(runtime, detail::run_add(runtime, pooled, neg_bias_bcast), scale_bcast);
    }
    return pooled;
}

} // namespace infinilm::models::gemma4
