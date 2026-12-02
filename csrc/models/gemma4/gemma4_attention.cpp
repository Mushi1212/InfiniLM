#include "gemma4_attention.hpp"
#include "../../execution/submit.hpp"
#include <base/add.h>
#include <base/copy.h>
#include <base/fill.h>
#include <base/gelu.h>
#include <base/gemm.h>
#include <base/mul.h>
#include <base/rms_norm.h>
#include <base/rotary_embedding.h>
#include <base/softmax.h>
#include <base/tril.h>
#include <base/triu.h>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace infinilm::models::gemma4 {

using infinilm::execution::RecordingPolicy;
using infinilm::layers::RMSNorm;
using infinilm::layers::linear::ReplicatedLinear;
using infinilm::runtime::DataType;
using infinilm::runtime::Device;
using infinilm::runtime::Runtime;
using infinilm::runtime::Tensor;

namespace detail {

Tensor make_filled_tensor(Runtime &runtime, const infinilm::runtime::Shape &shape, DataType dtype, double value) {
    auto t = Tensor::empty(runtime, shape, dtype);
    infinilm::execution::submit<infini::ops::Fill>(
        runtime, RecordingPolicy::DeviceOnly,
        infini::ops::Fill::DefaultConfig(runtime.device().type()),
        t, value, t);
    return t;
}

Tensor build_cos_sin_cache(Runtime &runtime, size_t max_pos, size_t head_dim,
                           const Gemma4RopeParams &rp, DataType dtype) {
    const size_t half = head_dim / 2;
    size_t rope_angles = half;
    if (rp.rope_type == "proportional") {
        const size_t rotary_dim = static_cast<size_t>(static_cast<double>(head_dim) * rp.partial_rotary_factor);
        rope_angles = rotary_dim / 2;
    }

    std::vector<float> inv_freq(half, 0.0f);
    for (size_t i = 0; i < rope_angles; ++i) {
        inv_freq[i] = 1.0f / std::pow(static_cast<float>(rp.rope_theta), 2.0f * static_cast<float>(i) / static_cast<float>(head_dim));
    }

    std::vector<float> combined_f32(max_pos * head_dim);
    for (size_t pos = 0; pos < max_pos; ++pos) {
        for (size_t d = 0; d < half; ++d) {
            const float angle = static_cast<float>(pos) * inv_freq[d];
            combined_f32[pos * head_dim + d] = std::cos(angle);
            combined_f32[pos * head_dim + half + d] = std::sin(angle);
        }
    }

    auto dev = Tensor::empty(runtime, {max_pos, head_dim}, dtype);
    const Device cpu_dev(Device::Type::kCpu, 0);
    if (dtype == DataType::kFloat32) {
        auto host = Tensor::from_blob(combined_f32.data(), {max_pos, head_dim}, dtype, cpu_dev);
        dev->copy_from(runtime, host);
    } else if (dtype == DataType::kBFloat16) {
        std::vector<uint16_t> buf(combined_f32.size());
        for (size_t i = 0; i < combined_f32.size(); ++i) {
            uint32_t bits = 0;
            std::memcpy(&bits, &combined_f32[i], sizeof(bits));
            bits += 0x7FFFu + ((bits >> 16) & 1u);
            buf[i] = static_cast<uint16_t>(bits >> 16);
        }
        auto host = Tensor::from_blob(buf.data(), {max_pos, head_dim}, dtype, cpu_dev);
        dev->copy_from(runtime, host);
    } else if (dtype == DataType::kFloat16) {
        std::vector<uint16_t> buf(combined_f32.size());
        for (size_t i = 0; i < combined_f32.size(); ++i) {
            uint32_t x = 0;
            std::memcpy(&x, &combined_f32[i], sizeof(x));
            uint32_t sign = (x >> 16) & 0x8000u;
            int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
            uint32_t mant = (x >> 13) & 0x03FFu;
            if (exp <= 0) {
                buf[i] = static_cast<uint16_t>(sign);
            } else if (exp >= 31) {
                buf[i] = static_cast<uint16_t>(sign | 0x7C00u);
            } else {
                buf[i] = static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | mant);
            }
        }
        auto host = Tensor::from_blob(buf.data(), {max_pos, head_dim}, dtype, cpu_dev);
        dev->copy_from(runtime, host);
    } else {
        throw std::invalid_argument("Gemma4 build_cos_sin_cache: unsupported dtype");
    }
    runtime.syncStream();
    return dev;
}

Tensor run_gemm(Runtime &runtime, const Tensor &a, const Tensor &b, float alpha) {
    auto out_shape = a->shape();
    out_shape.back() = b->size(b->ndim() - 1);
    auto out = Tensor::empty(runtime, out_shape, a->dtype());
    const auto dev_type = runtime.device().type();
    infinilm::execution::submit<infini::ops::Gemm>(
        runtime, RecordingPolicy::DeviceOnly,
        infini::ops::Gemm::DefaultConfig(dev_type),
        a, b, std::optional<Tensor>{}, std::optional<float>{alpha},
        std::optional<float>{0.0f}, std::optional<int>{}, std::optional<int>{}, out);
    return out;
}

Tensor run_gelu_tanh(Runtime &runtime, const Tensor &x) {
    auto out = Tensor::empty(runtime, x->shape(), x->dtype());
    infinilm::execution::submit<infini::ops::Gelu>(
        runtime, infini::ops::Gelu::DefaultConfig(runtime.device().type()),
        x, std::string{"tanh"}, out);
    return out;
}

Tensor run_mul(Runtime &runtime, const Tensor &a, const Tensor &b) {
    auto out = Tensor::empty(runtime, a->shape(), a->dtype());
    infinilm::execution::submit<infini::ops::Mul>(
        runtime, infini::ops::Mul::DefaultConfig(runtime.device().type()),
        a, b, out);
    return out;
}

Tensor run_add(Runtime &runtime, const Tensor &a, const Tensor &b) {
    auto out = Tensor::empty(runtime, a->shape(), a->dtype());
    infinilm::execution::submit<infini::ops::Add>(
        runtime, infini::ops::Add::DefaultConfig(runtime.device().type()),
        a, b, out);
    return out;
}

Tensor run_mul_scalar_buf(Runtime &runtime, const Tensor &x, const Tensor &scalar_1) {
    std::vector<size_t> bshape(x->ndim(), 1);
    auto s_view = scalar_1->view(bshape);
    return run_mul(runtime, x, s_view);
}

Tensor run_add_scalar_buf(Runtime &runtime, const Tensor &x, const Tensor &scalar_1) {
    std::vector<size_t> bshape(x->ndim(), 1);
    auto s_view = scalar_1->view(bshape);
    return run_add(runtime, x, s_view);
}

Tensor run_rmsnorm_with_weight(Runtime &runtime, const Tensor &x, const Tensor &weight, double eps) {
    auto y = Tensor::empty(runtime, x->shape(), x->dtype());
    infinilm::execution::submit<infini::ops::RmsNorm>(
        runtime, infini::ops::RmsNorm::DefaultConfig(runtime.device().type()),
        x, weight, static_cast<float>(eps), y);
    return y;
}

} // namespace detail

Gemma4Attention::Gemma4Attention(Runtime &runtime,
                                 const Gemma4TextConfig &cfg,
                                 size_t layer_idx,
                                 DataType dtype,
                                 const engine::distributed::RankInfo &)
    : layer_idx_(layer_idx),
      layer_type_(cfg.layer_types.at(layer_idx)),
      is_sliding_(cfg.is_sliding(layer_idx)),
      is_kv_shared_(cfg.is_kv_shared(layer_idx)),
      k_eq_v_(cfg.layer_k_eq_v(layer_idx)),
      head_dim_(cfg.layer_head_dim(layer_idx)),
      kv_heads_(cfg.layer_kv_heads(layer_idx)),
      num_heads_(cfg.num_attention_heads),
      sliding_window_(cfg.sliding_window),
      rms_norm_eps_(cfg.rms_norm_eps) {
    const size_t h = cfg.hidden_size;

    v_norm_ones_ = detail::make_filled_tensor(runtime, {head_dim_}, dtype, 1.0);
    q_proj_ = bind_child("q_proj", std::make_shared<ReplicatedLinear>(runtime, h, num_heads_ * head_dim_, cfg.attention_bias, dtype));
    q_norm_ = bind_child("q_norm", std::make_shared<RMSNorm>(runtime, head_dim_, rms_norm_eps_, dtype));
    o_proj_ = bind_child("o_proj", std::make_shared<ReplicatedLinear>(runtime, num_heads_ * head_dim_, h, cfg.attention_bias, dtype));
    if (!is_kv_shared_) {
        k_proj_ = bind_child("k_proj", std::make_shared<ReplicatedLinear>(runtime, h, kv_heads_ * head_dim_, cfg.attention_bias, dtype));
        k_norm_ = bind_child("k_norm", std::make_shared<RMSNorm>(runtime, head_dim_, rms_norm_eps_, dtype));
        if (!k_eq_v_) {
            v_proj_ = bind_child("v_proj", std::make_shared<ReplicatedLinear>(runtime, h, kv_heads_ * head_dim_, cfg.attention_bias, dtype));
        }
    }
}

Tensor Gemma4Attention::forward(
    Runtime &runtime,
    const Tensor &hidden_states,
    const Tensor &pos_ids,
    const Tensor &cos_sin_cache,
    std::unordered_map<std::string, std::pair<Tensor, Tensor>> &shared_kv_states,
    size_t past_len,
    global_state::ForwardContext &forward_context) const {
    const size_t bsz = hidden_states->size(0);
    const size_t seq_len = hidden_states->size(1);
    const size_t ng = num_heads_ / kv_heads_;
    const auto dev_type = runtime.device().type();

    auto x = hidden_states;
    auto q = q_proj_->forward(runtime, x)->view({bsz * seq_len * num_heads_, head_dim_});
    q = q_norm_->forward(runtime, q);
    auto q_flat = q->view({bsz * seq_len, num_heads_, head_dim_});
    infinilm::execution::submit<infini::ops::RotaryEmbedding>(
        runtime, RecordingPolicy::AllowHostReplay,
        infini::ops::RotaryEmbedding::DefaultConfig(dev_type),
        pos_ids, q_flat, std::optional<Tensor>{}, cos_sin_cache,
        static_cast<int64_t>(head_dim_), true, int64_t{0}, false);
    auto q_bhsd = q_flat->view({bsz, seq_len, num_heads_, head_dim_})->permute({0, 2, 1, 3})->contiguous(runtime);

    Tensor k_bhsd;
    Tensor v_bhsd;
    if (is_kv_shared_) {
        auto it = shared_kv_states.find(layer_type_);
        if (it == shared_kv_states.end()) {
            throw std::runtime_error("Gemma4Attention: missing shared KV state for " + layer_type_);
        }
        k_bhsd = it->second.first;
        v_bhsd = it->second.second;
    } else {
        auto k_raw = k_proj_->forward(runtime, x)->view({bsz * seq_len * kv_heads_, head_dim_});
        auto v_raw = k_eq_v_ ? k_raw : v_proj_->forward(runtime, x)->view({bsz * seq_len * kv_heads_, head_dim_});

        auto k_normed = k_norm_->forward(runtime, k_raw)->view({bsz * seq_len, kv_heads_, head_dim_});
        infinilm::execution::submit<infini::ops::RotaryEmbedding>(
            runtime, RecordingPolicy::AllowHostReplay,
            infini::ops::RotaryEmbedding::DefaultConfig(dev_type),
            pos_ids, k_normed, std::optional<Tensor>{}, cos_sin_cache,
            static_cast<int64_t>(head_dim_), true, int64_t{0}, false);
        k_bhsd = k_normed->view({bsz, seq_len, kv_heads_, head_dim_})->permute({0, 2, 1, 3})->contiguous(runtime);

        auto v_normed = detail::run_rmsnorm_with_weight(runtime, v_raw, v_norm_ones_, rms_norm_eps_);
        v_bhsd = v_normed->view({bsz, seq_len, kv_heads_, head_dim_})->permute({0, 2, 1, 3})->contiguous(runtime);

        // 若已通过 reset_cache 分配异构 KV Cache，则执行设备侧写入并按需切片历史上下文（0 CPU fallback）
        if (2 * layer_idx_ + 1 < forward_context.kv_cache_vec.size()) {
            auto &k_cache = forward_context.kv_cache_vec[2 * layer_idx_];
            auto &v_cache = forward_context.kv_cache_vec[2 * layer_idx_ + 1];
            const size_t full_len = past_len + seq_len;
            if (bsz > k_cache->size(0) || full_len > k_cache->size(2)) {
                throw std::out_of_range("Gemma4Attention: sequence length or batch exceeds static KV cache capacity");
            }

            auto k_slot = k_cache->narrow({{0, 0, bsz}, {2, past_len, seq_len}});
            auto v_slot = v_cache->narrow({{0, 0, bsz}, {2, past_len, seq_len}});
            infinilm::execution::submit<infini::ops::Copy>(
                runtime, infini::ops::Copy::DefaultConfig(dev_type), k_bhsd, false, k_slot);
            infinilm::execution::submit<infini::ops::Copy>(
                runtime, infini::ops::Copy::DefaultConfig(dev_type), v_bhsd, false, v_slot);

            // Decode(seq_len==1) 且 Sliding 层超出窗口时直接切片最近 sliding_window_ 个 token，省去无效计算
            size_t start_pos = 0;
            size_t win_len = full_len;
            if (seq_len == 1 && is_sliding_ && full_len > sliding_window_) {
                start_pos = full_len - sliding_window_;
                win_len = sliding_window_;
            }
            k_bhsd = k_cache->narrow({{0, 0, bsz}, {2, start_pos, win_len}})->contiguous(runtime);
            v_bhsd = v_cache->narrow({{0, 0, bsz}, {2, start_pos, win_len}})->contiguous(runtime);
        }
        shared_kv_states[layer_type_] = {k_bhsd, v_bhsd};
    }

    const size_t total_len = k_bhsd->size(2);
    // GQA 布局重组：[bsz * kv_heads, ng * seq_len, head_dim] x [bsz * kv_heads, head_dim, total_len]
    auto Q = q_bhsd->view({bsz * kv_heads_, ng * seq_len, head_dim_});
    auto K_t = k_bhsd->view({bsz * kv_heads_, total_len, head_dim_})->permute({0, 2, 1});
    auto V = v_bhsd->view({bsz * kv_heads_, total_len, head_dim_});

    auto scores = detail::run_gemm(runtime, Q, K_t, 1.0f); // Gemma 4 scaling = 1.0
    auto scores_3d = scores->view({bsz * num_heads_, seq_len, total_len});

    // 因果掩码 + 滑动窗口掩码（Prefill / Chunked Prefill 生效；Decode 阶段已按窗口切片无需掩码）
    if (seq_len > 1) {
        const auto rows = static_cast<int64_t>(seq_len);
        const auto cols = static_cast<int64_t>(total_len);
        auto mask = detail::make_filled_tensor(runtime, {seq_len, total_len}, scores_3d->dtype(),
                                               -std::numeric_limits<double>::infinity());
        infinilm::execution::submit<infini::ops::Triu>(
            runtime, RecordingPolicy::DeviceOnly, infini::ops::Triu::DefaultConfig(dev_type),
            mask, cols - rows + 1, mask);
        infinilm::execution::submit<infini::ops::Tril>(
            runtime, RecordingPolicy::DeviceOnly, infini::ops::Tril::DefaultConfig(dev_type),
            scores_3d, cols - rows, scores_3d);
        infinilm::execution::submit<infini::ops::Add>(
            runtime, RecordingPolicy::DeviceOnly, infini::ops::Add::DefaultConfig(dev_type),
            scores_3d, mask, scores_3d);

        if (is_sliding_ && total_len > sliding_window_) {
            const int64_t sw_diag = cols - rows - static_cast<int64_t>(sliding_window_);
            auto sw_mask = detail::make_filled_tensor(runtime, {seq_len, total_len}, scores_3d->dtype(),
                                                      -std::numeric_limits<double>::infinity());
            infinilm::execution::submit<infini::ops::Tril>(
                runtime, RecordingPolicy::DeviceOnly, infini::ops::Tril::DefaultConfig(dev_type),
                sw_mask, sw_diag, sw_mask);
            infinilm::execution::submit<infini::ops::Triu>(
                runtime, RecordingPolicy::DeviceOnly, infini::ops::Triu::DefaultConfig(dev_type),
                scores_3d, sw_diag + 1, scores_3d);
            infinilm::execution::submit<infini::ops::Add>(
                runtime, RecordingPolicy::DeviceOnly, infini::ops::Add::DefaultConfig(dev_type),
                scores_3d, sw_mask, scores_3d);
        }
    }

    infinilm::execution::submit<infini::ops::Softmax>(
        runtime, RecordingPolicy::DeviceOnly, infini::ops::Softmax::DefaultConfig(dev_type),
        scores_3d, int64_t{-1}, std::optional<infini::ops::DataType>{}, scores_3d);

    auto attn_out = detail::run_gemm(runtime, scores, V, 1.0f)
                        ->view({bsz, num_heads_, seq_len, head_dim_})
                        ->permute({0, 2, 1, 3})
                        ->contiguous(runtime)
                        ->view({bsz, seq_len, num_heads_ * head_dim_});
    return o_proj_->forward(runtime, attn_out);
}

} // namespace infinilm::models::gemma4
