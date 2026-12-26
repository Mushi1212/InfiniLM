#include "gemma4_attention.hpp"
#include "../../execution/submit.hpp"
#include <algorithm>
#include <base/add.h>
#include <base/cast.h>
#include <base/cat.h>
#include <base/causal_window_softmax.h>
#include <base/clamp.h>
#include <base/conv1d.h>
#include <base/conv2d.h>
#include <base/copy.h>
#include <base/fill.h>
#include <base/gelu.h>
#include <base/gelu_tanh_mul.h>
#include <base/gemm.h>
#include <base/layer_norm.h>
#include <base/mul.h>
#include <base/pad.h>
#include <base/relu.h>
#include <base/rms_norm.h>
#include <base/rms_norm_add_mul.h>
#include <base/rms_norm_rotary_embedding.h>
#include <base/rotary_embedding.h>
#include <base/sigmoid.h>
#include <base/silu.h>
#include <base/softmax.h>
#include <base/softplus.h>
#include <base/tanh.h>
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
using infinilm::runtime::Shape;
using infinilm::runtime::Tensor;
using infinilm::weights::Weight;

namespace detail {

// 控制面读取 int64/int32 整数张量（用于占位符边界与 token ID 扫描，严禁用于浮点张量计算）
std::vector<int64_t> read_int_tensor_host(Runtime &runtime, const Tensor &t) {
    if (!t->is_contiguous() || (t->device().type() != Device::Type::kCpu && t->device() != runtime.device())) {
        throw std::invalid_argument("Gemma4 expected contiguous metadata on CPU or the model device");
    }
    const size_t n = t->numel();
    std::vector<int64_t> out(n, 0);
    if (n == 0) {
        return out;
    }
    if (t->dtype() == DataType::kInt64) {
        if (t->device().type() == Device::Type::kCpu) {
            std::memcpy(out.data(), t->data(), n * sizeof(int64_t));
        } else {
            runtime.memcpyD2H(out.data(), t->data(), n * sizeof(int64_t));
            runtime.syncStream();
        }
        return out;
    }
    if (t->dtype() == DataType::kInt32) {
        std::vector<int32_t> tmp(n, 0);
        if (t->device().type() == Device::Type::kCpu) {
            std::memcpy(tmp.data(), t->data(), n * sizeof(int32_t));
        } else {
            runtime.memcpyD2H(tmp.data(), t->data(), n * sizeof(int32_t));
            runtime.syncStream();
        }
        for (size_t i = 0; i < n; ++i) {
            out[i] = static_cast<int64_t>(tmp[i]);
        }
        return out;
    }
    throw std::invalid_argument("Gemma4Model: expected int32/int64 tensor for control-plane metadata");
}

Tensor make_filled_tensor(Runtime &runtime, const Shape &shape, DataType dtype, double value) {
    auto t = Tensor::empty(runtime, shape, dtype);
    infinilm::execution::submit<infini::ops::Fill>(
        runtime, RecordingPolicy::DeviceOnly,
        infini::ops::Fill::DefaultConfig(runtime.device().type()),
        t, value, t);
    return t;
}

Tensor copy_f32_to_device(Runtime &runtime, const std::vector<float> &data,
                          const Shape &shape, DataType target_dtype) {
    auto dev_f32 = Tensor::empty(runtime, shape, DataType::kFloat32);
    const Device cpu_dev(Device::Type::kCpu, 0);
    auto host = Tensor::from_blob(const_cast<float *>(data.data()), shape, DataType::kFloat32, cpu_dev);
    dev_f32->copy_from(runtime, host);
    runtime.syncStream();
    if (target_dtype == DataType::kFloat32) {
        return dev_f32;
    }
    return run_cast(runtime, dev_f32, target_dtype);
}

Tensor build_cos_sin_cache(Runtime &runtime, size_t max_pos, size_t head_dim,
                           const Gemma4RopeParams &rp, DataType dtype) {
    if (max_pos == 0 || head_dim == 0 || head_dim % 2 != 0 || !(rp.rope_theta > 0)
        || !(rp.partial_rotary_factor >= 0 && rp.partial_rotary_factor <= 1)) {
        throw std::invalid_argument("Gemma4 invalid rotary embedding configuration");
    }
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

    // Bound temporary FP32 storage independently of the configured context.
    auto cache = Tensor::empty(runtime, {max_pos, head_dim}, dtype);
    const size_t chunk = std::min<size_t>(8192, max_pos);
    std::vector<float> values(chunk * head_dim);
    for (size_t start = 0; start < max_pos; start += chunk) {
        const size_t rows = std::min(chunk, max_pos - start);
        for (size_t row = 0; row < rows; ++row) {
            for (size_t d = 0; d < half; ++d) {
                const float angle = static_cast<float>(start + row) * inv_freq[d];
                values[row * head_dim + d] = std::cos(angle);
                values[row * head_dim + half + d] = std::sin(angle);
            }
        }
        auto block = copy_f32_to_device(runtime, values, {rows, head_dim}, dtype);
        cache->narrow({{0, start, rows}})->copy_from(runtime, block);
    }
    return cache;
}

Tensor run_gemm(Runtime &runtime, const Tensor &a, const Tensor &b, float alpha) {
    const auto dev_type = runtime.device().type();
    auto out_shape = a->shape();
    out_shape.back() = b->shape().back();
    auto out = Tensor::empty(runtime, out_shape, a->dtype());
    infinilm::execution::submit<infini::ops::Gemm>(
        runtime, RecordingPolicy::DeviceOnly,
        infini::ops::Gemm::DefaultConfig(dev_type),
        a, b, std::optional<Tensor>{}, std::optional<float>{alpha},
        std::optional<float>{0.0f}, std::optional<int>{0}, std::optional<int>{0}, out);
    return out;
}

bool use_fused_kernels(Runtime &runtime, const Tensor &x) {
    const auto type = runtime.device().type();
    return (type == Device::Type::kMetax || type == Device::Type::kNvidia || type == Device::Type::kMars)
        && (x->dtype() == DataType::kBFloat16 || x->dtype() == DataType::kFloat16 || x->dtype() == DataType::kFloat32)
        && x->is_contiguous();
}

Tensor run_gated_gelu(Runtime &runtime, Tensor gate, const Tensor &up) {
    if (!use_fused_kernels(runtime, gate) || !up->is_contiguous() || gate->shape() != up->shape() || gate->dtype() != up->dtype()) {
        return run_mul(runtime, run_gelu_tanh(runtime, gate), up);
    }
    infinilm::execution::submit<infini::ops::GeluTanhMul>(
        runtime, RecordingPolicy::DeviceOnly, infini::ops::GeluTanhMul::DefaultConfig(runtime.device().type()),
        gate, up, gate);
    return gate;
}

Tensor run_post_norm(Runtime &runtime, const RMSNorm &norm, const Tensor &input, const Tensor &residual, const std::optional<Tensor> &scale) {
    if (!use_fused_kernels(runtime, input) || !residual->is_contiguous() || norm.weight()->dtype() != input->dtype()
        || residual->dtype() != input->dtype() || (scale && (*scale)->dtype() != input->dtype())) {
        auto sum = run_add(runtime, residual, norm.forward(runtime, input));
        return scale ? run_mul_scalar_buf(runtime, sum, *scale) : sum;
    }
    auto out = Tensor::empty(runtime, input->shape(), input->dtype());
    infinilm::execution::submit<infini::ops::RmsNormAddMul>(
        runtime, RecordingPolicy::DeviceOnly, infini::ops::RmsNormAddMul::DefaultConfig(runtime.device().type()),
        input, norm.weight(), static_cast<float>(norm.eps()), residual, scale, out);
    return out;
}

Tensor run_gelu_tanh(Runtime &runtime, const Tensor &x) {
    auto out = Tensor::empty(runtime, x->shape(), x->dtype());
    infinilm::execution::submit<infini::ops::Gelu>(
        runtime, infini::ops::Gelu::DefaultConfig(runtime.device().type()),
        x, std::string("tanh"), out);
    return out;
}

Tensor run_silu(Runtime &runtime, const Tensor &x) {
    auto out = Tensor::empty(runtime, x->shape(), x->dtype());
    infinilm::execution::submit<infini::ops::Silu>(
        runtime, RecordingPolicy::DeviceOnly,
        infini::ops::Silu::DefaultConfig(runtime.device().type()),
        x, out);
    return out;
}

Tensor run_sigmoid(Runtime &runtime, const Tensor &x) {
    auto out = Tensor::empty(runtime, x->shape(), x->dtype());
    infinilm::execution::submit<infini::ops::Sigmoid>(
        runtime, RecordingPolicy::DeviceOnly,
        infini::ops::Sigmoid::DefaultConfig(runtime.device().type()),
        x, out);
    return out;
}

Tensor run_relu(Runtime &runtime, const Tensor &x) {
    auto out = Tensor::empty(runtime, x->shape(), x->dtype());
    infinilm::execution::submit<infini::ops::Relu>(
        runtime, RecordingPolicy::DeviceOnly,
        infini::ops::Relu::DefaultConfig(runtime.device().type()),
        x, out);
    return out;
}

Tensor run_softplus(Runtime &runtime, const Tensor &x, double beta, double threshold) {
    auto out = Tensor::empty(runtime, x->shape(), x->dtype());
    infinilm::execution::submit<infini::ops::Softplus>(
        runtime, RecordingPolicy::DeviceOnly,
        infini::ops::Softplus::DefaultConfig(runtime.device().type()),
        x, beta, threshold, out);
    return out;
}

Tensor run_tanh(Runtime &runtime, const Tensor &x) {
    auto out = Tensor::empty(runtime, x->shape(), x->dtype());
    infinilm::execution::submit<infini::ops::Tanh>(
        runtime, RecordingPolicy::DeviceOnly,
        infini::ops::Tanh::DefaultConfig(runtime.device().type()),
        x, out);
    return out;
}

Tensor run_cast(Runtime &runtime, const Tensor &x, DataType target_dtype) {
    if (x->dtype() == target_dtype) {
        return x;
    }
    auto out = Tensor::empty(runtime, x->shape(), target_dtype);
    infinilm::execution::submit<infini::ops::Cast>(
        runtime, RecordingPolicy::DeviceOnly,
        infini::ops::Cast::DefaultConfig(runtime.device().type()),
        x, out);
    return out;
}

Tensor run_clamp_scalar(Runtime &runtime, const Tensor &x,
                        std::optional<double> min_val, std::optional<double> max_val) {
    auto out = Tensor::empty(runtime, x->shape(), x->dtype());
    infinilm::execution::submit<infini::ops::Clamp>(
        runtime, RecordingPolicy::DeviceOnly,
        infini::ops::Clamp::DefaultConfig(runtime.device().type()),
        x, min_val, max_val, out);
    return out;
}

Tensor run_clamp_tensor(Runtime &runtime, const Tensor &x,
                        const std::optional<Tensor> &min_val,
                        const std::optional<Tensor> &max_val) {
    auto out = Tensor::empty(runtime, x->shape(), x->dtype());
    infinilm::execution::submit<infini::ops::Clamp>(
        runtime, RecordingPolicy::DeviceOnly,
        infini::ops::Clamp::DefaultConfig(runtime.device().type()),
        x, min_val, max_val, out);
    return out;
}

Tensor run_pad(Runtime &runtime, const Tensor &x, const std::vector<int64_t> &pad, double value) {
    auto out_shape = x->shape();
    const size_t ndim = out_shape.size();
    const size_t num_pairs = pad.size() / 2;
    for (size_t i = 0; i < num_pairs; ++i) {
        out_shape[ndim - 1 - i] = static_cast<size_t>(
            static_cast<int64_t>(out_shape[ndim - 1 - i]) + pad[2 * i] + pad[2 * i + 1]);
    }
    auto out = Tensor::empty(runtime, out_shape, x->dtype());
    infinilm::execution::submit<infini::ops::Pad>(
        runtime, RecordingPolicy::DeviceOnly,
        infini::ops::Pad::DefaultConfig(runtime.device().type()),
        x, pad, std::string("constant"), std::optional<double>(value), out);
    return out;
}

Tensor run_cat(Runtime &runtime, const std::vector<Tensor> &tensors, int64_t dim) {
    if (tensors.empty()) {
        throw std::invalid_argument("run_cat requires non-empty tensor list");
    }
    const auto ndim = static_cast<int64_t>(tensors[0]->ndim());
    int64_t norm_dim = dim < 0 ? dim + ndim : dim;
    auto out_shape = tensors[0]->shape();
    size_t cat_len = 0;
    for (const auto &t : tensors) {
        cat_len += t->size(static_cast<size_t>(norm_dim));
    }
    out_shape[static_cast<size_t>(norm_dim)] = cat_len;
    auto out = Tensor::empty(runtime, out_shape, tensors[0]->dtype());
    infinilm::execution::submit<infini::ops::Cat>(
        runtime, RecordingPolicy::DeviceOnly,
        infini::ops::Cat::DefaultConfig(runtime.device().type()),
        tensors, norm_dim, out);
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
    auto bcast = scalar_1->as_strided(x->shape(), std::vector<ptrdiff_t>(x->ndim(), 0));
    return run_mul(runtime, x, bcast);
}

Tensor run_add_scalar_buf(Runtime &runtime, const Tensor &x, const Tensor &scalar_1) {
    auto bcast = scalar_1->as_strided(x->shape(), std::vector<ptrdiff_t>(x->ndim(), 0));
    return run_add(runtime, x, bcast);
}

Tensor run_rmsnorm_with_weight(Runtime &runtime, const Tensor &x, const Tensor &weight, double eps) {
    const auto shape = x->shape();
    const size_t last = shape.back();
    const size_t rows = x->numel() / last;
    auto x_2d = x->contiguous(runtime)->view({rows, last});
    auto out_2d = Tensor::empty(runtime, {rows, last}, x->dtype());
    infinilm::execution::submit<infini::ops::RmsNorm>(
        runtime, infini::ops::RmsNorm::DefaultConfig(runtime.device().type()),
        x_2d, weight, static_cast<float>(eps), out_2d);
    return out_2d->view(shape);
}

Tensor run_layer_norm(Runtime &runtime, const Tensor &x, const Tensor &weight, double eps) {
    const auto shape = x->shape();
    const size_t last = shape.back();
    const size_t rows = x->numel() / last;
    auto x_2d = x->contiguous(runtime)->view({rows, last});
    auto out_2d = Tensor::empty(runtime, {rows, last}, x->dtype());
    infinilm::execution::submit<infini::ops::LayerNorm>(
        runtime, RecordingPolicy::DeviceOnly,
        infini::ops::LayerNorm::DefaultConfig(runtime.device().type()),
        x_2d, weight, std::optional<infini::ops::Tensor>{}, static_cast<float>(eps), out_2d);
    return out_2d->view(shape);
}

Tensor run_conv2d(Runtime &runtime, const Tensor &input, const Tensor &weight,
                  const std::vector<int64_t> &stride, const std::vector<int64_t> &padding,
                  const std::vector<int64_t> &dilation, int64_t groups) {
    const size_t n = input->size(0);
    const size_t c_out = weight->size(0);
    const int64_t h_in = static_cast<int64_t>(input->size(2));
    const int64_t w_in = static_cast<int64_t>(input->size(3));
    const int64_t kh = static_cast<int64_t>(weight->size(2));
    const int64_t kw = static_cast<int64_t>(weight->size(3));
    const size_t h_out = static_cast<size_t>((h_in + 2 * padding[0] - dilation[0] * (kh - 1) - 1) / stride[0] + 1);
    const size_t w_out = static_cast<size_t>((w_in + 2 * padding[1] - dilation[1] * (kw - 1) - 1) / stride[1] + 1);
    auto out = Tensor::empty(runtime, {n, c_out, h_out, w_out}, input->dtype());
    infinilm::execution::submit<infini::ops::Conv2d>(
        runtime, RecordingPolicy::DeviceOnly,
        infini::ops::Conv2d::DefaultConfig(runtime.device().type()),
        input, weight, std::optional<infini::ops::Tensor>{}, stride, padding, dilation, groups, out);
    return out;
}

Tensor run_conv1d(Runtime &runtime, const Tensor &input, const Tensor &weight,
                  const std::vector<int64_t> &stride, const std::vector<int64_t> &padding,
                  const std::vector<int64_t> &dilation, int64_t groups) {
    const size_t n = input->size(0);
    const size_t c_out = weight->size(0);
    const int64_t l_in = static_cast<int64_t>(input->size(2));
    const int64_t kl = static_cast<int64_t>(weight->size(2));
    const size_t l_out = static_cast<size_t>((l_in + 2 * padding[0] - dilation[0] * (kl - 1) - 1) / stride[0] + 1);
    auto out = Tensor::empty(runtime, {n, c_out, l_out}, input->dtype());
    infinilm::execution::submit<infini::ops::Conv1d>(
        runtime, RecordingPolicy::DeviceOnly,
        infini::ops::Conv1d::DefaultConfig(runtime.device().type()),
        input, weight, std::optional<infini::ops::Tensor>{}, stride, padding, dilation, groups, out);
    return out;
}

} // namespace detail

Gemma4ClippableLinear::Gemma4ClippableLinear(Runtime &runtime,
                                             size_t in_features,
                                             size_t out_features,
                                             bool use_clipped_linears,
                                             DataType dtype)
    : use_clipped_(use_clipped_linears) {
    linear_ = bind_child("linear", std::make_shared<ReplicatedLinear>(runtime, in_features, out_features, false, dtype));
    if (use_clipped_) {
        input_min_ = bind_weight("input_min", Weight(runtime, {}, dtype));
        input_max_ = bind_weight("input_max", Weight(runtime, {}, dtype));
        output_min_ = bind_weight("output_min", Weight(runtime, {}, dtype));
        output_max_ = bind_weight("output_max", Weight(runtime, {}, dtype));
    }
}

Tensor Gemma4ClippableLinear::forward(Runtime &runtime, const Tensor &x) const {
    Tensor cur = x;
    if (use_clipped_) {
        cur = detail::run_clamp_tensor(runtime, cur, input_min_.tensor(), input_max_.tensor());
    }
    cur = linear_->forward(runtime, cur);
    if (use_clipped_) {
        cur = detail::run_clamp_tensor(runtime, cur, output_min_.tensor(), output_max_.tensor());
    }
    return cur;
}

Gemma4MultimodalEmbedder::Gemma4MultimodalEmbedder(Runtime &runtime,
                                                   size_t multimodal_hidden_size,
                                                   size_t text_hidden_size,
                                                   double rms_norm_eps,
                                                   DataType dtype)
    : eps_(rms_norm_eps) {
    norm_ones_ = detail::make_filled_tensor(runtime, {multimodal_hidden_size}, dtype, 1.0);
    embedding_projection_ = bind_child(
        "embedding_projection",
        std::make_shared<ReplicatedLinear>(runtime, multimodal_hidden_size, text_hidden_size, false, dtype));
}

Tensor Gemma4MultimodalEmbedder::forward(Runtime &runtime, const Tensor &inputs_embeds) const {
    auto normed = detail::run_rmsnorm_with_weight(runtime, inputs_embeds, norm_ones_, eps_);
    return embedding_projection_->forward(runtime, normed);
}

Gemma4Attention::Gemma4Attention(Runtime &runtime,
                                 const Gemma4TextConfig &cfg,
                                 size_t layer_idx,
                                 DataType dtype,
                                 const engine::distributed::RankInfo &)
    : layer_idx_(layer_idx),
      layer_type_(cfg.layer_types[layer_idx]),
      is_sliding_(cfg.is_sliding(layer_idx)),
      is_kv_shared_(cfg.is_kv_shared(layer_idx)),
      k_eq_v_(cfg.layer_k_eq_v(layer_idx)),
      use_bidir_vision_(cfg.use_bidirectional_attention == "vision"),
      head_dim_(cfg.layer_head_dim(layer_idx)),
      kv_heads_(cfg.layer_kv_heads(layer_idx)),
      num_heads_(cfg.num_attention_heads),
      sliding_window_(cfg.sliding_window),
      rms_norm_eps_(cfg.rms_norm_eps) {
    const size_t h = cfg.hidden_size;
    v_norm_ones_ = detail::make_filled_tensor(runtime, {head_dim_}, dtype, 1.0);
    q_proj_ = bind_child("q_proj", std::make_shared<ReplicatedLinear>(runtime, h, num_heads_ * head_dim_, false, dtype));
    q_norm_ = bind_child("q_norm", std::make_shared<RMSNorm>(runtime, head_dim_, rms_norm_eps_, dtype));
    if (!is_kv_shared_) {
        k_proj_ = bind_child("k_proj", std::make_shared<ReplicatedLinear>(runtime, h, kv_heads_ * head_dim_, false, dtype));
        k_norm_ = bind_child("k_norm", std::make_shared<RMSNorm>(runtime, head_dim_, rms_norm_eps_, dtype));
        if (!k_eq_v_) {
            v_proj_ = bind_child("v_proj", std::make_shared<ReplicatedLinear>(runtime, h, kv_heads_ * head_dim_, false, dtype));
        }
    }
    o_proj_ = bind_child("o_proj", std::make_shared<ReplicatedLinear>(runtime, num_heads_ * head_dim_, h, false, dtype));
}

Tensor Gemma4Attention::forward(
    Runtime &runtime,
    const Tensor &hidden_states,
    const Tensor &pos_ids,
    const Tensor &cos_sin_cache,
    std::unordered_map<std::string, std::pair<Tensor, Tensor>> &shared_kv_states,
    size_t past_len,
    global_state::ForwardContext &forward_context,
    const std::vector<std::pair<size_t, size_t>> *vision_ranges) const {
    const size_t bsz = hidden_states->size(0);
    const size_t seq_len = hidden_states->size(1);
    const size_t ng = num_heads_ / kv_heads_;
    const auto dev_type = runtime.device().type();

    // 1. Q 投影、RMSNorm 与位置旋转（滑动层常规 RoPE / 全局层 p-RoPE）
    Tensor x_mut = hidden_states;
    // Q/K use the precomputed NeoX table. V only needs RMSNorm and the layout change.
    auto project_heads = [&](const Tensor &raw, const Tensor &weight, size_t heads, bool rotate) {
        auto input = raw->view({bsz, seq_len, heads, head_dim_});
        if (detail::use_fused_kernels(runtime, input) && head_dim_ % 2 == 0 && weight->dtype() == input->dtype()
            && (!rotate || (pos_ids->is_contiguous() && cos_sin_cache->dtype() == input->dtype()))) {
            auto out = Tensor::empty(runtime, {bsz, heads, seq_len, head_dim_}, input->dtype());
            infinilm::execution::submit<infini::ops::RmsNormRotaryEmbedding>(
                runtime, RecordingPolicy::AllowHostReplay, infini::ops::RmsNormRotaryEmbedding::DefaultConfig(dev_type),
                input, weight, static_cast<float>(rms_norm_eps_),
                rotate ? std::optional<Tensor>{pos_ids} : std::nullopt,
                rotate ? std::optional<Tensor>{cos_sin_cache} : std::nullopt, out);
            return out;
        }
        auto result = detail::run_rmsnorm_with_weight(runtime, input, weight, rms_norm_eps_);
        if (rotate) {
            auto flat = result->view({bsz * seq_len, heads, head_dim_});
            infinilm::execution::submit<infini::ops::RotaryEmbedding>(
                runtime, RecordingPolicy::AllowHostReplay, infini::ops::RotaryEmbedding::DefaultConfig(dev_type),
                pos_ids, flat, std::optional<Tensor>{}, cos_sin_cache, static_cast<int64_t>(head_dim_), true, int64_t{0}, false);
        }
        return result->permute({0, 2, 1, 3})->contiguous(runtime);
    };
    auto q_bhsd = project_heads(q_proj_->forward(runtime, x_mut), q_norm_->weight(), num_heads_, true);

    // 2. K / V 计算、KV 跨层共享与 Static KV Cache 读写
    Tensor k_bhsd, v_bhsd;
    if (is_kv_shared_) {
        auto it = shared_kv_states.find(layer_type_);
        if (it == shared_kv_states.end()) {
            throw std::runtime_error("Gemma4Attention: KV shared layer missing source state for " + layer_type_);
        }
        k_bhsd = it->second.first;
        v_bhsd = it->second.second;
    } else {
        auto k_raw = k_proj_->forward(runtime, x_mut);
        auto v_raw = k_eq_v_ ? k_raw : v_proj_->forward(runtime, x_mut);

        k_bhsd = project_heads(k_raw, k_norm_->weight(), kv_heads_, true);
        v_bhsd = project_heads(v_raw, v_norm_ones_, kv_heads_, false);

        const size_t cache_idx = layer_idx_ * 2;
        if (cache_idx + 1 < forward_context.kv_cache_vec.size()) {
            auto &k_cache = forward_context.kv_cache_vec[cache_idx];
            auto &v_cache = forward_context.kv_cache_vec[cache_idx + 1];
            const size_t full_len = past_len + seq_len;
            const size_t cache_cap = k_cache->size(2);
            if (bsz > k_cache->size(0)) {
                throw std::out_of_range("Gemma4Attention: batch exceeds static KV cache capacity");
            }

            if (is_sliding_) {
                // 滑动层 Ring Buffer（容量 W = min(max_len, sliding_window_)）
                const size_t W = cache_cap;
                auto write_ring = [&](const Tensor &src, Tensor &cache) {
                    const size_t keep = std::min(seq_len, W);
                    const size_t src_off = seq_len - keep;
                    const size_t dst_off = (past_len + src_off) % W;
                    const size_t first_len = std::min(keep, W - dst_off);
                    auto s1 = src->narrow({{2, src_off, first_len}});
                    auto d1 = cache->narrow({{0, 0, bsz}, {2, dst_off, first_len}});
                    infinilm::execution::submit<infini::ops::Copy>(
                        runtime, infini::ops::Copy::DefaultConfig(dev_type), s1, false, d1);
                    if (keep > first_len) {
                        const size_t second_len = keep - first_len;
                        auto s2 = src->narrow({{2, src_off + first_len, second_len}});
                        auto d2 = cache->narrow({{0, 0, bsz}, {2, 0, second_len}});
                        infinilm::execution::submit<infini::ops::Copy>(
                            runtime, infini::ops::Copy::DefaultConfig(dev_type), s2, false, d2);
                    }
                };

                if (past_len == 0) {
                    // 标准 Prefill：写入末尾 min(seq_len, W) 至 Ring Buffer，注意力直接复用连续的 k_bhsd/v_bhsd
                    write_ring(k_bhsd, k_cache);
                    write_ring(v_bhsd, v_cache);
                } else if (seq_len == 1) {
                    // 单步 Decode：写入 slot = past_len % W；注意力对 K/V 排列不变，直接读 [0, min(full_len, W))
                    write_ring(k_bhsd, k_cache);
                    write_ring(v_bhsd, v_cache);
                    const size_t eff_len = std::min(full_len, W);
                    k_bhsd = k_cache->narrow({{0, 0, bsz}, {2, 0, eff_len}})->contiguous(runtime);
                    v_bhsd = v_cache->narrow({{0, 0, bsz}, {2, 0, eff_len}})->contiguous(runtime);
                } else {
                    // 带历史前缀的多 token 增量 Prefill：先按时序拼接历史窗口，再写入新 token
                    const size_t past_keep = std::min(past_len, W);
                    const size_t read_off = (past_len - past_keep) % W;
                    auto assemble_ring = [&](const Tensor &cache, const Tensor &cur) {
                        auto out = Tensor::empty(runtime, {bsz, kv_heads_, past_keep + seq_len, head_dim_}, cur->dtype());
                        const size_t p1 = std::min(past_keep, W - read_off);
                        auto dst1 = out->narrow({{2, 0, p1}});
                        infinilm::execution::submit<infini::ops::Copy>(
                            runtime, infini::ops::Copy::DefaultConfig(dev_type),
                            cache->narrow({{0, 0, bsz}, {2, read_off, p1}}), false, dst1);
                        if (past_keep > p1) {
                            const size_t p2 = past_keep - p1;
                            auto dst2 = out->narrow({{2, p1, p2}});
                            infinilm::execution::submit<infini::ops::Copy>(
                                runtime, infini::ops::Copy::DefaultConfig(dev_type),
                                cache->narrow({{0, 0, bsz}, {2, 0, p2}}), false, dst2);
                        }
                        auto dst_cur = out->narrow({{2, past_keep, seq_len}});
                        infinilm::execution::submit<infini::ops::Copy>(
                            runtime, infini::ops::Copy::DefaultConfig(dev_type), cur, false, dst_cur);
                        return out;
                    };
                    auto k_new = k_bhsd;
                    auto v_new = v_bhsd;
                    k_bhsd = assemble_ring(k_cache, k_new);
                    v_bhsd = assemble_ring(v_cache, v_new);
                    write_ring(k_new, k_cache);
                    write_ring(v_new, v_cache);
                }
            } else {
                // Full 全局注意力层：线性写入 Static KV Cache
                if (full_len > cache_cap) {
                    throw std::out_of_range("Gemma4Attention: sequence length exceeds static KV cache capacity");
                }
                auto k_slot = k_cache->narrow({{0, 0, bsz}, {2, past_len, seq_len}});
                auto v_slot = v_cache->narrow({{0, 0, bsz}, {2, past_len, seq_len}});
                infinilm::execution::submit<infini::ops::Copy>(
                    runtime, infini::ops::Copy::DefaultConfig(dev_type), k_bhsd, false, k_slot);
                infinilm::execution::submit<infini::ops::Copy>(
                    runtime, infini::ops::Copy::DefaultConfig(dev_type), v_bhsd, false, v_slot);
                if (past_len > 0) {
                    // Keep the cache-backed strided [bsz, kv_heads, full_len, head_dim] view.
                    // BlasGemm consumes ldb=head_dim and batch_stride=cache_cap*head_dim directly,
                    // avoiding a contiguous KV readback copy on full-attention decode steps.
                    k_bhsd = k_cache->narrow({{0, 0, bsz}, {2, 0, full_len}});
                    v_bhsd = v_cache->narrow({{0, 0, bsz}, {2, 0, full_len}});
                }
            }
        }
        shared_kv_states[layer_type_] = {k_bhsd, v_bhsd};
    }

    const size_t total_len = k_bhsd->size(2);
    auto K_t = k_bhsd->view({bsz * kv_heads_, total_len, head_dim_})->permute({0, 2, 1});
    auto V = v_bhsd->view({bsz * kv_heads_, total_len, head_dim_});

    // 3. 注意力计算与掩码（长序列 seq_len > 512 自动按 Q_CHUNK=512 分块，将 scores 峰值显存从 256MiB 降至 64MiB）
    auto run_attn_chunk = [&](const Tensor &q_chunk_bhsd, size_t q_start, size_t q_len) {
        auto Q = q_chunk_bhsd->view({bsz * kv_heads_, ng * q_len, head_dim_});
        auto scores = detail::run_gemm(runtime, Q, K_t, 1.0f);
        auto scores_3d = scores->view({bsz * num_heads_, q_len, total_len});

        const size_t past_off = total_len - seq_len;
        const int64_t causal_diag = static_cast<int64_t>(past_off + q_start);
        const bool apply_bidir = is_sliding_ && use_bidir_vision_ && vision_ranges != nullptr && !vision_ranges->empty();
        if (!apply_bidir && detail::use_fused_kernels(runtime, scores_3d)) {
            // Decode already reads the valid cache range, including any ring-buffer wrap.
            const int64_t window = seq_len > 1 && is_sliding_ ? static_cast<int64_t>(sliding_window_) : 0;
            infinilm::execution::submit<infini::ops::CausalWindowSoftmax>(
                runtime, RecordingPolicy::DeviceOnly, infini::ops::CausalWindowSoftmax::DefaultConfig(dev_type),
                scores_3d, causal_diag, window, scores_3d);
        } else {
            if (seq_len > 1) {
                auto mask = detail::make_filled_tensor(runtime, {q_len, total_len}, scores_3d->dtype(),
                                                       -std::numeric_limits<double>::infinity());
                infinilm::execution::submit<infini::ops::Triu>(
                    runtime, RecordingPolicy::DeviceOnly, infini::ops::Triu::DefaultConfig(dev_type),
                    mask, causal_diag + 1, mask);

                if (apply_bidir) {
                    for (const auto &rng : *vision_ranges) {
                        const size_t st = rng.first;
                        const size_t en = std::min(rng.second, seq_len);
                        const size_t r_st = std::max(st, q_start);
                        const size_t r_en = std::min(en, q_start + q_len);
                        if (r_en > r_st && en > st && past_off + en <= total_len) {
                            auto blk = mask->narrow({{0, r_st - q_start, r_en - r_st}, {1, past_off + st, en - st}});
                            infinilm::execution::submit<infini::ops::Fill>(
                                runtime, RecordingPolicy::DeviceOnly, infini::ops::Fill::DefaultConfig(dev_type),
                                blk, 0.0, blk);
                        }
                    }
                } else {
                    infinilm::execution::submit<infini::ops::Tril>(
                        runtime, RecordingPolicy::DeviceOnly, infini::ops::Tril::DefaultConfig(dev_type),
                        scores_3d, causal_diag, scores_3d);
                }
                infinilm::execution::submit<infini::ops::Add>(
                    runtime, RecordingPolicy::DeviceOnly, infini::ops::Add::DefaultConfig(dev_type),
                    scores_3d, mask, scores_3d);

                if (is_sliding_ && total_len > sliding_window_) {
                    const int64_t sw_diag = causal_diag - static_cast<int64_t>(sliding_window_);
                    auto sw_mask = detail::make_filled_tensor(runtime, {q_len, total_len}, scores_3d->dtype(),
                                                              -std::numeric_limits<double>::infinity());
                    infinilm::execution::submit<infini::ops::Tril>(
                        runtime, RecordingPolicy::DeviceOnly, infini::ops::Tril::DefaultConfig(dev_type),
                        sw_mask, sw_diag, sw_mask);
                    if (!apply_bidir) {
                        infinilm::execution::submit<infini::ops::Triu>(
                            runtime, RecordingPolicy::DeviceOnly, infini::ops::Triu::DefaultConfig(dev_type),
                            scores_3d, sw_diag + 1, scores_3d);
                    }
                    infinilm::execution::submit<infini::ops::Add>(
                        runtime, RecordingPolicy::DeviceOnly, infini::ops::Add::DefaultConfig(dev_type),
                        scores_3d, sw_mask, scores_3d);
                }
            }

            infinilm::execution::submit<infini::ops::Softmax>(
                runtime, RecordingPolicy::DeviceOnly, infini::ops::Softmax::DefaultConfig(dev_type),
                scores_3d, int64_t{-1}, std::optional<infini::ops::DataType>{}, scores_3d);
        }

        return detail::run_gemm(runtime, scores, V, 1.0f)->view({bsz, num_heads_, q_len, head_dim_});
    };

    Tensor attn_bhsd;
    constexpr size_t kQueryChunk = 512;
    if (seq_len <= kQueryChunk) {
        attn_bhsd = run_attn_chunk(q_bhsd, 0, seq_len);
    } else {
        attn_bhsd = Tensor::empty(runtime, {bsz, num_heads_, seq_len, head_dim_}, q_bhsd->dtype());
        for (size_t q_start = 0; q_start < seq_len; q_start += kQueryChunk) {
            const size_t q_len = std::min(kQueryChunk, seq_len - q_start);
            auto q_chunk = q_bhsd->narrow({{2, q_start, q_len}})->contiguous(runtime);
            auto out_chunk = run_attn_chunk(q_chunk, q_start, q_len);
            auto dst_chunk = attn_bhsd->narrow({{2, q_start, q_len}});
            infinilm::execution::submit<infini::ops::Copy>(
                runtime, infini::ops::Copy::DefaultConfig(dev_type), out_chunk, false, dst_chunk);
        }
    }

    Tensor attn_out;
    if (seq_len == 1 && attn_bhsd->is_contiguous()) {
        // With seq_len == 1, contiguous [bsz, H, 1, D] and [bsz, 1, H, D] share the
        // same physical element order; view directly without permute/copy.
        attn_out = attn_bhsd->view({bsz, seq_len, num_heads_ * head_dim_});
    } else {
        attn_out = attn_bhsd->permute({0, 2, 1, 3})
                       ->contiguous(runtime)
                       ->view({bsz, seq_len, num_heads_ * head_dim_});
    }
    return o_proj_->forward(runtime, attn_out);
}

} // namespace infinilm::models::gemma4
