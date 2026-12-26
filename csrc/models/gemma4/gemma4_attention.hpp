#pragma once

// Gemma 4 注意力与公共设备侧算子模块：支持 Hybrid Sliding/Full Attention、p-RoPE、Unified K=V、KV 跨层共享、
// ClippableLinear 与 MultimodalEmbedder（全程驻留目标设备，严禁 operator-level CPU fallback）

#include "../../global_state/global_state.hpp"
#include "../../layers/linear/linear.hpp"
#include "../../layers/normalization/rmsnorm.hpp"
#include "../../weights/weights.hpp"
#include "gemma4_config.hpp"
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace infinilm::models::gemma4 {

namespace detail {

std::vector<int64_t> read_int_tensor_host(infinilm::runtime::Runtime &runtime, const infinilm::runtime::Tensor &t);

// 设备侧基础算子封装（全程驻留目标加速设备，严禁 operator-level CPU fallback）
infinilm::runtime::Tensor make_filled_tensor(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Shape &shape,
    infinilm::runtime::DataType dtype,
    double value);

// 从主机 FP32 数组拷贝至设备并转为目标 dtype
infinilm::runtime::Tensor copy_f32_to_device(
    infinilm::runtime::Runtime &runtime,
    const std::vector<float> &data,
    const infinilm::runtime::Shape &shape,
    infinilm::runtime::DataType target_dtype);

// 预计算 [max_pos, head_dim] 的 [cos, sin] 表（proportional p-RoPE 高位频率置 0，cos=1, sin=0）
infinilm::runtime::Tensor build_cos_sin_cache(
    infinilm::runtime::Runtime &runtime,
    size_t max_pos,
    size_t head_dim,
    const Gemma4RopeParams &rp,
    infinilm::runtime::DataType dtype);

infinilm::runtime::Tensor run_gemm(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &a,
    const infinilm::runtime::Tensor &b,
    float alpha = 1.0f);

bool use_fused_kernels(infinilm::runtime::Runtime &runtime, const infinilm::runtime::Tensor &x);

// Consumes the gate projection, which may be overwritten in place.
infinilm::runtime::Tensor run_gated_gelu(infinilm::runtime::Runtime &runtime, infinilm::runtime::Tensor gate, const infinilm::runtime::Tensor &up);
infinilm::runtime::Tensor run_post_norm(infinilm::runtime::Runtime &runtime, const infinilm::layers::RMSNorm &norm, const infinilm::runtime::Tensor &input, const infinilm::runtime::Tensor &residual, const std::optional<infinilm::runtime::Tensor> &scale = std::nullopt);

infinilm::runtime::Tensor run_gelu_tanh(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &x);

infinilm::runtime::Tensor run_silu(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &x);

infinilm::runtime::Tensor run_sigmoid(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &x);

infinilm::runtime::Tensor run_relu(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &x);

infinilm::runtime::Tensor run_softplus(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &x,
    double beta = 1.0,
    double threshold = 20.0);

infinilm::runtime::Tensor run_tanh(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &x);

infinilm::runtime::Tensor run_cast(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &x,
    infinilm::runtime::DataType target_dtype);

infinilm::runtime::Tensor run_clamp_scalar(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &x,
    std::optional<double> min_val,
    std::optional<double> max_val);

infinilm::runtime::Tensor run_clamp_tensor(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &x,
    const std::optional<infinilm::runtime::Tensor> &min_val,
    const std::optional<infinilm::runtime::Tensor> &max_val);

infinilm::runtime::Tensor run_pad(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &x,
    const std::vector<int64_t> &pad,
    double value = 0.0);

infinilm::runtime::Tensor run_cat(
    infinilm::runtime::Runtime &runtime,
    const std::vector<infinilm::runtime::Tensor> &tensors,
    int64_t dim);

infinilm::runtime::Tensor run_mul(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &a,
    const infinilm::runtime::Tensor &b);

infinilm::runtime::Tensor run_add(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &a,
    const infinilm::runtime::Tensor &b);

infinilm::runtime::Tensor run_mul_scalar_buf(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &x,
    const infinilm::runtime::Tensor &scalar_1);

infinilm::runtime::Tensor run_add_scalar_buf(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &x,
    const infinilm::runtime::Tensor &scalar_1);

infinilm::runtime::Tensor run_rmsnorm_with_weight(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &x,
    const infinilm::runtime::Tensor &weight,
    double eps);

infinilm::runtime::Tensor run_layer_norm(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &x,
    const infinilm::runtime::Tensor &weight,
    double eps);

infinilm::runtime::Tensor run_conv2d(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &input,
    const infinilm::runtime::Tensor &weight,
    const std::vector<int64_t> &stride,
    const std::vector<int64_t> &padding,
    const std::vector<int64_t> &dilation,
    int64_t groups);

infinilm::runtime::Tensor run_conv1d(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &input,
    const infinilm::runtime::Tensor &weight,
    const std::vector<int64_t> &stride,
    const std::vector<int64_t> &padding,
    const std::vector<int64_t> &dilation,
    int64_t groups);

} // namespace detail

// 对齐 HF Gemma4ClippableLinear：统一绑定 *.linear.weight，use_clipped_linears=true 时额外绑定输入/输出裁剪标量
class Gemma4ClippableLinear : public infinilm::weights::ModelWeights {
public:
    Gemma4ClippableLinear(infinilm::runtime::Runtime &runtime,
                          size_t in_features,
                          size_t out_features,
                          bool use_clipped_linears,
                          infinilm::runtime::DataType dtype);

    infinilm::runtime::Tensor forward(
        infinilm::runtime::Runtime &runtime,
        const infinilm::runtime::Tensor &x) const;

private:
    bool use_clipped_{false};
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> linear_;
    infinilm::weights::Weight input_min_;
    infinilm::weights::Weight input_max_;
    infinilm::weights::Weight output_min_;
    infinilm::weights::Weight output_max_;
};

// 对齐 HF Gemma4MultimodalEmbedder：无权重预投影 RMSNorm + embedding_projection 线性层
class Gemma4MultimodalEmbedder : public infinilm::weights::ModelWeights {
public:
    Gemma4MultimodalEmbedder(infinilm::runtime::Runtime &runtime,
                             size_t multimodal_hidden_size,
                             size_t text_hidden_size,
                             double rms_norm_eps,
                             infinilm::runtime::DataType dtype);

    infinilm::runtime::Tensor forward(
        infinilm::runtime::Runtime &runtime,
        const infinilm::runtime::Tensor &inputs_embeds) const;

private:
    double eps_{1e-6};
    infinilm::runtime::Tensor norm_ones_;
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> embedding_projection_;
};

// 单层注意力：对应权重前缀 layers.{i}.self_attn.*
class Gemma4Attention : public infinilm::weights::ModelWeights {
public:
    Gemma4Attention(infinilm::runtime::Runtime &runtime,
                    const Gemma4TextConfig &cfg,
                    size_t layer_idx,
                    infinilm::runtime::DataType dtype,
                    const engine::distributed::RankInfo &rank);

    infinilm::runtime::Tensor forward(
        infinilm::runtime::Runtime &runtime,
        const infinilm::runtime::Tensor &hidden_states,
        const infinilm::runtime::Tensor &pos_ids,
        const infinilm::runtime::Tensor &cos_sin_cache,
        std::unordered_map<std::string, std::pair<infinilm::runtime::Tensor, infinilm::runtime::Tensor>> &shared_kv_states,
        size_t past_len,
        global_state::ForwardContext &forward_context,
        const std::vector<std::pair<size_t, size_t>> *vision_ranges = nullptr) const;

private:
    size_t layer_idx_{0};
    std::string layer_type_;
    bool is_sliding_{true};
    bool is_kv_shared_{false};
    bool k_eq_v_{false};
    bool use_bidir_vision_{false};
    size_t head_dim_{256};
    size_t kv_heads_{1};
    size_t num_heads_{8};
    size_t sliding_window_{512};
    double rms_norm_eps_{1e-6};

    infinilm::runtime::Tensor v_norm_ones_; // 无权重 v_norm（with_scale=False）复用的全 1 设备缓冲区
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> q_proj_;
    std::shared_ptr<infinilm::layers::RMSNorm> q_norm_;
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> k_proj_;
    std::shared_ptr<infinilm::layers::RMSNorm> k_norm_;
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> v_proj_;
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> o_proj_;
};

} // namespace infinilm::models::gemma4
