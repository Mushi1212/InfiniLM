#pragma once

// Gemma 4 注意力模块：支持 Hybrid Sliding/Full Attention、p-RoPE、Unified K=V 与 KV 跨层共享

#include "../../global_state/global_state.hpp"
#include "../../layers/linear/linear.hpp"
#include "../../layers/normalization/rmsnorm.hpp"
#include "../../weights/weights.hpp"
#include "gemma4_config.hpp"
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>

namespace infinilm::models::gemma4 {

namespace detail {

// 设备侧基础算子封装（全程驻留目标加速设备，严禁 operator-level CPU fallback）
infinilm::runtime::Tensor make_filled_tensor(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Shape &shape,
    infinilm::runtime::DataType dtype,
    double value);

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

infinilm::runtime::Tensor run_gelu_tanh(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &x);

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

} // namespace detail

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
        global_state::ForwardContext &forward_context) const;

private:
    size_t layer_idx_{0};
    std::string layer_type_;
    bool is_sliding_{true};
    bool is_kv_shared_{false};
    bool k_eq_v_{false};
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
