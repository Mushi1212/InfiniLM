#pragma once

// Gemma 4 MoE 模块（26B-A4B 可选加分项：128 routed experts + 1 shared expert，Top-8 路由）
// 仅在 enable_moe_block=true 时由 Gemma4TextDecoderLayer 实例化，与 Dense 路径严格隔离

#include "../../layers/linear/linear.hpp"
#include "../../layers/moe/ep/ep_config.hpp"
#include "../../weights/weights.hpp"
#include "gemma4_config.hpp"
#include <memory>

namespace infinilm::models::gemma4 {

// Router 设备侧输出（全部驻留目标设备，严禁 D2H 拷贝）
struct Gemma4RouterOutput {
    infinilm::runtime::Tensor topk_weights; // [num_tokens, top_k] float32（已归一化并乘 per_expert_scale）
    infinilm::runtime::Tensor topk_indices; // [num_tokens, top_k] int32
};

// MoE 中间激活缓冲复用区（避免每步 Decode 反复申请释放临时显存）
struct Gemma4MoEWorkspace {
    size_t capacity_tokens{0};
    infinilm::runtime::Tensor topk_weights_f32;      // [T, K] float32
    infinilm::runtime::Tensor topk_indices_i32;      // [T, K] int32
    infinilm::runtime::Tensor token_expert_indices;  // [T, K] int32
    infinilm::runtime::Tensor expert_scale_gathered; // [T * K, 1] working dtype

    void ensure(infinilm::runtime::Runtime &runtime,
                size_t num_tokens,
                size_t top_k,
                infinilm::runtime::DataType dtype);
};

// 路由子模块：对齐 HF Gemma4TextRouter（无权重 RMSNorm → scale * H^-0.5 → proj → TopkSoftmax → per_expert_scale）
class Gemma4Router : public infinilm::weights::ModelWeights {
public:
    Gemma4Router(infinilm::runtime::Runtime &runtime,
                 const Gemma4TextConfig &cfg,
                 infinilm::runtime::DataType dtype);

    Gemma4RouterOutput forward(
        infinilm::runtime::Runtime &runtime,
        const infinilm::runtime::Tensor &hidden_states,
        Gemma4MoEWorkspace &workspace) const;

private:
    size_t hidden_size_{0};
    size_t num_experts_{0};
    size_t top_k_{0};
    double rms_norm_eps_{1e-6};
    infinilm::runtime::DataType dtype_{infinilm::runtime::DataType::kBFloat16};

    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> proj_;
    infinilm::weights::Weight scale_;
    infinilm::weights::Weight per_expert_scale_;
    infinilm::runtime::Tensor norm_ones_;
    infinilm::runtime::Tensor root_size_inv_buf_;
};

// 专家权重子模块：对应权重前缀 layers.{i}.experts.*（3D 融合张量，预留基础 Expert Parallel 切分元数据）
class Gemma4Experts : public infinilm::weights::ModelWeights {
public:
    Gemma4Experts(infinilm::runtime::Runtime &runtime,
                  const Gemma4TextConfig &cfg,
                  infinilm::runtime::DataType dtype,
                  const infinilm::layers::moe::EPConfig &ep_config = {});

    infinilm::runtime::Tensor forward(
        infinilm::runtime::Runtime &runtime,
        const infinilm::runtime::Tensor &hidden_states,
        const infinilm::runtime::Tensor &topk_indices,
        const infinilm::runtime::Tensor &topk_weights) const;

    size_t ep_rank() const { return ep_rank_; }
    size_t ep_size() const { return ep_size_; }
    size_t expert_offset() const { return expert_offset_; }
    size_t local_num_experts() const { return local_num_experts_; }

private:
    size_t num_experts_{0};
    size_t local_num_experts_{0};
    size_t expert_offset_{0};
    size_t ep_rank_{0};
    size_t ep_size_{1};
    size_t hidden_size_{0};
    size_t moe_intermediate_size_{0};

    infinilm::weights::Weight gate_up_proj_;
    infinilm::weights::Weight down_proj_;
};

// MoE 门面类：持有 router、experts 与可复用 workspace，全程设备侧执行（零 CPU fallback）
class Gemma4MoE {
public:
    Gemma4MoE(std::shared_ptr<Gemma4Router> router,
              std::shared_ptr<Gemma4Experts> experts,
              size_t num_experts,
              size_t top_k);

    // router_input 为注意力残差后未 Norm 的 residual；experts_input 为 pre_feedforward_layernorm_2(residual)
    infinilm::runtime::Tensor forward(
        infinilm::runtime::Runtime &runtime,
        const infinilm::runtime::Tensor &router_input,
        const infinilm::runtime::Tensor &experts_input) const;

private:
    std::shared_ptr<Gemma4Router> router_;
    std::shared_ptr<Gemma4Experts> experts_;
    size_t num_experts_{0};
    size_t top_k_{0};
    mutable Gemma4MoEWorkspace workspace_;
};

} // namespace infinilm::models::gemma4
