#pragma once

// Gemma 4 MoE 模块（26B-A4B 可选加分项：128 routed experts + 1 shared expert，Top-8 路由）
// 仅在 enable_moe_block=true 时由 Gemma4TextDecoderLayer 实例化，与 Dense 路径严格隔离

#include "../../layers/linear/linear.hpp"
#include "../../weights/weights.hpp"
#include "gemma4_config.hpp"
#include <memory>

namespace infinilm::models::gemma4 {

// 路由子模块：对应权重前缀 layers.{i}.router.*
class Gemma4Router : public infinilm::weights::ModelWeights {
public:
    Gemma4Router(infinilm::runtime::Runtime &runtime,
                 const Gemma4TextConfig &cfg,
                 infinilm::runtime::DataType dtype);

private:
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> proj_;
    infinilm::weights::Weight scale_;
    infinilm::weights::Weight per_expert_scale_;
};

// 专家权重子模块：对应权重前缀 layers.{i}.experts.*
class Gemma4Experts : public infinilm::weights::ModelWeights {
public:
    Gemma4Experts(infinilm::runtime::Runtime &runtime,
                  const Gemma4TextConfig &cfg,
                  infinilm::runtime::DataType dtype);

private:
    infinilm::weights::Weight gate_up_proj_;
    infinilm::weights::Weight down_proj_;
};

// MoE 门面类：持有 router 与 experts 子模块并提供设备侧前向接口（M4 阶段补齐计算内核）
class Gemma4MoE {
public:
    Gemma4MoE(std::shared_ptr<Gemma4Router> router,
              std::shared_ptr<Gemma4Experts> experts,
              size_t num_experts,
              size_t top_k);

    infinilm::runtime::Tensor forward(
        infinilm::runtime::Runtime &runtime,
        const infinilm::runtime::Tensor &hidden_states) const;

private:
    std::shared_ptr<Gemma4Router> router_;
    std::shared_ptr<Gemma4Experts> experts_;
    size_t num_experts_{0};
    size_t top_k_{0};
};

} // namespace infinilm::models::gemma4
