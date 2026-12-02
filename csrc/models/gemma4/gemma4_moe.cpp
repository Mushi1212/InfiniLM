#include "gemma4_moe.hpp"
#include <stdexcept>
#include <utility>

namespace infinilm::models::gemma4 {

using infinilm::layers::linear::ReplicatedLinear;
using infinilm::runtime::DataType;
using infinilm::runtime::Runtime;
using infinilm::runtime::Tensor;
using infinilm::weights::Weight;

Gemma4Router::Gemma4Router(Runtime &runtime,
                           const Gemma4TextConfig &cfg,
                           DataType dtype) {
    const size_t h = cfg.hidden_size;
    proj_ = bind_child("proj", std::make_shared<ReplicatedLinear>(runtime, h, cfg.num_experts, false, dtype));
    scale_ = bind_weight("scale", Weight(runtime, {h}, dtype));
    per_expert_scale_ = bind_weight("per_expert_scale", Weight(runtime, {cfg.num_experts}, dtype));
}

Gemma4Experts::Gemma4Experts(Runtime &runtime,
                             const Gemma4TextConfig &cfg,
                             DataType dtype) {
    const size_t h = cfg.hidden_size;
    gate_up_proj_ = bind_weight("gate_up_proj", Weight(runtime, {cfg.num_experts, 2 * cfg.moe_intermediate_size, h}, dtype));
    down_proj_ = bind_weight("down_proj", Weight(runtime, {cfg.num_experts, h, cfg.moe_intermediate_size}, dtype));
}

Gemma4MoE::Gemma4MoE(std::shared_ptr<Gemma4Router> router,
                     std::shared_ptr<Gemma4Experts> experts,
                     size_t num_experts,
                     size_t top_k)
    : router_(std::move(router)),
      experts_(std::move(experts)),
      num_experts_(num_experts),
      top_k_(top_k) {}

Tensor Gemma4MoE::forward(Runtime &, const Tensor &) const {
    // 遵循赛题 4.6：算子/路径未实现时显式失败，严禁静默降级或 CPU fallback
    throw std::runtime_error("Gemma4MoE::forward is not implemented yet (planned for M4)");
}

} // namespace infinilm::models::gemma4
