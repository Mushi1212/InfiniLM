#include "gemma4_moe.hpp"
#include "../../execution/submit.hpp"
#include "gemma4_attention.hpp"
#include <base/embedding.h>
#include <base/moe_align_block_size.h>
#include <base/moe_fused_dense.h>
#include <base/rms_norm_mul.h>
#include <base/topk_softmax.h>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace infinilm::models::gemma4 {

using infinilm::execution::RecordingPolicy;
using infinilm::layers::linear::ReplicatedLinear;
using infinilm::layers::moe::EPConfig;
using infinilm::runtime::DataType;
using infinilm::runtime::Runtime;
using infinilm::runtime::Tensor;
using infinilm::weights::Weight;

void Gemma4MoEWorkspace::ensure(Runtime &runtime, size_t num_tokens, size_t top_k, DataType dtype) {
    if (capacity_tokens >= num_tokens && topk_weights_f32 && topk_indices_i32 && token_expert_indices && expert_scale_gathered) {
        return;
    }
    capacity_tokens = num_tokens;
    topk_weights_f32 = Tensor::empty(runtime, {num_tokens, top_k}, DataType::kFloat32);
    topk_indices_i32 = Tensor::empty(runtime, {num_tokens, top_k}, DataType::kInt32);
    token_expert_indices = Tensor::empty(runtime, {num_tokens, top_k}, DataType::kInt32);
    expert_scale_gathered = Tensor::empty(runtime, {num_tokens * top_k, 1}, dtype);
}

Gemma4Router::Gemma4Router(Runtime &runtime,
                           const Gemma4TextConfig &cfg,
                           DataType dtype)
    : hidden_size_(cfg.hidden_size),
      num_experts_(cfg.num_experts),
      top_k_(cfg.top_k_experts),
      rms_norm_eps_(cfg.rms_norm_eps),
      dtype_(dtype) {
    proj_ = bind_child("proj", std::make_shared<ReplicatedLinear>(runtime, hidden_size_, num_experts_, false, dtype));
    scale_ = bind_weight("scale", Weight(runtime, {hidden_size_}, dtype));
    per_expert_scale_ = bind_weight("per_expert_scale", Weight(runtime, {num_experts_}, dtype));
    norm_ones_ = detail::make_filled_tensor(runtime, {hidden_size_}, dtype, 1.0);
    root_size_inv_buf_ = detail::make_filled_tensor(
        runtime, {1}, dtype, 1.0 / std::sqrt(static_cast<double>(hidden_size_)));
}

// 全设备侧路由前向（严格对齐 HF Gemma4TextRouter，零 D2H / 零 CPU fallback）：
//   1. 无权重 RMSNorm(hidden_states, eps)
//   2. 逐元素乘 router.scale * (hidden_size ** -0.5)
//   3. router.proj 线性投影 → [T, E]
//   4. TopkSoftmax（FP32 softmax + Top-K + renormalize=true，对齐 vLLM _moe_C::topk_softmax）
//   5. 归一化权重乘 per_expert_scale[topk_indices]（设备侧 Embedding 查表）
Gemma4RouterOutput Gemma4Router::forward(Runtime &runtime,
                                         const Tensor &hidden_states,
                                         Gemma4MoEWorkspace &workspace) const {
    const size_t num_tokens = hidden_states->size(0);
    const auto dev_type = runtime.device().type();

    Tensor scaled;
    if (detail::use_fused_kernels(runtime, hidden_states) && hidden_states->dtype() == dtype_) {
        scaled = Tensor::empty(runtime, hidden_states->shape(), dtype_);
        infinilm::execution::submit<infini::ops::RmsNormMul>(runtime, RecordingPolicy::DeviceOnly,
                                                             infini::ops::RmsNormMul::DefaultConfig(dev_type), hidden_states, static_cast<float>(rms_norm_eps_), scale_.tensor(), root_size_inv_buf_, scaled);
    } else {
        auto normed = detail::run_rmsnorm_with_weight(runtime, hidden_states, norm_ones_, rms_norm_eps_);
        auto scale_bcast = scale_.tensor()->as_strided({num_tokens, hidden_size_}, {0, 1});
        scaled = detail::run_mul(runtime, normed, scale_bcast);
        scaled = detail::run_mul_scalar_buf(runtime, scaled, root_size_inv_buf_);
    }

    auto expert_scores = proj_->forward(runtime, scaled); // [T, E]

    workspace.ensure(runtime, num_tokens, top_k_, dtype_);
    auto topk_weights = workspace.topk_weights_f32->narrow({{0, 0, num_tokens}})->contiguous(runtime);
    auto topk_indices = workspace.topk_indices_i32->narrow({{0, 0, num_tokens}})->contiguous(runtime);
    auto token_expert_indices = workspace.token_expert_indices->narrow({{0, 0, num_tokens}})->contiguous(runtime);

    infinilm::execution::submit<infini::ops::TopkSoftmax>(
        runtime, RecordingPolicy::DeviceOnly,
        infini::ops::TopkSoftmax::DefaultConfig(dev_type),
        expert_scores, std::optional<Tensor>{}, std::optional<Tensor>{},
        true /* renormalize */, topk_weights, topk_indices, token_expert_indices);

    // 乘以 per_expert_scale[topk_indices]（Embedding 原生支持 int32 索引，无需 Cast int32->int64）
    auto idx_flat_i32 = topk_indices->view({num_tokens * top_k_});
    auto scale_table = per_expert_scale_.tensor()->view({num_experts_, 1});
    auto gathered = workspace.expert_scale_gathered->narrow({{0, 0, num_tokens * top_k_}})->contiguous(runtime);
    infinilm::execution::submit<infini::ops::Embedding>(
        runtime, RecordingPolicy::DeviceOnly,
        infini::ops::Embedding::DefaultConfig(dev_type),
        idx_flat_i32, scale_table, gathered);

    auto gathered_f32 = detail::run_cast(runtime, gathered->view({num_tokens, top_k_}), DataType::kFloat32);
    topk_weights = detail::run_mul(runtime, topk_weights, gathered_f32);
    return {topk_weights, topk_indices};
}

Gemma4Experts::Gemma4Experts(Runtime &runtime,
                             const Gemma4TextConfig &cfg,
                             DataType dtype,
                             const EPConfig &ep_config)
    : num_experts_(cfg.num_experts),
      hidden_size_(cfg.hidden_size),
      moe_intermediate_size_(cfg.moe_intermediate_size) {
    ep_size_ = (ep_config.ep_size > 0) ? static_cast<size_t>(ep_config.ep_size) : 1;
    ep_rank_ = ep_config.ep_rank;
    if (num_experts_ % ep_size_ != 0) {
        throw std::invalid_argument("Gemma4Experts: num_experts must be divisible by ep_size");
    }
    local_num_experts_ = num_experts_ / ep_size_;
    expert_offset_ = ep_rank_ * local_num_experts_;

    gate_up_proj_ = bind_weight(
        "gate_up_proj", Weight(runtime, {local_num_experts_, 2 * moe_intermediate_size_, hidden_size_}, dtype));
    down_proj_ = bind_weight(
        "down_proj", Weight(runtime, {local_num_experts_, hidden_size_, moe_intermediate_size_}, dtype));
}

Tensor Gemma4Experts::forward(Runtime &runtime,
                              const Tensor &hidden_states,
                              const Tensor &topk_indices,
                              const Tensor &topk_weights) const {
    const auto dev_type = runtime.device().type();
    const size_t num_tokens = hidden_states->size(0);
    const size_t top_k = topk_indices->size(1);
    const size_t pairs = num_tokens * top_k;
    constexpr size_t kBlockSize = 16;
    const size_t max_padded = pairs < local_num_experts_
                                ? pairs * kBlockSize
                                : pairs + local_num_experts_ * (kBlockSize - 1);
    const size_t max_blocks = (max_padded + kBlockSize - 1) / kBlockSize;

    auto sorted_token_ids = Tensor::empty(runtime, {max_padded}, DataType::kInt32);
    auto expert_ids = Tensor::empty(runtime, {max_blocks}, DataType::kInt32);
    auto num_tokens_post_pad = Tensor::empty(runtime, {1}, DataType::kInt32);
    auto output = Tensor::empty(runtime, hidden_states->shape(), hidden_states->dtype());

    infinilm::execution::submit<infini::ops::MoeAlignBlockSize>(
        runtime, RecordingPolicy::DeviceOnly,
        infini::ops::MoeAlignBlockSize::DefaultConfig(dev_type),
        topk_indices, std::optional<Tensor>{},
        static_cast<int64_t>(local_num_experts_),
        static_cast<int64_t>(kBlockSize),
        sorted_token_ids, expert_ids, num_tokens_post_pad);

    infinilm::execution::submit<infini::ops::MoeFusedDense>(
        runtime, RecordingPolicy::DeviceOnly,
        infini::ops::MoeFusedDense::DefaultConfig(dev_type),
        output, hidden_states, gate_up_proj_.tensor(), down_proj_.tensor(),
        topk_weights, topk_indices, sorted_token_ids, expert_ids,
        num_tokens_post_pad, kBlockSize,
        std::optional<Tensor>{}, std::optional<Tensor>{},
        std::string("gelu_pytorch_tanh"));
    return output;
}

Gemma4MoE::Gemma4MoE(std::shared_ptr<Gemma4Router> router,
                     std::shared_ptr<Gemma4Experts> experts,
                     size_t num_experts,
                     size_t top_k)
    : router_(std::move(router)),
      experts_(std::move(experts)),
      num_experts_(num_experts),
      top_k_(top_k) {}

Tensor Gemma4MoE::forward(Runtime &runtime,
                          const Tensor &router_input,
                          const Tensor &experts_input) const {
    const auto orig_shape = router_input->shape();
    const size_t h = orig_shape.back();
    const size_t num_tokens = router_input->numel() / h;
    auto router_flat = router_input->contiguous(runtime)->view({num_tokens, h});
    auto experts_flat = experts_input->contiguous(runtime)->view({num_tokens, h});

    auto routed = router_->forward(runtime, router_flat, workspace_);
    auto out_flat = experts_->forward(runtime, experts_flat, routed.topk_indices, routed.topk_weights);
    return out_flat->view(orig_shape);
}

} // namespace infinilm::models::gemma4
