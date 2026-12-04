#include "gemma4_text.hpp"
#include "../../execution/submit.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <operator.h>
#include <optional>
#include <stdexcept>
#include <vector>

namespace infinilm::models::gemma4 {

using infinilm::layers::Embedding;
using infinilm::layers::RMSNorm;
using infinilm::layers::linear::ReplicatedLinear;
using infinilm::runtime::DataType;
using infinilm::runtime::Device;
using infinilm::runtime::Runtime;
using infinilm::runtime::Tensor;
using infinilm::weights::Weight;

namespace {

// 控制面读取单个历史序列长度标量（用于 RoPE 位置偏移与 KV Cache 写入槽位索引）
size_t read_past_len(Runtime &runtime, const std::optional<Tensor> &past_seq_lens) {
    if (!past_seq_lens.has_value()) {
        return 0;
    }
    const auto &t = past_seq_lens.value();
    if (t->numel() == 0) {
        return 0;
    }
    if (t->dtype() == DataType::kInt32) {
        int32_t val = 0;
        if (t->device().type() == Device::Type::kCpu) {
            std::memcpy(&val, t->data(), sizeof(val));
        } else if (t->device() == runtime.device()) {
            runtime.memcpyD2H(&val, t->data(), sizeof(val));
        } else {
            throw std::invalid_argument("Gemma4TextModel: past_sequence_lengths on unexpected device");
        }
        return val > 0 ? static_cast<size_t>(val) : 0;
    }
    if (t->dtype() == DataType::kInt64) {
        int64_t val = 0;
        if (t->device().type() == Device::Type::kCpu) {
            std::memcpy(&val, t->data(), sizeof(val));
        } else if (t->device() == runtime.device()) {
            runtime.memcpyD2H(&val, t->data(), sizeof(val));
        } else {
            throw std::invalid_argument("Gemma4TextModel: past_sequence_lengths on unexpected device");
        }
        return val > 0 ? static_cast<size_t>(val) : 0;
    }
    throw std::invalid_argument("Gemma4TextModel: unsupported past_sequence_lengths dtype");
}

} // namespace

Gemma4TextDecoderLayer::Gemma4TextDecoderLayer(Runtime &runtime,
                                               const Gemma4TextConfig &cfg,
                                               size_t layer_idx,
                                               DataType dtype,
                                               const engine::distributed::RankInfo &rank)
    : enable_ple_(cfg.hidden_size_per_layer_input > 0),
      enable_moe_(cfg.enable_moe_block) {
    const size_t h = cfg.hidden_size;
    const size_t mid = cfg.layer_intermediate_size(layer_idx);
    const double eps = cfg.rms_norm_eps;

    layer_scalar_ = bind_weight("layer_scalar", Weight(runtime, {1}, dtype));
    input_layernorm_ = bind_child("input_layernorm", std::make_shared<RMSNorm>(runtime, h, eps, dtype));
    post_attention_layernorm_ = bind_child("post_attention_layernorm", std::make_shared<RMSNorm>(runtime, h, eps, dtype));
    pre_feedforward_layernorm_ = bind_child("pre_feedforward_layernorm", std::make_shared<RMSNorm>(runtime, h, eps, dtype));
    post_feedforward_layernorm_ = bind_child("post_feedforward_layernorm", std::make_shared<RMSNorm>(runtime, h, eps, dtype));

    self_attn_ = bind_child("self_attn", std::make_shared<Gemma4Attention>(runtime, cfg, layer_idx, dtype, rank));

    gate_proj_ = bind_child("mlp.gate_proj", std::make_shared<ReplicatedLinear>(runtime, h, mid, false, dtype));
    up_proj_ = bind_child("mlp.up_proj", std::make_shared<ReplicatedLinear>(runtime, h, mid, false, dtype));
    down_proj_ = bind_child("mlp.down_proj", std::make_shared<ReplicatedLinear>(runtime, mid, h, false, dtype));

    if (enable_ple_) {
        const size_t ple_dim = cfg.hidden_size_per_layer_input;
        per_layer_input_gate_ = bind_child("per_layer_input_gate", std::make_shared<ReplicatedLinear>(runtime, h, ple_dim, false, dtype));
        per_layer_projection_ = bind_child("per_layer_projection", std::make_shared<ReplicatedLinear>(runtime, ple_dim, h, false, dtype));
        post_per_layer_input_norm_ = bind_child("post_per_layer_input_norm", std::make_shared<RMSNorm>(runtime, h, eps, dtype));
    }

    if (enable_moe_) {
        auto router = bind_child("router", std::make_shared<Gemma4Router>(runtime, cfg, dtype));
        auto experts = bind_child("experts", std::make_shared<Gemma4Experts>(runtime, cfg, dtype));
        moe_ = std::make_shared<Gemma4MoE>(router, experts, cfg.num_experts, cfg.top_k_experts);
        pre_feedforward_layernorm_2_ = bind_child("pre_feedforward_layernorm_2", std::make_shared<RMSNorm>(runtime, h, eps, dtype));
        post_feedforward_layernorm_1_ = bind_child("post_feedforward_layernorm_1", std::make_shared<RMSNorm>(runtime, h, eps, dtype));
        post_feedforward_layernorm_2_ = bind_child("post_feedforward_layernorm_2", std::make_shared<RMSNorm>(runtime, h, eps, dtype));
    }
}

Tensor Gemma4TextDecoderLayer::forward(
    Runtime &runtime,
    const Tensor &hidden_states,
    const Tensor &pos_ids,
    const Tensor &cos_sin_cache,
    const Tensor *per_layer_input,
    std::unordered_map<std::string, std::pair<Tensor, Tensor>> &shared_kv_states,
    size_t past_len,
    global_state::ForwardContext &forward_context,
    const std::vector<std::pair<size_t, size_t>> *vision_ranges) const {
    // 1. 自注意力块
    auto residual = hidden_states;
    auto x = input_layernorm_->forward(runtime, hidden_states);
    auto attn_out = self_attn_->forward(
        runtime, x, pos_ids, cos_sin_cache, shared_kv_states, past_len, forward_context, vision_ranges);
    attn_out = post_attention_layernorm_->forward(runtime, attn_out);
    auto h = detail::run_add(runtime, residual, attn_out);

    // 2. MLP / MoE 块（对齐 HF Gemma4TextDecoderLayer：Dense 与 MoE 严格隔离，Shared Expert 不送入路由）
    residual = h;
    auto x_ff = pre_feedforward_layernorm_->forward(runtime, h);
    auto gate = gate_proj_->forward(runtime, x_ff);
    infinilm::execution::submit<infini::ops::Gelu>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::Gelu::DefaultConfig(runtime.device().type()),
        gate, std::string("tanh"), gate);
    {
        auto up = up_proj_->forward(runtime, x_ff);
        infinilm::execution::submit<infini::ops::Mul>(
            runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
            infini::ops::Mul::DefaultConfig(runtime.device().type()),
            gate, up, gate);
    }
    auto mlp_out = down_proj_->forward(runtime, gate);

    if (enable_moe_ && moe_) {
        // Shared Expert 分支：post_feedforward_layernorm_1(mlp(pre_feedforward_layernorm(residual)))
        auto h_shared = post_feedforward_layernorm_1_->forward(runtime, mlp_out);
        // Routed Experts 分支：Router 接收未 Norm 的 residual，Experts 接收 pre_feedforward_layernorm_2(residual)
        auto x_moe = pre_feedforward_layernorm_2_->forward(runtime, residual);
        auto h_moe = moe_->forward(runtime, residual, x_moe);
        h_moe = post_feedforward_layernorm_2_->forward(runtime, h_moe);
        // 双分支相加后统一过 post_feedforward_layernorm 与残差相加
        mlp_out = detail::run_add(runtime, h_shared, h_moe);
    }
    mlp_out = post_feedforward_layernorm_->forward(runtime, mlp_out);
    h = detail::run_add(runtime, residual, mlp_out);

    // 3. PLE 门控残差（仅 E2B / E4B）
    if (enable_ple_ && per_layer_input != nullptr) {
        residual = h;
        auto g_ple = detail::run_gelu_tanh(runtime, per_layer_input_gate_->forward(runtime, h));
        g_ple = detail::run_mul(runtime, g_ple, *per_layer_input);
        auto p_ple = per_layer_projection_->forward(runtime, g_ple);
        p_ple = post_per_layer_input_norm_->forward(runtime, p_ple);
        h = detail::run_add(runtime, residual, p_ple);
    }

    // 4. 每层输出标量缩放 layer_scalar
    h = detail::run_mul_scalar_buf(runtime, h, layer_scalar_.tensor());
    return h;
}

Gemma4TextModel::Gemma4TextModel(Runtime &runtime,
                                 const Gemma4TextConfig &cfg,
                                 DataType dtype,
                                 const engine::distributed::RankInfo &rank)
    : cfg_(cfg), dtype_(dtype) {
    embed_tokens_ = bind_child("embed_tokens", std::make_shared<Embedding>(runtime, cfg.vocab_size, cfg.hidden_size, std::nullopt, dtype));
    norm_ = bind_child("norm", std::make_shared<RMSNorm>(runtime, cfg.hidden_size, cfg.rms_norm_eps, dtype));

    const size_t cache_pos = std::min<size_t>(cfg.max_position_embeddings, 8192);
    sliding_cos_sin_cache_ = detail::build_cos_sin_cache(runtime, cache_pos, cfg.head_dim, cfg.rope_sliding, dtype);
    full_cos_sin_cache_ = detail::build_cos_sin_cache(runtime, cache_pos, cfg.global_head_dim, cfg.rope_full, dtype);
    embed_scale_buf_ = detail::make_filled_tensor(runtime, {1}, dtype, std::sqrt(static_cast<double>(cfg.hidden_size)));

    if (cfg.hidden_size_per_layer_input > 0) {
        const size_t total_ple = cfg.num_hidden_layers * cfg.hidden_size_per_layer_input;
        embed_tokens_per_layer_ = bind_child("embed_tokens_per_layer",
                                             std::make_shared<Embedding>(runtime, cfg.vocab_size_per_layer_input, total_ple, std::nullopt, dtype));
        per_layer_model_projection_ = bind_child("per_layer_model_projection",
                                                 std::make_shared<ReplicatedLinear>(runtime, cfg.hidden_size, total_ple, false, dtype));
        per_layer_projection_norm_ = bind_child("per_layer_projection_norm",
                                                std::make_shared<RMSNorm>(runtime, cfg.hidden_size_per_layer_input, cfg.rms_norm_eps, dtype));
        ple_embed_scale_buf_ = detail::make_filled_tensor(runtime, {1}, dtype, std::sqrt(static_cast<double>(cfg.hidden_size_per_layer_input)));
        ple_proj_scale_buf_ = detail::make_filled_tensor(runtime, {1}, dtype, 1.0 / std::sqrt(static_cast<double>(cfg.hidden_size)));
        ple_combine_scale_buf_ = detail::make_filled_tensor(runtime, {1}, dtype, 1.0 / std::sqrt(2.0));
    }

    layers_.reserve(cfg.num_hidden_layers);
    for (size_t i = 0; i < cfg.num_hidden_layers; ++i) {
        layers_.push_back(bind_child(
            "layers." + std::to_string(i),
            std::make_shared<Gemma4TextDecoderLayer>(runtime, cfg, i, dtype, rank)));
    }
}

Tensor Gemma4TextModel::embed_tokens_scaled(Runtime &runtime, const Tensor &ids) const {
    auto hidden = embed_tokens_->forward(runtime, ids);
    return detail::run_mul_scalar_buf(runtime, hidden, embed_scale_buf_);
}

std::optional<Tensor> Gemma4TextModel::compute_per_layer_inputs(
    Runtime &runtime, const Tensor &ids, const Tensor &scaled_embeds) const {
    if (cfg_.hidden_size_per_layer_input == 0) {
        return std::nullopt;
    }
    const size_t bsz = ids->size(0);
    const size_t seq_len = ids->size(1);
    const size_t ple_dim = cfg_.hidden_size_per_layer_input;
    const size_t ple_rows = bsz * seq_len * cfg_.num_hidden_layers;
    auto ple_tok = embed_tokens_per_layer_->forward(runtime, ids);
    ple_tok = detail::run_mul_scalar_buf(runtime, ple_tok, ple_embed_scale_buf_)->view({ple_rows, ple_dim});
    Tensor scaled_mut = scaled_embeds;
    auto proj = per_layer_model_projection_->forward(runtime, scaled_mut);
    proj = detail::run_mul_scalar_buf(runtime, proj, ple_proj_scale_buf_)->view({ple_rows, ple_dim});
    proj = per_layer_projection_norm_->forward(runtime, proj);
    return detail::run_mul_scalar_buf(runtime, detail::run_add(runtime, proj, ple_tok), ple_combine_scale_buf_)
        ->view({bsz, seq_len, cfg_.num_hidden_layers, ple_dim});
}

Tensor Gemma4TextModel::forward_from_embeds(
    Runtime &runtime,
    Tensor hidden,
    const std::optional<Tensor> &per_layer_inputs,
    const infinilm::InfinilmModel::Input &input,
    global_state::ForwardContext &forward_context,
    const std::vector<std::pair<size_t, size_t>> *vision_ranges) const {
    const size_t bsz = hidden->size(0);
    const size_t seq_len = hidden->size(1);
    const size_t past_len = read_past_len(runtime, input.past_sequence_lengths);

    // 构造扁平 pos_ids [bsz * seq_len]（Decode 阶段必须加上 past_len 位置偏移）
    Tensor pos_ids;
    if (input.position_ids.has_value()) {
        pos_ids = input.position_ids.value()->view({bsz * seq_len});
    } else {
        std::vector<int64_t> pos_host(bsz * seq_len);
        for (size_t b = 0; b < bsz; ++b) {
            for (size_t s = 0; s < seq_len; ++s) {
                pos_host[b * seq_len + s] = static_cast<int64_t>(past_len + s);
            }
        }
        auto host_t = Tensor::from_blob(pos_host.data(), {bsz * seq_len}, DataType::kInt64, Device(Device::Type::kCpu, 0));
        pos_ids = Tensor::empty(runtime, {bsz * seq_len}, DataType::kInt64);
        pos_ids->copy_from(runtime, host_t);
        runtime.syncStream();
    }

    std::unordered_map<std::string, std::pair<Tensor, Tensor>> shared_kv_states;
    for (size_t i = 0; i < layers_.size(); ++i) {
        const auto &cs = cfg_.is_sliding(i) ? sliding_cos_sin_cache_ : full_cos_sin_cache_;
        std::optional<Tensor> pli_slice;
        if (per_layer_inputs.has_value()) {
            pli_slice = per_layer_inputs.value()
                            ->narrow({{2, i, 1}})
                            ->contiguous(runtime)
                            ->view({bsz, seq_len, cfg_.hidden_size_per_layer_input});
        }
        hidden = layers_[i]->forward(
            runtime, hidden, pos_ids, cs,
            pli_slice ? &(*pli_slice) : nullptr,
            shared_kv_states, past_len, forward_context, vision_ranges);
    }
    return norm_->forward(runtime, hidden);
}

Tensor Gemma4TextModel::forward(const infinilm::InfinilmModel::Input &input,
                                global_state::ForwardContext &forward_context) const {
    auto &runtime = forward_context.require_runtime();
    if (!input.input_ids.has_value()) {
        throw std::invalid_argument("Gemma4TextModel requires input_ids");
    }
    const auto &ids = input.input_ids.value();
    auto hidden = embed_tokens_scaled(runtime, ids);
    auto per_layer_inputs = compute_per_layer_inputs(runtime, ids, hidden);
    return forward_from_embeds(runtime, std::move(hidden), per_layer_inputs, input, forward_context, nullptr);
}

} // namespace infinilm::models::gemma4
