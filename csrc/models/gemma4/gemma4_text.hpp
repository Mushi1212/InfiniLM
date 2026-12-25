#pragma once

// Gemma 4 纯文本主干：包含 Gemma4TextDecoderLayer（Attention + MLP + 可选 PLE/MoE）与 Gemma4TextModel

#include "../../layers/embedding/embedding.hpp"
#include "../../layers/linear/linear.hpp"
#include "../../layers/normalization/rmsnorm.hpp"
#include "../infinilm_model.hpp"
#include "gemma4_attention.hpp"
#include "gemma4_config.hpp"
#include "gemma4_moe.hpp"
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace infinilm::models::gemma4 {

// 单层解码器：组装自注意力、双倍宽 MLP、可选 PLE 门控残差、可选 MoE 分支与 layer_scalar
class Gemma4TextDecoderLayer : public infinilm::weights::ModelWeights {
public:
    Gemma4TextDecoderLayer(infinilm::runtime::Runtime &runtime,
                           const Gemma4TextConfig &cfg,
                           size_t layer_idx,
                           infinilm::runtime::DataType dtype,
                           const engine::distributed::RankInfo &rank);

    // Consumes the residual buffer for the fused attention residual update.
    infinilm::runtime::Tensor forward(
        infinilm::runtime::Runtime &runtime,
        infinilm::runtime::Tensor &&hidden_states,
        const infinilm::runtime::Tensor &pos_ids,
        const infinilm::runtime::Tensor &cos_sin_cache,
        const infinilm::runtime::Tensor *per_layer_input,
        std::unordered_map<std::string, std::pair<infinilm::runtime::Tensor, infinilm::runtime::Tensor>> &shared_kv_states,
        size_t past_len,
        global_state::ForwardContext &forward_context,
        const std::vector<std::pair<size_t, size_t>> *vision_ranges = nullptr) const;

private:
    bool enable_ple_{false};
    bool enable_moe_{false};

    infinilm::weights::Weight layer_scalar_;
    std::shared_ptr<infinilm::layers::RMSNorm> input_layernorm_;
    std::shared_ptr<infinilm::layers::RMSNorm> post_attention_layernorm_;
    std::shared_ptr<infinilm::layers::RMSNorm> pre_feedforward_layernorm_;
    std::shared_ptr<infinilm::layers::RMSNorm> post_feedforward_layernorm_;

    std::shared_ptr<Gemma4Attention> self_attn_;

    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> gate_proj_;
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> up_proj_;
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> down_proj_;

    // PLE 专属子层（仅 E2B / E4B 启用）
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> per_layer_input_gate_;
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> per_layer_projection_;
    std::shared_ptr<infinilm::layers::RMSNorm> post_per_layer_input_norm_;

    // MoE 专属模块与归一化层（仅 26B-A4B 启用）
    std::shared_ptr<Gemma4MoE> moe_;
    std::shared_ptr<infinilm::layers::RMSNorm> pre_feedforward_layernorm_2_;
    std::shared_ptr<infinilm::layers::RMSNorm> post_feedforward_layernorm_1_;
    std::shared_ptr<infinilm::layers::RMSNorm> post_feedforward_layernorm_2_;
};

// 纯文本主干模型：对应权重前缀 model.language_model.*
class Gemma4TextModel : public infinilm::weights::ModelWeights {
public:
    Gemma4TextModel(infinilm::runtime::Runtime &runtime,
                    const Gemma4TextConfig &cfg,
                    infinilm::runtime::DataType dtype,
                    const engine::distributed::RankInfo &rank);

    infinilm::runtime::Tensor embed_tokens_scaled(
        infinilm::runtime::Runtime &runtime,
        const infinilm::runtime::Tensor &ids) const;

    std::optional<infinilm::runtime::Tensor> compute_per_layer_inputs(
        infinilm::runtime::Runtime &runtime,
        const infinilm::runtime::Tensor &ids,
        const infinilm::runtime::Tensor &scaled_embeds) const;

    infinilm::runtime::Tensor forward_from_embeds(
        infinilm::runtime::Runtime &runtime,
        infinilm::runtime::Tensor hidden,
        const std::optional<infinilm::runtime::Tensor> &per_layer_inputs,
        const infinilm::InfinilmModel::Input &input,
        global_state::ForwardContext &forward_context,
        const std::vector<std::pair<size_t, size_t>> *vision_ranges = nullptr) const;

    infinilm::runtime::Tensor forward(const infinilm::InfinilmModel::Input &input,
                                      global_state::ForwardContext &forward_context) const;

    infinilm::runtime::Tensor embed_tokens_weight() const { return embed_tokens_->weight(); }

private:
    Gemma4TextConfig cfg_;
    infinilm::runtime::DataType dtype_;
    std::shared_ptr<infinilm::layers::Embedding> embed_tokens_;
    std::shared_ptr<infinilm::layers::RMSNorm> norm_;
    std::vector<std::shared_ptr<Gemma4TextDecoderLayer>> layers_;

    // 预计算设备侧 cos_sin_cache（sliding 与 full/p-RoPE 各一份）
    infinilm::runtime::Tensor sliding_cos_sin_cache_;
    infinilm::runtime::Tensor full_cos_sin_cache_;
    infinilm::runtime::Tensor embed_scale_buf_;

    // PLE 全局投影与词表（仅 E2B / E4B）
    std::shared_ptr<infinilm::layers::Embedding> embed_tokens_per_layer_;
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> per_layer_model_projection_;
    std::shared_ptr<infinilm::layers::RMSNorm> per_layer_projection_norm_;
    infinilm::runtime::Tensor ple_embed_scale_buf_;
    infinilm::runtime::Tensor ple_proj_scale_buf_;
    infinilm::runtime::Tensor ple_combine_scale_buf_;
};

} // namespace infinilm::models::gemma4
