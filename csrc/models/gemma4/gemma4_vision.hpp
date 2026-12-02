#pragma once

// Gemma 4 视觉编码器：对齐 HF Gemma4VisionModel（PatchEmbedder + 2D Axial RoPE + ViT + Pooler + Standardize）

#include "../../engine/distributed/distributed.hpp"
#include "../../layers/linear/linear.hpp"
#include "../../layers/normalization/rmsnorm.hpp"
#include "../../runtime/runtime.hpp"
#include "../../weights/weights.hpp"
#include "gemma4_attention.hpp"
#include "gemma4_config.hpp"
#include <memory>
#include <optional>
#include <utility>
#include <vector>

namespace infinilm::models::gemma4 {

// 单层视觉编码器：对应权重前缀 model.vision_tower.encoder.layers.{i}.*
class Gemma4VisionEncoderLayer : public infinilm::weights::ModelWeights {
public:
    Gemma4VisionEncoderLayer(infinilm::runtime::Runtime &runtime,
                             const Gemma4VisionConfig &cfg,
                             infinilm::runtime::DataType dtype);

    infinilm::runtime::Tensor forward(
        infinilm::runtime::Runtime &runtime,
        const infinilm::runtime::Tensor &hidden_states,
        const infinilm::runtime::Tensor &x_ids,
        const infinilm::runtime::Tensor &y_ids,
        const infinilm::runtime::Tensor &axial_cos_sin_cache) const;

private:
    size_t num_heads_{12};
    size_t kv_heads_{12};
    size_t head_dim_{64};
    double rms_norm_eps_{1e-6};

    infinilm::runtime::Tensor v_norm_ones_;
    std::shared_ptr<infinilm::layers::RMSNorm> input_layernorm_;
    std::shared_ptr<infinilm::layers::RMSNorm> post_attention_layernorm_;
    std::shared_ptr<infinilm::layers::RMSNorm> pre_feedforward_layernorm_;
    std::shared_ptr<infinilm::layers::RMSNorm> post_feedforward_layernorm_;

    std::shared_ptr<Gemma4ClippableLinear> q_proj_;
    std::shared_ptr<Gemma4ClippableLinear> k_proj_;
    std::shared_ptr<Gemma4ClippableLinear> v_proj_;
    std::shared_ptr<Gemma4ClippableLinear> o_proj_;
    std::shared_ptr<infinilm::layers::RMSNorm> q_norm_;
    std::shared_ptr<infinilm::layers::RMSNorm> k_norm_;

    std::shared_ptr<Gemma4ClippableLinear> gate_proj_;
    std::shared_ptr<Gemma4ClippableLinear> up_proj_;
    std::shared_ptr<Gemma4ClippableLinear> down_proj_;
};

// 视觉编码器主体：对应权重前缀 model.vision_tower.*（投影层 embed_vision 独立绑定在 Gemma4Model）
class Gemma4VisionModel : public infinilm::weights::ModelWeights {
public:
    Gemma4VisionModel(infinilm::runtime::Runtime &runtime,
                      const Gemma4VisionConfig &cfg,
                      size_t text_hidden_size,
                      infinilm::runtime::DataType dtype,
                      const engine::distributed::RankInfo &rank);

    // 支持 [1, 3, H, W] / [3, H, W]（自动分块）或 [1, N, 3*P*P] / [N, 3*P*P] 预分块输入
    infinilm::runtime::Tensor forward(
        infinilm::runtime::Runtime &runtime,
        const infinilm::runtime::Tensor &pixel_values,
        const std::optional<std::pair<size_t, size_t>> &tgt_grid_hw = std::nullopt) const;

    const Gemma4VisionConfig &config() const { return cfg_; }

private:
    Gemma4VisionConfig cfg_;
    size_t text_hidden_size_{0};
    infinilm::runtime::DataType dtype_;

    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> input_proj_;
    infinilm::weights::Weight position_embedding_table_;
    infinilm::weights::Weight std_bias_;
    infinilm::weights::Weight std_scale_;
    std::vector<std::shared_ptr<Gemma4VisionEncoderLayer>> layers_;

    infinilm::runtime::Tensor neg_half_buf_;
    infinilm::runtime::Tensor two_buf_;
    infinilm::runtime::Tensor neg_one_f32_buf_;
    infinilm::runtime::Tensor axial_cos_sin_cache_;
};

} // namespace infinilm::models::gemma4
