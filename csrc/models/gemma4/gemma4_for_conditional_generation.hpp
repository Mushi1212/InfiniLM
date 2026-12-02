#pragma once

// Gemma 4 条件生成顶层模型（配置驱动注册 model_type=gemma4，不侵入 model_factory 与公共 TextCausalLM）

#include "../../layers/moe/ep/ep_config.hpp"
#include "../infinilm_model.hpp"
#include "gemma4_attention.hpp"
#include "gemma4_audio.hpp"
#include "gemma4_config.hpp"
#include "gemma4_text.hpp"
#include "gemma4_vision.hpp"
#include <memory>

namespace infinilm::models::gemma4 {

// 多模态顶层容器：对应权重前缀 model.*（组合 language_model、vision_tower、embed_vision、audio_tower、embed_audio）
class Gemma4Model : public infinilm::weights::ModelWeights {
public:
    Gemma4Model(infinilm::runtime::Runtime &runtime,
                const Gemma4Config &cfg,
                infinilm::runtime::DataType dtype,
                const engine::distributed::RankInfo &rank);

    infinilm::runtime::Tensor forward(const infinilm::InfinilmModel::Input &input,
                                      global_state::ForwardContext &forward_context) const;

    infinilm::runtime::Tensor embed_tokens_weight() const { return language_model_->embed_tokens_weight(); }

private:
    Gemma4Config cfg_;
    std::shared_ptr<Gemma4TextModel> language_model_;
    std::shared_ptr<Gemma4VisionModel> vision_tower_;
    std::shared_ptr<Gemma4MultimodalEmbedder> embed_vision_;
    std::shared_ptr<Gemma4AudioModel> audio_tower_;
    std::shared_ptr<Gemma4MultimodalEmbedder> embed_audio_;
};

// 条件生成入口：实现 InfinilmModel::forward（含 tied lm_head 与 FP32 softcapping）与异构分层 reset_cache
class Gemma4ForConditionalGeneration : public InfinilmModel {
public:
    Gemma4ForConditionalGeneration(infinilm::runtime::Runtime &runtime,
                                   std::shared_ptr<infinilm::config::ModelConfig> model_config,
                                   const engine::distributed::RankInfo &rank,
                                   backends::AttentionBackend attention_backend,
                                   const layers::moe::EPConfig &ep);

    Output forward(const Input &input, global_state::ForwardContext &forward_context) const override;

    void reset_cache(const cache::CacheConfig *cache_config,
                     global_state::ForwardContext &forward_context,
                     backends::AttentionBackend attention_backend,
                     const engine::distributed::RankInfo &rank) override;

private:
    Gemma4Config cfg_;
    std::shared_ptr<Gemma4Model> model_;
    infinilm::runtime::Tensor softcap_inv_f32_buf_; // 1.0 / cap (FP32)
    infinilm::runtime::Tensor softcap_f32_buf_;     // cap (FP32)
};

} // namespace infinilm::models::gemma4
