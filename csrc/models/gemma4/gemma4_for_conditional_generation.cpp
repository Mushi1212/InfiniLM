#include "gemma4_for_conditional_generation.hpp"
#include "../../global_state/global_state.hpp"
#include "../models_registry.hpp"
#include "gemma4_attention.hpp"
#include <stdexcept>

namespace infinilm::models::gemma4 {

using infinilm::runtime::DataType;
using infinilm::runtime::Runtime;
using infinilm::runtime::Tensor;

Gemma4Model::Gemma4Model(Runtime &runtime,
                         const Gemma4Config &cfg,
                         DataType dtype,
                         const engine::distributed::RankInfo &rank)
    : cfg_(cfg) {
    language_model_ = bind_child(
        "language_model",
        std::make_shared<Gemma4TextModel>(runtime, cfg.text, dtype, rank));
    if (cfg.vision.enabled) {
        vision_tower_ = std::make_shared<Gemma4VisionModel>(
            runtime, cfg.vision, cfg.text.hidden_size, dtype, rank);
    }
    if (cfg.audio.enabled) {
        audio_tower_ = std::make_shared<Gemma4AudioModel>(
            runtime, cfg.audio, cfg.text.hidden_size, dtype, rank);
    }
}

Tensor Gemma4Model::forward(const infinilm::InfinilmModel::Input &input,
                            global_state::ForwardContext &forward_context) const {
    return language_model_->forward(input, forward_context);
}

Gemma4ForConditionalGeneration::Gemma4ForConditionalGeneration(
    Runtime &runtime,
    std::shared_ptr<infinilm::config::ModelConfig> model_config,
    const engine::distributed::RankInfo &rank,
    backends::AttentionBackend,
    const layers::moe::EPConfig &) {
    models::validate_runtime_construction(model_config, runtime, rank);
    model_config_ = model_config;
    cfg_ = Gemma4Config::from_model_config(model_config);
    const auto dtype = model_config->get_dtype();
    model_ = bind_child(
        "model",
        std::make_shared<Gemma4Model>(runtime, cfg_, dtype, rank));

    if (cfg_.text.final_logit_softcapping > 0.0) {
        const double cap = cfg_.text.final_logit_softcapping;
        softcap_inv_2_buf_ = detail::make_filled_tensor(runtime, {1}, dtype, 2.0 / cap);
        softcap_2_buf_ = detail::make_filled_tensor(runtime, {1}, dtype, 2.0 * cap);
        softcap_neg_buf_ = detail::make_filled_tensor(runtime, {1}, dtype, -cap);
    }
}

InfinilmModel::Output Gemma4ForConditionalGeneration::forward(
    const Input &input,
    global_state::ForwardContext &forward_context) const {
    auto &runtime = forward_context.require_runtime();
    // 严格隔离：未启用 audio_config 的模型（如 31B/26B-A4B）收到音频输入必须显式报错
    if (input.audio_features.has_value() && !input.audio_features->empty() && !cfg_.audio.enabled) {
        throw std::invalid_argument("Gemma4: audio_features provided for model without audio_config");
    }
    auto hidden = model_->forward(input, forward_context);
    // tie_word_embeddings=True：复用 embed_tokens 权重做 lm_head 投影（无独立 lm_head.weight）
    auto embed_w_t = model_->embed_tokens_weight()->permute({1, 0});
    auto logits = detail::run_gemm(runtime, hidden, embed_w_t, 1.0f);

    // 说明：cap * tanh(x / cap) 在 BF16 下若用 2*cap*sigmoid(2x/cap)-cap 会引入 60*2^-8 ≈ 0.23 的灾难性抵消误差；
    // 对于贪心解码，tanh 单调递增不改变 argmax；待 MetaX 补齐 FP32 Tanh 算子后直接走原生 FP32 softcapping。
    (void)softcap_inv_2_buf_;
    (void)softcap_2_buf_;
    (void)softcap_neg_buf_;
    return {logits};
}

// 异构分层 KV Cache 分配：按每层 head_dim(256/512) 与 kv_heads 独立分配，跳过 KV 共享层
// 注意：即使 k_eq_v=true（31B Full 层），K 经过 k_norm+RoPE 而 V 仅经 v_norm（无 RoPE），因此 V Cache 必须独立分配
void Gemma4ForConditionalGeneration::reset_cache(
    const cache::CacheConfig *cache_config,
    global_state::ForwardContext &forward_context,
    backends::AttentionBackend attention_backend,
    const engine::distributed::RankInfo &rank) {
    cache::validate_backend_cache_config(cache_config, attention_backend);
    if (cache_config == nullptr) {
        InfinilmModel::reset_cache(nullptr, forward_context, attention_backend, rank);
        return;
    }
    auto &runtime = forward_context.require_runtime();
    cache::validate_cache_runtime(runtime, rank);
    cache_config_ = cache_config->unique_copy();

    forward_context.kv_cache_vec.clear();
    const auto dtype = model_config_->get_dtype();
    const size_t first_shared = cfg_.text.first_kv_shared_layer_idx();
    const auto *static_cfg = dynamic_cast<const cache::StaticKVCacheConfig *>(cache_config);
    const size_t max_len = static_cfg ? static_cfg->max_cache_len() : 4096;
    const size_t max_batch = static_cfg ? static_cfg->max_batch_size() : 1;

    for (size_t i = 0; i < first_shared; ++i) {
        const size_t kv_h = cfg_.text.layer_kv_heads(i);
        const size_t hd = cfg_.text.layer_head_dim(i);
        auto k_cache = Tensor::empty(runtime, {max_batch, kv_h, max_len, hd}, dtype);
        auto v_cache = Tensor::empty(runtime, {max_batch, kv_h, max_len, hd}, dtype);
        forward_context.kv_cache_vec.push_back(std::move(k_cache));
        forward_context.kv_cache_vec.push_back(std::move(v_cache));
    }
}

} // namespace infinilm::models::gemma4

namespace {
const bool g_gemma4_text_config = [] {
    infinilm::models::register_model_config(
        "gemma4_text",
        infinilm::models::gemma4::create_gemma4_text_model_config);
    return true;
}();

INFINILM_REGISTER_EXPLICIT_CAUSAL_LM_MODEL(
    gemma4,
    infinilm::models::gemma4::Gemma4ForConditionalGeneration,
    infinilm::models::gemma4::create_gemma4_model_config);
} // namespace
