#include "gemma4_for_conditional_generation.hpp"
#include "../../execution/submit.hpp"
#include "../../global_state/global_state.hpp"
#include "../models_registry.hpp"
#include <base/copy.h>
#include <base/logit_softcap.h>
#include <cstring>
#include <stdexcept>
#include <utility>
#include <vector>

namespace infinilm::models::gemma4 {

using infinilm::execution::RecordingPolicy;
using infinilm::runtime::DataType;
using infinilm::runtime::Device;
using infinilm::runtime::Runtime;
using infinilm::runtime::Tensor;

namespace {

// 控制面读取 int64/int32 整数张量（用于占位符边界与 token ID 扫描，严禁用于浮点张量计算）
std::vector<int64_t> read_int_tensor_host(Runtime &runtime, const Tensor &t) {
    const size_t n = t->numel();
    std::vector<int64_t> out(n, 0);
    if (n == 0) {
        return out;
    }
    if (t->dtype() == DataType::kInt64) {
        if (t->device().type() == Device::Type::kCpu) {
            std::memcpy(out.data(), t->data(), n * sizeof(int64_t));
        } else {
            runtime.memcpyD2H(out.data(), t->data(), n * sizeof(int64_t));
            runtime.syncStream();
        }
        return out;
    }
    if (t->dtype() == DataType::kInt32) {
        std::vector<int32_t> tmp(n, 0);
        if (t->device().type() == Device::Type::kCpu) {
            std::memcpy(tmp.data(), t->data(), n * sizeof(int32_t));
        } else {
            runtime.memcpyD2H(tmp.data(), t->data(), n * sizeof(int32_t));
            runtime.syncStream();
        }
        for (size_t i = 0; i < n; ++i) {
            out[i] = static_cast<int64_t>(tmp[i]);
        }
        return out;
    }
    throw std::invalid_argument("Gemma4Model: expected int32/int64 tensor for control-plane metadata");
}

std::vector<std::pair<size_t, size_t>> find_contiguous_spans(
    const std::vector<int64_t> &ids, size_t row_offset, size_t seq_len, int64_t target_id) {
    std::vector<std::pair<size_t, size_t>> spans;
    size_t i = 0;
    while (i < seq_len) {
        if (ids[row_offset + i] == target_id) {
            const size_t st = i;
            while (i < seq_len && ids[row_offset + i] == target_id) {
                ++i;
            }
            spans.emplace_back(st, i);
        } else {
            ++i;
        }
    }
    return spans;
}

} // namespace

Gemma4Model::Gemma4Model(Runtime &runtime,
                         const Gemma4Config &cfg,
                         DataType dtype,
                         const engine::distributed::RankInfo &rank)
    : cfg_(cfg) {
    language_model_ = bind_child(
        "language_model",
        std::make_shared<Gemma4TextModel>(runtime, cfg.text, dtype, rank));
    if (cfg.vision.enabled) {
        vision_tower_ = bind_child(
            "vision_tower",
            std::make_shared<Gemma4VisionModel>(
                runtime, cfg.vision, cfg.text.hidden_size, dtype, rank));
        embed_vision_ = bind_child(
            "embed_vision",
            std::make_shared<Gemma4MultimodalEmbedder>(
                runtime, cfg.vision.hidden_size, cfg.text.hidden_size, cfg.vision.rms_norm_eps, dtype));
    }
    if (cfg.audio.enabled) {
        audio_tower_ = bind_child(
            "audio_tower",
            std::make_shared<Gemma4AudioModel>(
                runtime, cfg.audio, cfg.text.hidden_size, dtype, rank));
        embed_audio_ = bind_child(
            "embed_audio",
            std::make_shared<Gemma4MultimodalEmbedder>(
                runtime, cfg.audio.output_proj_dims, cfg.text.hidden_size, cfg.audio.rms_norm_eps, dtype));
    }
}

Tensor Gemma4Model::forward(const infinilm::InfinilmModel::Input &input,
                            global_state::ForwardContext &forward_context) const {
    const bool has_images = input.pixel_values.has_value() && !input.pixel_values->empty();
    const bool has_audios = input.audio_features.has_value() && !input.audio_features->empty();
    if (!has_images && !has_audios) {
        return language_model_->forward(input, forward_context);
    }

    auto &runtime = forward_context.require_runtime();
    if (!input.input_ids.has_value()) {
        throw std::invalid_argument("Gemma4Model: multimodal forward requires input_ids");
    }
    const auto &ids = input.input_ids.value();
    const size_t bsz = ids->size(0);
    const size_t seq_len = ids->size(1);
    const size_t text_hidden = cfg_.text.hidden_size;

    // 1. 控制面解析多模态占位符并将多模态位置临时替换为 pad_token_id=0（对齐 HF PLE 语义）
    auto host_ids = read_int_tensor_host(runtime, ids);
    std::vector<int64_t> llm_host_ids = host_ids;
    for (auto &tok : llm_host_ids) {
        if (tok == cfg_.image_token_id || tok == cfg_.audio_token_id || tok == cfg_.video_token_id) {
            tok = 0; // pad_token_id
        }
    }
    const Device cpu_dev(Device::Type::kCpu, 0);
    auto llm_ids = Tensor::empty(runtime, ids->shape(), DataType::kInt64);
    llm_ids->copy_from(runtime, Tensor::from_blob(llm_host_ids.data(), ids->shape(), DataType::kInt64, cpu_dev));
    runtime.syncStream();

    auto hidden = language_model_->embed_tokens_scaled(runtime, llm_ids);

    std::vector<std::pair<size_t, size_t>> vision_ranges;
    const auto dev_type = runtime.device().type();

    // 2. 视觉编码与软 Token 替换（设备侧 Copy，零 CPU fallback）
    if (has_images) {
        if (!vision_tower_ || !embed_vision_) {
            throw std::runtime_error("Gemma4Model: pixel_values provided but vision_config is disabled");
        }
        const auto &pvs = input.pixel_values.value();
        std::vector<size_t> per_req_img_idx(bsz, 0);

        for (size_t i = 0; i < pvs.size(); ++i) {
            const size_t req_id = (input.image_req_ids.has_value() && i < input.image_req_ids->size())
                                    ? (*input.image_req_ids)[i]
                                    : 0;
            if (req_id >= bsz) {
                throw std::out_of_range("Gemma4Model: image_req_id out of batch bounds");
            }
            std::optional<std::pair<size_t, size_t>> tgt_hw;
            if (input.tgt_sizes.has_value() && i < input.tgt_sizes->size()) {
                auto hw = read_int_tensor_host(runtime, (*input.tgt_sizes)[i]);
                if (hw.size() >= 2 && hw[0] > 0 && hw[1] > 0) {
                    tgt_hw = std::make_pair(static_cast<size_t>(hw[0]), static_cast<size_t>(hw[1]));
                }
            }

            auto vis_hidden = vision_tower_->forward(runtime, pvs[i], tgt_hw);
            auto img_embeds = embed_vision_->forward(runtime, vis_hidden); // [num_soft, text_hidden]
            const size_t num_soft = img_embeds->size(0);

            size_t st = 0;
            size_t en = 0;
            if (input.image_bound.has_value() && i < input.image_bound->size()) {
                auto bnd = read_int_tensor_host(runtime, (*input.image_bound)[i]);
                if (bnd.size() < 2) {
                    throw std::invalid_argument("Gemma4Model: invalid image_bound tensor");
                }
                st = static_cast<size_t>(bnd[0]);
                en = static_cast<size_t>(bnd[1]);
            } else {
                auto spans = find_contiguous_spans(host_ids, req_id * seq_len, seq_len, cfg_.image_token_id);
                const size_t local_idx = per_req_img_idx[req_id]++;
                if (local_idx >= spans.size()) {
                    throw std::invalid_argument("Gemma4Model: more images than image_token_id spans in input_ids");
                }
                st = spans[local_idx].first;
                en = spans[local_idx].second;
            }
            if (en <= st || en > seq_len || (en - st) != num_soft) {
                throw std::invalid_argument(
                    "Gemma4Model: image soft token count mismatch (span=" + std::to_string(en - st) + ", encoded=" + std::to_string(num_soft) + ")");
            }

            auto dst_slot = hidden->narrow({{0, req_id, 1}, {1, st, num_soft}})->view({num_soft, text_hidden});
            infinilm::execution::submit<infini::ops::Copy>(
                runtime, RecordingPolicy::DeviceOnly,
                infini::ops::Copy::DefaultConfig(dev_type),
                img_embeds, false, dst_slot);
            if (req_id == 0) {
                vision_ranges.emplace_back(st, en);
            }
        }
    }

    // 3. 音频编码与软 Token 替换（仅 E2B/E4B 启用，31B 严格隔离；设备侧 Copy，零 CPU fallback）
    if (has_audios) {
        if (!audio_tower_ || !embed_audio_) {
            throw std::invalid_argument("Gemma4Model: audio_features provided for model without audio_config");
        }
        const auto &afs = input.audio_features.value();
        std::vector<size_t> per_req_aud_idx(bsz, 0);

        for (size_t i = 0; i < afs.size(); ++i) {
            const size_t req_id = (input.audio_req_ids.has_value() && i < input.audio_req_ids->size())
                                    ? (*input.audio_req_ids)[i]
                                    : 0;
            if (req_id >= bsz) {
                throw std::out_of_range("Gemma4Model: audio_req_id out of batch bounds");
            }
            auto aud_hidden = audio_tower_->forward(runtime, afs[i]);
            auto aud_embeds = embed_audio_->forward(runtime, aud_hidden); // [T_out, text_hidden]
            const size_t num_soft = aud_embeds->size(0);

            size_t st = 0;
            size_t en = 0;
            if (input.audio_bound.has_value() && i < input.audio_bound->size()) {
                auto bnd = read_int_tensor_host(runtime, (*input.audio_bound)[i]);
                if (bnd.size() < 2) {
                    throw std::invalid_argument("Gemma4Model: invalid audio_bound tensor");
                }
                st = static_cast<size_t>(bnd[0]);
                en = static_cast<size_t>(bnd[1]);
            } else {
                auto spans = find_contiguous_spans(host_ids, req_id * seq_len, seq_len, cfg_.audio_token_id);
                const size_t local_idx = per_req_aud_idx[req_id]++;
                if (local_idx >= spans.size()) {
                    throw std::invalid_argument("Gemma4Model: more audios than audio_token_id spans in input_ids");
                }
                st = spans[local_idx].first;
                en = spans[local_idx].second;
            }
            if (en <= st || en > seq_len || (en - st) != num_soft) {
                throw std::invalid_argument(
                    "Gemma4Model: audio soft token count mismatch (span=" + std::to_string(en - st) + ", encoded=" + std::to_string(num_soft) + ")");
            }

            auto dst_slot = hidden->narrow({{0, req_id, 1}, {1, st, num_soft}})->view({num_soft, text_hidden});
            infinilm::execution::submit<infini::ops::Copy>(
                runtime, RecordingPolicy::DeviceOnly,
                infini::ops::Copy::DefaultConfig(dev_type),
                aud_embeds, false, dst_slot);
        }
    }

    // 对齐 HF Gemma4Model.forward + Gemma4TextModel.project_per_layer_inputs：
    // embed_tokens_per_layer 使用 pad_token_id=0 的 llm_ids，而 per_layer_model_projection 必须投影拼接多模态软 token 后的 hidden
    auto per_layer_inputs = language_model_->compute_per_layer_inputs(runtime, llm_ids, hidden);

    return language_model_->forward_from_embeds(
        runtime, std::move(hidden), per_layer_inputs, input, forward_context,
        vision_ranges.empty() ? nullptr : &vision_ranges);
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
        softcap_inv_f32_buf_ = detail::make_filled_tensor(runtime, {1}, DataType::kFloat32, 1.0 / cap);
        softcap_f32_buf_ = detail::make_filled_tensor(runtime, {1}, DataType::kFloat32, cap);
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
    // 大词表（262144）单序列常规 prefill（!sample_all_positions）仅对末位 token 投影 lm_head 与 FP32 softcapping，
    // 避免为丢弃 token 分配数 GB FP32 logits 缓冲（rank_worker 原生支持 logits_are_last_token_only）
    if (!input.sample_all_positions && hidden->ndim() == 3
        && hidden->size(0) == 1 && hidden->size(1) > 1
        && cfg_.text.vocab_size >= 65536) {
        hidden = hidden->narrow({{1, hidden->size(1) - 1, 1}});
    }
    // tie_word_embeddings=True：复用 embed_tokens 权重做 lm_head 投影（无独立 lm_head.weight）
    auto embed_w_t = model_->embed_tokens_weight()->permute({1, 0});
    auto logits = detail::run_gemm(runtime, hidden, embed_w_t, 1.0f);

    // Keep FP32 intermediate arithmetic even for a reduced-precision LM head.
    const double cap = cfg_.text.final_logit_softcapping;
    if (cap > 0.0 && detail::use_fused_kernels(runtime, logits)) {
        infinilm::execution::submit<infini::ops::LogitSoftcap>(
            runtime, RecordingPolicy::DeviceOnly, infini::ops::LogitSoftcap::DefaultConfig(runtime.device().type()),
            logits, cap, logits);
    } else if (cap > 0.0) {
        auto logits_f32 = detail::run_cast(runtime, logits, DataType::kFloat32);
        logits_f32 = detail::run_mul_scalar_buf(runtime, logits_f32, softcap_inv_f32_buf_);
        logits_f32 = detail::run_tanh(runtime, logits_f32);
        logits_f32 = detail::run_mul_scalar_buf(runtime, logits_f32, softcap_f32_buf_);
        logits = detail::run_cast(runtime, logits_f32, logits->dtype());
    }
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
        // 滑动注意力层仅分配 min(max_len, sliding_window) 的 Ring Buffer 槽位（31B 50 层滑动层直接省 1.2~2.34 GiB）
        const size_t layer_cap = cfg_.text.is_sliding(i)
                                   ? std::min(max_len, cfg_.text.sliding_window)
                                   : max_len;
        auto k_cache = Tensor::empty(runtime, {max_batch, kv_h, layer_cap, hd}, dtype);
        auto v_cache = Tensor::empty(runtime, {max_batch, kv_h, layer_cap, hd}, dtype);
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
