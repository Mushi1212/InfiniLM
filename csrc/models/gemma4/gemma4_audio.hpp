#pragma once

// Gemma 4 音频 Conformer 编码器：对齐 HF Gemma4AudioModel（仅 E2B/E4B 启用，31B/26B-A4B 严格隔离）

#include "../../engine/distributed/distributed.hpp"
#include "../../layers/linear/linear.hpp"
#include "../../layers/normalization/rmsnorm.hpp"
#include "../../runtime/runtime.hpp"
#include "../../weights/weights.hpp"
#include "gemma4_attention.hpp"
#include "gemma4_config.hpp"
#include <memory>
#include <vector>

namespace infinilm::models::gemma4 {

// Macaron 双 FFN 子块：对应 feed_forward1 / feed_forward2
class Gemma4AudioFeedForward : public infinilm::weights::ModelWeights {
public:
    Gemma4AudioFeedForward(infinilm::runtime::Runtime &runtime,
                           const Gemma4AudioConfig &cfg,
                           infinilm::runtime::DataType dtype);

    infinilm::runtime::Tensor forward(
        infinilm::runtime::Runtime &runtime,
        const infinilm::runtime::Tensor &hidden_states) const;

private:
    double grad_clip_{1e10};
    infinilm::runtime::Tensor res_weight_buf_;
    std::shared_ptr<infinilm::layers::RMSNorm> pre_layer_norm_;
    std::shared_ptr<infinilm::layers::RMSNorm> post_layer_norm_;
    std::shared_ptr<Gemma4ClippableLinear> ffw_layer_1_;
    std::shared_ptr<Gemma4ClippableLinear> ffw_layer_2_;
};

// 轻量因果深度可分离 1D 卷积子块：对应 lconv1d
class Gemma4AudioLightConv1d : public infinilm::weights::ModelWeights {
public:
    Gemma4AudioLightConv1d(infinilm::runtime::Runtime &runtime,
                           const Gemma4AudioConfig &cfg,
                           infinilm::runtime::DataType dtype);

    infinilm::runtime::Tensor forward(
        infinilm::runtime::Runtime &runtime,
        const infinilm::runtime::Tensor &hidden_states) const;

private:
    size_t hidden_size_{1024};
    size_t kernel_size_{5};
    double grad_clip_{1e10};

    std::shared_ptr<infinilm::layers::RMSNorm> pre_layer_norm_;
    std::shared_ptr<infinilm::layers::RMSNorm> conv_norm_;
    std::shared_ptr<Gemma4ClippableLinear> linear_start_;
    std::shared_ptr<Gemma4ClippableLinear> linear_end_;
    infinilm::weights::Weight depthwise_conv1d_weight_;
};

// 分块局部相对位置自注意力：对应 self_attn（FP32 精度 + softplus(per_dim_scale) + softcap tanh）
class Gemma4AudioAttention : public infinilm::weights::ModelWeights {
public:
    Gemma4AudioAttention(infinilm::runtime::Runtime &runtime,
                         const Gemma4AudioConfig &cfg,
                         infinilm::runtime::DataType dtype);

    void process_weights_after_loading(infinilm::runtime::Runtime &runtime, bool pre_transpose) override;

    infinilm::runtime::Tensor forward(
        infinilm::runtime::Runtime &runtime,
        const infinilm::runtime::Tensor &hidden_states,
        const infinilm::runtime::Tensor &pos_embed) const;

private:
    size_t hidden_size_{1024};
    size_t num_heads_{8};
    size_t head_dim_{128};
    size_t chunk_size_{12};
    size_t max_past_{12};
    size_t max_future_{0};
    size_t context_size_{24};
    double q_scale_{1.0};
    double k_scale_{1.0};
    double softcap_{50.0};
    double invalid_logit_{-1e9};

    std::shared_ptr<Gemma4ClippableLinear> q_proj_;
    std::shared_ptr<Gemma4ClippableLinear> k_proj_;
    std::shared_ptr<Gemma4ClippableLinear> v_proj_;
    std::shared_ptr<Gemma4ClippableLinear> post_;
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> relative_k_proj_;
    infinilm::weights::Weight per_dim_scale_;

    // 加载后预计算的 FP32 缩放向量 q_scale * softplus(per_dim_scale)（前向零 CPU fallback）
    infinilm::runtime::Tensor q_scale_vec_f32_;
    infinilm::runtime::Tensor k_scale_f32_buf_;
    infinilm::runtime::Tensor softcap_inv_f32_buf_;
    infinilm::runtime::Tensor softcap_f32_buf_;
};

// 单层 Conformer：对应 model.audio_tower.layers.{i}.*
class Gemma4AudioLayer : public infinilm::weights::ModelWeights {
public:
    Gemma4AudioLayer(infinilm::runtime::Runtime &runtime,
                     const Gemma4AudioConfig &cfg,
                     infinilm::runtime::DataType dtype);

    infinilm::runtime::Tensor forward(
        infinilm::runtime::Runtime &runtime,
        const infinilm::runtime::Tensor &hidden_states,
        const infinilm::runtime::Tensor &pos_embed) const;

private:
    double grad_clip_{1e10};
    std::shared_ptr<Gemma4AudioFeedForward> feed_forward1_;
    std::shared_ptr<Gemma4AudioFeedForward> feed_forward2_;
    std::shared_ptr<Gemma4AudioAttention> self_attn_;
    std::shared_ptr<Gemma4AudioLightConv1d> lconv1d_;
    std::shared_ptr<infinilm::layers::RMSNorm> norm_pre_attn_;
    std::shared_ptr<infinilm::layers::RMSNorm> norm_post_attn_;
    std::shared_ptr<infinilm::layers::RMSNorm> norm_out_;
};

// 音频编码器主体：对应权重前缀 model.audio_tower.*（投影层 embed_audio 独立绑定在 Gemma4Model）
class Gemma4AudioModel : public infinilm::weights::ModelWeights {
public:
    Gemma4AudioModel(infinilm::runtime::Runtime &runtime,
                     const Gemma4AudioConfig &cfg,
                     size_t text_hidden_size,
                     infinilm::runtime::DataType dtype,
                     const engine::distributed::RankInfo &rank);

    // 支持 [T, M] 或 [1, T, M] Log-Mel 特征输入，输出 [T_out, output_proj_dims]
    infinilm::runtime::Tensor forward(
        infinilm::runtime::Runtime &runtime,
        const infinilm::runtime::Tensor &audio_features) const;

    const Gemma4AudioConfig &config() const { return cfg_; }

private:
    Gemma4AudioConfig cfg_;
    size_t text_hidden_size_{0};
    infinilm::runtime::DataType dtype_;

    infinilm::weights::Weight sub_conv0_w_;
    infinilm::weights::Weight sub_norm0_w_;
    infinilm::weights::Weight sub_conv1_w_;
    infinilm::weights::Weight sub_norm1_w_;
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> input_proj_linear_;
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> output_proj_;
    std::vector<std::shared_ptr<Gemma4AudioLayer>> layers_;

    infinilm::runtime::Tensor rel_pos_embed_;
};

} // namespace infinilm::models::gemma4
