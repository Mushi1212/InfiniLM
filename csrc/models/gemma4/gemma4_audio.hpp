#pragma once

// Gemma 4 音频 Conformer 编码器骨架（仅 E2B/E4B 启用，31B/26B-A4B 严格隔离；M2 阶段补齐）

#include "../../engine/distributed/distributed.hpp"
#include "../../runtime/runtime.hpp"
#include "../../weights/weights.hpp"
#include "gemma4_config.hpp"

namespace infinilm::models::gemma4 {

// 音频编码器：对应权重前缀 model.audio_tower.* 与 model.embed_audio.*
class Gemma4AudioModel : public infinilm::weights::ModelWeights {
public:
    Gemma4AudioModel(infinilm::runtime::Runtime &runtime,
                     const Gemma4AudioConfig &cfg,
                     size_t text_hidden_size,
                     infinilm::runtime::DataType dtype,
                     const engine::distributed::RankInfo &rank);

    infinilm::runtime::Tensor forward(
        infinilm::runtime::Runtime &runtime,
        const infinilm::runtime::Tensor &audio_features) const;

    const Gemma4AudioConfig &config() const { return cfg_; }

private:
    Gemma4AudioConfig cfg_;
    size_t text_hidden_size_{0};
};

} // namespace infinilm::models::gemma4
