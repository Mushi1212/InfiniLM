#pragma once

// Gemma 4 视觉编码器骨架（M2 阶段补齐 ViT 前向、动态分辨率池化与 Image Projection）

#include "../../engine/distributed/distributed.hpp"
#include "../../runtime/runtime.hpp"
#include "../../weights/weights.hpp"
#include "gemma4_config.hpp"

namespace infinilm::models::gemma4 {

// 视觉编码器：对应权重前缀 model.vision_tower.* 与 model.embed_vision.*
class Gemma4VisionModel : public infinilm::weights::ModelWeights {
public:
    Gemma4VisionModel(infinilm::runtime::Runtime &runtime,
                      const Gemma4VisionConfig &cfg,
                      size_t text_hidden_size,
                      infinilm::runtime::DataType dtype,
                      const engine::distributed::RankInfo &rank);

    infinilm::runtime::Tensor forward(
        infinilm::runtime::Runtime &runtime,
        const infinilm::runtime::Tensor &pixel_values) const;

    const Gemma4VisionConfig &config() const { return cfg_; }

private:
    Gemma4VisionConfig cfg_;
    size_t text_hidden_size_{0};
};

} // namespace infinilm::models::gemma4
