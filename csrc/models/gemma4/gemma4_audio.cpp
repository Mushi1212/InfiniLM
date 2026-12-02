#include "gemma4_audio.hpp"
#include <stdexcept>

namespace infinilm::models::gemma4 {

using infinilm::runtime::DataType;
using infinilm::runtime::Runtime;
using infinilm::runtime::Tensor;

Gemma4AudioModel::Gemma4AudioModel(Runtime &,
                                   const Gemma4AudioConfig &cfg,
                                   size_t text_hidden_size,
                                   DataType,
                                   const engine::distributed::RankInfo &)
    : cfg_(cfg), text_hidden_size_(text_hidden_size) {
    // TODO(M2): 按 cfg_ 绑定 subsampling_conv、conformer layers 与 embed_audio 投影权重
}

Tensor Gemma4AudioModel::forward(Runtime &, const Tensor &) const {
    // 遵循赛题 4.6：算子/路径未实现时显式失败，严禁静默降级或 CPU fallback
    throw std::runtime_error("Gemma4AudioModel::forward is not implemented yet (planned for M2)");
}

} // namespace infinilm::models::gemma4
