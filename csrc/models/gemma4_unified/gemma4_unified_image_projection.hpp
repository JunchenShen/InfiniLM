#pragma once

#include "../../layers/linear/linear.hpp"
#include "../../layers/normalization/layer_norm.hpp"
#include "gemma4_unified_config.hpp"

namespace infinilm::models::gemma4_unified {

class ImageProjection final : public weights::ModelWeights {
public:
    ImageProjection(runtime::Runtime &runtime, const VisionConfig &config,
                    size_t text_size, runtime::DataType dtype);
    runtime::Tensor forward(runtime::Runtime &runtime, runtime::Tensor pixels,
                            const runtime::Tensor &positions) const;

private:
    size_t patch_dim_, embed_dim_;
    float epsilon_;
    std::shared_ptr<layers::LayerNorm> patch_ln1_, patch_ln2_, pos_norm_;
    std::shared_ptr<layers::linear::ReplicatedLinear> patch_dense_, projection_;
    runtime::Tensor positions_, rms_weight_;
};

} // namespace infinilm::models::gemma4_unified
