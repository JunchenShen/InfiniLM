#pragma once

#include "../../config/model_config.hpp"
#include "../../layers/linear/linear.hpp"
#include "../../layers/normalization/layer_norm.hpp"

namespace infinilm::models::gemma4_unified {

class ImageProjection final : public weights::ModelWeights {
public:
    ImageProjection(runtime::Runtime &runtime, const nlohmann::json &config,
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

// Only sliding layers allow a patch to see later patches of the same image.
// The mask contains only host-side sequence metadata, never model activations.
runtime::Tensor make_image_attention_mask(runtime::Runtime &runtime, size_t seq,
                                          size_t window, runtime::DataType dtype,
                                          const std::vector<size_t> &spans);

} // namespace infinilm::models::gemma4_unified
