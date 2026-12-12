#pragma once

#include "../../layers/linear/linear.hpp"
#include "../../layers/normalization/rmsnorm.hpp"
#include "../../layers/rotary_embedding/rope.hpp"
#include "gemma4_unified_config.hpp"

namespace infinilm::models::gemma4_unified {

// Construct once per forward. Single-token decode needs no additive mask.
struct AttentionMasks {
    runtime::Tensor full;
    runtime::Tensor sliding;
};

AttentionMasks make_attention_masks(runtime::Runtime &runtime, const TextConfig &config,
                                    size_t seq, size_t past,
                                    const std::optional<std::vector<size_t>> &image_spans);

class Attention final : public weights::ModelWeights {
public:
    Attention(runtime::Runtime &runtime, const TextConfig &config,
              const AttentionConfig &attention, std::shared_ptr<layers::RoPE> rope);

    runtime::Tensor forward(runtime::Runtime &runtime, runtime::Tensor input,
                            const runtime::Tensor &positions, const runtime::Tensor &cache,
                            size_t past, const AttentionMasks &masks) const;

private:
    using Linear = layers::linear::ReplicatedLinear;
    AttentionConfig config_;
    size_t heads_;
    float epsilon_;
    std::shared_ptr<Linear> query_, key_, value_, output_;
    std::shared_ptr<layers::RMSNorm> query_norm_, key_norm_;
    std::shared_ptr<layers::RoPE> rope_;
    runtime::Tensor value_norm_weight_;
};

std::shared_ptr<layers::RoPE> create_rope(runtime::Runtime &runtime, const TextConfig &config,
                                          const AttentionConfig &attention);

} // namespace infinilm::models::gemma4_unified
