#pragma once

#include "../../layers/linear/linear.hpp"
#include "gemma4_unified_config.hpp"

namespace infinilm::models::gemma4_unified {

class AudioProjection final : public weights::ModelWeights {
public:
    AudioProjection(runtime::Runtime &runtime, const AudioConfig &audio, const TextConfig &text);
    runtime::Tensor forward(runtime::Runtime &runtime, const runtime::Tensor &frames) const;

private:
    AudioConfig config_;
    runtime::Tensor norm_weight_;
    std::shared_ptr<layers::linear::ReplicatedLinear> projection_;
};

} // namespace infinilm::models::gemma4_unified
