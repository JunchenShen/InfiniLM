#include "gemma4_unified_audio_projection.hpp"
#include "../../execution/submit.hpp"
#include <stdexcept>

namespace infinilm::models::gemma4_unified {

using execution::submit;
using layers::linear::ReplicatedLinear;
using runtime::Runtime;
using runtime::Tensor;
using namespace infini::ops;

AudioProjection::AudioProjection(Runtime &runtime, const AudioConfig &audio, const TextConfig &text)
    : config_(audio),
      norm_weight_(Tensor::empty_parameter(runtime, {audio.frame_size}, text.dtype)) {
    projection_ = bind_child("embedding_projection", std::make_shared<ReplicatedLinear>(
                                                         runtime, audio.frame_size, text.hidden_size, false, text.dtype));
    submit<Fill>(runtime, Fill::DefaultConfig(runtime.device().type()), norm_weight_, 1.0, norm_weight_);
}

Tensor AudioProjection::forward(Runtime &runtime, const Tensor &frames) const {
    if (frames->device() != runtime.device() || frames->dtype() != norm_weight_->dtype()
        || frames->size(1) != config_.frame_size) {
        throw std::invalid_argument("Gemma4 Unified received invalid audio frames");
    }
    // The official audio embedder normalizes raw frames without learned scale.
    auto normalized = Tensor::empty(runtime, frames->shape(), frames->dtype());
    submit<RmsNorm>(runtime, RmsNorm::DefaultConfig(runtime.device().type()), frames,
                    norm_weight_, config_.epsilon, normalized);
    return projection_->forward(runtime, normalized);
}

} // namespace infinilm::models::gemma4_unified
