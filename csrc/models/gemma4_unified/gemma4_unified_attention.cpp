#include "gemma4_unified_attention.hpp"
#include "../../execution/submit.hpp"
#include <algorithm>
#include <limits>

namespace infinilm::models::gemma4_unified {
namespace {

using execution::submit;
using runtime::Runtime;
using runtime::Tensor;
using namespace infini::ops;

// Proportional RoPE rotates within both halves of the full head. Frequencies
// above the configured pair count are zero, so those channels pass through.
class ProportionalRoPE final : public layers::RopeScalingConfig {
public:
    ProportionalRoPE(size_t pairs, float scale) : pairs_(pairs), scale_(scale) {}

    float get_freq_scale(size_t, size_t pair, float) const override {
        return pair < pairs_ ? scale_ : 0.0f;
    }

private:
    size_t pairs_;
    float scale_;
};

Tensor matrix_product(Runtime &runtime, const Tensor &lhs, const Tensor &rhs) {
    auto shape = lhs->shape();
    shape.back() = rhs->size(rhs->ndim() - 1);
    auto out = Tensor::empty(runtime, shape, lhs->dtype());
    submit<Gemm>(runtime, execution::RecordingPolicy::DeviceOnly, Gemm::DefaultConfig(runtime.device().type()),
                 lhs, rhs, std::optional<Tensor>{}, std::optional<float>{1.0f},
                 std::optional<float>{0.0f}, std::optional<int>{}, std::optional<int>{}, out);
    return out;
}

size_t visible_past(size_t past, size_t window) {
    return window ? std::min(past, window - 1) : past;
}

} // namespace

AttentionMasks make_attention_masks(Runtime &runtime, const TextConfig &config, size_t seq, size_t past,
                                    const std::optional<std::vector<size_t>> &image_spans) {
    if (seq == 1) {
        return {};
    }
    constexpr double negative_inf = -std::numeric_limits<double>::infinity();
    const auto device = runtime.device().type();
    auto causal = [&](size_t prefix) {
        auto mask = Tensor::empty(runtime, {seq, prefix + seq}, config.dtype);
        submit<Fill>(runtime, Fill::DefaultConfig(device), mask, negative_inf, mask);
        submit<Triu>(runtime, Triu::DefaultConfig(device), mask, static_cast<int64_t>(prefix + 1), mask);
        return mask;
    };

    auto full = causal(past);
    const auto window = config.sliding_window;
    const bool vision = config.bidirectional_vision && image_spans.has_value();
    if (!vision && past + seq <= window) {
        return {full, full};
    }

    const auto prefix = visible_past(past, window);
    auto sliding = causal(prefix);
    // Only sliding layers see future patches in the same image. Apply the
    // window lower bound last, including for images larger than the window.
    if (vision) {
        const auto &spans = *image_spans;
        for (size_t i = 0; i < spans.size(); i += 2) {
            const auto start = spans[i];
            const auto length = spans[i + 1] - start;
            auto block = sliding->narrow({{0, start, length}, {1, prefix + start, length}});
            submit<Fill>(runtime, Fill::DefaultConfig(device), block, 0.0, block);
        }
    }
    if (prefix + seq > window) {
        auto lower = Tensor::empty(runtime, sliding->shape(), config.dtype);
        const auto diagonal = static_cast<int64_t>(prefix) - static_cast<int64_t>(window);
        submit<Fill>(runtime, Fill::DefaultConfig(device), lower, negative_inf, lower);
        submit<Tril>(runtime, Tril::DefaultConfig(device), lower, diagonal, lower);
        submit<Add>(runtime, Add::DefaultConfig(device), sliding, lower, sliding);
    }
    return {full, sliding};
}

std::shared_ptr<layers::RoPE> create_rope(Runtime &runtime, const TextConfig &config,
                                          const AttentionConfig &attention) {
    return std::make_shared<layers::RoPE>(runtime, attention.head_dim, attention.head_dim,
                                          config.max_positions, attention.theta, layers::RoPE::Algo::GPT_NEOX,
                                          config.dtype, runtime.device(),
                                          std::make_shared<ProportionalRoPE>(attention.rotary_pairs, attention.frequency_scale));
}

Attention::Attention(Runtime &runtime, const TextConfig &config, const AttentionConfig &attention,
                     std::shared_ptr<layers::RoPE> rope)
    : config_(attention), heads_(config.heads), epsilon_(config.epsilon), rope_(std::move(rope)) {
    const auto q_size = heads_ * config_.head_dim;
    const auto kv_size = config_.kv_heads * config_.head_dim;
    query_ = bind_child("q_proj", std::make_shared<Linear>(runtime, config.hidden_size, q_size, false, config.dtype));
    key_ = bind_child("k_proj", std::make_shared<Linear>(runtime, config.hidden_size, kv_size, false, config.dtype));
    if (!config_.shared_kv_projection) {
        value_ = bind_child("v_proj", std::make_shared<Linear>(runtime, config.hidden_size, kv_size, false, config.dtype));
    }
    output_ = bind_child("o_proj", std::make_shared<Linear>(runtime, q_size, config.hidden_size, false, config.dtype));
    query_norm_ = bind_child("q_norm", std::make_shared<layers::RMSNorm>(runtime, config_.head_dim, epsilon_, config.dtype));
    key_norm_ = bind_child("k_norm", std::make_shared<layers::RMSNorm>(runtime, config_.head_dim, epsilon_, config.dtype));
    value_norm_weight_ = Tensor::empty_parameter(runtime, {config_.head_dim}, config.dtype);
    submit<Fill>(runtime, Fill::DefaultConfig(runtime.device().type()), value_norm_weight_, 1.0, value_norm_weight_);
}

Tensor Attention::forward(Runtime &runtime, Tensor input, const Tensor &positions,
                          const Tensor &cache, size_t past, const AttentionMasks &masks) const {
    const auto seq = input->size(1);
    const auto dim = config_.head_dim;
    const auto kv_heads = config_.kv_heads;
    const auto device = runtime.device().type();
    auto q = query_norm_->forward(runtime, query_->forward(runtime, input)->view({seq, heads_, dim}));
    auto k_raw = key_->forward(runtime, input)->view({seq, kv_heads, dim});
    auto v_raw = value_ ? value_->forward(runtime, input)->view({seq, kv_heads, dim}) : k_raw;
    auto k = key_norm_->forward(runtime, k_raw);
    auto v = Tensor::empty(runtime, v_raw->shape(), v_raw->dtype());
    submit<RmsNorm>(runtime, RmsNorm::DefaultConfig(device), v_raw, value_norm_weight_, epsilon_, v);

    auto flat_positions = positions->view({seq});
    q = rope_->forward(runtime, q, flat_positions, true);
    k = rope_->forward(runtime, k, flat_positions, true);

    auto keys = cache->narrow({{0, 0, 1}})->squeeze(0)->squeeze(0);
    auto values = cache->narrow({{0, 1, 1}})->squeeze(0)->squeeze(0);
    auto store = [&](const Tensor &states, const Tensor &destination) {
        submit<Copy>(runtime, Copy::DefaultConfig(device), states->permute({1, 0, 2}), false,
                     destination->narrow({{1, past, seq}}));
    };
    store(k, keys);
    store(v, values);

    const auto start = past - visible_past(past, config_.window);
    const auto visible = past + seq - start;
    keys = keys->narrow({{1, start, visible}});
    values = values->narrow({{1, start, visible}});
    auto queries = q->permute({1, 0, 2})->contiguous(runtime)->view({kv_heads, heads_ / kv_heads * seq, dim});
    auto scores = matrix_product(runtime, queries, keys->permute({0, 2, 1}));
    auto probabilities = scores->view({heads_, seq, visible});
    const auto &mask = config_.window ? masks.sliding : masks.full;
    if (mask) {
        submit<Add>(runtime, Add::DefaultConfig(device), probabilities, mask, probabilities);
    }
    submit<Softmax>(runtime, Softmax::DefaultConfig(device), probabilities,
                    int64_t{-1}, std::optional<infini::ops::DataType>{}, probabilities);
    auto attended = matrix_product(runtime, scores, values);
    auto merged = attended->view({heads_, seq, dim})->permute({1, 0, 2})->contiguous(runtime);
    auto flat = merged->view({1, seq, heads_ * dim});
    return output_->forward(runtime, flat);
}

} // namespace infinilm::models::gemma4_unified
