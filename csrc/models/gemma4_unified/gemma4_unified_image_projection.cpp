#include "gemma4_unified_image_projection.hpp"
#include "../../execution/submit.hpp"
#include "../../layers/linear/dense.hpp"
#include "runtime/custom_types.h"
#include "runtime/runtime.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace infinilm::models::gemma4_unified {
namespace {

using execution::submit;
using runtime::Runtime;
using runtime::Tensor;
using namespace infini::ops;

size_t positive_size(const nlohmann::json &config, const char *name) {
    const auto value = config.at(name).get<int64_t>();
    if (value <= 0) {
        throw std::invalid_argument(std::string("Gemma4 Unified vision requires positive ") + name);
    }
    return static_cast<size_t>(value);
}

template <typename T>
void upload_image_mask(Runtime &runtime, Tensor &mask, const std::vector<int> &groups,
                       size_t window, T masked) {
    const auto seq = groups.size();
    std::vector<T> values(seq * seq);
    for (size_t query = 0; query < seq; ++query) {
        const auto first_key = query >= window ? query - window + 1 : 0;
        for (size_t key = 0; key < seq; ++key) {
            const bool same_image = groups[query] >= 0 && groups[query] == groups[key];
            if (key < first_key || (key > query && !same_image)) {
                values[query * seq + key] = masked;
            }
        }
    }
    runtime.memcpyH2D(mask->data(), values.data(), values.size() * sizeof(T), false);
}

} // namespace

ImageProjection::ImageProjection(Runtime &runtime, const nlohmann::json &config,
                                 size_t text_size, runtime::DataType dtype) {
    const auto patch = positive_size(config, "model_patch_size");
    if (patch > std::sqrt(std::numeric_limits<size_t>::max() / 3.0)) {
        throw std::invalid_argument("Gemma4 Unified image patch width is too large");
    }
    patch_dim_ = patch * patch * 3;
    embed_dim_ = positive_size(config, "mm_embed_dim");
    const auto table_size = positive_size(config, "mm_posemb_size");
    epsilon_ = config.at("rms_norm_eps").get<float>();
    if (positive_size(config, "output_proj_dims") != embed_dim_ || !std::isfinite(epsilon_) || epsilon_ <= 0) {
        throw std::invalid_argument("Invalid Gemma4 Unified image projection geometry");
    }

    // The upstream embedder uses torch.nn.LayerNorm's default epsilon. The
    // vision-config epsilon applies only to the unscaled RMS normalization.
    constexpr double layer_norm_eps = 1e-5;
    patch_ln1_ = bind_child("patch_ln1", std::make_shared<layers::LayerNorm>(runtime, patch_dim_, layer_norm_eps, dtype));
    patch_dense_ = bind_child("patch_dense", std::make_shared<layers::linear::ReplicatedLinear>(runtime, patch_dim_, embed_dim_, true, dtype));
    patch_ln2_ = bind_child("patch_ln2", std::make_shared<layers::LayerNorm>(runtime, embed_dim_, layer_norm_eps, dtype));
    pos_norm_ = bind_child("pos_norm", std::make_shared<layers::LayerNorm>(runtime, embed_dim_, layer_norm_eps, dtype));
    projection_ = bind_child("embedding_projection", std::make_shared<layers::linear::ReplicatedLinear>(runtime, embed_dim_, text_size, false, dtype));
    positions_ = bind_weight("pos_embedding", weights::Weight(runtime, {table_size, 2, embed_dim_}, dtype));
    rms_weight_ = Tensor::empty_parameter(runtime, {embed_dim_}, dtype);
    submit<Fill>(runtime, Fill::DefaultConfig(runtime.device().type()), rms_weight_, 1.0, rms_weight_);
}

Tensor ImageProjection::forward(Runtime &runtime, Tensor pixels, const Tensor &positions) const {
    if (pixels->device() != runtime.device() || positions->device() != runtime.device()
        || pixels->ndim() != 2 || pixels->size(1) != patch_dim_ || pixels->dtype() != positions_->dtype()
        || positions->ndim() != 2 || positions->size(1) != 2 || positions->size(0) != pixels->size(0)
        || positions->dtype() != runtime::DataType::kInt64 || pixels->size(0) == 0) {
        throw std::invalid_argument("Gemma4 Unified image projection received invalid patch tensors");
    }
    auto x = patch_ln1_->forward(runtime, pixels);
    // Include the bias in the GEMM's FP32 accumulator. A separate BF16
    // Add would round the dot product before applying the bias.
    const auto device = runtime.device().type();
    const auto dtype = pixels->dtype();
    const auto patch_count = pixels->size(0);
    constexpr size_t gemm_alignment = 16;
    const auto augmented_dim = (patch_dim_ / gemm_alignment + 1) * gemm_alignment;
    auto augmented_pixels = Tensor::empty(runtime, {patch_count, augmented_dim}, dtype);
    auto augmented_weight = Tensor::empty(runtime, {embed_dim_, augmented_dim}, dtype);
    submit<Fill>(runtime, Fill::DefaultConfig(device), augmented_pixels, 0.0, augmented_pixels);
    submit<Fill>(runtime, Fill::DefaultConfig(device), augmented_weight, 0.0, augmented_weight);
    auto pixel_features = augmented_pixels->narrow({{1, 0, patch_dim_}});
    auto pixel_ones = augmented_pixels->narrow({{1, patch_dim_, 1}});
    auto weight_features = augmented_weight->narrow({{1, 0, patch_dim_}});
    auto weight_bias = augmented_weight->narrow({{1, patch_dim_, 1}})->squeeze(1);
    submit<Copy>(runtime, Copy::DefaultConfig(device), x, false, pixel_features);
    submit<Fill>(runtime, Fill::DefaultConfig(device), pixel_ones, 1.0, pixel_ones);
    submit<Copy>(runtime, Copy::DefaultConfig(device), patch_dense_->weight(), false, weight_features);
    submit<Copy>(runtime, Copy::DefaultConfig(device), patch_dense_->bias(), false, weight_bias);
    x = layers::linear::dense_projection(runtime, augmented_pixels, augmented_weight, std::nullopt);
    x = patch_ln2_->forward(runtime, x);
    auto gather_axis = [&](size_t axis) {
        auto table = positions_->narrow({{1, axis, 1}})->squeeze(1)->contiguous(runtime);
        auto index = positions->narrow({{1, axis, 1}})->squeeze(1)->contiguous(runtime);
        auto result = Tensor::empty(runtime, x->shape(), x->dtype());
        submit<Embedding>(runtime, Embedding::DefaultConfig(device), index, table, result);
        return result;
    };
    auto x_positions = gather_axis(0);
    auto y_positions = gather_axis(1);
    submit<Add>(runtime, Add::DefaultConfig(device), x_positions, y_positions, x_positions);
    submit<Add>(runtime, Add::DefaultConfig(device), x, x_positions, x);
    x = pos_norm_->forward(runtime, x);
    auto normalized = Tensor::empty(runtime, x->shape(), x->dtype());
    submit<RmsNorm>(runtime, RmsNorm::DefaultConfig(device), x, rms_weight_, epsilon_, normalized);
    return projection_->forward(runtime, normalized);
}

Tensor make_image_attention_mask(Runtime &runtime, size_t seq, size_t window,
                                 runtime::DataType dtype, const std::vector<size_t> &spans) {
    std::vector<int> groups(seq, -1);
    for (size_t i = 0; i < spans.size(); i += 2) {
        std::fill(groups.begin() + spans[i], groups.begin() + spans[i + 1], static_cast<int>(i / 2));
    }
    auto mask = Tensor::empty(runtime, {seq, seq}, dtype);
    const auto masked = -std::numeric_limits<float>::infinity();
    if (dtype == runtime::DataType::kBFloat16) {
        upload_image_mask(runtime, mask, groups, window, ::utils::cast<bf16_t, float>(masked));
    } else {
        upload_image_mask(runtime, mask, groups, window, masked);
    }
    return mask;
}

} // namespace infinilm::models::gemma4_unified
