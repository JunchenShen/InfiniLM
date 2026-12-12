#include "../../execution/submit.hpp"
#include "../../global_state/forward_context.hpp"
#include "../../layers/embedding/embedding.hpp"
#include "../../layers/linear/dense.hpp"
#include "../models_registry.hpp"
#include "gemma4_unified_attention.hpp"
#include "gemma4_unified_image_projection.hpp"
#include <algorithm>
#include <base/tanh.h>
#include <cmath>
#include <stdexcept>

namespace infinilm::models::gemma4_unified {
namespace {

using execution::submit;
using layers::linear::ReplicatedLinear;
using runtime::Runtime;
using runtime::Tensor;
using namespace infini::ops;

template <class Op>
Tensor binary(Runtime &runtime, const Tensor &input, const Tensor &other) {
    auto result = Tensor::empty(runtime, input->shape(), input->dtype());
    submit<Op>(runtime, Op::DefaultConfig(runtime.device().type()), input, other, result);
    return result;
}

Tensor scalar(Runtime &runtime, runtime::DataType dtype, double value) {
    auto result = Tensor::empty_parameter(runtime, {1}, dtype);
    submit<Fill>(runtime, Fill::DefaultConfig(runtime.device().type()), result, value, result);
    return result;
}

class AudioProjection final : public weights::ModelWeights {
public:
    AudioProjection(Runtime &runtime, const AudioConfig &audio, const TextConfig &text)
        : config_(audio),
          norm_weight_(Tensor::empty_parameter(runtime, {audio.frame_size}, text.dtype)) {
        projection_ = bind_child("embedding_projection", std::make_shared<ReplicatedLinear>(
                                                             runtime, audio.frame_size, text.hidden_size, false, text.dtype));
        submit<Fill>(runtime, Fill::DefaultConfig(runtime.device().type()), norm_weight_, 1.0, norm_weight_);
    }

    Tensor forward(Runtime &runtime, Tensor frames) const {
        if (frames->device() != runtime.device() || frames->dtype() != norm_weight_->dtype()
            || frames->ndim() != 2 || frames->size(1) != config_.frame_size) {
            throw std::invalid_argument("Gemma4 Unified received invalid audio frames");
        }
        // The official audio embedder normalizes raw frames without learned scale.
        auto normalized = Tensor::empty(runtime, frames->shape(), frames->dtype());
        submit<RmsNorm>(runtime, RmsNorm::DefaultConfig(runtime.device().type()), frames,
                        norm_weight_, config_.epsilon, normalized);
        return projection_->forward(runtime, normalized);
    }

private:
    AudioConfig config_;
    Tensor norm_weight_;
    std::shared_ptr<ReplicatedLinear> projection_;
};

class FeedForward final : public weights::ModelWeights {
public:
    FeedForward(Runtime &runtime, const TextConfig &config) {
        const auto dim = config.hidden_size;
        const auto mid = config.intermediate_size;
        gate_ = bind_child("gate_proj", std::make_shared<ReplicatedLinear>(runtime, dim, mid, false, config.dtype));
        up_ = bind_child("up_proj", std::make_shared<ReplicatedLinear>(runtime, dim, mid, false, config.dtype));
        down_ = bind_child("down_proj", std::make_shared<ReplicatedLinear>(runtime, mid, dim, false, config.dtype));
    }

    Tensor forward(Runtime &runtime, Tensor input) const {
        auto gate = gate_->forward(runtime, input);
        auto activated = Tensor::empty(runtime, gate->shape(), gate->dtype());
        submit<Gelu>(runtime, Gelu::DefaultConfig(runtime.device().type()), gate, std::string{"tanh"}, activated);
        auto gated = binary<Mul>(runtime, activated, up_->forward(runtime, input));
        return down_->forward(runtime, gated);
    }

private:
    std::shared_ptr<ReplicatedLinear> gate_, up_, down_;
};

class DecoderLayer final : public weights::ModelWeights {
public:
    DecoderLayer(Runtime &runtime, const TextConfig &config, const AttentionConfig &attention,
                 std::shared_ptr<layers::RoPE> rope) {
        attention_ = bind_child("self_attn", std::make_shared<Attention>(runtime, config, attention, std::move(rope)));
        mlp_ = bind_child("mlp", std::make_shared<FeedForward>(runtime, config));
        auto norm = [&](const char *name) {
            return bind_child(name, std::make_shared<layers::RMSNorm>(runtime, config.hidden_size, config.epsilon, config.dtype));
        };
        input_norm_ = norm("input_layernorm");
        attention_norm_ = norm("post_attention_layernorm");
        mlp_input_norm_ = norm("pre_feedforward_layernorm");
        mlp_output_norm_ = norm("post_feedforward_layernorm");
        layer_scalar_ = bind_weight("layer_scalar", weights::Weight(runtime, {1}, config.dtype));
    }

    Tensor forward(Runtime &runtime, const Tensor &input, const Tensor &positions, const Tensor &cache, size_t past, const Tensor &image_mask) const {
        auto x = attention_->forward(runtime, input_norm_->forward(runtime, input), positions, cache, past, image_mask);
        x = binary<Add>(runtime, input, attention_norm_->forward(runtime, x));
        auto y = mlp_->forward(runtime, mlp_input_norm_->forward(runtime, x));
        y = binary<Add>(runtime, x, mlp_output_norm_->forward(runtime, y));
        return binary<Mul>(runtime, y, layer_scalar_);
    }

private:
    std::shared_ptr<Attention> attention_;
    std::shared_ptr<FeedForward> mlp_;
    std::shared_ptr<layers::RMSNorm> input_norm_, attention_norm_, mlp_input_norm_, mlp_output_norm_;
    Tensor layer_scalar_;
};

class UnifiedTextModel final : public InfinilmModel {
public:
    UnifiedTextModel(Runtime &runtime, std::shared_ptr<config::ModelConfig> model,
                     const engine::distributed::RankInfo &rank, backends::AttentionBackend backend,
                     const layers::moe::EPConfig &, bool use_mla)
        : config_(*model) {
        models::validate_runtime_construction(model, runtime, rank);
        if (rank.tp_size != 1 || rank.pp_size != 1 || use_mla || backend != backends::AttentionBackend::STATIC_ATTN) {
            throw std::invalid_argument("Gemma4 Unified text currently requires single-device static attention");
        }
        model_config_ = std::move(model);
        const auto &root = model_config_->get_config_json();
        const auto vision = root.find("vision_config");
        if (vision != root.end() && !vision->is_null()) {
            image_projection_ = bind_child("model.vision_embedder",
                                           std::make_shared<ImageProjection>(runtime, *vision, config_.hidden_size, config_.dtype));
            if (root.at("text_config").value("use_bidirectional_attention", std::string{}) == "vision") {
                vision_window_ = root.at("text_config").at("sliding_window").get<size_t>();
            }
        }
        if (config_.audio) {
            audio_projection_ = bind_child("model.embed_audio", std::make_shared<AudioProjection>(runtime, *config_.audio, config_));
        }
        embedding_ = bind_child("model.embed_tokens", std::make_shared<layers::Embedding>(runtime, config_.vocab_size, config_.hidden_size, std::nullopt, config_.dtype));
        norm_ = bind_child("model.norm", std::make_shared<layers::RMSNorm>(runtime, config_.hidden_size, config_.epsilon, config_.dtype));
        std::shared_ptr<layers::RoPE> sliding_rope, full_rope;
        for (const auto &attention : config_.attention) {
            auto &rope = attention.window ? sliding_rope : full_rope;
            if (!rope) {
                rope = create_rope(runtime, config_, attention);
            }
            layers_.push_back(bind_child("model.layers." + std::to_string(layers_.size()),
                                         std::make_shared<DecoderLayer>(runtime, config_, attention, rope)));
        }
        embedding_scale_ = scalar(runtime, config_.dtype, std::sqrt(static_cast<float>(config_.hidden_size)));
    }

    void reset_cache(const cache::CacheConfig *cache_config, global_state::ForwardContext &context,
                     backends::AttentionBackend backend, const engine::distributed::RankInfo &rank) override {
        cache::validate_backend_cache_config(cache_config, backend);
        if (!cache_config) {
            cache_config_.reset();
            context.kv_cache_vec.clear();
            return;
        }
        auto &runtime = context.require_runtime();
        cache::validate_cache_runtime(runtime, rank);
        const auto *static_config = dynamic_cast<const cache::StaticKVCacheConfig *>(cache_config);
        if (!static_config || static_config->max_batch_size() != 1) {
            throw std::invalid_argument("Gemma4 Unified text requires a single-row static cache");
        }
        std::vector<Tensor> caches;
        for (const auto &attention : config_.attention) {
            caches.push_back(cache::StaticKVCache::create_layer_kv_cache(
                runtime, rank, attention.head_dim, attention.head_dim, attention.kv_heads, attention.kv_heads,
                config_.max_positions, config_.dtype, *static_config));
        }
        cache_config_ = cache_config->unique_copy();
        context.kv_cache_vec = std::move(caches);
    }

    Output forward(const Input &input, global_state::ForwardContext &context) const override {
        auto &runtime = context.require_runtime();
        const auto &meta = context.attn_metadata;
        if (!input.input_ids || !input.position_ids || input.target_hidden_states
            || runtime.isGraphRecording() || context.kv_cache_vec.size() != layers_.size()
            || !meta.first_past_sequence_length || !meta.first_total_sequence_length) {
            throw std::invalid_argument("Gemma4 Unified requires eager input and static cache metadata");
        }
        const auto &ids = *input.input_ids;
        const auto &positions = *input.position_ids;
        if (ids->ndim() != 2 || ids->size(0) != 1 || ids->size(1) == 0 || positions->numel() != ids->numel()) {
            throw std::invalid_argument("Gemma4 Unified requires a single sequence and matching positions");
        }
        const auto seq = ids->size(1);
        const auto past = *meta.first_past_sequence_length;
        const auto limit = std::min(config_.max_positions, context.kv_cache_vec.front()->size(3));
        if (past > limit || seq > limit - past || *meta.first_total_sequence_length != past + seq) {
            throw std::invalid_argument("Gemma4 Unified received invalid cache lengths");
        }
        auto x = binary<Mul>(runtime, embedding_->forward(runtime, ids), embedding_scale_);
        auto merge_embeddings = [&](const Tensor &projected, size_t start, size_t end) {
            auto destination = x->narrow({{1, start, end - start}})->squeeze(0);
            submit<Copy>(runtime, Copy::DefaultConfig(runtime.device().type()), projected, false, destination);
        };
        Tensor image_mask;
        if (input.pixel_values || input.image_position_ids || input.visual_token_ranges) {
            if (!image_projection_ || past != 0 || !input.pixel_values
                || !input.image_position_ids || !input.visual_token_ranges) {
                throw std::invalid_argument("Gemma4 Unified images require complete prefill, patches, positions and spans");
            }
            const auto &images = *input.pixel_values;
            const auto &coordinates = *input.image_position_ids;
            const auto &spans = *input.visual_token_ranges;
            if (images.empty() || images.size() != coordinates.size() || spans.size() != 2 * images.size()) {
                throw std::invalid_argument("Gemma4 Unified image metadata count mismatch");
            }
            size_t previous_end = 0;
            for (size_t i = 0; i < images.size(); ++i) {
                const auto start = spans[2 * i];
                const auto end = spans[2 * i + 1];
                if (start < previous_end || end <= start || end > seq
                    || !images[i] || !coordinates[i] || images[i]->ndim() != 2
                    || images[i]->size(0) != end - start) {
                    throw std::invalid_argument("Gemma4 Unified invalid image token span");
                }
                auto projected = image_projection_->forward(runtime, images[i], coordinates[i]);
                merge_embeddings(projected, start, end);
                previous_end = end;
            }
            if (vision_window_) {
                image_mask = make_image_attention_mask(runtime, seq, vision_window_, config_.dtype, spans);
            }
        }
        if (input.audio_features || input.audio_token_ranges) {
            if (!audio_projection_ || past != 0 || !input.audio_features || !input.audio_token_ranges) {
                throw std::invalid_argument("Gemma4 Unified audio requires complete prefill, frames and spans");
            }
            const auto &clips = *input.audio_features;
            const auto &spans = *input.audio_token_ranges;
            if (clips.empty() || spans.size() != 2 * clips.size()) {
                throw std::invalid_argument("Gemma4 Unified audio metadata count mismatch");
            }
            size_t previous_end = 0;
            for (size_t i = 0; i < clips.size(); ++i) {
                const auto start = spans[2 * i];
                const auto end = spans[2 * i + 1];
                if (start < previous_end || end <= start || end > seq
                    || !clips[i] || clips[i]->ndim() != 2 || clips[i]->size(0) != end - start) {
                    throw std::invalid_argument("Gemma4 Unified invalid audio token span");
                }
                if (input.visual_token_ranges) {
                    const auto &visual = *input.visual_token_ranges;
                    for (size_t j = 0; j < visual.size(); j += 2) {
                        if (start < visual[j + 1] && visual[j] < end) {
                            throw std::invalid_argument("Gemma4 Unified image and audio token spans overlap");
                        }
                    }
                }
                merge_embeddings(audio_projection_->forward(runtime, clips[i]), start, end);
                previous_end = end;
            }
        }
        for (size_t i = 0; i < layers_.size(); ++i) {
            x = layers_[i]->forward(runtime, x, positions, context.kv_cache_vec[i], past, image_mask);
        }
        x = norm_->forward(runtime, x);
        auto head_input = input.sample_all_positions ? x : x->narrow({{1, seq - 1, 1}});
        auto logits = layers::linear::dense_projection(runtime, head_input, embedding_->weight(), std::nullopt);
        auto scaled = Tensor::empty(runtime, logits->shape(), logits->dtype());
        const auto device = runtime.device().type();
        submit<Mul>(runtime, Mul::DefaultConfig(device), logits, 1.0 / config_.logit_softcap, scaled);
        submit<Tanh>(runtime, Tanh::DefaultConfig(device), scaled, logits);
        submit<Mul>(runtime, Mul::DefaultConfig(device), logits, static_cast<double>(config_.logit_softcap), scaled);
        return {scaled, x};
    }

private:
    TextConfig config_;
    std::shared_ptr<layers::Embedding> embedding_;
    std::shared_ptr<layers::RMSNorm> norm_;
    std::vector<std::shared_ptr<DecoderLayer>> layers_;
    Tensor embedding_scale_;
    std::shared_ptr<ImageProjection> image_projection_;
    std::shared_ptr<AudioProjection> audio_projection_;
    size_t vision_window_{0};
};

INFINILM_REGISTER_EXPLICIT_CAUSAL_LM_MODEL(gemma4_unified, UnifiedTextModel, create_model_config);

} // namespace
} // namespace infinilm::models::gemma4_unified
