#include "gemma4_unified_config.hpp"
#include <cmath>
#include <limits>
#include <stdexcept>

namespace infinilm::models::gemma4_unified {
namespace {

size_t positive_size(const nlohmann::json &object, const char *key) {
    const auto value = object.at(key).get<int64_t>();
    if (value <= 0) {
        throw std::invalid_argument(std::string("Gemma4 Unified requires a positive ") + key);
    }
    return static_cast<size_t>(value);
}

} // namespace

VisionConfig::VisionConfig(const nlohmann::json &vision)
    : embed_dim(positive_size(vision, "mm_embed_dim")),
      table_size(positive_size(vision, "mm_posemb_size")),
      epsilon(vision.at("rms_norm_eps").get<float>()) {
    const auto patch = positive_size(vision, "model_patch_size");
    if (patch > std::numeric_limits<size_t>::max() / 3 / patch
        || positive_size(vision, "output_proj_dims") != embed_dim
        || !std::isfinite(epsilon) || epsilon <= 0) {
        throw std::invalid_argument("Invalid Gemma4 Unified image projection geometry");
    }
    patch_dim = patch * patch * 3;
}

AudioConfig::AudioConfig(const nlohmann::json &audio)
    : frame_size(positive_size(audio, "audio_samples_per_token")),
      epsilon(audio.at("rms_norm_eps").get<float>()) {
    if (audio.value("model_type", std::string{}) != "gemma4_unified_audio"
        || positive_size(audio, "audio_embed_dim") != frame_size
        || positive_size(audio, "output_proj_dims") != frame_size
        || !std::isfinite(epsilon) || epsilon <= 0) {
        throw std::invalid_argument("Invalid Gemma4 Unified audio projection configuration");
    }
}

TextConfig::TextConfig(const config::ModelConfig &model) {
    const auto &root = model.get_config_json();
    const auto &text = root.at("text_config");
    if (root.at("model_type") != "gemma4_unified" || text.at("model_type") != "gemma4_unified_text") {
        throw std::invalid_argument("Gemma4 Unified requires its own nested text configuration");
    }
    if (!root.value("tie_word_embeddings", true) || !text.value("tie_word_embeddings", true)
        || text.value("attention_bias", false) || text.value("enable_moe_block", false)
        || text.value("num_kv_shared_layers", 0) != 0
        || text.value("hidden_size_per_layer_input", 0) != 0
        || text.value("use_double_wide_mlp", false)
        || text.value("use_bidirectional_attention", std::string{}) == "all"
        || text.value("hidden_activation", std::string{}) != "gelu_pytorch_tanh") {
        throw std::invalid_argument("Unsupported Gemma4 Unified text architecture");
    }
    if (const auto vision_config = root.find("vision_config"); vision_config != root.end() && !vision_config->is_null()) {
        vision.emplace(*vision_config);
    }
    if (const auto audio_config = root.find("audio_config"); audio_config != root.end() && !audio_config->is_null()) {
        audio.emplace(*audio_config);
    }

    hidden_size = positive_size(text, "hidden_size");
    intermediate_size = positive_size(text, "intermediate_size");
    vocab_size = positive_size(text, "vocab_size");
    heads = positive_size(text, "num_attention_heads");
    max_positions = positive_size(text, "max_position_embeddings");
    const auto layer_count = positive_size(text, "num_hidden_layers");
    sliding_window = positive_size(text, "sliding_window");
    bidirectional_vision = text.value("use_bidirectional_attention", std::string{}) == "vision";
    epsilon = text.at("rms_norm_eps").get<float>();
    logit_softcap = text.at("final_logit_softcapping").get<float>();
    dtype = model.get_dtype();
    if (!std::isfinite(epsilon) || epsilon <= 0 || !std::isfinite(logit_softcap) || logit_softcap <= 0
        || (dtype != runtime::DataType::kBFloat16 && dtype != runtime::DataType::kFloat32)) {
        throw std::invalid_argument("Unsupported Gemma4 Unified norm, softcap or dtype");
    }

    const auto &types = text.at("layer_types");
    if (!types.is_array() || types.size() != layer_count) {
        throw std::invalid_argument("Gemma4 Unified requires one attention type per layer");
    }
    for (const auto &value : types) {
        const auto type = value.get<std::string>();
        const bool sliding = type == "sliding_attention";
        if (!sliding && type != "full_attention") {
            throw std::invalid_argument("Unknown Gemma4 Unified attention type: " + type);
        }
        const bool shared_projection = !sliding && text.value("attention_k_eq_v", false);
        const auto dim = positive_size(text, sliding ? "head_dim" : "global_head_dim");
        const auto kv = positive_size(text, shared_projection ? "num_global_key_value_heads" : "num_key_value_heads");
        const auto &rope = text.at("rope_parameters").at(type);
        const auto theta = rope.at("rope_theta").get<double>();
        const auto factor = rope.value("factor", 1.0);
        const auto fraction = rope.value("partial_rotary_factor", 1.0);
        const auto rope_type = rope.at("rope_type").get<std::string>();
        if (dim % 2 || heads % kv || !std::isfinite(theta) || theta <= 0
            || !std::isfinite(factor) || factor <= 0 || !std::isfinite(fraction)
            || fraction <= 0 || fraction > 1
            || (rope_type != "proportional" && (rope_type != "default" || fraction != 1 || factor != 1))) {
            throw std::invalid_argument("Invalid Gemma4 Unified attention geometry");
        }
        attention.push_back({dim, kv, sliding ? sliding_window : 0,
                             static_cast<size_t>(fraction * (dim / 2)), theta,
                             1.0 / factor, shared_projection});
    }
}

std::shared_ptr<config::ModelConfig> create_model_config(std::shared_ptr<config::ModelConfig> model) {
    if (!model) {
        throw std::invalid_argument("Gemma4 Unified requires a configuration");
    }
    (void)TextConfig(*model);
    return model;
}

} // namespace infinilm::models::gemma4_unified
