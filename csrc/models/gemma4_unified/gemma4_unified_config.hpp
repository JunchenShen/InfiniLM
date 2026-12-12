#pragma once

#include "../../config/model_config.hpp"
#include <optional>

namespace infinilm::models::gemma4_unified {

struct AttentionConfig {
    size_t head_dim;
    size_t kv_heads;
    size_t window;
    size_t rotary_pairs;
    double theta;
    double frequency_scale;
    bool shared_kv_projection;
};

struct VisionConfig {
    explicit VisionConfig(const nlohmann::json &vision);

    size_t patch_dim;
    size_t embed_dim;
    size_t table_size;
    float epsilon;
};

struct AudioConfig {
    explicit AudioConfig(const nlohmann::json &audio);

    size_t frame_size;
    float epsilon;
};

struct TextConfig {
    explicit TextConfig(const config::ModelConfig &model);

    size_t hidden_size;
    size_t intermediate_size;
    size_t vocab_size;
    size_t heads;
    size_t max_positions;
    size_t sliding_window;
    bool bidirectional_vision;
    float epsilon;
    float logit_softcap;
    runtime::DataType dtype;
    std::vector<AttentionConfig> attention;
    std::optional<VisionConfig> vision;
    std::optional<AudioConfig> audio;
};

std::shared_ptr<config::ModelConfig> create_model_config(std::shared_ptr<config::ModelConfig> model);

} // namespace infinilm::models::gemma4_unified
