#pragma once

#include "../../config/model_config.hpp"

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

struct TextConfig {
    explicit TextConfig(const config::ModelConfig &model);

    size_t hidden_size;
    size_t intermediate_size;
    size_t vocab_size;
    size_t heads;
    size_t max_positions;
    float epsilon;
    float logit_softcap;
    runtime::DataType dtype;
    std::vector<AttentionConfig> attention;
};

std::shared_ptr<config::ModelConfig> create_model_config(std::shared_ptr<config::ModelConfig> model);

} // namespace infinilm::models::gemma4_unified
