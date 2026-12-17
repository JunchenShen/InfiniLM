from infinilm import _core as core


def test_official_encoder_free_config(engine, accelerator):
    native = engine.engine.model_runner.model_engine
    config = native.hf_config
    assert config["model_type"] == "gemma4_unified"
    text = config["text_config"]
    assert text["model_type"] == "gemma4_unified_text"
    assert text["max_position_embeddings"] == 262144
    assert text["sliding_window"] == 1024
    assert set(text["layer_types"]) == {"full_attention", "sliding_attention"}
    audio = config["audio_config"]
    assert audio["model_type"] == "gemma4_unified_audio"
    assert audio["audio_samples_per_token"] == audio["output_proj_dims"] == 640
    keys = set(native.state_dict_keyname())
    assert "model.embed_audio.embedding_projection.weight" in keys
    assert "model.vision_embedder.embedding_projection.weight" in keys
    (weights,) = native.state_dict()
    assert set(weights) == keys
    assert len(weights) == 677
    devices = {core.Tensor(weight).device.type for weight in weights.values()}
    assert devices == {accelerator}
    print(f"Gemma4 Unified loaded {len(weights)} named weights on {devices}")
