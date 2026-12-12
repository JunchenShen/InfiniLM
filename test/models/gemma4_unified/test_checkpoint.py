import pytest
from infinilm.modeling_utils import _remap_gemma4_unified


def test_remap_text_and_media_weights():
    embeddings = object()
    projection = object()
    state = {
        "model.language_model.embed_tokens.weight": embeddings,
        "model.language_model.layers.5.self_attn.k_proj.weight": projection,
        "model.embed_vision.embedding_projection.weight": projection,
        "model.vision_embedder.pos_embedding": embeddings,
        "model.embed_audio.embedding_projection.weight": projection,
    }
    assert _remap_gemma4_unified(state) == {
        "model.embed_tokens.weight": embeddings,
        "model.layers.5.self_attn.k_proj.weight": projection,
        "model.vision_embedder.embedding_projection.weight": projection,
        "model.vision_embedder.pos_embedding": embeddings,
        "model.embed_audio.embedding_projection.weight": projection,
    }


@pytest.mark.parametrize("key", ["unrelated.weight", "model.other.unexpected"])
def test_unexpected_checkpoint_key_is_rejected(key):
    with pytest.raises(ValueError, match="Unexpected Gemma4 Unified checkpoint key"):
        _remap_gemma4_unified({key: object()})


def test_duplicate_vision_projection_is_rejected():
    with pytest.raises(ValueError, match="Duplicate Gemma4 Unified"):
        _remap_gemma4_unified(
            {
                "model.embed_vision.embedding_projection.weight": object(),
                "model.vision_embedder.embedding_projection.weight": object(),
            }
        )
