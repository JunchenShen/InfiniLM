import pytest
from infinilm.modeling_utils import _remap_gemma4_unified_text


def test_remap_text_prefix_and_skip_known_media_keys():
    embeddings = object()
    projection = object()
    state = {
        "model.language_model.embed_tokens.weight": embeddings,
        "model.language_model.layers.5.self_attn.k_proj.weight": projection,
        "model.embed_audio.embedding_projection.weight": object(),
    }
    assert _remap_gemma4_unified_text(state) == {
        "model.embed_tokens.weight": embeddings,
        "model.layers.5.self_attn.k_proj.weight": projection,
    }


@pytest.mark.parametrize(
    "key", ["unrelated.weight", "model.vision_embedder.unexpected"]
)
def test_unexpected_checkpoint_key_is_rejected(key):
    with pytest.raises(ValueError, match="Unexpected Gemma4 Unified checkpoint key"):
        _remap_gemma4_unified_text({key: object()})
