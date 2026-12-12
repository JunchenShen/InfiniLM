"""Media dispatch and span checks without downloading a checkpoint."""

import pytest
from infinilm.multimodal.multimodal import has_multimodal_inputs
from infinilm.processors.gemma4_unified_processor import Gemma4UnifiedProcessor


@pytest.mark.parametrize("kind", ["image_url", "audio_url", "input_audio"])
def test_media_after_text_turn(kind):
    messages = [{"role": "system", "content": "Answer briefly."}]
    assert not has_multimodal_inputs(messages)
    messages.append({"role": "user", "content": [{"type": kind}]})
    assert has_multimodal_inputs(messages)


def test_interleaved_media_spans():
    processor = Gemma4UnifiedProcessor.__new__(Gemma4UnifiedProcessor)
    processor.image_token_id = 1
    processor.audio_token_id = 2
    ids = [2, 2, 0, 1, 1, 1, 0, 2]
    assert processor._token_spans(ids, 2) == [(0, 2), (7, 8)]
    assert processor.get_mm_token_index_list(
        ids, image_ids=["photo"], audio_ids=["first", "last"]
    ) == [
        {"start_index": 0, "identifier": "first"},
        {"start_index": 3, "identifier": "photo"},
        {"start_index": 7, "identifier": "last"},
    ]
    with pytest.raises(ValueError, match="media count"):
        processor.get_mm_token_index_list(ids, image_ids=["photo"], audio_ids=["first"])
