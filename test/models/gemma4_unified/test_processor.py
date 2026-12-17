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


def test_audio_backend_compatibility(monkeypatch):
    from infinilm.processors.gemma4_unified_processor import _load_waveform
    from transformers import audio_utils

    calls = []
    waveform = object()

    def load(source, sampling_rate, timeout, backend):
        assert (source, sampling_rate, timeout) == ("test.wav", 16000, 30)
        calls.append(backend)
        if backend == "soundfile":
            raise ValueError("Unknown backend 'soundfile'; expected 'torchaudio'.")
        return waveform

    monkeypatch.setattr(audio_utils, "load_audio", load)
    assert _load_waveform("test.wav", 16000) is waveform
    assert calls == ["soundfile", "torchaudio"]


def test_audio_decode_errors_propagate(monkeypatch):
    from infinilm.processors.gemma4_unified_processor import _load_waveform
    from transformers import audio_utils

    def load(source, **kwargs):
        assert kwargs["backend"] == "soundfile"
        raise ValueError("Invalid waveform")

    monkeypatch.setattr(audio_utils, "load_audio", load)
    with pytest.raises(ValueError, match="Invalid waveform"):
        _load_waveform("invalid.wav", 16000)
