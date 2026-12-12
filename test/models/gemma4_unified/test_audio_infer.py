"""Compare waveform preprocessing and MetaX greedy generation with Transformers."""

import base64
import hashlib
import json
import os
from pathlib import Path

import pytest
import torch
from infinilm import SamplingParams
from infinilm.multimodal.multimodal import resolve_multimodal_inputs


@pytest.fixture(scope="module")
def audio_reference():
    reference = os.environ.get("GEMMA4_UNIFIED_AUDIO_REFERENCE")
    if not reference:
        pytest.skip("Set GEMMA4_UNIFIED_AUDIO_REFERENCE for the MetaX audio fixtures")
    path = Path(reference)
    cases = [json.loads(line) for line in path.read_text().splitlines()]
    assert {case["name"] for case in cases} == {
        "tone",
        "silence",
        "two_audio",
        "image_audio",
        "speech",
    }
    return path.parent, {case["name"]: case for case in cases}


@pytest.mark.parametrize(
    "name", ["tone", "silence", "two_audio", "speech", "image_audio"]
)
def test_audio_text_greedy(engine, audio_reference, name):
    folder, cases = audio_reference
    case = cases[name]
    content = []
    for kind, value in case["content"]:
        if kind == "text":
            content.append({"type": "text", "text": value})
            continue
        source = folder / value
        if kind == "audio" and case["name"] == "silence":
            # Cover the OpenAI input_audio representation as well as audio_url.
            encoded = base64.b64encode(source.read_bytes()).decode("ascii")
            content.append(
                {
                    "type": "input_audio",
                    "input_audio": {"data": encoded, "format": "wav"},
                }
            )
        else:
            media_type = f"{kind}_url"
            content.append({"type": media_type, media_type: {"url": str(source)}})
    messages = [{"role": "user", "content": content}]
    processor = engine.engine.processor
    media = resolve_multimodal_inputs(messages)
    prompt = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    data = processor(
        prompt, images=media["images"], audios=media["audios"], return_tensors="pt"
    )
    assert data["input_ids"][0].tolist() == case["input_ids"]
    assert data["mm_token_type_ids"][0].tolist() == case["token_types"]
    assert data["input_features_mask"].tolist() == case["frame_mask"]
    assert data["input_features_mask"].sum(-1).tolist() == case["frames"]
    word_dtype = torch.int16 if processor.pixel_dtype == torch.bfloat16 else torch.int32
    payloads = [
        frames[mask].to(processor.pixel_dtype).view(word_dtype).contiguous().numpy()
        for frames, mask in zip(data["input_features"], data["input_features_mask"])
    ]
    assert [hashlib.sha256(value.tobytes()).hexdigest() for value in payloads] == case[
        "frame_hashes"
    ]

    [result] = engine.chat(
        messages,
        sampling_params=SamplingParams(
            max_tokens=8, temperature=1.0, top_k=1, top_p=1.0
        ),
        use_tqdm=False,
    )
    expected = case["generated_ids"]
    actual = result.outputs[0].token_ids
    match = actual == expected and result.prompt_token_ids == case["input_ids"]
    print(
        json.dumps(
            {
                "audio_case": case["name"],
                "frames": case["frames"],
                "actual": actual,
                "expected": expected,
                "match": match,
            }
        ),
        flush=True,
    )
    assert match
