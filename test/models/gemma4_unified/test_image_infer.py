"""Check image preprocessing and real MetaX greedy decoding against Transformers."""

import hashlib
import json
import os
from pathlib import Path

import pytest
import torch
from infinilm import SamplingParams
from infinilm.multimodal.multimodal import resolve_multimodal_inputs


def test_image_text_greedy(engine):
    reference = os.environ.get("GEMMA4_UNIFIED_IMAGE_REFERENCE")
    if not reference:
        pytest.skip("Set GEMMA4_UNIFIED_IMAGE_REFERENCE for the MetaX image fixtures")
    path = Path(reference)
    entries = [json.loads(line) for line in path.read_text().splitlines()]
    assert {entry["name"] for entry in entries} == {
        "red",
        "stripes",
        "shapes",
        "two_images",
    }
    errors = []
    for case in entries:
        media = [
            {"type": "image_url", "image_url": {"url": str(path.parent / file)}}
            for file in case["files"]
        ]
        text = {"type": "text", "text": case["text"]}
        messages = [
            {
                "role": "user",
                "content": [text, *media] if case["text_first"] else [*media, text],
            }
        ]
        processor = engine.engine.processor
        prompt = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        images = resolve_multimodal_inputs(messages)["images"]
        data = processor(prompt, images=images, return_tensors="pt")
        assert data["input_ids"][0].tolist() == case["input_ids"]
        image_positions = data["input_ids"][0] == processor.image_token_id
        assert torch.equal(data["mm_token_type_ids"][0] == 1, image_positions)
        assert len(data["pixel_values"]) == len(case["files"])
        for patches, coords, expected_coords, checksum in zip(
            data["pixel_values"],
            data["image_position_ids"],
            case["positions"],
            case["pixel_hashes"],
        ):
            valid = (coords >= 0).all(dim=-1)
            assert coords[valid].tolist() == expected_coords
            word_dtype = (
                torch.int16 if processor.pixel_dtype == torch.bfloat16 else torch.int32
            )
            payload = patches[valid].to(processor.pixel_dtype).view(word_dtype).numpy()
            assert hashlib.sha256(payload.tobytes()).hexdigest() == checksum

        [result] = engine.chat(
            messages,
            sampling_params=SamplingParams(
                max_tokens=8, temperature=1.0, top_k=1, top_p=1.0
            ),
            use_tqdm=False,
        )
        actual = result.outputs[0].token_ids
        expected = case["generated_ids"]
        match = actual == expected and result.prompt_token_ids == case["input_ids"]
        print(
            json.dumps(
                {
                    "image_case": case["name"],
                    "patch_counts": [len(coords) for coords in case["positions"]],
                    "actual": actual,
                    "expected": expected,
                    "match": match,
                }
            ),
            flush=True,
        )
        if not match:
            errors.append(case["name"])
    assert not errors, f"Image greedy mismatches: {errors}"
