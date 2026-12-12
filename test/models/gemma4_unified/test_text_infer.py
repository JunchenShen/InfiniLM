"""Compare the MetaX InfiniLM text path with a pinned Transformers run."""

import json
import os
from pathlib import Path

import pytest
from infinilm import LLM, SamplingParams
from infinilm import _core as core
from infinilm.infer_engine import GenerationConfig


@pytest.fixture(scope="module")
def engine():
    model = os.environ.get("GEMMA4_UNIFIED_MODEL")
    if not model:
        pytest.skip("Set GEMMA4_UNIFIED_MODEL for MetaX")
    llm = LLM(
        model_path=model,
        device="metax",
        cache_type="static",
        max_batch_size=1,
        max_cache_len=2048,
        enable_prefix_caching=False,
    )
    try:
        yield llm
    finally:
        llm.close()


def test_fixed_greedy_prompts(engine):
    reference = os.environ.get("GEMMA4_UNIFIED_REFERENCE")
    if not reference:
        pytest.skip("Set GEMMA4_UNIFIED_REFERENCE to the Transformers token fixture")
    prompts_path = Path(__file__).with_name("text_prompts.json")
    prompts = json.loads(prompts_path.read_text(encoding="utf-8"))
    cases = [json.loads(line) for line in Path(reference).read_text().splitlines()]
    assert [case["prompt"] for case in cases] == prompts
    assert len(cases) >= 20
    assert len({case["prompt"] for case in cases}) == len(cases)
    errors = []
    for case in cases:
        messages = [
            {
                "role": "user",
                "content": [{"type": "text", "text": case["prompt"]}],
            }
        ]
        [result] = engine.chat(
            messages,
            sampling_params=SamplingParams(
                max_tokens=8, top_k=1, top_p=1.0, temperature=1.0
            ),
            use_tqdm=False,
        )
        actual = result.outputs[0].token_ids
        expected = case["generated_ids"]
        tokens_match = result.prompt_token_ids == case["input_ids"]
        print(
            json.dumps(
                {
                    "prompt": case["prompt"],
                    "prompt_tokens_match": tokens_match,
                    "actual": actual,
                    "expected": expected,
                    "match": tokens_match and actual == expected,
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
        if not tokens_match or actual != expected:
            errors.append(case["prompt"])
    assert not errors, f"Greedy mismatches ({len(errors)}/{len(cases)}): {errors}"


def test_sliding_window_prefill_and_decode(engine):
    reference = os.environ.get("GEMMA4_UNIFIED_WINDOW_REFERENCE")
    if not reference:
        pytest.skip("Set GEMMA4_UNIFIED_WINDOW_REFERENCE to the long-sequence fixture")
    case = json.loads(Path(reference).read_text())
    native = engine.engine.model_runner.model_engine
    config = native.hf_config["text_config"]
    assert config["max_position_embeddings"] == 262144
    assert len(case["input_ids"]) > config["sliding_window"]
    input_ids = core.from_list([case["input_ids"]], dtype=core.int64)
    generated = native.generate(
        input_ids,
        GenerationConfig(max_new_tokens=len(case["generated_ids"]), top_k=1, top_p=1.0),
    )
    actual = [int(token.to_numpy().reshape(-1)[0]) for token in generated]
    print(
        "WINDOW_ACTUAL",
        len(case["input_ids"]),
        actual,
        "EXPECTED",
        case["generated_ids"],
    )
    assert actual == case["generated_ids"]
