import os

import pytest
from infinilm import LLM


@pytest.fixture(scope="session")
def accelerator():
    device = os.environ.get("GEMMA4_UNIFIED_DEVICE", "metax")
    if device not in {"metax", "mars"}:
        raise ValueError("GEMMA4_UNIFIED_DEVICE must be metax or mars")
    return device


@pytest.fixture(scope="session")
def engine(accelerator):
    model = os.environ.get("GEMMA4_UNIFIED_MODEL")
    if not model:
        pytest.skip("Set GEMMA4_UNIFIED_MODEL for MetaX or Mars")
    llm = LLM(
        model_path=model,
        device=accelerator,
        cache_type="static",
        max_batch_size=1,
        max_cache_len=2048,
        enable_prefix_caching=False,
    )
    try:
        yield llm
    finally:
        llm.close()
