import os

import pytest
from infinilm import LLM


@pytest.fixture(scope="session")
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
