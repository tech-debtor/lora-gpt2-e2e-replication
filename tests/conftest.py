import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@pytest.fixture(scope="session")
def tok():
    from transformers import GPT2TokenizerFast
    return GPT2TokenizerFast.from_pretrained(os.environ.get("GPT2_TOKENIZER", "openai-community/gpt2"))


@pytest.fixture(scope="session")
def e2e_dir():
    from lora_repro.data import download_e2e
    return os.environ.get("E2E_DATA_DIR") or download_e2e(os.path.join(os.path.dirname(__file__), "..", "data", "e2e"))
