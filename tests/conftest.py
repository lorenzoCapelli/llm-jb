import pytest


@pytest.fixture(scope="session")
def gpt2_tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained("gpt2")


@pytest.fixture(scope="session")
def gpt2_model():
    from transformer_lens import HookedTransformer

    return HookedTransformer.from_pretrained("gpt2", device="cpu")


@pytest.fixture(scope="session")
def llama3_tokenizer():
    """The target model's tokenizer. Gated on HuggingFace, so tests that
    need it skip rather than fail when the token/licence is missing."""
    from transformers import AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained("meta-llama/Meta-Llama-3-8B-Instruct")
    except Exception as e:  # gated / offline / no HF_TOKEN
        pytest.skip(f"Llama-3 tokenizer unavailable: {e}")
