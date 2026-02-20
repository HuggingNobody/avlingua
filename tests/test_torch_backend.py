"""torch 后端的冒烟测试；缺少可选依赖时自动跳过。"""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from avlingua.llm.torch_backend import TorchCausalLLM  # noqa: E402
from avlingua.prompt import PromptBuilder  # noqa: E402
from avlingua.tokenizer import VIDEO_TOKEN  # noqa: E402


@pytest.fixture(scope="module")
def backend():
    # 用最小的公开模型做冒烟测试。
    return TorchCausalLLM(model_name="sshleifer/tiny-gpt2", hidden_dim=2)


def test_merge_embeds_concatenates(backend):
    emb = {"video": np.zeros((3, backend.hidden_dim), dtype=np.float64)}
    prompt = PromptBuilder().build(f"{VIDEO_TOKEN}描述", emb)
    merged = backend._merge_embeds(prompt)
    assert merged.shape[0] == 1
    assert merged.shape[-1] == backend.hidden_dim


def test_generate_returns_text(backend):
    from avlingua.generation import GenerationConfig

    emb = {"video": np.zeros((2, backend.hidden_dim), dtype=np.float64)}
    prompt = PromptBuilder().build(f"{VIDEO_TOKEN}hello", emb)
    out = backend.generate(prompt, GenerationConfig(max_new_tokens=3))
    assert isinstance(out.text, str)
