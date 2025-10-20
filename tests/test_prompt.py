import numpy as np
import pytest

from avlingua.prompt import PromptBuilder
from avlingua.tokenizer import AUDIO_TOKEN, VIDEO_TOKEN


@pytest.fixture
def builder():
    return PromptBuilder()


def test_placeholder_expands_to_embeddings(builder):
    emb = {"video": np.zeros((5, 8)), "audio": np.zeros((3, 8))}
    prompt = builder.build(f"{VIDEO_TOKEN}{AUDIO_TOKEN}描述一下", emb)
    assert prompt.num_modality_tokens == 8
    assert prompt.modality_embeddings().shape == (8, 8)


def test_missing_modality_is_dropped(builder):
    prompt = builder.build(f"{VIDEO_TOKEN}只有视频", {"video": np.ones((4, 6))})
    # 没有 audio 占位符时不应报错，只有 video 段。
    modality_segs = [s for s in prompt.segments if s.kind == "modality"]
    assert len(modality_segs) == 1
    assert modality_segs[0].modality == "video"


def test_text_only_prompt(builder):
    prompt = builder.build("纯文本没有占位符", {})
    assert prompt.num_modality_tokens == 0
    assert prompt.modality_embeddings().shape == (0, 0)


def test_zero_length_embedding_skipped(builder):
    prompt = builder.build(f"{AUDIO_TOKEN}x", {"audio": np.zeros((0, 8))})
    assert prompt.num_modality_tokens == 0


def test_segment_order_preserved(builder):
    emb = {"video": np.zeros((2, 4)), "audio": np.zeros((2, 4))}
    prompt = builder.build(f"前{VIDEO_TOKEN}中{AUDIO_TOKEN}后", emb)
    kinds = [s.kind for s in prompt.segments]
    assert kinds == ["text", "modality", "text", "modality", "text"]
