import numpy as np
import pytest

from avlingua import AVLinguaConfig, AVLinguaModel, AVSample
from avlingua.config import EncoderConfig, LLMConfig, ProjectorConfig
from avlingua.data import synth_sample


@pytest.mark.parametrize("kind", ["linear", "mlp", "qformer"])
def test_end_to_end_generate(kind):
    cfg = AVLinguaConfig(projector=ProjectorConfig(kind=kind))
    model = AVLinguaModel.from_config(cfg)
    out = model.generate(synth_sample(seed=0), "画面里发生了什么？")
    assert isinstance(out.text, str) and out.text


def test_caption_and_answer_helpers():
    model = AVLinguaModel.from_config(AVLinguaConfig())
    sample = synth_sample(seed=3)
    assert model.caption(sample)
    assert model.answer(sample, "有声音吗？")


def test_encode_then_project_shapes():
    model = AVLinguaModel.from_config(AVLinguaConfig(projector=ProjectorConfig(kind="mlp")))
    seg = model.encode(synth_sample(seed=1))
    assert set(seg.available()) == {"audio", "video"}
    projected = model.project(seg)
    assert projected["audio"].shape[1] == model.llm.hidden_dim
    assert projected["video"].shape[1] == model.llm.hidden_dim


