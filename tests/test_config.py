import json

import pytest

from avlingua.config import (
    AVLinguaConfig,
    EncoderConfig,
    LLMConfig,
    ProjectorConfig,
)


def test_roundtrip_dict():
    cfg = AVLinguaConfig(
        projector=ProjectorConfig(kind="qformer", num_query_tokens=16),
        llm=LLMConfig(hidden_dim=256),
    )
    restored = AVLinguaConfig.from_dict(cfg.to_dict())
    assert restored.projector.kind == "qformer"
    assert restored.projector.num_query_tokens == 16
    assert restored.llm.hidden_dim == 256


def test_save_and_load_json(tmp_path):
    cfg = AVLinguaConfig(audio=EncoderConfig(dim=64), video=None)
    path = tmp_path / "cfg.json"
    cfg.save(path)
    loaded = AVLinguaConfig.load(path)
    assert loaded.video is None
    assert loaded.audio.dim == 64


def test_json_is_readable(tmp_path):
    cfg = AVLinguaConfig()
    path = tmp_path / "cfg.json"
    cfg.save(path)
    data = json.loads(path.read_text())
    assert "projector" in data and "llm" in data


def test_reject_empty_config():
    with pytest.raises(ValueError):
        AVLinguaConfig(audio=None, video=None)


