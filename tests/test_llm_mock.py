import numpy as np

from avlingua.generation import GenerationConfig
from avlingua.llm import MockLLM
from avlingua.prompt import PromptBuilder
from avlingua.tokenizer import AUDIO_TOKEN, VIDEO_TOKEN


def _prompt(query, video_steps=4, audio_steps=3, seed=0):
    rng = np.random.default_rng(seed)
    emb = {}
    if video_steps:
        emb["video"] = rng.standard_normal((video_steps, 8))
    if audio_steps:
        emb["audio"] = rng.standard_normal((audio_steps, 8))
    template = f"{VIDEO_TOKEN}{AUDIO_TOKEN}{query}"
    return PromptBuilder().build(template, emb)


def test_generation_is_deterministic():
    llm = MockLLM()
    cfg = GenerationConfig()
    p = _prompt("描述这段素材")
    assert llm.generate(p, cfg).text == llm.generate(p, cfg).text


def test_output_depends_on_modality_content():
    llm = MockLLM()
    cfg = GenerationConfig()
    quiet_emb = {"video": np.zeros((4, 8)), "audio": np.zeros((3, 8)) + 0.01}
    loud_emb = {"video": np.full((4, 8), 0.9), "audio": np.full((3, 8), 0.9)}
    quiet = llm.generate(
        PromptBuilder().build(f"{VIDEO_TOKEN}{AUDIO_TOKEN}描述", quiet_emb), cfg
    ).text
    loud = llm.generate(
        PromptBuilder().build(f"{VIDEO_TOKEN}{AUDIO_TOKEN}描述", loud_emb), cfg
    ).text
    # 安静与高能量素材应产生不同的 grounded 描述。
    assert quiet != loud


def test_audio_question_focuses_on_sound():
    llm = MockLLM()
    out = llm.generate(_prompt("这段声音是什么？"), GenerationConfig()).text
    assert "声音" in out or "能量" in out


def test_video_question_focuses_on_visual():
    llm = MockLLM()
    out = llm.generate(_prompt("画面里有什么？"), GenerationConfig()).text
    assert "画面" in out or "视觉" in out


def test_max_new_tokens_truncates():
    llm = MockLLM()
    cfg = GenerationConfig(max_new_tokens=1)
    out = llm.generate(_prompt("描述"), cfg)
    assert out.finish_reason == "length"


def test_prompt_token_count_reported():
    llm = MockLLM()
    out = llm.generate(_prompt("hi", video_steps=4, audio_steps=2), GenerationConfig())
    assert out.num_prompt_tokens >= 6
