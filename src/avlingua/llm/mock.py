"""确定性离线语言模型后端。

它不含任何预训练权重，而是从投影后的模态嵌入里读出可复现的统计描述子
（活跃度、能量、时序变化、模态占比），再按任务模板组织成通顺的中文回复。
输出因此**依赖于输入的音视频内容**（可在测试里观测到 grounding），且完全
确定。真实语义质量需要接入 :mod:`avlingua.llm.torch_backend` 的预训练 LLM。
"""

from __future__ import annotations

import numpy as np

from ..generation import GenerationConfig, GenerationOutput
from ..prompt import MultimodalPrompt
from ..tokenizer import AUDIO_TOKEN, VIDEO_TOKEN
from .base import BaseLLM

__all__ = ["MockLLM"]

_MOTION = ["平缓", "舒缓", "适中", "活跃", "剧烈"]
_ENERGY = ["近乎安静", "轻柔", "较为清晰", "明显", "强烈"]


class MockLLM(BaseLLM):
    """基于模态描述子的确定性文本合成器。"""

    def __init__(self, hidden_dim: int = 384) -> None:
        self.hidden_dim = hidden_dim

    def generate(self, prompt: MultimodalPrompt, config: GenerationConfig) -> GenerationOutput:
        query = self._extract_query(prompt)
        desc = self._describe(prompt)
        body = self._compose(query, desc)
        # 中文无空格，按「非空白字符」切分才能得到有意义的 token 计数。
        tokens = _segment(body)
        truncated = False
        if len(tokens) > config.max_new_tokens:
            tokens = tokens[: config.max_new_tokens]
            truncated = True
        text = "".join(tokens)
        return GenerationOutput(
            text=text,
            finish_reason="length" if truncated else "stop",
            num_prompt_tokens=prompt.num_modality_tokens + len(query),
            num_generated_tokens=len(tokens),
        )

    def _extract_query(self, prompt: MultimodalPrompt) -> str:
        parts = [s.text for s in prompt.segments if s.kind == "text"]
        text = "".join(parts)
        for marker in (AUDIO_TOKEN, VIDEO_TOKEN):
            text = text.replace(marker, "")
        return text.strip()

    def _describe(self, prompt: MultimodalPrompt) -> dict[str, object]:
        present = {s.modality for s in prompt.segments if s.kind == "modality"}
        emb = prompt.modality_embeddings()
        if emb.shape[0] == 0:
            return {"present": present, "motion": 0.0, "energy": 0.0, "steps": 0}
        motion = float(np.mean(np.std(emb, axis=0)))
        energy = float(np.mean(np.abs(emb)))
        return {
            "present": present,
            "motion": motion,
            "energy": energy,
            "steps": int(emb.shape[0]),
        }

    def _compose(self, query: str, desc: dict[str, object]) -> str:
        present = desc["present"]
        assert isinstance(present, set)
        motion = float(desc["motion"])  # type: ignore[arg-type]
        energy = float(desc["energy"])  # type: ignore[arg-type]
        motion_word = _bucket(motion, _MOTION)
        energy_word = _bucket(energy, _ENERGY)
        # 量化指纹让描述随输入内容变化，同时保持确定性。
        fp = f"（动态{motion:.2f}/能量{energy:.2f}）"

        mods = []
        if "video" in present:
            mods.append("画面")
        if "audio" in present:
            mods.append("声音")
        modality_text = "与".join(mods) if mods else "文本"

        if _wants_audio(query):
            return f"就声音而言，音轨能量{energy_word}{fp}，可作为回答「{query}」的听觉依据。"
        if _wants_video(query):
            return f"从画面看，视觉动态{motion_word}{fp}，据此回应「{query}」。"
        if not query or _wants_caption(query):
            return (
                f"这段素材包含{modality_text}；视觉动态整体{motion_word}，"
                f"音轨能量{energy_word}{fp}，可据此生成描述。"
            )
        return (
            f"结合{modality_text}线索（动态{motion_word}、能量{energy_word}）{fp}，"
            f"针对「{query}」给出如上判断。"
        )


def _bucket(value: float, words: list[str]) -> str:
    idx = int(np.clip(value * len(words) * 2.0, 0, len(words) - 1))
    return words[idx]


def _segment(text: str) -> list[str]:
    """按「非空白字符」切分，得到 CJK 友好的 token 序列。"""
    return [ch for ch in text if not ch.isspace()]


def _wants_audio(q: str) -> bool:
    return any(k in q for k in ("声音", "听", "audio", "sound", "音频"))


def _wants_video(q: str) -> bool:
    return any(k in q for k in ("画面", "看", "视觉", "video", "visual", "场景"))


def _wants_caption(q: str) -> bool:
    return any(k in q for k in ("描述", "caption", "describe", "概括", "总结"))
