"""解码栈。

这里实现与具体后端无关的采样逻辑：温度缩放、top-k / top-p 截断、
重复惩罚，以及贪心/随机两种下一 token 选择。可选的 torch 后端与离线
mock 后端都复用同一套 :class:`GenerationConfig` 语义，保证行为一致。
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .functional import softmax
from .types import FloatArray

__all__ = ["GenerationConfig", "GenerationOutput", "apply_repetition_penalty", "sample_next_token"]


@dataclass
class GenerationConfig:
    """文本生成的解码超参。"""

    max_new_tokens: int = 64
    temperature: float = 0.7
    top_k: int = 0
    top_p: float = 1.0
    repetition_penalty: float = 1.0
    greedy: bool = True
    seed: int = 0

    def __post_init__(self) -> None:
        if self.max_new_tokens <= 0:
            raise ValueError("max_new_tokens 必须为正")
        if self.temperature < 0:
            raise ValueError("temperature 不能为负")
        if not 0.0 < self.top_p <= 1.0:
            raise ValueError("top_p 必须落在 (0, 1]")
        if self.repetition_penalty <= 0:
            raise ValueError("repetition_penalty 必须为正")


@dataclass
class GenerationOutput:
    """一次生成的结果。"""

    text: str
    finish_reason: str = "stop"
    num_prompt_tokens: int = 0
    num_generated_tokens: int = 0


def apply_repetition_penalty(
    logits: FloatArray, generated: Sequence[int], penalty: float
) -> FloatArray:
    """对已出现过的 token 施加重复惩罚（CTRL 论文的做法）。"""
    if penalty == 1.0 or not generated:
        return logits
    out = logits.copy()
    for tok in set(generated):
        if out[tok] > 0:
            out[tok] /= penalty
        else:
            out[tok] *= penalty
    return out


def sample_next_token(
    logits: FloatArray,
    config: GenerationConfig,
    generated: Sequence[int] = (),
    rng: np.random.Generator | None = None,
) -> int:
    """按解码配置从一条 logits 里选出下一个 token id。"""
    logits = apply_repetition_penalty(logits, generated, config.repetition_penalty)
    if config.greedy or config.temperature == 0.0:
        return int(np.argmax(logits))

    scaled = logits / config.temperature
    scaled = _top_k_filter(scaled, config.top_k)
    scaled = _top_p_filter(scaled, config.top_p)
    probs = softmax(scaled, axis=-1)
    rng = rng or np.random.default_rng(config.seed)
    return int(rng.choice(len(probs), p=probs))


def _top_k_filter(logits: FloatArray, k: int) -> FloatArray:
    if k <= 0 or k >= logits.shape[-1]:
        return logits
    out = logits.copy()
    threshold = np.sort(out)[-k]
    out[out < threshold] = -np.inf
    return out


def _top_p_filter(logits: FloatArray, p: float) -> FloatArray:
    if p >= 1.0:
        return logits
    order = np.argsort(logits)[::-1]
    probs = softmax(logits[order], axis=-1)
    cumulative = np.cumsum(probs)
    # 保留使累计概率首次跨过 p 的最小前缀。
    keep = cumulative <= p
    keep[0] = True  # 至少保留最高概率的 token
    out = np.full_like(logits, -np.inf)
    out[order[keep]] = logits[order[keep]]
    return out
