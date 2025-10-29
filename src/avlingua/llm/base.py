"""语言模型后端基类。

后端接收「文本 + 已投影的模态嵌入」，产出文本回复。离线的 mock 后端
让整条多模态链路无需权重即可运行；torch 后端（可选依赖）把同一接口
接到 HuggingFace 因果语言模型上。
"""

from __future__ import annotations

import abc

from ..generation import GenerationConfig, GenerationOutput
from ..prompt import MultimodalPrompt

__all__ = ["BaseLLM"]


class BaseLLM(abc.ABC):
    """因果语言模型后端的抽象接口。"""

    hidden_dim: int

    @abc.abstractmethod
    def generate(self, prompt: MultimodalPrompt, config: GenerationConfig) -> GenerationOutput:
        """基于多模态提示词生成文本。"""
        raise NotImplementedError

    def __repr__(self) -> str:  # pragma: no cover - 调试用
        return f"{type(self).__name__}(hidden_dim={self.hidden_dim})"
