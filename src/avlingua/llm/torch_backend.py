"""可选的 PyTorch / Transformers 后端。

只有安装了 ``avlingua[torch]`` 才会用到本模块。它把真实的 HuggingFace
因果语言模型接进 :class:`~avlingua.llm.base.BaseLLM` 接口：先把投影后的
模态嵌入拼进 ``inputs_embeds``，再交给 ``model.generate`` 解码。核心离线
路径不 import 本模块，因此缺少 torch 时框架其余部分照常可用。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from ..generation import GenerationConfig, GenerationOutput
from ..prompt import MultimodalPrompt
from .base import BaseLLM

if TYPE_CHECKING:  # pragma: no cover
    pass

__all__ = ["TorchCausalLLM"]


class TorchCausalLLM(BaseLLM):
    """把 HuggingFace 因果 LM 接入多模态提示词的后端。"""

    def __init__(self, model_name: str = "gpt2", hidden_dim: int = 768) -> None:
        try:
            import torch  # noqa: F401
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:  # pragma: no cover - 取决于可选依赖
            raise ImportError("torch 后端需要安装可选依赖：pip install 'avlingua[torch]'") from exc
        self.hidden_dim = hidden_dim
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name)
        self.model.eval()

    def _merge_embeds(self, prompt: MultimodalPrompt) -> Any:
        """把文本 token 嵌入与模态嵌入按段拼成一条 inputs_embeds。"""
        import torch

        embed_layer = self.model.get_input_embeddings()
        blocks = []
        for seg in prompt.segments:
            if seg.kind == "text" and seg.text:
                ids = self.tokenizer(seg.text, return_tensors="pt").input_ids
                blocks.append(embed_layer(ids)[0])
            elif seg.kind == "modality" and seg.embeddings is not None:
                blocks.append(torch.tensor(seg.embeddings, dtype=torch.float32))
        if not blocks:
            raise ValueError("空提示词，无法生成")
        return torch.cat(blocks, dim=0).unsqueeze(0)

    def generate(
        self, prompt: MultimodalPrompt, config: GenerationConfig
    ) -> GenerationOutput:  # pragma: no cover - 需要真实权重
        import torch

        inputs_embeds = self._merge_embeds(prompt)
        with torch.no_grad():
            out = self.model.generate(
                inputs_embeds=inputs_embeds,
                max_new_tokens=config.max_new_tokens,
                do_sample=not config.greedy,
                temperature=max(config.temperature, 1e-5),
                top_k=config.top_k or None,
                top_p=config.top_p,
                repetition_penalty=config.repetition_penalty,
            )
        text = self.tokenizer.decode(out[0], skip_special_tokens=True)
        return GenerationOutput(
            text=text,
            num_prompt_tokens=int(inputs_embeds.shape[1]),
            num_generated_tokens=int(out.shape[1]),
        )

    @staticmethod
    def _to_numpy(tensor: Any) -> np.ndarray:  # pragma: no cover - 辅助
        return tensor.detach().cpu().numpy()
