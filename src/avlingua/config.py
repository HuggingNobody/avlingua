"""框架配置对象。

用一组可序列化的 dataclass 描述「音频编码器 / 视频编码器 / 投影器 /
语言模型 / 解码」的全部超参。核心只依赖 JSON（标准库）做读写；若安装了
PyYAML，也可直接读 ``.yaml`` 配置。
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .generation import GenerationConfig

__all__ = [
    "AVLinguaConfig",
    "EncoderConfig",
    "LLMConfig",
    "ProjectorConfig",
]


@dataclass
class EncoderConfig:
    """单个模态编码器的配置。"""

    name: str = "mock"
    dim: int = 256
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class ProjectorConfig:
    """投影器配置。"""

    kind: str = "mlp"  # linear / mlp / qformer
    num_query_tokens: int = 32
    hidden_dim: int | None = None
    num_heads: int = 4


@dataclass
class LLMConfig:
    """语言模型后端配置。"""

    backend: str = "mock"  # mock / torch
    hidden_dim: int = 384
    model_name: str | None = None


@dataclass
class AVLinguaConfig:
    """一个完整多模态模型的顶层配置。"""

    audio: EncoderConfig | None = field(default_factory=EncoderConfig)
    video: EncoderConfig | None = field(default_factory=EncoderConfig)
    projector: ProjectorConfig = field(default_factory=ProjectorConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    generation: GenerationConfig = field(default_factory=GenerationConfig)

    def __post_init__(self) -> None:
        if self.audio is None and self.video is None:
            raise ValueError("音频与视频编码器不能同时为空")

    # ---- 序列化 ---------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        return {
            "audio": asdict(self.audio) if self.audio else None,
            "video": asdict(self.video) if self.video else None,
            "projector": asdict(self.projector),
            "llm": asdict(self.llm),
            "generation": asdict(self.generation),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AVLinguaConfig:
        audio = EncoderConfig(**data["audio"]) if data.get("audio") else None
        video = EncoderConfig(**data["video"]) if data.get("video") else None
        return cls(
            audio=audio,
            video=video,
            projector=ProjectorConfig(**data.get("projector", {})),
            llm=LLMConfig(**data.get("llm", {})),
            generation=GenerationConfig(**data.get("generation", {})),
        )

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2))

    @classmethod
    def load(cls, path: str | Path) -> AVLinguaConfig:
        p = Path(path)
        text = p.read_text()
        data = _load_yaml(text) if p.suffix in (".yaml", ".yml") else json.loads(text)
        return cls.from_dict(data)


def _load_yaml(text: str) -> dict[str, Any]:
    try:
        import yaml  # type: ignore[import-untyped]
    except ImportError as exc:  # pragma: no cover - 取决于可选依赖
        raise ImportError("读取 YAML 配置需要安装 PyYAML：pip install pyyaml") from exc
    return yaml.safe_load(text)
