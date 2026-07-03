"""AVLingua 顶层模型：把编码器、投影器与语言模型串成一条推理链路。

调用流程：
    原始音/视频信号 → 各模态编码器 → 投影器（映射进 LLM 空间）
    → PromptBuilder（把模态嵌入织进文本模板）→ LLM.generate → 文本。
"""

from __future__ import annotations

from dataclasses import dataclass

from .config import AVLinguaConfig
from .encoders import BaseEncoder, MockAudioEncoder, MockVideoEncoder
from .generation import GenerationConfig, GenerationOutput
from .llm import BaseLLM, MockLLM
from .projectors import (
    BaseProjector,
    LinearProjector,
    MLPProjector,
    QFormerProjector,
)
from .prompt import PromptBuilder
from .tokenizer import AUDIO_TOKEN, VIDEO_TOKEN, SimpleTokenizer
from .types import EncodedSegment, FloatArray, Modality, ModalityFeatures

__all__ = ["AVLinguaModel", "AVSample"]


@dataclass
class AVSample:
    """一次推理的输入：可选的音频波形与视频帧序列。"""

    audio: FloatArray | None = None
    audio_sr: float = 16000.0
    video: FloatArray | None = None
    video_fps: float = 1.0

    def __post_init__(self) -> None:
        if self.audio is None and self.video is None:
            raise ValueError("AVSample 至少要包含一路模态")


class AVLinguaModel:
    """编排「编码 → 投影 → 组装 → 生成」的完整多模态模型。"""

    def __init__(
        self,
        audio_encoder: BaseEncoder | None,
        video_encoder: BaseEncoder | None,
        projector: BaseProjector,
        llm: BaseLLM,
        tokenizer: SimpleTokenizer | None = None,
    ) -> None:
        if audio_encoder is None and video_encoder is None:
            raise ValueError("至少要提供一路模态编码器")
        self.audio_encoder = audio_encoder
        self.video_encoder = video_encoder
        self.projector = projector
        self.llm = llm
        self.tokenizer = tokenizer or SimpleTokenizer()
        self.prompt_builder = PromptBuilder(self.tokenizer)

    # ---- 分步 API -------------------------------------------------------
    def encode(self, sample: AVSample) -> EncodedSegment:
        """把原始信号编码成各模态特征序列。"""
        seg = EncodedSegment()
        if sample.audio is not None and self.audio_encoder is not None:
            seg.audio = self.audio_encoder.encode(sample.audio, sample.audio_sr)
        if sample.video is not None and self.video_encoder is not None:
            seg.video = self.video_encoder.encode(sample.video, sample.video_fps)
        return seg

    def project(self, segment: EncodedSegment) -> dict[Modality, FloatArray]:
        """把各模态特征投影进 LLM 词嵌入空间。"""
        out: dict[Modality, FloatArray] = {}
        for modality in segment.available():
            feats = getattr(segment, modality)
            assert isinstance(feats, ModalityFeatures)
            out[modality] = self.projector.project(feats.features)
        return out

    def generate(
        self,
        sample: AVSample,
        instruction: str,
        config: GenerationConfig | None = None,
    ) -> GenerationOutput:
        """端到端：给定素材与指令，产出文本回复。"""
        config = config or GenerationConfig()
        segment = self.encode(sample)
        projected = self.project(segment)
        template = self._default_template(segment.available(), instruction)
        prompt = self.prompt_builder.build(template, projected)
        return self.llm.generate(prompt, config)

    # ---- 便捷任务封装 ---------------------------------------------------
    def caption(self, sample: AVSample, config: GenerationConfig | None = None) -> str:
        """视频描述：无需显式指令，直接概括素材内容。"""
        return self.generate(sample, "请描述这段素材的内容。", config).text

    def answer(
        self, sample: AVSample, question: str, config: GenerationConfig | None = None
    ) -> str:
        """视听问答：针对素材回答问题。"""
        return self.generate(sample, question, config).text

    def _default_template(self, modalities: list[Modality], instruction: str) -> str:
        markers = []
        if "video" in modalities:
            markers.append(VIDEO_TOKEN)
        if "audio" in modalities:
            markers.append(AUDIO_TOKEN)
        prefix = "".join(markers)
        return f"{prefix}{instruction}"

    # ---- 从配置构建 -----------------------------------------------------
    @classmethod
    def from_config(cls, config: AVLinguaConfig) -> AVLinguaModel:
        audio_enc = _build_encoder(config.audio, "audio") if config.audio else None
        video_enc = _build_encoder(config.video, "video") if config.video else None
        enc_dim = (config.audio or config.video).dim  # type: ignore[union-attr]
        projector = _build_projector(config.projector, enc_dim, config.llm.hidden_dim)
        llm = _build_llm(config.llm)
        return cls(audio_enc, video_enc, projector, llm)


def _build_encoder(cfg, modality: Modality) -> BaseEncoder:  # type: ignore[no-untyped-def]
    if cfg.name != "mock":
        raise ValueError(f"离线核心仅内置 mock 编码器，收到 '{cfg.name}'")
    if modality == "audio":
        return MockAudioEncoder(output_dim=cfg.dim, **cfg.params)
    return MockVideoEncoder(output_dim=cfg.dim, **cfg.params)


def _build_projector(cfg, input_dim: int, output_dim: int) -> BaseProjector:  # type: ignore[no-untyped-def]
    if cfg.kind == "linear":
        return LinearProjector(input_dim, output_dim)
    if cfg.kind == "mlp":
        return MLPProjector(input_dim, output_dim, hidden_dim=cfg.hidden_dim)
    if cfg.kind == "qformer":
        return QFormerProjector(
            input_dim,
            output_dim,
            num_query_tokens=cfg.num_query_tokens,
            num_heads=cfg.num_heads,
        )
    raise ValueError(f"未知投影器类型 '{cfg.kind}'")


def _build_llm(cfg) -> BaseLLM:  # type: ignore[no-untyped-def]
    if cfg.backend == "mock":
        return MockLLM(hidden_dim=cfg.hidden_dim)
    if cfg.backend == "torch":  # pragma: no cover - 需要可选依赖
        from .llm.torch_backend import TorchCausalLLM

        return TorchCausalLLM(model_name=cfg.model_name or "gpt2", hidden_dim=cfg.hidden_dim)
    raise ValueError(f"未知 LLM 后端 '{cfg.backend}'")
