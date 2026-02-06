"""命令行入口 ``avlingua``。

子命令：
    demo      跑一遍离线的音视频问答/描述演示。
    caption   对合成或清单素材生成描述。
    info      打印当前可用的组件与版本信息。
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from . import __version__
from .config import AVLinguaConfig, LLMConfig, ProjectorConfig
from .data import synth_sample
from .generation import GenerationConfig
from .model import AVLinguaModel

__all__ = ["build_parser", "main"]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="avlingua",
        description="把预训练音视频编码器接入大语言模型的多模态框架。",
    )
    parser.add_argument("--version", action="version", version=f"avlingua {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    demo = sub.add_parser("demo", help="离线跑一遍视听问答演示")
    demo.add_argument("-q", "--question", default="画面里发生了什么？", help="要问的问题")
    demo.add_argument("--projector", default="mlp", choices=["linear", "mlp", "qformer"])
    demo.add_argument("--seed", type=int, default=0)

    cap = sub.add_parser("caption", help="对合成素材生成描述")
    cap.add_argument("--projector", default="qformer", choices=["linear", "mlp", "qformer"])
    cap.add_argument("--max-new-tokens", type=int, default=48)
    cap.add_argument("--seed", type=int, default=0)

    sub.add_parser("info", help="打印可用组件与版本")
    return parser


def _make_model(projector_kind: str) -> AVLinguaModel:
    config = AVLinguaConfig(
        projector=ProjectorConfig(kind=projector_kind),
        llm=LLMConfig(backend="mock"),
    )
    return AVLinguaModel.from_config(config)


def _cmd_demo(args: argparse.Namespace) -> int:
    model = _make_model(args.projector)
    sample = synth_sample(seed=args.seed)
    answer = model.answer(sample, args.question)
    print(f"问题：{args.question}")
    print(f"回答：{answer}")
    return 0


def _cmd_caption(args: argparse.Namespace) -> int:
    model = _make_model(args.projector)
    sample = synth_sample(seed=args.seed)
    cfg = GenerationConfig(max_new_tokens=args.max_new_tokens)
    print(model.caption(sample, cfg))
    return 0


def _cmd_info(_: argparse.Namespace) -> int:
    from .encoders import MockAudioEncoder, MockVideoEncoder  # noqa: F401
    from .projectors import LinearProjector, MLPProjector, QFormerProjector  # noqa: F401

    print(f"avlingua {__version__}")
    print("编码器: mock-audio, mock-video")
    print("投影器: linear, mlp, qformer")
    print("LLM 后端: mock (内置), torch (可选)")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    handlers = {"demo": _cmd_demo, "caption": _cmd_caption, "info": _cmd_info}
    return handlers[args.command](args)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
