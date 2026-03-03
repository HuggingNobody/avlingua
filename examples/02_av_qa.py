"""示例 02：视听问答（audio-visual QA）。

对同一段素材提出不同侧重（视觉 / 听觉）的问题，观察模型如何依据
对应模态的线索作答。
"""

from __future__ import annotations

from avlingua import AVLinguaConfig, AVLinguaModel
from avlingua.data import synth_sample


def main() -> None:
    model = AVLinguaModel.from_config(AVLinguaConfig())
    sample = synth_sample(seed=3)

    questions = [
        "画面里发生了什么？",
        "这段素材里有什么声音？",
        "请概括一下整体内容。",
    ]
    for q in questions:
        print(f"Q: {q}")
        print(f"A: {model.answer(sample, q)}\n")


if __name__ == "__main__":
    main()
