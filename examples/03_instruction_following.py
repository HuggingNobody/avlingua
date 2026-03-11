"""示例 03：多模态指令跟随 + 批量评测。

从 JSONL 清单里读取「指令 + 参考答案」，对合成素材逐条生成回答，
再用 BLEU / ROUGE-L 与参考做对比，演示评测闭环。
"""

from __future__ import annotations

from pathlib import Path

from avlingua import AVLinguaConfig, AVLinguaModel
from avlingua.data import read_manifest, synth_sample
from avlingua.metrics import bleu, rouge_l

MANIFEST = Path(__file__).parent / "data" / "sample_manifest.jsonl"


def main() -> None:
    model = AVLinguaModel.from_config(AVLinguaConfig())
    sample = synth_sample(seed=0)

    for ex in read_manifest(MANIFEST):
        answer = model.answer(sample, ex.instruction)
        b = bleu(answer, ex.reference) if ex.reference else float("nan")
        r = rouge_l(answer, ex.reference) if ex.reference else float("nan")
        print(f"[{ex.uid}] 指令：{ex.instruction}")
        print(f"      回答：{answer}")
        print(f"      BLEU={b:.3f}  ROUGE-L={r:.3f}\n")


if __name__ == "__main__":
    main()
