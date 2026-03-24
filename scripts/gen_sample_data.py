"""生成一个用于演示/评测的合成素材清单。

把若干合成音视频样本的元信息写成 JSONL，供 `examples/03` 或自定义评测脚本
读取。真实数据集只需把 `audio_path` / `video_path` 换成实际文件路径即可。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

PROMPTS = [
    ("请描述这段素材的内容。", "画面缓慢变化，伴随轻微的背景声音。"),
    ("画面里有什么？", "一个方块在画面中平移。"),
    ("这段声音听起来怎么样？", "声音较为轻柔平缓。"),
    ("总结音频与视频的整体氛围。", "整体氛围安静舒缓。"),
]


def main() -> None:
    parser = argparse.ArgumentParser(description="生成合成素材清单 (JSONL)")
    parser.add_argument("-o", "--output", default="manifest.jsonl")
    parser.add_argument("-n", "--num", type=int, default=len(PROMPTS))
    args = parser.parse_args()

    out = Path(args.output)
    with out.open("w", encoding="utf-8") as fh:
        for i in range(args.num):
            instruction, reference = PROMPTS[i % len(PROMPTS)]
            record = {
                "uid": f"synth-{i:03d}",
                "instruction": instruction,
                "reference": reference,
            }
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"已写入 {args.num} 条到 {out}")


if __name__ == "__main__":
    main()
