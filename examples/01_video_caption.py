"""示例 01：视频描述（video captioning）。

用离线的 mock 后端把一段合成素材编码、投影、组装提示词并生成描述。
真实使用时，把 ``AVLinguaConfig`` 里的编码器/LLM 换成预训练权重即可。
"""

from __future__ import annotations

from avlingua import AVLinguaConfig, AVLinguaModel, GenerationConfig
from avlingua.config import ProjectorConfig
from avlingua.data import synth_sample


def main() -> None:
    # Q-Former 投影器把逐帧特征压成固定数目的查询 token，适合长视频。
    config = AVLinguaConfig(projector=ProjectorConfig(kind="qformer", num_query_tokens=32))
    model = AVLinguaModel.from_config(config)

    sample = synth_sample(seed=0)
    caption = model.caption(sample, GenerationConfig(max_new_tokens=64))
    print("视频描述：", caption)


if __name__ == "__main__":
    main()
