"""示例 04：自定义投影器。

投影器只需继承 :class:`avlingua.projectors.BaseProjector` 并实现 ``project``。
这里实现一个「均值池化 + 线性」的极简投影器，把整段特征压成单个 token，
再手动装配成一个 :class:`AVLinguaModel`。
"""

from __future__ import annotations

import numpy as np

from avlingua import MockAudioEncoder, MockVideoEncoder, MockLLM
from avlingua.data import synth_sample
from avlingua.functional import linear
from avlingua.model import AVLinguaModel
from avlingua.projectors import BaseProjector


class MeanTokenProjector(BaseProjector):
    """把 (T, D_in) 先做时间均值，再线性映射到 (1, D_out)。"""

    def __init__(self, input_dim: int, output_dim: int) -> None:
        super().__init__(input_dim, output_dim)
        self.weight = self._init_weight((output_dim, input_dim), seed=7)

    def project(self, features: np.ndarray) -> np.ndarray:
        self._check_input(features)
        pooled = features.mean(axis=0, keepdims=True)
        return linear(pooled, self.weight)


def main() -> None:
    model = AVLinguaModel(
        audio_encoder=MockAudioEncoder(output_dim=256),
        video_encoder=MockVideoEncoder(output_dim=256),
        projector=MeanTokenProjector(256, 384),
        llm=MockLLM(hidden_dim=384),
    )
    sample = synth_sample(seed=1)
    print("自定义投影器输出：", model.caption(sample))


if __name__ == "__main__":
    main()
