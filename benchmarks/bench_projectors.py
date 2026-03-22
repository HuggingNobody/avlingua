"""投影器前向吞吐基准。

比较线性 / MLP / Q-Former 三种投影器在不同输入长度下的单次前向耗时，
帮助在「压缩率 vs. 计算量」之间做选择。纯 CPU、NumPy，无需额外依赖。
"""

from __future__ import annotations

import time

import numpy as np

from avlingua.projectors import LinearProjector, MLPProjector, QFormerProjector

INPUT_DIM = 256
OUTPUT_DIM = 384
LENGTHS = [16, 64, 256, 1024]
REPEATS = 50


def _bench(name: str, proj, feats: np.ndarray) -> float:
    proj.project(feats)  # 预热
    start = time.perf_counter()
    for _ in range(REPEATS):
        proj.project(feats)
    return (time.perf_counter() - start) / REPEATS * 1e3  # ms


def main() -> None:
    print(f"{'proj':<10}{'T':>8}{'out_tokens':>12}{'ms/iter':>12}")
    for length in LENGTHS:
        feats = np.random.default_rng(0).standard_normal((length, INPUT_DIM))
        projectors = {
            "linear": LinearProjector(INPUT_DIM, OUTPUT_DIM),
            "mlp": MLPProjector(INPUT_DIM, OUTPUT_DIM),
            "qformer": QFormerProjector(INPUT_DIM, OUTPUT_DIM, num_query_tokens=32),
        }
        for name, proj in projectors.items():
            ms = _bench(name, proj, feats)
            out_tokens = proj.project(feats).shape[0]
            print(f"{name:<10}{length:>8}{out_tokens:>12}{ms:>12.3f}")


if __name__ == "__main__":
    main()
