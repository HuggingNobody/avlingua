"""临时的随机种子工具（后续并入各组件的显式 seed 参数）。"""

from __future__ import annotations

import numpy as np


def set_global_seed(seed: int) -> np.random.Generator:
    """返回一个独立的随机数发生器；避免污染全局状态。"""
    return np.random.default_rng(seed)
