"""跨模态对比对齐。

在接入 LLM 之前，音频与视频 token 常先用对比损失对齐到同一语义空间
（CLIP / ImageBind 的做法）。这里实现对称 InfoNCE 损失与检索评测所需的
相似度矩阵、Recall@K、以及 median rank，全部纯 NumPy、可微性无关。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .functional import l2_normalize, softmax
from .types import FloatArray

__all__ = [
    "RetrievalReport",
    "cosine_similarity_matrix",
    "info_nce_loss",
    "median_rank",
    "recall_at_k",
]


def cosine_similarity_matrix(a: FloatArray, b: FloatArray) -> FloatArray:
    """返回 (N, M) 的余弦相似度矩阵。"""
    a = l2_normalize(a, axis=-1)
    b = l2_normalize(b, axis=-1)
    return a @ b.T


def info_nce_loss(audio_emb: FloatArray, video_emb: FloatArray, temperature: float = 0.07) -> float:
    """对称 InfoNCE：把配对的 (audio_i, video_i) 视作正样本。"""
    if audio_emb.shape != video_emb.shape:
        raise ValueError("两模态嵌入形状必须一致")
    logits = cosine_similarity_matrix(audio_emb, video_emb) / temperature
    n = logits.shape[0]
    labels = np.arange(n)
    loss_a = _cross_entropy(logits, labels)
    loss_v = _cross_entropy(logits.T, labels)
    return float(0.5 * (loss_a + loss_v))


def _cross_entropy(logits: FloatArray, labels: np.ndarray) -> float:
    probs = softmax(logits, axis=-1)
    picked = probs[np.arange(len(labels)), labels]
    return float(-np.mean(np.log(np.clip(picked, 1e-12, 1.0))))


def recall_at_k(similarity: FloatArray, k: int) -> float:
    """给定 (N, N) 相似度矩阵，计算对角线正样本的 Recall@K。"""
    if k <= 0:
        raise ValueError("k 必须为正")
    ranks = _diagonal_ranks(similarity)
    return float(np.mean(ranks < k))


def median_rank(similarity: FloatArray) -> float:
    """正样本命中位次（0-based）的中位数。"""
    return float(np.median(_diagonal_ranks(similarity)))


def _diagonal_ranks(similarity: FloatArray) -> FloatArray:
    """每行里对角元素的排名（降序，0 表示排第一）。"""
    n = similarity.shape[0]
    order = np.argsort(-similarity, axis=1)
    ranks = np.empty(n, dtype=int)
    for i in range(n):
        ranks[i] = int(np.where(order[i] == i)[0][0])
    return ranks


@dataclass
class RetrievalReport:
    """检索评测的汇总结果。"""

    recall_at_1: float
    recall_at_5: float
    recall_at_10: float
    median_rank: float

    @classmethod
    def from_similarity(cls, similarity: FloatArray) -> RetrievalReport:
        return cls(
            recall_at_1=recall_at_k(similarity, 1),
            recall_at_5=recall_at_k(similarity, 5),
            recall_at_10=recall_at_k(similarity, 10),
            median_rank=median_rank(similarity),
        )
