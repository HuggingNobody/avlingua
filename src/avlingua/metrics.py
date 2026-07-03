"""生成质量评测指标。

覆盖视频描述常用的 BLEU-n、ROUGE-L、CIDEr，以及视听问答用的
精确匹配与 token 级 F1。全部纯 Python 实现，不依赖 nltk / pycocoevalcap，
便于在 CI 里稳定复现。分词按空白切分并做小写归一化；中文可先自行切好词
再传入。
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence

__all__ = [
    "bleu",
    "cider",
    "exact_match",
    "rouge_l",
    "token_f1",
    "tokenize",
]


def tokenize(text: str) -> list[str]:
    """空白切分 + 小写化的轻量分词。"""
    return text.lower().split()


def _ngrams(tokens: Sequence[str], n: int) -> Counter[tuple[str, ...]]:
    return Counter(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


def bleu(prediction: str, reference: str, max_n: int = 4) -> float:
    """带简短惩罚（brevity penalty）的句级 BLEU。"""
    pred = tokenize(prediction)
    ref = tokenize(reference)
    if not pred:
        return 0.0
    precisions = []
    for n in range(1, max_n + 1):
        pred_ngrams = _ngrams(pred, n)
        ref_ngrams = _ngrams(ref, n)
        if not pred_ngrams:
            precisions.append(0.0)
            continue
        overlap = sum((pred_ngrams & ref_ngrams).values())
        precisions.append(overlap / max(sum(pred_ngrams.values()), 1))
    if min(precisions) == 0:
        geo_mean = 0.0
    else:
        geo_mean = math.exp(sum(math.log(p) for p in precisions) / max_n)
    bp = 1.0 if len(pred) > len(ref) else math.exp(1 - len(ref) / max(len(pred), 1))
    return bp * geo_mean


def _lcs(a: Sequence[str], b: Sequence[str]) -> int:
    """最长公共子序列长度（动态规划）。"""
    dp = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            if a[i - 1] == b[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])
    return dp[-1][-1]


def rouge_l(prediction: str, reference: str, beta: float = 1.2) -> float:
    """基于最长公共子序列的 ROUGE-L F 值。"""
    pred = tokenize(prediction)
    ref = tokenize(reference)
    if not pred or not ref:
        return 0.0
    lcs = _lcs(pred, ref)
    if lcs == 0:
        return 0.0
    recall = lcs / len(ref)
    precision = lcs / len(pred)
    beta2 = beta * beta
    return (1 + beta2) * precision * recall / (recall + beta2 * precision)


def cider(prediction: str, references: Sequence[str], max_n: int = 4) -> float:
    """CIDEr 的单样本近似：对 1..n gram 做 TF 加权余弦相似再平均。

    完整 CIDEr 需要在整个语料上估计 IDF，这里退化为 TF 版本，用于相对比较。
    """
    pred = tokenize(prediction)
    scores = []
    for n in range(1, max_n + 1):
        pred_vec = _ngrams(pred, n)
        ref_vecs = [_ngrams(tokenize(r), n) for r in references]
        ref_vecs = [v for v in ref_vecs if v]
        if not pred_vec or not ref_vecs:
            scores.append(0.0)
            continue
        sims = [_cosine(pred_vec, rv) for rv in ref_vecs]
        scores.append(sum(sims) / len(sims))
    return sum(scores) / max_n * 10.0


def _cosine(a: Counter, b: Counter) -> float:
    keys = set(a) | set(b)
    dot = sum(a[k] * b[k] for k in keys)
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


def exact_match(prediction: str, reference: str) -> float:
    """归一化后的精确匹配（0/1）。"""
    return float(_normalize(prediction) == _normalize(reference))


def token_f1(prediction: str, reference: str) -> float:
    """SQuAD 式的 token 级 F1。"""
    pred = tokenize(_normalize(prediction))
    ref = tokenize(_normalize(reference))
    if not pred or not ref:
        return float(pred == ref)
    common = Counter(pred) & Counter(ref)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred)
    recall = overlap / len(ref)
    return 2 * precision * recall / (precision + recall)


def _normalize(text: str) -> str:
    return " ".join(text.lower().strip().split())
