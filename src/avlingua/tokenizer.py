"""轻量分词器。

离线核心不依赖任何预训练词表：用一个确定性的哈希分词器把词映射到
稳定 id，并预留若干特殊 token（包括模态占位符）。真实部署时可用
:class:`avlingua.llm.torch_backend` 里的 HuggingFace tokenizer 替换它，
接口保持一致。
"""

from __future__ import annotations

import hashlib
import re

__all__ = ["AUDIO_TOKEN", "VIDEO_TOKEN", "SimpleTokenizer"]

AUDIO_TOKEN = "<audio>"
VIDEO_TOKEN = "<video>"

_SPECIAL = ("<pad>", "<bos>", "<eos>", "<unk>", AUDIO_TOKEN, VIDEO_TOKEN)
_WORD_RE = re.compile(r"<\w+>|\w+|[^\s\w]", re.UNICODE)


class SimpleTokenizer:
    """确定性哈希分词器，词表大小固定。"""

    def __init__(self, vocab_size: int = 32000) -> None:
        if vocab_size <= len(_SPECIAL):
            raise ValueError("vocab_size 需大于特殊 token 数量")
        self.vocab_size = vocab_size
        self.special = {tok: i for i, tok in enumerate(_SPECIAL)}
        self._base = len(_SPECIAL)

    def tokenize(self, text: str) -> list[str]:
        return _WORD_RE.findall(text)

    def token_to_id(self, token: str) -> int:
        if token in self.special:
            return self.special[token]
        digest = hashlib.sha1(token.encode("utf-8")).hexdigest()
        return self._base + int(digest, 16) % (self.vocab_size - self._base)

    def encode(self, text: str, add_special: bool = True) -> list[int]:
        ids = [self.token_to_id(t) for t in self.tokenize(text)]
        if add_special:
            ids = [self.special["<bos>"], *ids, self.special["<eos>"]]
        return ids

    def count_tokens(self, text: str) -> int:
        return len(self.tokenize(text))
