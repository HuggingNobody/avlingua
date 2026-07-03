"""语言模型后端子包。"""

from __future__ import annotations

from .base import BaseLLM
from .mock import MockLLM

__all__ = ["BaseLLM", "MockLLM"]
