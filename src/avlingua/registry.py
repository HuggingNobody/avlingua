"""极简组件注册表。

用装饰器把编码器 / 投影器 / LLM 后端登记到全局命名空间，配置里就能用
字符串名字引用它们。第三方插件可以在 import 时注册自己的实现，无需改动
框架源码。
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Generic, TypeVar

T = TypeVar("T")

__all__ = ["Registry", "encoder_registry", "llm_registry", "projector_registry"]


class Registry(Generic[T]):
    """名字 → 工厂/类 的简单映射。"""

    def __init__(self, kind: str) -> None:
        self.kind = kind
        self._store: dict[str, type[T]] = {}

    def register(self, name: str) -> Callable[[type[T]], type[T]]:
        def deco(cls: type[T]) -> type[T]:
            if name in self._store:
                raise KeyError(f"{self.kind} '{name}' 已被注册")
            self._store[name] = cls
            return cls

        return deco

    def get(self, name: str) -> type[T]:
        if name not in self._store:
            raise KeyError(f"未知的 {self.kind} '{name}'，可选：{sorted(self._store)}")
        return self._store[name]

    def available(self) -> list[str]:
        return sorted(self._store)

    def __contains__(self, name: str) -> bool:
        return name in self._store


encoder_registry: Registry = Registry("encoder")
projector_registry: Registry = Registry("projector")
llm_registry: Registry = Registry("llm")
