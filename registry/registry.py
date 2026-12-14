from typing import Any


class Registry:
    def __init__(self, name: str):
        self._name = name
        self._registry: dict[str, Any] = {}

    def register(self, name: str | None):
        def decorator(obj):
            reg_name = name or obj.__name__
            if reg_name in self._registry:
                raise KeyError(f"[{self._name}] {reg_name} already registered")
            self._registry[reg_name] = obj
            return obj

        return decorator

    def get(self, name: str) -> Any:
        if name not in self._registry:
            raise KeyError(
                f"[{self._name}] {name} not found, available: {list(self._registry.keys())}"
            )
        return self._registry[name]

    def list(self):
        return list(self._registry.keys())


# 流处理节点注册器：拉流执行单元
OP_REGISTRY = Registry("operateion")
INFER_REGISTRY = Registry("inference")

# 快捷装饰器别名，简化组件注册代码书写
reg_op = OP_REGISTRY.register  # 装饰器：流处理节点
reg_infer = INFER_REGISTRY.register  # 装饰器：模型推理
