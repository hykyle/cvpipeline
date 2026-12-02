import importlib
import pkgutil
from typing import Tuple


class ModuleScanner:
    """
    基于 pkgutil.walk_packages 的包扫描器
    按照Python包语义递归遍历子模块/子包，自动导入，触发装饰器注册
    """

    def __init__(self):
        self._scanned: set[str] = set()

    def scan(self, package: str, skip_prefix: Tuple[str, ...] = ("_", "test")):
        """
        扫描指定包下所有模块并导入
        :param package: 根包名，例如 "components"
        :param skip_prefix: 模块名前缀命中则跳过，默认跳过 _ 和 test 开头
        """
        # 防重复扫描
        if package in self._scanned:
            return
        self._scanned.add(package)

        # 导入根包
        pkg = importlib.import_module(package)
        # 不是包（只是单个模块文件，没有子模块）直接返回
        if not hasattr(pkg, "__path__"):
            return

        # walk_packages 递归遍历该包下所有子模块、子包
        for _, module_name, is_pkg in pkgutil.walk_packages(
            pkg.__path__, pkg.__name__ + "."
        ):
            mod_short = module_name.rsplit(".", 1)[-1]
            # 命中跳过前缀
            if mod_short.startswith(skip_prefix):
                continue
            importlib.import_module(module_name)
            print(f"[SCAN] loaded module: {module_name}")


# 全局单例扫描器
scanner = ModuleScanner()
