from config import ModelConfig
from registry.registry import INFER_REGISTRY
from inference.base_infer import BaseInferPool


def init_model_pools(
    model_cfgs: dict[str, ModelConfig],
) -> dict[str, BaseInferPool]:
    """根据模型配置批量初始化推理池，按 model_type 自动选择对应进程池实现"""

    # 可被mp.Queue进行pickle序列化的模型池
    model_pools: dict[str, BaseInferPool] = {}

    # 初始化所有模型推理池（模型子进程，主进程创建 result_q 并注册进 dispatcher）
    for m_name, m_cfg in model_cfgs.items():
        model_type = m_cfg.model_type
        model_pool_impl = INFER_REGISTRY.get(model_type)
        if model_pool_impl is None:
            raise NotImplementedError(
                f"model_type [{model_type}] 没有对应的推理池实现，model={m_name}"
            )
        model = model_pool_impl(m_cfg)
        model_pools[m_name] = model.get_proxy()

    return model_pools
