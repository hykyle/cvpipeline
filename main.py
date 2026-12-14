import logging
import argparse
import time
import logger.log as log
from config import AppConfig
import multiprocessing as mp
from registry.scan import scanner
from inference.all_model_mgr import init_model_pools
from capture.worker import init_capture_workers


def main(yaml_path: str):
    cfg = AppConfig.load_yaml(yaml_path)
    log.setup_logging(
        log_dir="logs",
        log_file="app.log",
        log_level=cfg.runtime.log_level,
        max_bytes=100 * 1024 * 1024,
        backup_count=10,
        console=True,  # 是否终端打印
    )

    log.info(cfg.model_dump_json())

    # 初始化所有模型推理池（模型子进程，主进程创建 result_q 并注册进 dispatcher）
    scanner.scan("inference")
    model_pools = init_model_pools(cfg.models)

    # 等待推理进程加载完毕
    time.sleep(5)

    # 逐个启动相机流处理进程
    worker_processes = init_capture_workers(
        cfg.runtime, cfg.stream, cfg.cameras, model_pools
    )

    # 等待所有流进程退出
    for proc in worker_processes:
        proc.join()


if __name__ == "__main__":
    mp.freeze_support()  # exe打包必须设置

    parser = argparse.ArgumentParser()
    parser.add_argument("-c", "--config", default="config.yaml")
    args = parser.parse_args()
    main(args.config)
