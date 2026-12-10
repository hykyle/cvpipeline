import requests
from concurrent.futures import ThreadPoolExecutor
import logger.log as log

# 全局线程池
executor = ThreadPoolExecutor(max_workers=4)


def sync_http(url: str, payload: dict):
    """同步http请求接口，给线程池执行"""
    try:
        requests.post(url, json=payload, timeout=2.0)
    except Exception as e:
        log.error("http failed", url=url, err=e)


def async_http(url: str, payload: dict):
    """公共异步http请求接口，非阻塞提交到线程池"""
    executor.submit(sync_http, url, payload)
