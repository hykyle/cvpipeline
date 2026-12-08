"""Multiprocess and multithread safe logging.

Usage:
    import log
    log.info("hello")

The main process must call setup_logging() once. Each worker process must
call setup_worker_logging(queue) before emitting logs.
"""

from __future__ import annotations

import atexit
import logging
import logging.handlers
import os
import sys
import queue
import threading
import traceback
from pathlib import Path
from typing import Callable, Any
import json
import multiprocessing as mp
from multiprocessing.context import SpawnProcess
from dataclasses import dataclass

LOG_FORMAT = (
    "%(asctime)s %(levelname)s "
    "%(one_level_path)s:%(lineno)d:%(funcName)s  %(message)s"
)
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

_DEFAULT_LOG_DIR = "logs"
_DEFAULT_LOG_FILE = "app.log"
_DEFAULT_MAX_BYTES = 100 * 1024 * 1024
_DEFAULT_BACKUP_COUNT = 10
_DEFAULT_QUEUE_SIZE = 100000

_state_lock = threading.RLock()
_log_queue = None
_listener_process = None
_listener_config = None
_initialized = False
_queue_log_config = None


@dataclass(frozen=True)  # frozen 可选：配置只读，防止业务侧意外篡改
class QueueLogConfig:
    """队列日志链路配置，主进程生成，用于下发给子进程"""

    queue: mp.Queue  # 日志队列
    level: int  # 日志等级


class _SourcePathFilter(logging.Filter):
    """Add the source filename required by the configured format."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.one_level_path = os.path.basename(record.pathname)
        return True


class _SafeQueueHandler(logging.handlers.QueueHandler):
    """QueueHandler that preserves exception text and source information."""

    def prepare(self, record: logging.LogRecord) -> logging.LogRecord:
        # QueueHandler.prepare normally formats the record and clears args and
        # exc_info. The base implementation also preserves pathname/lineno/
        # funcName, but serializing a prepared record keeps the payload simple.
        prepared = super().prepare(record)
        if not hasattr(prepared, "one_level_path"):
            prepared.one_level_path = os.path.basename(prepared.pathname)
        return prepared

    def enqueue(self, record: logging.LogRecord) -> None:
        # The queue is unbounded, so put_nowait normally cannot block.
        try:
            self.queue.put_nowait(record)
        except queue.Full:
            pass  # 队列满时丢弃新日志


def _listener_main(
    log_queue,
    log_dir: str,
    log_file: str,
    level: int,
    max_bytes: int,
    backup_count: int,
    console: bool,
) -> None:
    """Consume records and write them from this process only."""
    Path(log_dir).mkdir(parents=True, exist_ok=True)

    formatter = logging.Formatter(LOG_FORMAT, datefmt=DATE_FORMAT)
    handlers: list[logging.Handler] = []

    if console:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(level)
        console_handler.setFormatter(formatter)
        handlers.append(console_handler)

    file_handler = logging.handlers.RotatingFileHandler(
        filename=str(Path(log_dir) / log_file),
        maxBytes=max_bytes,
        backupCount=backup_count,
        encoding="utf-8",
        delay=True,
    )
    file_handler.setLevel(level)
    file_handler.setFormatter(formatter)
    handlers.append(file_handler)

    try:
        while True:
            record = log_queue.get()
            if record is None:
                break
            try:
                for handler in handlers:
                    if record.levelno >= handler.level:
                        handler.handle(record)
            except Exception:
                traceback.print_exc(file=sys.stderr)
    finally:
        for handler in handlers:
            try:
                handler.flush()
                handler.close()
            except Exception:
                traceback.print_exc(file=sys.stderr)


def _install_queue_handler(log_queue, level: int) -> None:
    """Replace root handlers so logs from all imported modules use the queue."""
    root = logging.getLogger()
    for handler in root.handlers[:]:
        root.removeHandler(handler)
        try:
            handler.close()
        except Exception:
            pass

    root.setLevel(level)
    handler = _SafeQueueHandler(log_queue)
    handler.addFilter(_SourcePathFilter())
    root.addHandler(handler)

    # Let common third-party loggers propagate to the root queue handler.
    # Do not override loggers that explicitly set propagate=False.
    for name in ("asyncio",):
        logging.getLogger(name).setLevel(level)


def _log_level(level_name: str) -> int:
    level_map = {
        "NOTSET": logging.NOTSET,
        "DEBUG": logging.DEBUG,
        "INFO": logging.INFO,
        "WARNING": logging.WARNING,
        "WARN": logging.WARNING,
        "ERROR": logging.ERROR,
        "CRITICAL": logging.CRITICAL,
        "FATAL": logging.CRITICAL,
    }
    return level_map.get(level_name.upper(), logging.INFO)


def setup_logging(
    log_dir: str = _DEFAULT_LOG_DIR,
    log_file: str = _DEFAULT_LOG_FILE,
    log_level: str = "INFO",
    max_bytes: int = _DEFAULT_MAX_BYTES,
    backup_count: int = _DEFAULT_BACKUP_COUNT,
    console: bool = False,
):
    """Initialize logging in the main process and return the shared queue.

    Call once, under `if __name__ == "__main__":`.
    Pass the returned queue to each child process.
    """
    global _log_queue, _listener_process, _listener_config, _initialized, _queue_log_config

    with _state_lock:
        if _initialized:
            return _log_queue

        if max_bytes < 0:
            raise ValueError("max_bytes must be >= 0")
        if backup_count < 0:
            raise ValueError("backup_count must be >= 0")

        level = _log_level(log_level)
        resolved_dir = str(Path(log_dir).resolve())
        config = (
            resolved_dir,
            log_file,
            level,
            max_bytes,
            backup_count,
            console,
        )

        ctx = mp.get_context("spawn")
        log_queue = ctx.Queue(maxsize=_DEFAULT_QUEUE_SIZE)
        listener = ctx.Process(
            target=_listener_main,
            args=(log_queue, *config),
            name="LogListener",
            daemon=False,
        )
        listener.start()

        _log_queue = log_queue
        _listener_process = listener
        _listener_config = config
        _queue_log_config = QueueLogConfig(queue=log_queue, level=level)
        _initialized = True
        _install_queue_handler(log_queue, level)
        atexit.register(shutdown_logging)
        return _queue_log_config


def log_config() -> QueueLogConfig | None:
    """获取在主进程中初始化的队列日志的配置"""
    if not _initialized:
        raise RuntimeError("setup_logging not called yet")
    return _queue_log_config


def process_wrapper(log_cfg: QueueLogConfig, target, *args):
    """spawn模式下、初始化子进程日志wrapper"""
    setup_worker_logging(log_cfg.queue, log_cfg.level)
    try:
        target(*args)
    except Exception:
        exception("process execution failed")
        raise


# --------------------------
# 启动spawn模式子进程:多进程队列日志库，需要跨进程初始化日志队列
# --------------------------
def wrap_spawn_process(target: Callable, *args: Any) -> SpawnProcess:
    """
    统一创建带日志初始化的子进程
    :param target: 业务子进程函数
    :param args: 业务子进程函数的参数
    """
    ctx = mp.get_context("spawn")
    proc = ctx.Process(
        target=process_wrapper,
        args=(log_config(), target, *args),
        daemon=True,  # daemon模式下随主进程退出
    )
    return proc


def setup_worker_logging(log_queue, level: int = logging.INFO) -> None:
    """Configure a child process to send records to the main shared queue."""
    _install_queue_handler(log_queue, level)


def shutdown_logging(timeout: float = 30.0) -> None:
    """Flush queued records and stop the listener. Call after all workers exit."""
    global _log_queue, _listener_process, _listener_config, _initialized

    with _state_lock:
        if not _initialized:
            return

        log_queue = _log_queue
        listener = _listener_process
        if log_queue is None or listener is None:
            return

        # Stop new local records from being submitted before sending sentinel.
        root = logging.getLogger()
        for handler in root.handlers[:]:
            root.removeHandler(handler)
            try:
                handler.close()
            except Exception:
                pass

        try:
            # Queue is unbounded. The sentinel is placed after records already
            # submitted by the parent; callers must join child processes first.
            log_queue.put(None)
            listener.join(timeout=timeout)
            if listener.is_alive():
                # Do not silently leave a hung listener running forever.
                listener.terminate()
                listener.join()
        finally:
            log_queue.close()
            log_queue.join_thread()
            _log_queue = None
            _listener_process = None
            _listener_config = None
            _initialized = False


def _format_message(msg, args, kwargs):
    """统一格式化日志消息，兼容多参数和关键字字段。"""

    if not args and not kwargs:
        return str(msg)

    # 兼容 logging 原生的 % 格式化
    if args and isinstance(msg, str) and "%" in msg:
        try:
            msg = msg % args
            args = ()
        except (TypeError, ValueError, KeyError):
            pass

    parts = [str(msg)]

    # 追加位置参数
    for value in args:
        if isinstance(value, (dict, list, tuple)):
            parts.append(
                json.dumps(
                    value,
                    ensure_ascii=False,
                    default=str,
                )
            )
        else:
            parts.append(str(value))

    # 追加关键字参数
    if kwargs:
        fields = json.dumps(
            kwargs,
            ensure_ascii=False,
            default=str,
        )
        parts.append(fields)

    return " ".join(parts)


def _log(level: int, msg, *args, **kwargs) -> None:
    """统一日志入口。"""

    # 保留 logging 原生参数
    stacklevel = kwargs.pop("stacklevel", 3)
    exc_info = kwargs.pop("exc_info", None)
    stack_info = kwargs.pop("stack_info", False)
    extra = kwargs.pop("extra", None)

    # 格式化业务日志内容
    message = _format_message(msg, args, kwargs)

    # 交给 logging
    logging.getLogger().log(
        level,
        message,
        exc_info=exc_info,
        stack_info=stack_info,
        stacklevel=stacklevel,
        extra=extra,
    )


def debug(msg, *args, **kwargs) -> None:
    _log(logging.DEBUG, msg, *args, **kwargs)


def info(msg, *args, **kwargs) -> None:
    _log(logging.INFO, msg, *args, **kwargs)


def warning(msg, *args, **kwargs) -> None:
    _log(logging.WARNING, msg, *args, **kwargs)


def error(msg, *args, **kwargs) -> None:
    _log(logging.ERROR, msg, *args, **kwargs)


def critical(msg, *args, **kwargs) -> None:
    _log(logging.CRITICAL, msg, *args, **kwargs)


def exception(msg, *args, **kwargs) -> None:
    kwargs.setdefault("exc_info", True)
    _log(logging.ERROR, msg, *args, **kwargs)


def log(level: int, msg, *args, **kwargs) -> None:
    """Log at a custom numeric logging level."""
    _log(level, msg, *args, **kwargs)


# ---------------- Demo ----------------
def worker(pid: int):
    debug("worker %s start", pid)
    info("worker %s done", pid)


if __name__ == "__main__":
    mp.freeze_support()

    setup_logging(console=True, log_level="DEBUG")

    procs = [wrap_spawn_process(worker, i) for i in range(4)]
    try:
        for p in procs:
            p.start()
        for p in procs:
            p.join()
        for p in procs:
            if p.exitcode != 0:
                raise RuntimeError(f"{p.name} exitcode={p.exitcode}")
    finally:
        for p in procs:
            if p.is_alive():
                p.terminate()
                p.join()
        shutdown_logging()
