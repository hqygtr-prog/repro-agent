"""ReproAgent 统一运行时日志。"""

from __future__ import annotations

import logging
import sys
import time
from datetime import datetime
from pathlib import Path
from threading import Lock
from typing import Callable, Optional

from config.settings import OUTPUTS_DIR

RUNTIME_LOG_PATH = OUTPUTS_DIR / "runtime.log"

_on_activity_callbacks: list[Callable[[], None]] = []
_logger_lock = Lock()
_runtime_logger: Optional[logging.Logger] = None
_latest_message: str = ""
_last_log_time: float = time.time()


def _local_timestamp() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _ensure_runtime_logger() -> logging.Logger:
    global _runtime_logger
    with _logger_lock:
        if _runtime_logger is not None:
            return _runtime_logger

        OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
        logger = logging.getLogger("reproagent.runtime")
        logger.setLevel(logging.INFO)
        logger.propagate = False
        logger.handlers.clear()

        formatter = logging.Formatter("%(message)s")

        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

        file_handler = logging.FileHandler(RUNTIME_LOG_PATH, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

        _runtime_logger = logger
        return logger


def register_activity_callback(callback: Callable[[], None]) -> None:
    """注册日志活动回调，供前端刷新 UI。"""
    if callback not in _on_activity_callbacks:
        _on_activity_callbacks.append(callback)


def clear_activity_callbacks() -> None:
    """清除活动回调。"""
    _on_activity_callbacks.clear()


def _notify_activity() -> None:
    for callback in list(_on_activity_callbacks):
        try:
            callback()
        except Exception:
            pass


def log_phase(phase: str, status: str, message: str) -> None:
    """写入统一格式日志到 terminal 与 outputs/runtime.log。"""
    global _latest_message, _last_log_time
    line = f"[{_local_timestamp()}] [{phase}] {status.upper()} - {message}"
    _latest_message = line
    _last_log_time = time.time()
    _ensure_runtime_logger().info(line)
    _notify_activity()


def log_command_output(phase: str, line: str, stream: str = "stdout") -> None:
    """记录命令实时输出的一行。"""
    global _latest_message, _last_log_time
    stripped = line.rstrip("\n\r")
    if not stripped:
        return
    prefix = "STDERR" if stream == "stderr" else "OUT"
    formatted = f"[{_local_timestamp()}] [{phase}] {prefix} - {stripped}"
    _latest_message = formatted
    _last_log_time = time.time()
    _ensure_runtime_logger().info(formatted)
    _notify_activity()


def get_latest_message() -> str:
    """返回最新一条日志。"""
    return _latest_message


def get_last_log_time() -> float:
    """返回最近一次日志活动时间戳（monotonic 不可用，用 time.time）。"""
    return _last_log_time


def seconds_since_last_log() -> float:
    """距离上次日志输出的秒数。"""
    return max(0.0, time.time() - _last_log_time)


def tail_runtime_log(max_lines: int = 50) -> str:
    """读取 runtime.log 最近 N 行。"""
    if not RUNTIME_LOG_PATH.is_file():
        return "(runtime.log 尚未生成)"
    try:
        lines = RUNTIME_LOG_PATH.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return "(无法读取 runtime.log)"
    if not lines:
        return "(runtime.log 为空)"
    return "\n".join(lines[-max_lines:])


def reset_runtime_log_session(header: str = "Reproduction Pipeline session started") -> None:
    """新 Pipeline 运行前写入会话分隔。"""
    log_phase("Pipeline", "RUNNING", header)


def get_runtime_log_path() -> Path:
    """返回 runtime.log 路径。"""
    return RUNTIME_LOG_PATH
