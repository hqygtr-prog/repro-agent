"""Workspace 内命令执行工具。"""

from __future__ import annotations

import json
import re
import subprocess
import threading
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional, TYPE_CHECKING

from config.logger import log_command_output, log_phase

if TYPE_CHECKING:
    from tools.workspace_manager import WorkspaceManager


class CommandRunnerError(Exception):
    """命令执行相关基础异常。"""


class CommandSafetyError(CommandRunnerError):
    """命令被安全策略拒绝。"""


class CommandWorkdirError(CommandRunnerError):
    """工作目录无效或越界。"""


@dataclass
class CommandResult:
    """命令执行结果。"""

    command: str
    return_code: int
    stdout: str
    stderr: str
    start_time: str
    end_time: str
    duration: float
    status: str
    success: bool = False
    cwd: str = ""
    log_file: str = ""
    stream_log_file: str = ""
    safe: bool = True
    rejection_reason: str = ""
    work_dir: str = ""

    def __post_init__(self) -> None:
        if not self.work_dir and self.cwd:
            self.work_dir = self.cwd

    def to_dict(self) -> dict[str, Any]:
        """转为字典。"""
        return asdict(self)


DANGEROUS_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bsudo\b", re.IGNORECASE), "contains privileged command 'sudo'"),
    (re.compile(r"\brm\s+(-[^\s]*\s+)*(-[^\s]*\s+)*\/(\s|$)", re.IGNORECASE), "contains destructive 'rm -rf /' pattern"),
    (re.compile(r"\brm\s+-rf\s+\/", re.IGNORECASE), "contains destructive 'rm -rf /'"),
    (re.compile(r"\bmkfs\b", re.IGNORECASE), "contains filesystem formatting command 'mkfs'"),
    (re.compile(r"\bshutdown\b", re.IGNORECASE), "contains system shutdown command"),
    (re.compile(r"\breboot\b", re.IGNORECASE), "contains system reboot command"),
    (re.compile(r"\bpoweroff\b", re.IGNORECASE), "contains system poweroff command"),
    (re.compile(r"\bchmod\s+-R\s+777\s+\/", re.IGNORECASE), "contains unsafe 'chmod -R 777 /'"),
    (re.compile(r"\bchown\s+-R\s+\/", re.IGNORECASE), "contains unsafe 'chown -R /'"),
    (re.compile(r"curl[^\n|]*\|\s*bash", re.IGNORECASE), "contains piped remote shell execution 'curl | bash'"),
    (re.compile(r"wget[^\n|]*\|\s*bash", re.IGNORECASE), "contains piped remote shell execution 'wget | bash'"),
    (re.compile(r"\bdd\s+if=", re.IGNORECASE), "contains raw disk write command"),
    (re.compile(r">\s*/dev/", re.IGNORECASE), "contains redirect to device path"),
    (re.compile(r"\bformat\s+[a-z]:", re.IGNORECASE), "contains disk format command"),
)


class CommandRunner:
    """在 workspace 隔离目录内执行实验命令。"""

    def __init__(
        self,
        work_dir: str | Path | None = None,
        *,
        workspace_manager: Optional["WorkspaceManager"] = None,
        timeout: Optional[int] = None,
        log_phase_name: str = "CommandRunner",
        on_output_line: Optional[Callable[[str, str], None]] = None,
    ) -> None:
        self.workspace_manager = workspace_manager
        self.log_phase_name = log_phase_name
        self.on_output_line = on_output_line
        if workspace_manager is not None:
            self.work_dir = workspace_manager.workspace_path.resolve()
            self.timeout = timeout or 1800
        elif work_dir is not None:
            self.work_dir = Path(work_dir).expanduser().resolve()
            self.timeout = timeout or 300
        else:
            raise CommandRunnerError("Either work_dir or workspace_manager must be provided.")

    def validate(self) -> bool:
        """检查默认工作目录是否存在。"""
        return self.work_dir.is_dir()

    def is_dangerous_command(self, command: str) -> tuple[bool, str]:
        """判断命令是否属于宿主机破坏性命令。"""
        normalized = command.strip()
        if not normalized:
            return True, "Command is empty."

        for pattern, reason in DANGEROUS_PATTERNS:
            if pattern.search(normalized):
                return True, reason
        return False, ""

    def is_safe_command(self, command: str) -> tuple[bool, str]:
        """兼容旧接口：非破坏性命令视为可执行。"""
        dangerous, reason = self.is_dangerous_command(command)
        if dangerous:
            return False, reason
        return True, "Command allowed by workspace runtime policy."

    def ensure_cwd_inside_workspace(self, cwd: str | Path) -> Path:
        """确保 cwd 位于 workspace 内；无 workspace 时仅校验目录存在。"""
        resolved = Path(cwd).expanduser().resolve()
        if not resolved.exists():
            raise CommandWorkdirError(f"Working directory not found: {resolved}")
        if not resolved.is_dir():
            raise CommandWorkdirError(f"Working directory is not a directory: {resolved}")

        if self.workspace_manager is not None:
            if not self.workspace_manager.is_path_inside_workspace(resolved):
                raise CommandWorkdirError(f"Working directory escapes workspace: {resolved}")
        return resolved

    def _resolve_stream_log_path(self) -> Path:
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        if self.workspace_manager is not None:
            logs_dir = self.workspace_manager.get_logs_dir()
        else:
            logs_dir = Path("outputs") / "logs"
        logs_dir.mkdir(parents=True, exist_ok=True)
        return logs_dir / f"command_{timestamp}.log"

    def _emit_output_line(self, line: str, stream: str, stream_log_handle) -> None:
        stream_log_handle.write(line)
        stream_log_handle.flush()
        log_command_output(self.log_phase_name, line, stream=stream)
        if self.on_output_line:
            self.on_output_line(line, stream)

    def _read_stream(
        self,
        stream,
        stream_name: str,
        buffer: list[str],
        stream_log_handle,
        stop_event: threading.Event,
    ) -> None:
        try:
            for line in iter(stream.readline, ""):
                if stop_event.is_set():
                    break
                buffer.append(line)
                self._emit_output_line(line, stream_name, stream_log_handle)
        except Exception as exc:
            error_line = f"[stream-read-error:{stream_name}] {exc}\n"
            buffer.append(error_line)
            self._emit_output_line(error_line, stream_name, stream_log_handle)
        finally:
            try:
                stream.close()
            except Exception:
                pass

    def _run_streaming(
        self,
        command: str,
        target_cwd: Path,
        env: Optional[dict[str, str]],
        start_time: str,
        start_dt: datetime,
    ) -> CommandResult:
        stream_log_path = self._resolve_stream_log_path()
        stdout_lines: list[str] = []
        stderr_lines: list[str] = []
        stop_event = threading.Event()

        log_phase(self.log_phase_name, "RUNNING", f"Executing: {command}")
        log_phase(self.log_phase_name, "RUNNING", f"CWD: {target_cwd}")
        log_phase(self.log_phase_name, "RUNNING", f"Stream log: {stream_log_path}")

        with stream_log_path.open("w", encoding="utf-8") as stream_log_handle:
            stream_log_handle.write(f"Command: {command}\n")
            stream_log_handle.write(f"CWD: {target_cwd}\n")
            stream_log_handle.write(f"Start: {start_time}\n\n")
            stream_log_handle.flush()

            process = subprocess.Popen(
                command,
                shell=True,
                cwd=str(target_cwd),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )

            stdout_thread = threading.Thread(
                target=self._read_stream,
                args=(process.stdout, "stdout", stdout_lines, stream_log_handle, stop_event),
                daemon=True,
            )
            stderr_thread = threading.Thread(
                target=self._read_stream,
                args=(process.stderr, "stderr", stderr_lines, stream_log_handle, stop_event),
                daemon=True,
            )
            stdout_thread.start()
            stderr_thread.start()

            deadline = time.monotonic() + float(self.timeout)
            timed_out = False
            while process.poll() is None:
                if time.monotonic() > deadline:
                    timed_out = True
                    stop_event.set()
                    process.kill()
                    break
                time.sleep(0.2)

            stdout_thread.join(timeout=5)
            stderr_thread.join(timeout=5)

            return_code = process.returncode if process.returncode is not None else -1
            end_dt = datetime.now(timezone.utc)
            duration = (end_dt - start_dt).total_seconds()
            stdout = "".join(stdout_lines)
            stderr = "".join(stderr_lines)

            if timed_out:
                stderr = (stderr + f"\nCommand timed out after {self.timeout} seconds.").strip()
                status = "timeout"
                success = False
                return_code = -1
            else:
                success = return_code == 0
                status = "success" if success else "failed"

            stream_log_handle.write(
                f"\n--- END ---\nStatus: {status}\nReturn Code: {return_code}\nDuration: {duration:.2f}s\n"
            )
            stream_log_handle.flush()

        result = CommandResult(
            command=command,
            return_code=return_code,
            stdout=stdout,
            stderr=stderr,
            start_time=start_time,
            end_time=end_dt.isoformat(),
            duration=duration,
            status=status,
            success=success,
            cwd=str(target_cwd),
            stream_log_file=str(stream_log_path),
        )
        log_phase(
            self.log_phase_name,
            status.upper(),
            f"Finished with code {return_code} in {duration:.1f}s",
        )
        self.save_command_log(result)
        return result

    def run(
        self,
        command: str,
        cwd: str | Path | None = None,
        env: Optional[dict[str, str]] = None,
    ) -> CommandResult:
        """执行命令并返回结构化结果（实时流式输出）。"""
        target_cwd = self.ensure_cwd_inside_workspace(cwd or self.work_dir)
        dangerous, reason = self.is_dangerous_command(command)
        start_dt = datetime.now(timezone.utc)
        start_time = start_dt.isoformat()

        if dangerous:
            end_time = datetime.now(timezone.utc).isoformat()
            log_phase(self.log_phase_name, "FAILED", f"Command rejected: {reason}")
            return CommandResult(
                command=command,
                return_code=-1,
                stdout="",
                stderr=f"Command rejected by host safety policy: {reason}",
                start_time=start_time,
                end_time=end_time,
                duration=0.0,
                status="rejected",
                success=False,
                cwd=str(target_cwd),
                safe=False,
                rejection_reason=reason,
            )

        try:
            return self._run_streaming(command, target_cwd, env, start_time, start_dt)
        except Exception as exc:
            end_dt = datetime.now(timezone.utc)
            duration = (end_dt - start_dt).total_seconds()
            log_phase(self.log_phase_name, "FAILED", f"Command execution error: {exc}")
            result = CommandResult(
                command=command,
                return_code=-1,
                stdout="",
                stderr=f"Command execution error: {exc}",
                start_time=start_time,
                end_time=end_dt.isoformat(),
                duration=duration,
                status="failed",
                success=False,
                cwd=str(target_cwd),
            )
            self.save_command_log(result)
            return result

    def get_repo_cwd(self) -> Path:
        """返回 workspace/repo 作为 repo 内命令 cwd。"""
        if self.workspace_manager is not None:
            return self.workspace_manager.get_repo_dir()
        return self.work_dir

    def run_in_repo(self, command: str, env: Optional[dict[str, str]] = None) -> CommandResult:
        """在 workspace/repo 目录执行命令。"""
        return self.run(command, cwd=self.get_repo_cwd(), env=env)

    def run_command(self, command: str) -> CommandResult:
        """兼容旧接口：在 repo 或默认 work_dir 执行命令。"""
        if self.workspace_manager is not None:
            return self.run_in_repo(command)
        return self.run(command, cwd=self.work_dir)

    def run_smoke_test(self, command: str) -> CommandResult:
        """执行冒烟测试命令。"""
        return self.run(command, cwd=self.work_dir)

    def save_command_log(self, result: CommandResult) -> dict[str, str]:
        """保存命令日志到 workspace/logs 或 outputs/logs。"""
        if self.workspace_manager is not None:
            output_dir = self.workspace_manager.get_logs_dir()
        else:
            output_dir = Path("outputs") / "logs"
        return self.save_log(result, output_dir)

    def save_log(self, result: CommandResult | dict[str, Any], output_dir: str | Path) -> dict[str, str]:
        """保存命令执行日志。"""
        output_directory = Path(output_dir)
        output_directory.mkdir(parents=True, exist_ok=True)

        payload = result.to_dict() if isinstance(result, CommandResult) else dict(result)
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        base_name = f"command_run_{timestamp}"

        log_path = output_directory / f"{base_name}.log"
        json_path = output_directory / f"{base_name}.json"

        log_content = "\n".join(
            [
                f"Command: {payload.get('command', '')}",
                f"CWD: {payload.get('cwd', payload.get('work_dir', ''))}",
                f"Status: {payload.get('status', '')}",
                f"Return Code: {payload.get('return_code', '')}",
                f"Start Time: {payload.get('start_time', '')}",
                f"End Time: {payload.get('end_time', '')}",
                f"Duration: {payload.get('duration', '')}s",
                f"Stream Log: {payload.get('stream_log_file', '')}",
                f"Safe: {payload.get('safe', True)}",
                f"Rejection Reason: {payload.get('rejection_reason', '')}",
                "",
                "--- STDOUT ---",
                payload.get("stdout", ""),
                "",
                "--- STDERR ---",
                payload.get("stderr", ""),
            ]
        )
        log_path.write_text(log_content, encoding="utf-8")
        json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

        if isinstance(result, CommandResult):
            result.log_file = str(log_path)

        latest_log = output_directory / "latest_command_run.log"
        latest_json = output_directory / "latest_command_run.json"
        latest_log.write_text(log_content, encoding="utf-8")
        latest_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

        return {
            "log_path": str(log_path),
            "json_path": str(json_path),
            "latest_log_path": str(latest_log),
            "latest_json_path": str(latest_json),
            "stream_log_path": payload.get("stream_log_file", ""),
        }
