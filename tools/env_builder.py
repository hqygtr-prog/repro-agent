"""Workspace 虚拟环境构建工具。"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from config.logger import log_phase
from tools.command_runner import CommandResult, CommandRunner
from tools.workspace_manager import WorkspaceManager


DEPENDENCY_FILENAMES = (
    "requirements.txt",
    "environment.yml",
    "pyproject.toml",
    "setup.py",
)


@dataclass
class EnvironmentBuildResult:
    """环境构建结果。"""

    success: bool
    dependency_files: list[str] = field(default_factory=list)
    venv_python: str = ""
    install_log_path: str = ""
    steps: list[dict[str, Any]] = field(default_factory=list)
    suggestions: list[str] = field(default_factory=list)
    error: str = ""


class EnvironmentBuilder:
    """在 workspace 内创建 venv 并安装依赖。"""

    BASIC_IMPORTS = ("numpy", "pandas", "torch", "sklearn")

    def __init__(self, workspace_manager: WorkspaceManager) -> None:
        self.workspace = workspace_manager
        self.runner = CommandRunner(
            workspace_manager=workspace_manager,
            timeout=1800,
            log_phase_name="Setup Environment",
        )
        self.install_log_path = self.workspace.get_logs_dir() / "install.log"

    def detect_dependency_files(self, repo_dir: Optional[Path] = None) -> list[str]:
        """识别 repo 中的依赖文件。"""
        repo = repo_dir or self.workspace.get_repo_dir()
        found: list[str] = []
        for name in DEPENDENCY_FILENAMES:
            candidate = repo / name
            if candidate.is_file():
                found.append(str(candidate.relative_to(repo)))
        return found

    def create_venv(self) -> CommandResult:
        """在 workspace/venv 中创建 Python 虚拟环境。"""
        venv_dir = self.workspace.get_venv_dir()
        command = f'"{sys.executable}" -m venv "{venv_dir}"'
        log_phase("Setup Environment", "RUNNING", f"Creating workspace venv at {venv_dir}")
        log_phase("Setup Environment", "RUNNING", f"Host python: {sys.executable}")
        result = self.runner.run(command, cwd=self.workspace.workspace_path)
        self._append_install_log("create_venv", result)
        return result

    def get_python_executable(self) -> Path:
        """返回 workspace venv 的 python 可执行文件。"""
        venv_dir = self.workspace.get_venv_dir()
        if os.name == "nt":
            return venv_dir / "Scripts" / "python.exe"
        return venv_dir / "bin" / "python"

    def get_pip_executable(self) -> Path:
        """返回 workspace venv 的 pip 可执行文件。"""
        venv_dir = self.workspace.get_venv_dir()
        if os.name == "nt":
            return venv_dir / "Scripts" / "pip.exe"
        return venv_dir / "bin" / "pip"

    def install_requirements(self, requirements_path: str | Path) -> CommandResult:
        """使用 workspace venv 安装 requirements。"""
        req_path = Path(requirements_path)
        if not req_path.is_file():
            req_path = self.workspace.get_repo_dir() / requirements_path
        if not req_path.is_file():
            raise FileNotFoundError(f"Requirements file not found: {requirements_path}")

        pip_exe = self.get_pip_executable()
        python_exe = self.get_python_executable()
        repo_cwd = self.workspace.get_repo_dir()
        command = f'"{python_exe}" -m pip install -r "{req_path}"'

        log_phase("Setup Environment", "RUNNING", "Starting pip install for requirements.txt")
        log_phase("Setup Environment", "RUNNING", f"Python path: {python_exe}")
        log_phase("Setup Environment", "RUNNING", f"Pip path: {pip_exe}")
        log_phase("Setup Environment", "RUNNING", f"Requirements path: {req_path}")
        log_phase("Setup Environment", "RUNNING", f"Working directory: {repo_cwd}")
        log_phase("Setup Environment", "RUNNING", f"Command: {command}")

        result = self.runner.run(command, cwd=repo_cwd)
        self._append_install_log("install_requirements", result)
        return result

    def install_project_editable(self, repo_dir: Optional[Path] = None) -> CommandResult:
        """以 editable 模式安装 repo（若存在 pyproject/setup）。"""
        repo = repo_dir or self.workspace.get_repo_dir()
        pip_exe = self.get_pip_executable()
        if (repo / "pyproject.toml").is_file():
            command = f'"{pip_exe}" install -e "{repo}"'
        elif (repo / "setup.py").is_file():
            command = f'"{pip_exe}" install -e "{repo}"'
        else:
            return CommandResult(
                command="",
                return_code=0,
                stdout="No pyproject.toml or setup.py found; skipped editable install.",
                stderr="",
                start_time="",
                end_time="",
                duration=0.0,
                status="skipped",
                success=True,
                cwd=str(repo),
                log_file="",
            )
        result = self.runner.run(command, cwd=repo)
        self._append_install_log("install_project_editable", result)
        return result

    def verify_basic_imports(self) -> dict[str, Any]:
        """验证基础包是否可导入。"""
        python_exe = self.get_python_executable()
        checks: dict[str, Any] = {}
        for module_name in self.BASIC_IMPORTS:
            command = f'"{python_exe}" -c "import {module_name}; print(\'{module_name}:ok\')"'
            result = self.runner.run(command, cwd=self.workspace.get_repo_dir())
            checks[module_name] = {
                "success": result.success,
                "stdout": result.stdout.strip(),
                "stderr": result.stderr.strip(),
            }
            self._append_install_log(f"verify_import:{module_name}", result)
        return checks

    def build_environment(self) -> EnvironmentBuildResult:
        """完整环境构建流程。"""
        repo_dir = self.workspace.get_repo_dir()
        dependency_files = self.detect_dependency_files(repo_dir)
        steps: list[dict[str, Any]] = []
        suggestions: list[str] = []

        create_result = self.create_venv()
        steps.append({"step": "create_venv", "result": create_result.to_dict()})
        if not create_result.success:
            return EnvironmentBuildResult(
                success=False,
                dependency_files=dependency_files,
                venv_python=str(self.get_python_executable()),
                install_log_path=str(self.install_log_path),
                steps=steps,
                suggestions=["Failed to create virtual environment in workspace/venv."],
                error=create_result.stderr,
            )

        pip_exe = self.get_pip_executable()
        python_exe = self.get_python_executable()
        upgrade_cmd = f'"{python_exe}" -m pip install --upgrade pip'
        log_phase("Setup Environment", "RUNNING", f"Upgrading pip via: {upgrade_cmd}")
        upgrade_result = self.runner.run(upgrade_cmd, cwd=repo_dir)
        steps.append({"step": "upgrade_pip", "result": upgrade_result.to_dict()})
        self._append_install_log("upgrade_pip", upgrade_result)
        if not upgrade_result.success:
            log_phase(
                "Setup Environment",
                "RUNNING",
                "pip upgrade reported failure; continuing if pip remains usable",
            )

        requirements_file = next((name for name in dependency_files if name.endswith("requirements.txt")), None)
        if requirements_file:
            install_result = self.install_requirements(requirements_file)
            steps.append({"step": "install_requirements", "result": install_result.to_dict()})
            if not install_result.success:
                return EnvironmentBuildResult(
                    success=False,
                    dependency_files=dependency_files,
                    venv_python=str(self.get_python_executable()),
                    install_log_path=str(self.install_log_path),
                    steps=steps,
                    suggestions=[
                        "Check install.log for dependency conflicts.",
                        "Verify requirements.txt matches your local Python version.",
                    ],
                    error=install_result.stderr,
                )
        else:
            suggestions.append("No requirements.txt found; skipped automatic dependency installation.")
            if "pyproject.toml" in dependency_files:
                suggestions.append("Consider running editable install from pyproject.toml manually.")
            if "setup.py" in dependency_files:
                suggestions.append("Consider running editable install from setup.py manually.")

        if "pyproject.toml" in dependency_files or "setup.py" in dependency_files:
            editable_result = self.install_project_editable(repo_dir)
            steps.append({"step": "install_project_editable", "result": editable_result.to_dict()})

        import_checks = self.verify_basic_imports()
        steps.append({"step": "verify_basic_imports", "result": import_checks})

        return EnvironmentBuildResult(
            success=True,
            dependency_files=dependency_files,
            venv_python=str(self.get_python_executable()),
            install_log_path=str(self.install_log_path),
            steps=steps,
            suggestions=suggestions,
        )

    def _append_install_log(self, step_name: str, result: CommandResult) -> None:
        """追加安装日志。"""
        self.install_log_path.parent.mkdir(parents=True, exist_ok=True)
        block = "\n".join(
            [
                f"=== {step_name} ===",
                f"Command: {result.command}",
                f"Status: {result.status}",
                f"Return Code: {result.return_code}",
                "--- STDOUT ---",
                result.stdout,
                "--- STDERR ---",
                result.stderr,
                "",
            ]
        )
        with self.install_log_path.open("a", encoding="utf-8") as handle:
            handle.write(block)
