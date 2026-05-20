"""Workspace Runtime 执行中枢 Agent。"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from agents.experiment_agent import ExperimentAgent
from agents.log_agent import LogAgent
from config.llm_client import get_llm_client
from config.logger import log_phase
from config.settings import Settings, get_settings
from tools.command_runner import CommandResult, CommandRunner
from tools.env_builder import EnvironmentBuilder, EnvironmentBuildResult
from tools.system_profiler import SystemProfiler
from tools.workspace_manager import WorkspaceManager


class RuntimeAgent:
    """在隔离 workspace 中执行复现实验。"""

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()
        self.workspace_manager = WorkspaceManager(base_dir=self.settings.workspaces_dir)
        self.command_runner: Optional[CommandRunner] = None
        self.env_builder: Optional[EnvironmentBuilder] = None
        self.system_profile: dict[str, Any] = {}
        self.environment_result: Optional[EnvironmentBuildResult] = None
        self.experiment_plan: dict[str, Any] = {}
        self.dataset_path: Optional[Path] = None
        self.repo_path: Optional[Path] = None
        self.smoke_test_results: list[dict[str, Any]] = []
        self.main_experiment_results: list[dict[str, Any]] = []
        self.latest_diagnosis: dict[str, Any] = {}
        self.runtime_summary: dict[str, Any] = {}
        self.script_manifest: dict[str, Any] = {}
        self.repo_analysis: dict[str, Any] = {}
        self.dataset_summary: dict[str, Any] = {}
        self.experiment_agent = ExperimentAgent(settings=self.settings)

    def prepare_workspace(
        self,
        project_name: str,
        repo_path: str | Path,
        dataset_path: Optional[str | Path] = None,
    ) -> dict[str, Any]:
        """创建 workspace 并复制 repo。"""
        log_phase("Create Workspace", "RUNNING", f"project={project_name} repo={repo_path}")
        workspace_path = self.workspace_manager.create_workspace(project_name)
        copied_repo = self.workspace_manager.copy_repo_to_workspace(repo_path)
        self.repo_path = Path(repo_path).expanduser().resolve()

        dataset_mapping: dict[str, Any] = {}
        if dataset_path:
            self.dataset_path = Path(dataset_path).expanduser().resolve()
            dataset_mapping = self.workspace_manager.map_dataset_path(dataset_path)

        self.command_runner = CommandRunner(
            workspace_manager=self.workspace_manager,
            log_phase_name="CommandRunner",
        )
        self.env_builder = EnvironmentBuilder(self.workspace_manager)
        log_phase("Create Workspace", "SUCCESS", f"workspace={workspace_path}")

        return {
            "workspace_path": str(workspace_path),
            "repo_dir": str(copied_repo),
            "dataset_mapping": dataset_mapping,
            "metadata_path": str(self.workspace_manager.save_workspace_metadata()),
        }

    def load_workspace(self, workspace_path: str | Path) -> dict[str, Any]:
        """加载已有 workspace。"""
        log_phase("Create Workspace", "RUNNING", f"Loading workspace: {workspace_path}")
        path = self.workspace_manager.load_existing_workspace(workspace_path)
        if self.workspace_manager.metadata.get("dataset_path"):
            self.dataset_path = Path(self.workspace_manager.metadata["dataset_path"])
        self.command_runner = CommandRunner(
            workspace_manager=self.workspace_manager,
            log_phase_name="CommandRunner",
        )
        self.env_builder = EnvironmentBuilder(self.workspace_manager)
        log_phase("Create Workspace", "SUCCESS", f"Loaded workspace: {path}")
        return {"workspace_path": str(path)}

    def _resolve_experiment_plan(self, experiment_plan: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        if experiment_plan:
            return experiment_plan
        workspace_plan = self.workspace_manager.get_outputs_dir() / "experiment_plan.json"
        if workspace_plan.is_file():
            return json.loads(workspace_plan.read_text(encoding="utf-8"))
        return self.experiment_plan

    def _ensure_dataset_layout(self) -> None:
        self.workspace_manager.ensure_repo_dataset_layout(dataset_summary=self.dataset_summary)

    def setup_environment(self) -> EnvironmentBuildResult:
        """创建 venv 并安装依赖。"""
        if self.env_builder is None:
            raise RuntimeError("Workspace is not prepared.")
        log_phase("Setup Environment", "RUNNING", "Building workspace virtual environment")
        self.environment_result = self.env_builder.build_environment()
        status_path = self.workspace_manager.get_outputs_dir() / "environment_status.json"
        status_path.write_text(
            json.dumps(
                {
                    "success": self.environment_result.success,
                    "dependency_files": self.environment_result.dependency_files,
                    "venv_python": self.environment_result.venv_python,
                    "install_log_path": self.environment_result.install_log_path,
                    "suggestions": self.environment_result.suggestions,
                    "error": self.environment_result.error,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        if not self.environment_result.success:
            log_phase("Setup Environment", "FAILED", self.environment_result.error or "unknown error")
            self.handle_failure(
                {
                    "command": "build_environment",
                    "status": "failed",
                    "stderr": self.environment_result.error,
                    "stdout": "",
                    "return_code": 1,
                },
                failure_stage="environment_setup",
            )
        else:
            log_phase("Setup Environment", "SUCCESS", "Environment ready")
        return self.environment_result

    def profile_system(self) -> dict[str, Any]:
        """识别本地 CPU/GPU 环境。"""
        log_phase("Profile System", "RUNNING", "Profiling CPU/GPU/CUDA")
        python_executable = None
        if self.env_builder and self.env_builder.get_python_executable().exists():
            python_executable = self.env_builder.get_python_executable()
        profiler = SystemProfiler(python_executable=python_executable)
        profile_path = self.workspace_manager.get_outputs_dir() / "system_profile.json"
        self.system_profile = profiler.generate_profile(python_executable=python_executable)
        profiler.save_profile(profile_path, python_executable=python_executable)
        log_phase("Profile System", "SUCCESS", f"Saved profile: {profile_path}")
        return self.system_profile

    def load_repo_analysis(self, repo_analysis_path: str | Path) -> dict[str, Any]:
        """加载 repo_analysis.json。"""
        self.repo_analysis = self.experiment_agent.load_json(repo_analysis_path)
        return self.repo_analysis

    def load_dataset_summary(self, dataset_summary_path: str | Path) -> dict[str, Any]:
        """加载 dataset_summary.json。"""
        self.dataset_summary = self.experiment_agent.load_json(dataset_summary_path)
        return self.dataset_summary

    def generate_scripts(
        self,
        repo_analysis: Optional[dict[str, Any]] = None,
        dataset_summary: Optional[dict[str, Any]] = None,
        consistency_report: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        """调用 ScriptBuilder 生成 workspace/generated_scripts/ 下的脚本。"""
        if self.env_builder is None:
            self.env_builder = EnvironmentBuilder(self.workspace_manager)
        repo = repo_analysis or self.repo_analysis
        dataset = dataset_summary or self.dataset_summary
        if not repo:
            raise RuntimeError("repo_analysis is required for script generation.")

        log_phase("Generate Scripts", "RUNNING", "Building workspace execution scripts")
        layout_links = self.workspace_manager.ensure_repo_dataset_layout(dataset_summary=dataset)
        if layout_links:
            log_phase(
                "Generate Scripts",
                "RUNNING",
                f"Prepared dataset layout links: {[item.get('subdir') for item in layout_links]}",
            )
        build_result = self.experiment_agent.generate_execution_scripts(
            workspace_manager=self.workspace_manager,
            repo_analysis=repo,
            dataset_summary=dataset,
            consistency_report=consistency_report,
        )
        manifest = build_result.get("manifest", {})
        manifest["manifest_path"] = str(
            self.workspace_manager.get_generated_scripts_dir() / "script_manifest.json"
        )
        self.script_manifest = manifest

        if self.experiment_plan:
            self.experiment_plan = self.experiment_agent.update_experiment_plan_with_generated_scripts(
                self.experiment_plan,
                manifest,
            )
            plan_path = self.workspace_manager.get_outputs_dir() / "experiment_plan.json"
            plan_path.write_text(
                json.dumps(self.experiment_plan, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

        strategy_path = self.workspace_manager.get_metadata_dir() / "script_generation.json"
        strategy_path.write_text(json.dumps(build_result, ensure_ascii=False, indent=2), encoding="utf-8")
        log_phase(
            "Generate Scripts",
            "SUCCESS",
            f"mode={manifest.get('execution_mode', 'unknown')}",
        )
        return build_result

    def load_experiment_plan(self, experiment_plan_path: str | Path) -> dict[str, Any]:
        """加载 experiment_plan.json。"""
        path = Path(experiment_plan_path).expanduser().resolve()
        self.experiment_plan = json.loads(path.read_text(encoding="utf-8"))
        return self.experiment_plan

    def run_smoke_test(self, experiment_plan: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        """优先执行 generated_scripts 中的 smoke test。"""
        log_phase("Run Smoke Test", "RUNNING", "Starting smoke test")
        if self.command_runner is not None:
            self.command_runner.log_phase_name = "Run Smoke Test"
        self._ensure_dataset_layout()
        plan = self._resolve_experiment_plan(experiment_plan)
        commands = self._extract_generated_commands(plan, "smoke_test")
        if not commands:
            commands = self._extract_commands(plan, "smoke_test")
        self.smoke_test_results = self._run_command_candidates(commands, stage="smoke_test")
        summary = {
            "stage": "smoke_test",
            "total": len(self.smoke_test_results),
            "passed": sum(1 for item in self.smoke_test_results if item.get("success")),
            "results": self.smoke_test_results,
        }
        self._save_stage_summary("smoke_test_status.json", summary)
        if summary["passed"] == 0 and self.smoke_test_results:
            self.handle_failure(self.smoke_test_results[-1], failure_stage="smoke_test")
            log_phase("Run Smoke Test", "FAILED", "No smoke test command succeeded")
        else:
            log_phase("Run Smoke Test", "SUCCESS", f"passed={summary['passed']}/{summary['total']}")
        return summary

    def run_main_experiments(self, experiment_plan: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        """优先执行 generated_scripts 中的 main experiment。"""
        log_phase("Run Main Experiments", "RUNNING", "Starting main experiments")
        if self.command_runner is not None:
            self.command_runner.log_phase_name = "Run Main Experiments"
        self._ensure_dataset_layout()
        plan = self._resolve_experiment_plan(experiment_plan)
        commands = self._extract_generated_commands(plan, "main_experiment")
        if not commands:
            commands = self._extract_commands(plan, "main_experiments")
        self.main_experiment_results = self._run_command_candidates(commands, stage="main_experiments")
        summary = {
            "stage": "main_experiments",
            "total": len(self.main_experiment_results),
            "passed": sum(1 for item in self.main_experiment_results if item.get("success")),
            "results": self.main_experiment_results,
        }
        self._save_stage_summary("main_experiment_status.json", summary)
        if summary["passed"] == 0 and self.main_experiment_results:
            self.handle_failure(self.main_experiment_results[-1], failure_stage="main_experiments")
            log_phase("Run Main Experiments", "FAILED", "No main experiment command succeeded")
        else:
            log_phase(
                "Run Main Experiments",
                "SUCCESS",
                f"passed={summary['passed']}/{summary['total']}",
            )
        return summary

    def handle_failure(
        self,
        log_result: dict[str, Any],
        failure_stage: str = "unknown",
    ) -> dict[str, Any]:
        """调用 LogAgent 诊断失败。"""
        log_agent = LogAgent(settings=self.settings, llm_client=get_llm_client(self.settings))
        install_log_text = self._read_install_log()
        diagnosis_payload = self._process_diagnosis(
            log_agent,
            log_result,
            failure_stage=failure_stage,
            install_log_text=install_log_text,
        )
        self.latest_diagnosis = diagnosis_payload["diagnosis"]
        return diagnosis_payload

    def save_runtime_summary(self) -> Path:
        """保存 runtime_summary.json。"""
        self.runtime_summary = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "workspace_path": str(self.workspace_manager.workspace_path or ""),
            "repo_path": str(self.repo_path or ""),
            "dataset_path": str(self.dataset_path or ""),
            "system_profile_path": str(self.workspace_manager.get_outputs_dir() / "system_profile.json"),
            "environment_setup": {
                "success": self.environment_result.success if self.environment_result else None,
                "install_log_path": self.environment_result.install_log_path if self.environment_result else "",
            },
            "smoke_test": {
                "total": len(self.smoke_test_results),
                "passed": sum(1 for item in self.smoke_test_results if item.get("success")),
            },
            "main_experiments": {
                "total": len(self.main_experiment_results),
                "passed": sum(1 for item in self.main_experiment_results if item.get("success")),
            },
            "script_generation": {
                "execution_mode": self.script_manifest.get("execution_mode", ""),
                "manual_check_required": self.script_manifest.get("manual_check_required", True),
                "manifest_path": str(
                    self.workspace_manager.get_generated_scripts_dir() / "script_manifest.json"
                ),
                "scripts": self.script_manifest.get("scripts", []),
            },
            "latest_diagnosis": self.latest_diagnosis,
        }
        output_path = self.workspace_manager.get_outputs_dir() / "runtime_summary.json"
        output_path.write_text(json.dumps(self.runtime_summary, ensure_ascii=False, indent=2), encoding="utf-8")
        return output_path

    def _run_command_candidates(self, commands: list[str], stage: str) -> list[dict[str, Any]]:
        if self.command_runner is None:
            raise RuntimeError("Command runner is not initialized.")

        results: list[dict[str, Any]] = []
        for command in commands:
            prepared = self._prepare_command(command)
            cwd = self._resolve_command_cwd(prepared)
            result = self.command_runner.run(prepared, cwd=cwd)
            payload = result.to_dict()
            payload["stage"] = stage
            payload["prepared_command"] = prepared
            results.append(payload)
            if result.success:
                break
        return results

    def _resolve_command_cwd(self, command: str) -> Path:
        """generated_scripts 在 workspace 根目录执行，其余命令在 repo 内执行。"""
        if "generated_scripts/" in command.replace("\\", "/"):
            return self.workspace_manager.workspace_path  # type: ignore[return-value]
        return self.workspace_manager.get_repo_dir()

    def _extract_generated_commands(self, plan: dict[str, Any], purpose: str) -> list[str]:
        generated = plan.get("generated_scripts") or []
        commands = [
            str(item.get("recommended_command", "")).strip()
            for item in generated
            if item.get("purpose") == purpose and item.get("recommended_command")
        ]
        if commands:
            return commands

        if purpose == "smoke_test":
            fallback_purpose = "module_import_test"
        else:
            fallback_purpose = ""
        if fallback_purpose:
            return [
                str(item.get("recommended_command", "")).strip()
                for item in generated
                if item.get("purpose") == fallback_purpose and item.get("recommended_command")
            ]
        return []

    def _prepare_command(self, command: str) -> str:
        """将命令中的 python 替换为 workspace venv python。"""
        if self.env_builder is None:
            self.env_builder = EnvironmentBuilder(self.workspace_manager)
        python_exe = self.env_builder.get_python_executable()
        if not python_exe.exists():
            return command
        python_path = f'"{python_exe}"'
        pip_path = f'"{self.env_builder.get_pip_executable()}"'
        prepared = command.strip()
        # Use lambda replacements: Windows paths contain backslashes that re.sub
        # would treat as escape sequences in the replacement string (e.g. \U).
        prepared = re.sub(r"^python(?:\.\d+)?\b", lambda _: python_path, prepared)
        prepared = re.sub(r"(?<=\s)python(?:\.\d+)?\b", lambda _: python_path, prepared)
        prepared = re.sub(r"^pip(?:3)?\b", lambda _: pip_path, prepared)
        return prepared

    def _extract_commands(self, plan: dict[str, Any], section: str) -> list[str]:
        section_data = plan.get(section) or {}
        candidates = section_data.get("command_candidates") or []
        commands: list[str] = []
        for candidate in candidates:
            if isinstance(candidate, str):
                commands.append(candidate)
            elif isinstance(candidate, dict):
                command = candidate.get("command") or candidate.get("cmd")
                if command:
                    commands.append(str(command))
        return commands

    def _save_stage_summary(self, filename: str, summary: dict[str, Any]) -> None:
        path = self.workspace_manager.get_outputs_dir() / filename
        path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    def _read_install_log(self) -> str:
        if self.env_builder is None:
            return ""
        install_log = self.env_builder.install_log_path
        if install_log.is_file():
            return install_log.read_text(encoding="utf-8", errors="ignore")
        return ""

    def _process_diagnosis(
        self,
        log_agent: LogAgent,
        log_result: dict[str, Any],
        failure_stage: str,
        install_log_text: str,
    ) -> dict[str, Any]:
        diagnosis = log_agent.diagnose_runtime_failure(
            log_result=log_result,
            experiment_plan=self.experiment_plan,
            failure_stage=failure_stage,
            install_log_text=install_log_text,
            system_profile=self.system_profile,
        )
        output_dir = self.workspace_manager.get_logs_dir()
        output_path = log_agent.save_diagnosis(diagnosis, output_dir)
        return {"diagnosis": diagnosis, "output_path": str(output_path)}
