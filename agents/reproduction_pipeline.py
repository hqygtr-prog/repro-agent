"""统一复现流水线编排。"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

from agents.consistency_agent import ConsistencyAgent
from agents.experiment_agent import ExperimentAgent
from agents.log_agent import LogAgent
from agents.paper_agent import PaperAgent
from agents.repo_agent import RepoAgent
from agents.report_agent import ReportAgent
from agents.runtime_agent import RuntimeAgent
from config.llm_client import get_llm_client
from config.logger import log_phase, reset_runtime_log_session
from config.settings import Settings, get_settings
from tools.path_utils import normalize_user_path
from tools.pdf_reader import PDFReader


STEP_PENDING = "pending"
STEP_RUNNING = "running"
STEP_SUCCESS = "success"
STEP_FAILED = "failed"
STEP_SKIPPED = "skipped"

PIPELINE_STEP_DEFINITIONS: tuple[tuple[str, str], ...] = (
    ("parse_paper", "Parse Paper"),
    ("scan_repo", "Scan Repo"),
    ("check_consistency", "Check Consistency"),
    ("scan_dataset", "Scan Dataset"),
    ("generate_experiment_plan", "Generate Experiment Plan"),
    ("create_workspace", "Create Workspace"),
    ("setup_environment", "Setup Environment"),
    ("generate_scripts", "Generate Scripts"),
    ("run_smoke_test", "Run Smoke Test"),
    ("run_main_experiments", "Run Main Experiments"),
    ("diagnose_logs", "Diagnose Logs"),
    ("generate_report", "Generate Report"),
)

HALT_ON_FAILURE = {
    "parse_paper",
    "scan_repo",
    "check_consistency",
    "scan_dataset",
    "generate_experiment_plan",
    "create_workspace",
    "setup_environment",
    "generate_scripts",
}


@dataclass
class PipelineContext:
    """流水线上下文，步骤间自动传递路径与对象。"""

    project_name: str
    paper_pdf_path: str
    local_repo_path: str
    local_dataset_path: str
    settings: Settings

    paper_summary_path: Optional[Path] = None
    repo_analysis_path: Optional[Path] = None
    consistency_report_path: Optional[Path] = None
    dataset_summary_path: Optional[Path] = None
    experiment_plan_path: Optional[Path] = None
    workspace_path: Optional[Path] = None
    log_diagnosis_path: Optional[Path] = None
    report_output_dir: Optional[Path] = None

    experiment_plan: dict[str, Any] = field(default_factory=dict)
    runtime_agent: Optional[RuntimeAgent] = None
    smoke_test_passed: bool = False

    def to_artifacts(self) -> dict[str, str]:
        """转为 session_state 可存储的 artifact 字典。"""
        return {
            "project_name": self.project_name,
            "paper_pdf_path": self.paper_pdf_path,
            "local_repo_path": self.local_repo_path,
            "local_dataset_path": self.local_dataset_path,
            "paper_summary_path": str(self.paper_summary_path or ""),
            "repo_analysis_path": str(self.repo_analysis_path or ""),
            "consistency_report_path": str(self.consistency_report_path or ""),
            "dataset_summary_path": str(self.dataset_summary_path or ""),
            "experiment_plan_path": str(self.experiment_plan_path or ""),
            "workspace_path": str(self.workspace_path or ""),
            "log_diagnosis_path": str(self.log_diagnosis_path or ""),
            "report_output_dir": str(self.report_output_dir or ""),
        }


@dataclass
class StepResult:
    """单步执行结果。"""

    step_id: str
    label: str
    status: str = STEP_PENDING
    message: str = ""
    output_path: str = ""
    error: str = ""
    data: dict[str, Any] = field(default_factory=dict)
    start_time: str = ""
    end_time: str = ""
    duration_seconds: float = 0.0


class ReproductionPipeline:
    """一键复现流水线。"""

    def __init__(
        self,
        project_name: str,
        paper_pdf_path: str,
        local_repo_path: str,
        local_dataset_path: str,
        settings: Optional[Settings] = None,
    ) -> None:
        self.settings = settings or get_settings()
        base_dir = self.settings.project_root
        self.ctx = PipelineContext(
            project_name=project_name.strip() or "repro_project",
            paper_pdf_path=str(normalize_user_path(paper_pdf_path, base_dir=base_dir)),
            local_repo_path=str(normalize_user_path(local_repo_path, base_dir=base_dir)),
            local_dataset_path=(
                str(normalize_user_path(local_dataset_path, base_dir=base_dir))
                if local_dataset_path.strip()
                else ""
            ),
            settings=self.settings,
        )
        self._agent_kwargs = {
            "settings": self.settings,
            "llm_client": get_llm_client(self.settings),
        }
        self.pipeline_started_at = datetime.now(timezone.utc).isoformat()
        self.pipeline_started_monotonic = time.perf_counter()

    def initialize_steps(self) -> list[StepResult]:
        """初始化全部步骤为 pending。"""
        return [
            StepResult(step_id=step_id, label=label, status=STEP_PENDING)
            for step_id, label in PIPELINE_STEP_DEFINITIONS
        ]

    def run_all(
        self,
        on_step_start: Optional[Callable[[StepResult], None]] = None,
        on_step_finish: Optional[Callable[[StepResult], None]] = None,
        results: Optional[list[StepResult]] = None,
    ) -> tuple[list[StepResult], PipelineContext]:
        """顺序执行完整流水线。"""
        reset_runtime_log_session(
            f"project={self.ctx.project_name} paper={self.ctx.paper_pdf_path}"
        )
        log_phase("Pipeline", "RUNNING", "Starting full reproduction pipeline")

        step_results = results if results is not None else self.initialize_steps()
        halted = False

        for index, (step_id, _label) in enumerate(PIPELINE_STEP_DEFINITIONS):
            step_result = step_results[index]
            if halted:
                step_result.status = STEP_SKIPPED
                step_result.message = "Previous step failed; skipped."
                log_phase(step_result.label, "SKIPPED", step_result.message)
                if on_step_finish:
                    on_step_finish(step_result)
                continue

            step_result.status = STEP_RUNNING
            step_result.start_time = datetime.now(timezone.utc).isoformat()
            step_start = time.perf_counter()
            log_phase(step_result.label, "RUNNING", "Step started")
            if on_step_start:
                on_step_start(step_result)

            try:
                self._execute_step(step_id, step_result)
                if step_result.status == STEP_RUNNING:
                    step_result.status = STEP_SUCCESS
                if not step_result.message:
                    step_result.message = "Step completed."
                log_phase(
                    step_result.label,
                    step_result.status.upper(),
                    step_result.message,
                )
            except SkipStep as exc:
                step_result.status = STEP_SKIPPED
                step_result.message = str(exc)
                log_phase(step_result.label, "SKIPPED", step_result.message)
            except Exception as exc:
                step_result.status = STEP_FAILED
                step_result.error = str(exc)
                log_phase(step_result.label, "FAILED", str(exc))
                if step_id in HALT_ON_FAILURE:
                    halted = True
                elif step_id == "run_smoke_test":
                    halted = False

            step_result.end_time = datetime.now(timezone.utc).isoformat()
            step_result.duration_seconds = round(time.perf_counter() - step_start, 3)

            if on_step_finish:
                on_step_finish(step_result)

        self._save_pipeline_summary(step_results)
        total_duration = round(time.perf_counter() - self.pipeline_started_monotonic, 3)
        log_phase("Pipeline", "SUCCESS", f"Pipeline finished in {total_duration}s")
        return step_results, self.ctx

    def _execute_step(self, step_id: str, step_result: StepResult) -> None:
        dispatch = {
            "parse_paper": self._step_parse_paper,
            "scan_repo": self._step_scan_repo,
            "check_consistency": self._step_check_consistency,
            "scan_dataset": self._step_scan_dataset,
            "generate_experiment_plan": self._step_generate_experiment_plan,
            "create_workspace": self._step_create_workspace,
            "setup_environment": self._step_setup_environment,
            "generate_scripts": self._step_generate_scripts,
            "run_smoke_test": self._step_run_smoke_test,
            "run_main_experiments": self._step_run_main_experiments,
            "diagnose_logs": self._step_diagnose_logs,
            "generate_report": self._step_generate_report,
        }
        handler = dispatch[step_id]
        handler(step_result)

    def _step_parse_paper(self, step_result: StepResult) -> None:
        log_phase(step_result.label, "RUNNING", f"Reading PDF: {self.ctx.paper_pdf_path}")
        agent = PaperAgent(**self._agent_kwargs)
        result = agent.process_pdf(
            pdf_path=self.ctx.paper_pdf_path,
            output_dir=self.settings.paper_summary_dir,
            preview_chars=3000,
        )
        raw_text_path = self.settings.paper_summary_dir / "paper_raw_text.txt"
        PDFReader(self.ctx.paper_pdf_path).save_raw_text(raw_text_path)
        self.ctx.paper_summary_path = Path(result["output_path"])
        step_result.output_path = str(self.ctx.paper_summary_path)
        step_result.message = f"Paper summary saved ({result['summary'].get('text_length', 0)} chars)."
        step_result.data = {"raw_text_path": str(raw_text_path)}

    def _step_scan_repo(self, step_result: StepResult) -> None:
        log_phase(step_result.label, "RUNNING", f"Scanning repo: {self.ctx.local_repo_path}")
        agent = RepoAgent(**self._agent_kwargs)
        result = agent.process_repo(
            repo_path=self.ctx.local_repo_path,
            output_dir=self.settings.repo_summary_dir,
            max_depth=4,
        )
        self.ctx.repo_analysis_path = Path(result["output_path"])
        step_result.output_path = str(self.ctx.repo_analysis_path)
        step_result.message = "Repo analysis completed."
        step_result.data = {"repo_analysis": result.get("repo_analysis", {})}

    def _step_check_consistency(self, step_result: StepResult) -> None:
        log_phase(step_result.label, "RUNNING", "Checking paper-repo consistency")
        agent = ConsistencyAgent(**self._agent_kwargs)
        result = agent.process_check(
            paper_summary_path=_require_path(self.ctx.paper_summary_path, "paper_summary.json"),
            repo_analysis_path=_require_path(self.ctx.repo_analysis_path, "repo_analysis.json"),
            output_dir=self.settings.consistency_check_dir,
        )
        self.ctx.consistency_report_path = Path(result["output_path"])
        step_result.output_path = str(self.ctx.consistency_report_path)
        status = result.get("consistency_report", {}).get("overall_status", "unknown")
        step_result.message = f"Consistency check completed: {status}."
        step_result.data = {"overall_status": status}

    def _step_scan_dataset(self, step_result: StepResult) -> None:
        log_phase(step_result.label, "RUNNING", f"Scanning dataset: {self.ctx.local_dataset_path}")
        agent = ExperimentAgent(**self._agent_kwargs)
        paper_summary = agent.load_json(_require_path(self.ctx.paper_summary_path, "paper_summary.json"))
        consistency_report = agent.load_json(
            _require_path(self.ctx.consistency_report_path, "consistency_report.json")
        )
        result = agent.process_dataset_selection(
            dataset_path=self.ctx.local_dataset_path,
            paper_summary=paper_summary,
            consistency_report=consistency_report,
            output_dir=self.settings.experiment_plans_dir,
            max_csv_files=20,
        )
        self.ctx.dataset_summary_path = Path(result["dataset_summary_path"])
        step_result.output_path = str(self.ctx.dataset_summary_path)
        step_result.message = "Dataset scan and minimal experiment selection completed."
        step_result.data = {
            "minimal_experiment_set_path": result.get("minimal_experiment_set_path", ""),
            "smoke_test_plan_path": result.get("smoke_test_plan_path", ""),
        }

    def _step_generate_experiment_plan(self, step_result: StepResult) -> None:
        log_phase(step_result.label, "RUNNING", "Generating experiment plan")
        agent = ExperimentAgent(**self._agent_kwargs)
        result = agent.process_reproduction_plan(
            paper_summary_path=_require_path(self.ctx.paper_summary_path, "paper_summary.json"),
            repo_analysis_path=_require_path(self.ctx.repo_analysis_path, "repo_analysis.json"),
            consistency_report_path=_require_path(self.ctx.consistency_report_path, "consistency_report.json"),
            dataset_summary_path=_require_path(self.ctx.dataset_summary_path, "dataset_summary.json"),
            output_dir=self.settings.experiment_plans_dir,
        )
        self.ctx.experiment_plan_path = Path(result["output_path"])
        self.ctx.experiment_plan = result.get("experiment_plan", {})
        step_result.output_path = str(self.ctx.experiment_plan_path)
        step_result.message = "Experiment plan generated."
        step_result.data = {"experiment_plan": self.ctx.experiment_plan}

    def _step_create_workspace(self, step_result: StepResult) -> None:
        log_phase(step_result.label, "RUNNING", f"Creating workspace for {self.ctx.project_name}")
        runtime = _attach_runtime(self.ctx)
        result = runtime.prepare_workspace(
            project_name=self.ctx.project_name,
            repo_path=self.ctx.local_repo_path,
            dataset_path=self.ctx.local_dataset_path,
        )
        self.ctx.workspace_path = Path(result["workspace_path"])
        runtime.load_experiment_plan(_require_path(self.ctx.experiment_plan_path, "experiment_plan.json"))
        runtime.load_repo_analysis(_require_path(self.ctx.repo_analysis_path, "repo_analysis.json"))
        runtime.load_dataset_summary(_require_path(self.ctx.dataset_summary_path, "dataset_summary.json"))
        step_result.output_path = str(self.ctx.workspace_path)
        step_result.message = "Workspace created and repo copied."
        step_result.data = result

    def _step_setup_environment(self, step_result: StepResult) -> None:
        runtime = _attach_runtime(self.ctx)
        log_phase("Profile System", "RUNNING", "Detecting CPU/GPU environment")
        runtime.profile_system()
        log_phase("Profile System", "SUCCESS", "System profile saved")
        log_phase(step_result.label, "RUNNING", "Creating workspace venv and installing dependencies")
        result = runtime.setup_environment()
        runtime.save_runtime_summary()
        if not result.success:
            raise RuntimeError(result.error or "Environment setup failed.")
        step_result.output_path = result.install_log_path
        step_result.message = "Virtual environment created and requirements installed."
        step_result.data = {
            "dependency_files": result.dependency_files,
            "venv_python": result.venv_python,
        }

    def _step_generate_scripts(self, step_result: StepResult) -> None:
        log_phase(step_result.label, "RUNNING", "Generating execution scripts")
        runtime = _attach_runtime(self.ctx)
        build_result = runtime.generate_scripts()
        runtime.save_runtime_summary()
        manifest = build_result.get("manifest", {})
        manifest_path = runtime.workspace_manager.get_generated_scripts_dir() / "script_manifest.json"
        self.ctx.experiment_plan = runtime.experiment_plan or self.ctx.experiment_plan
        step_result.output_path = str(manifest_path)
        step_result.message = f"Scripts generated ({manifest.get('execution_mode', 'unknown')})."
        step_result.data = build_result

    def _step_run_smoke_test(self, step_result: StepResult) -> None:
        log_phase(step_result.label, "RUNNING", "Executing smoke test commands")
        runtime = _attach_runtime(self.ctx)
        summary = runtime.run_smoke_test()
        runtime.save_runtime_summary()
        self.ctx.smoke_test_passed = summary.get("passed", 0) > 0
        step_result.output_path = str(runtime.workspace_manager.get_outputs_dir() / "smoke_test_status.json")
        step_result.data = summary
        if self.ctx.smoke_test_passed:
            step_result.message = "Smoke test passed."
        else:
            step_result.message = "Smoke test failed."
            raise RuntimeError("Smoke test failed.")

    def _step_run_main_experiments(self, step_result: StepResult) -> None:
        if not self.ctx.smoke_test_passed:
            raise SkipStep("Smoke test did not pass; main experiments skipped.")
        log_phase(step_result.label, "RUNNING", "Executing main experiment commands")
        runtime = _attach_runtime(self.ctx)
        summary = runtime.run_main_experiments()
        runtime.save_runtime_summary()
        step_result.output_path = str(runtime.workspace_manager.get_outputs_dir() / "main_experiment_status.json")
        step_result.data = summary
        if summary.get("passed", 0) > 0:
            step_result.message = "Main experiments passed."
        else:
            step_result.message = "Main experiments failed."
            raise RuntimeError("Main experiments failed.")

    def _step_diagnose_logs(self, step_result: StepResult) -> None:
        log_phase(step_result.label, "RUNNING", "Diagnosing runtime logs")
        runtime = _attach_runtime(self.ctx)
        logs_dir = runtime.workspace_manager.get_logs_dir()

        if runtime.latest_diagnosis:
            diagnosis = runtime.latest_diagnosis
            output_path = logs_dir / "log_diagnosis.json"
            LogAgent(**self._agent_kwargs).save_diagnosis(diagnosis, logs_dir)
            self.ctx.log_diagnosis_path = output_path
            step_result.output_path = str(output_path)
            step_result.message = "Log diagnosis saved from runtime failure."
            step_result.data = {"diagnosis": diagnosis}
            return

        latest_json = logs_dir / "latest_command_run.json"
        if latest_json.is_file():
            log_result = json.loads(latest_json.read_text(encoding="utf-8"))
            payload = LogAgent(**self._agent_kwargs).process_diagnosis(
                log_result,
                experiment_plan=self.ctx.experiment_plan,
                output_dir=logs_dir,
            )
            self.ctx.log_diagnosis_path = Path(payload["output_path"])
            step_result.output_path = str(self.ctx.log_diagnosis_path)
            step_result.message = "Log diagnosis generated from latest command log."
            step_result.data = payload
            return

        install_log = logs_dir / "install.log"
        if install_log.is_file():
            log_result = {
                "command": "install_environment",
                "status": "failed",
                "stdout": install_log.read_text(encoding="utf-8", errors="ignore"),
                "stderr": "",
                "return_code": 1,
            }
            payload = LogAgent(**self._agent_kwargs).process_diagnosis(
                log_result,
                experiment_plan=self.ctx.experiment_plan,
                output_dir=logs_dir,
            )
            self.ctx.log_diagnosis_path = Path(payload["output_path"])
            step_result.output_path = str(self.ctx.log_diagnosis_path)
            step_result.message = "Log diagnosis generated from install.log."
            step_result.data = payload
            return

        raise SkipStep("No runtime logs available for diagnosis.")

    def _step_generate_report(self, step_result: StepResult) -> None:
        log_phase(step_result.label, "RUNNING", "Generating reproduction report")
        runtime = _attach_runtime(self.ctx)
        workspace_outputs = runtime.workspace_manager.get_outputs_dir()
        result_path = str(workspace_outputs if workspace_outputs.exists() else self.settings.logs_dir)

        report_result = ReportAgent(**self._agent_kwargs).process_report(
            result_path=result_path,
            paper_summary_path=self.ctx.paper_summary_path,
            repo_analysis_path=self.ctx.repo_analysis_path,
            consistency_report_path=self.ctx.consistency_report_path,
            experiment_plan_path=self.ctx.experiment_plan_path,
            log_diagnosis_path=self.ctx.log_diagnosis_path,
            output_dir=self.settings.reports_dir,
        )
        self.ctx.report_output_dir = Path(report_result["paths"]["report_markdown"])
        step_result.output_path = report_result["paths"]["report_markdown"]
        step_result.message = "Reproduction report generated."
        step_result.data = report_result

    def _save_pipeline_summary(self, results: list[StepResult]) -> Path:
        finished_at = datetime.now(timezone.utc).isoformat()
        total_duration = round(time.perf_counter() - self.pipeline_started_monotonic, 3)
        summary = {
            "project_name": self.ctx.project_name,
            "paper_pdf_path": self.ctx.paper_pdf_path,
            "local_repo_path": self.ctx.local_repo_path,
            "local_dataset_path": self.ctx.local_dataset_path,
            "started_at": self.pipeline_started_at,
            "finished_at": finished_at,
            "total_duration_seconds": total_duration,
            "artifacts": self.ctx.to_artifacts(),
            "steps": [
                {
                    "step_id": step.step_id,
                    "label": step.label,
                    "status": step.status,
                    "start_time": step.start_time,
                    "end_time": step.end_time,
                    "duration_seconds": step.duration_seconds,
                    "output_path": step.output_path,
                    "message": step.message,
                    "error": step.error,
                }
                for step in results
            ],
        }
        output_path = self.settings.outputs_dir / "pipeline_summary.json"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        log_phase("Pipeline", "SUCCESS", f"Saved pipeline summary: {output_path}")
        return output_path


class SkipStep(Exception):
    """跳过当前步骤。"""


def _require_path(path: Optional[Path], label: str) -> Path:
    if path is None or not path.exists():
        raise RuntimeError(f"{label} is not available.")
    return path


def _attach_runtime(ctx: PipelineContext) -> RuntimeAgent:
    if ctx.runtime_agent is None:
        ctx.runtime_agent = RuntimeAgent(settings=ctx.settings)
    return ctx.runtime_agent
