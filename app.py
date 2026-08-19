"""ReproAgent Streamlit 入口,agent启动指令:streamlit run app.py"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import streamlit as st

from agents.consistency_agent import ConsistencyAgent
from agents.experiment_agent import ExperimentAgent
from agents.log_agent import LogAgent
from agents.paper_agent import PaperAgent
from agents.repo_agent import RepoAgent
from agents.report_agent import ReportAgent
from agents.reproduction_pipeline import (
    PIPELINE_STEP_DEFINITIONS,
    STEP_FAILED,
    STEP_PENDING,
    STEP_RUNNING,
    STEP_SKIPPED,
    STEP_SUCCESS,
    ReproductionPipeline,
)
from agents.runtime_agent import RuntimeAgent
from config.logger import (
    get_latest_message,
    get_runtime_log_path,
    tail_runtime_log,
)
from config.settings import get_settings
from config.llm_client import describe_llm_status, get_llm_client
from tools.command_runner import CommandRunner, CommandWorkdirError
from tools.path_utils import normalize_user_path
from tools.result_parser import ResultPathNotFoundError, ResultParser
from tools.dataset_scanner import DatasetPathNotFoundError, DatasetScanner
from tools.pdf_reader import PDFInvalidFormatError, PDFPathNotFoundError, PDFReadError, PDFReader
from tools.repo_scanner import RepoPathNotFoundError, RepoScanner


def _path_base() -> Path:
    """相对路径解析基准目录（项目根）。"""
    return get_settings().project_root


def validate_paper_path(paper_pdf_path: str) -> list[str]:
    """校验论文 PDF 路径。"""
    errors: list[str] = []
    if not paper_pdf_path.strip():
        errors.append("请填写 paper_pdf_path。")
        return errors

    pdf_path = normalize_user_path(paper_pdf_path, base_dir=_path_base())
    if not pdf_path.exists():
        errors.append(f"论文 PDF 不存在: {pdf_path}")
    elif not pdf_path.is_file():
        errors.append(f"路径不是文件: {pdf_path}")
    elif pdf_path.suffix.lower() != ".pdf":
        errors.append(f"文件不是 PDF: {pdf_path}")

    return errors


def validate_dataset_path(dataset_path: str) -> list[str]:
    """校验数据集目录路径。"""
    errors: list[str] = []
    if not dataset_path.strip():
        errors.append("请填写 dataset_path。")
        return errors

    path = normalize_user_path(dataset_path, base_dir=_path_base())
    if not path.exists():
        errors.append(f"数据集目录不存在: {path}")
    elif not path.is_dir():
        errors.append(f"路径不是目录: {path}")

    return errors


def build_agent_kwargs(settings) -> dict:
    """构造 Agent 通用参数，自动注入 LLM 客户端。"""
    return {
        "settings": settings,
        "llm_client": get_llm_client(settings),
    }


def run_dataset_selection(
    dataset_path: str,
    paper_summary_path: Optional[Path] = None,
    consistency_report_path: Optional[Path] = None,
) -> dict:
    """执行数据集扫描与最小实验选择。"""
    settings = get_settings()
    agent = ExperimentAgent(**build_agent_kwargs(settings))

    paper_summary: dict = {}
    consistency_report: dict = {}

    if paper_summary_path and paper_summary_path.is_file():
        paper_summary = ConsistencyAgent(**build_agent_kwargs(settings)).load_json(paper_summary_path)
    if consistency_report_path and consistency_report_path.is_file():
        consistency_report = ConsistencyAgent(**build_agent_kwargs(settings)).load_json(consistency_report_path)

    return agent.process_dataset_selection(
        dataset_path=str(normalize_user_path(dataset_path, base_dir=_path_base())),
        paper_summary=paper_summary,
        consistency_report=consistency_report,
        output_dir=settings.experiment_plans_dir,
        max_csv_files=20,
    )


def validate_repo_path(repo_path: str) -> list[str]:
    """校验代码仓库路径。"""
    errors: list[str] = []
    if not repo_path.strip():
        errors.append("请填写 repo_path。")
        return errors

    path = normalize_user_path(repo_path, base_dir=_path_base())
    if not path.exists():
        errors.append(f"代码仓库不存在: {path}")
    elif not path.is_dir():
        errors.append(f"路径不是目录: {path}")

    return errors


def run_paper_parsing(paper_pdf_path: str) -> dict:
    """执行论文 PDF 解析闭环。"""
    settings = get_settings()
    agent = PaperAgent(**build_agent_kwargs(settings))
    resolved_pdf_path = normalize_user_path(paper_pdf_path, base_dir=_path_base())

    result = agent.process_pdf(
        pdf_path=str(resolved_pdf_path),
        output_dir=settings.paper_summary_dir,
        preview_chars=3000,
    )

    raw_text_path = settings.paper_summary_dir / "paper_raw_text.txt"
    PDFReader(resolved_pdf_path).save_raw_text(raw_text_path)

    return {
        "preview": result["preview"],
        "summary": result["summary"],
        "output_path": result["output_path"],
        "raw_text_path": str(raw_text_path),
        "text_length": result["summary"].get("text_length", 0),
    }


def run_repo_analysis(repo_path: str) -> dict:
    """执行仓库静态扫描与分析。"""
    settings = get_settings()
    agent = RepoAgent(**build_agent_kwargs(settings))
    resolved_repo_path = normalize_user_path(repo_path, base_dir=_path_base())
    result = agent.process_repo(
        repo_path=str(resolved_repo_path),
        output_dir=settings.repo_summary_dir,
        max_depth=4,
    )
    return result


def resolve_json_path(user_path: str, default_path: Path) -> Path:
    """解析用户指定 JSON 路径，为空时使用默认路径。"""
    if user_path.strip():
        return normalize_user_path(user_path, base_dir=_path_base())
    return default_path


def validate_json_path(json_path: Path, label: str) -> list[str]:
    """校验 JSON 文件路径。"""
    errors: list[str] = []
    if not json_path.exists():
        errors.append(f"{label} 不存在: {json_path}")
    elif not json_path.is_file():
        errors.append(f"{label} 不是文件: {json_path}")
    elif json_path.suffix.lower() != ".json":
        errors.append(f"{label} 不是 JSON 文件: {json_path}")
    return errors


def run_consistency_check(paper_summary_path: Path, repo_analysis_path: Path) -> dict:
    """执行论文-repo 一致性检查。"""
    settings = get_settings()
    agent = ConsistencyAgent(**build_agent_kwargs(settings))
    return agent.process_check(
        paper_summary_path=paper_summary_path,
        repo_analysis_path=repo_analysis_path,
        output_dir=settings.consistency_check_dir,
    )


def run_experiment_plan_generation(
    paper_summary_path: Path,
    repo_analysis_path: Path,
    consistency_report_path: Path,
    dataset_summary_path: Path,
) -> dict:
    """读取前阶段 JSON 并生成 experiment_plan.json。"""
    settings = get_settings()
    agent = ExperimentAgent(**build_agent_kwargs(settings))
    return agent.process_reproduction_plan(
        paper_summary_path=paper_summary_path,
        repo_analysis_path=repo_analysis_path,
        consistency_report_path=consistency_report_path,
        dataset_summary_path=dataset_summary_path,
        output_dir=settings.experiment_plans_dir,
    )


def extract_plan_commands(experiment_plan: dict) -> list[dict[str, str]]:
    """从 experiment_plan.json 提取可执行命令候选。"""
    commands: list[dict[str, str]] = []

    for index, step in enumerate(experiment_plan.get("environment_setup", []), start=1):
        command = step.get("command", "").strip()
        if command:
            commands.append(
                {
                    "label": f"environment #{index}: {step.get('step', 'setup')}",
                    "command": command,
                    "source": step.get("source", "environment_setup"),
                }
            )

    for index, candidate in enumerate(experiment_plan.get("smoke_test", {}).get("command_candidates", []), start=1):
        command = candidate.get("command", "").strip()
        if command:
            commands.append(
                {
                    "label": f"smoke_test #{index}",
                    "command": command,
                    "source": candidate.get("source", "smoke_test"),
                }
            )

    for index, candidate in enumerate(experiment_plan.get("main_experiments", {}).get("command_candidates", []), start=1):
        command = candidate.get("command", "").strip()
        if command:
            commands.append(
                {
                    "label": f"main_experiment #{index}",
                    "command": command,
                    "source": candidate.get("source", "main_experiments"),
                }
            )

    return commands


def validate_result_path(result_path: str) -> list[str]:
    """校验实验结果路径。"""
    errors: list[str] = []
    if not result_path.strip():
        errors.append("请填写 result_path。")
        return errors

    path = normalize_user_path(result_path, base_dir=_path_base())
    if not path.exists():
        errors.append(f"结果路径不存在: {path}")

    return errors


def run_report_generation(
    result_path: str,
    paper_summary_path: Optional[Path] = None,
    repo_analysis_path: Optional[Path] = None,
    consistency_report_path: Optional[Path] = None,
    experiment_plan_path: Optional[Path] = None,
    log_diagnosis_path: Optional[Path] = None,
) -> dict:
    """生成复现实验报告。"""
    settings = get_settings()
    agent = ReportAgent(**build_agent_kwargs(settings))
    resolved_result_path = normalize_user_path(result_path, base_dir=_path_base())
    return agent.process_report(
        result_path=str(resolved_result_path),
        paper_summary_path=paper_summary_path,
        repo_analysis_path=repo_analysis_path,
        consistency_report_path=consistency_report_path,
        experiment_plan_path=experiment_plan_path,
        log_diagnosis_path=log_diagnosis_path,
        output_dir=settings.reports_dir,
    )


def run_selected_command(
    repo_path: str,
    command: str,
    experiment_plan: dict,
) -> dict:
    """安全执行用户选择的命令并生成日志诊断。"""
    settings = get_settings()
    resolved_repo_path = str(normalize_user_path(repo_path, base_dir=_path_base()))
    runner = CommandRunner(work_dir=resolved_repo_path, timeout=300)
    safe, reason = runner.is_safe_command(command)

    if not safe:
        rejected = runner.run_command(command)
        log_paths = runner.save_log(rejected, settings.logs_dir)
        diagnosis = LogAgent(**build_agent_kwargs(settings)).process_diagnosis(
            rejected.to_dict(),
            experiment_plan=experiment_plan,
            output_dir=settings.logs_dir,
        )
        return {
            "safe": False,
            "rejection_reason": reason,
            "command_result": rejected.to_dict(),
            "log_paths": log_paths,
            "diagnosis": diagnosis,
        }

    result = runner.run_command(command)
    log_paths = runner.save_log(result, settings.logs_dir)
    diagnosis = LogAgent(**build_agent_kwargs(settings)).process_diagnosis(
        result.to_dict(),
        experiment_plan=experiment_plan,
        output_dir=settings.logs_dir,
    )
    return {
        "safe": True,
        "command_result": result.to_dict(),
        "log_paths": log_paths,
        "diagnosis": diagnosis,
    }


def render_status_badge(status: str) -> None:
    """根据 overall_status 展示状态。"""
    status_map = {
        "aligned": ("success", "aligned — 论文与 repo 基本一致"),
        "partially_aligned": ("info", "partially_aligned — 部分一致，可按 repo 标准继续"),
        "weakly_aligned": ("warning", "weakly_aligned — 一致项较少，需大量人工确认"),
        "abnormal_paper_or_repo": ("error", "abnormal_paper_or_repo — 明显不匹配或缺少关键条件"),
    }
    level, message = status_map.get(status, ("info", status))
    getattr(st, level)(message)


def get_pipeline_artifacts() -> dict:
    """读取流水线产物路径。"""
    return st.session_state.get("pipeline_artifacts", {})


def to_project_relative(path: str | Path) -> str:
    """将路径转为相对项目根目录的形式，避免 UI 暴露本机绝对路径。"""
    settings = get_settings()
    try:
        resolved = Path(path).expanduser().resolve()
        return str(resolved.relative_to(settings.project_root.resolve())).replace("\\", "/")
    except (ValueError, OSError):
        return str(path).replace("\\", "/")


def resolve_artifact_path(key: str, default_path: Path) -> str:
    """优先使用 pipeline 产物路径，否则回退到默认 outputs 路径（相对路径）。"""
    artifacts = get_pipeline_artifacts()
    artifact_value = artifacts.get(key, "")
    if artifact_value and normalize_user_path(artifact_value, base_dir=get_settings().project_root).exists():
        return to_project_relative(artifact_value)
    if default_path.is_file():
        return to_project_relative(default_path)
    return ""


def render_pipeline_step_status(
    step_results: list,
    running_step_id: Optional[str] = None,
) -> None:
    """展示流水线步骤状态表。"""
    status_icon = {
        STEP_PENDING: "⏳ pending",
        STEP_RUNNING: "🔄 running",
        STEP_SUCCESS: "✅ success",
        STEP_FAILED: "❌ failed",
        STEP_SKIPPED: "⏭️ skipped",
    }
    for step in step_results:
        is_active = running_step_id and step.step_id == running_step_id and step.status == STEP_RUNNING
        icon = status_icon.get(step.status, step.status)
        spinner_prefix = "🌀 " if is_active else ""
        line = f"{spinner_prefix}**{step.label}** — {icon}"
        if step.output_path:
            line += f"  \n↳ `{step.output_path}`"
        if step.message:
            line += f"  \n↳ {step.message}"
        if step.error:
            line += f"  \n↳ Error: {step.error}"
        if step.duration_seconds:
            line += f"  \n↳ Duration: {step.duration_seconds:.1f}s"
        if step.status == STEP_FAILED:
            st.error(line)
        elif step.status == STEP_SKIPPED:
            st.warning(line)
        elif step.status == STEP_SUCCESS:
            st.success(line)
        elif step.status == STEP_RUNNING:
            st.info(line)
            if is_active:
                st.caption(
                    "该步骤可能耗时较长（pip install / LLM / 训练）。"
                    "前端仅在步骤切换时刷新；实时输出请查看 **terminal** 或 **outputs/runtime.log**。"
                )
        else:
            st.write(line)


def _refresh_pipeline_live_ui(
    step_results: list,
    running_step_id: Optional[str],
    steps_box,
    latest_log_box,
    runtime_log_box,
    status_box,
    progress_bar,
    completed_count: int,
) -> None:
    """刷新 Pipeline 实时 UI 区块。"""
    with steps_box.container():
        st.markdown("### Pipeline Status")
        render_pipeline_step_status(step_results, running_step_id=running_step_id)

    latest_message = get_latest_message() or "等待日志输出..."
    status_box.markdown(f"**Latest log:** `{latest_message}`")
    latest_log_box.caption(latest_message)

    runtime_log_box.markdown("### Live Runtime Log (last 50 lines)")
    runtime_log_box.code(tail_runtime_log(50), language="text")

    if len(PIPELINE_STEP_DEFINITIONS) > 0:
        progress_bar.progress(min(1.0, completed_count / len(PIPELINE_STEP_DEFINITIONS)))


def render_reproduction_pipeline() -> None:
    """统一一键复现流水线页面。"""
    settings = get_settings()
    st.markdown("---")
    st.subheader("Reproduction Pipeline")
    st.info(
        "填写四个本地路径后，一键串联 Planning 与 Workspace Runtime。"
        "中间 JSON 会自动传递给下一步，无需手动复制路径。"
        "支持相对路径、绝对路径，以及 Windows「复制为路径」带引号的形式。"
    )

    artifacts = get_pipeline_artifacts()
    col1, col2 = st.columns(2)
    with col1:
        project_name = st.text_input(
            "project_name",
            value=artifacts.get("project_name", "repro_project"),
            key="pipeline_project_name",
        )
        paper_pdf_path = st.text_input(
            "paper_pdf_path",
            value=artifacts.get("paper_pdf_path", ""),
            placeholder="相对或绝对路径，如 ./paper/your_paper.pdf",
            key="pipeline_paper_pdf_path",
        )
    with col2:
        local_repo_path = st.text_input(
            "local_repo_path",
            value=artifacts.get("local_repo_path", ""),
            placeholder="相对或绝对路径，如 ./repo/official_repo 或 C:/path/to/repo",
            key="pipeline_local_repo_path",
        )
        local_dataset_path = st.text_input(
            "local_dataset_path",
            value=artifacts.get("local_dataset_path", ""),
            placeholder="相对或绝对路径，如 ./datasets",
            key="pipeline_local_dataset_path",
        )

    run_pipeline_clicked = st.button(
        "Run Full Reproduction Pipeline",
        type="primary",
        use_container_width=True,
        key="run_full_pipeline",
    )

    if "pipeline_step_results" not in st.session_state:
        st.session_state.pipeline_step_results = []

    if run_pipeline_clicked:
        errors: list[str] = []
        errors.extend(validate_paper_path(paper_pdf_path))
        errors.extend(validate_repo_path(local_repo_path))
        errors.extend(validate_dataset_path(local_dataset_path))
        if not project_name.strip():
            errors.append("请填写 project_name。")

        if errors:
            for err in errors:
                st.error(err)
        else:
            pipeline = ReproductionPipeline(
                project_name=project_name,
                paper_pdf_path=paper_pdf_path,
                local_repo_path=local_repo_path,
                local_dataset_path=local_dataset_path,
                settings=settings,
            )

            step_results = pipeline.initialize_steps()
            ui_state = {
                "running_step_id": None,
                "completed_count": 0,
            }

            progress = st.progress(0.0)
            status_box = st.empty()
            steps_box = st.empty()
            latest_log_box = st.empty()
            runtime_log_box = st.empty()

            st.caption(f"Runtime log file: `{get_runtime_log_path()}`")
            st.info(
                "Pipeline 运行期间，**terminal** 与 **outputs/runtime.log** 会实时刷新；"
                "浏览器在本步骤完成前可能暂时无新变化，属正常现象。"
            )

            def refresh_ui() -> None:
                _refresh_pipeline_live_ui(
                    step_results=step_results,
                    running_step_id=ui_state["running_step_id"],
                    steps_box=steps_box,
                    latest_log_box=latest_log_box,
                    runtime_log_box=runtime_log_box,
                    status_box=status_box,
                    progress_bar=progress,
                    completed_count=ui_state["completed_count"],
                )

            def on_start(step_result) -> None:
                ui_state["running_step_id"] = step_result.step_id
                refresh_ui()

            def on_finish(step_result) -> None:
                ui_state["running_step_id"] = None
                ui_state["completed_count"] += 1
                refresh_ui()

            refresh_ui()
            step_results, ctx = pipeline.run_all(
                on_step_start=on_start,
                on_step_finish=on_finish,
                results=step_results,
            )

            progress.progress(1.0)
            refresh_ui()
            st.session_state.pipeline_step_results = step_results
            st.session_state.pipeline_artifacts = ctx.to_artifacts()
            if ctx.runtime_agent is not None:
                st.session_state.runtime_agent = ctx.runtime_agent
            st.success("Reproduction Pipeline 执行完成。")
            st.caption("Summary saved to `outputs/pipeline_summary.json`")

    if st.session_state.pipeline_step_results and not run_pipeline_clicked:
        st.markdown("### Pipeline Status")
        render_pipeline_step_status(st.session_state.pipeline_step_results)

        st.markdown("### Latest Runtime Log")
        st.code(tail_runtime_log(50), language="text")

        artifacts = get_pipeline_artifacts()
        if artifacts.get("workspace_path"):
            st.markdown("### Pipeline Artifacts")
            st.json(artifacts)


def render_runtime_workflow() -> None:
    """Workspace Runtime 页面。"""
    settings = get_settings()
    st.markdown("---")
    st.subheader("Workspace Runtime")
    st.info(
        "在隔离 workspace 中复制 repo、创建 venv、安装依赖，并执行 smoke test / main experiments。"
        "不会修改原始 repo，也不会污染系统 Python。"
    )

    if "runtime_agent" not in st.session_state:
        st.session_state.runtime_agent = RuntimeAgent(settings=settings)

    runtime_agent: RuntimeAgent = st.session_state.runtime_agent

    artifacts = get_pipeline_artifacts()
    workspace_from_pipeline = artifacts.get("workspace_path", "")
    if workspace_from_pipeline and not runtime_agent.workspace_manager.workspace_path:
        try:
            runtime_agent.load_workspace(workspace_from_pipeline)
        except Exception:
            pass

    default_plan = settings.experiment_plans_dir / "experiment_plan.json"
    default_repo_analysis = settings.repo_summary_dir / "repo_analysis.json"
    default_dataset_summary = settings.experiment_plans_dir / "dataset_summary.json"

    project_name = st.text_input(
        "project_name",
        value=artifacts.get("project_name", "repro_project"),
        key="runtime_project_name",
    )
    local_repo_path = st.text_input(
        "local_repo_path",
        value=artifacts.get("local_repo_path", ""),
        placeholder="相对或绝对路径，如 ./repo/official_repo 或 C:/path/to/repo",
        key="runtime_repo_path",
    )
    local_dataset_path = st.text_input(
        "local_dataset_path",
        value=artifacts.get("local_dataset_path", ""),
        placeholder="相对或绝对路径，如 ./datasets",
        key="runtime_dataset_path",
    )
    experiment_plan_path = st.text_input(
        "experiment_plan_path",
        value=resolve_artifact_path("experiment_plan_path", default_plan),
        placeholder="相对或绝对路径，如 ./outputs/experiment_plans/experiment_plan.json",
        key="runtime_experiment_plan_path",
    )
    repo_analysis_path = st.text_input(
        "repo_analysis_path",
        value=resolve_artifact_path("repo_analysis_path", default_repo_analysis),
        placeholder="相对或绝对路径，如 ./outputs/repo_summary/repo_analysis.json",
        key="runtime_repo_analysis_path",
    )
    dataset_summary_path = st.text_input(
        "dataset_summary_path",
        value=resolve_artifact_path("dataset_summary_path", default_dataset_summary),
        placeholder="相对或绝对路径，如 ./outputs/experiment_plans/dataset_summary.json",
        key="runtime_dataset_summary_path",
    )

    default_existing_workspace = workspace_from_pipeline or st.session_state.get(
        "runtime_existing_workspace_path", ""
    )
    existing_workspace_path = st.text_input(
        "existing_workspace_path",
        value=default_existing_workspace,
        placeholder="相对或绝对路径，如 ./workspaces/repro_project_YYYYMMDD_HHMMSS",
        help="继续已有 workspace 时填写目录路径，然后点 Load Workspace。不要填到 project_name。",
        key="runtime_existing_workspace_path",
    )

    load_col, create_col = st.columns([1, 1])
    with load_col:
        load_clicked = st.button("Load Workspace", type="primary", use_container_width=True)
    with create_col:
        create_clicked = st.button("Create Workspace", use_container_width=True)

    button_row_1 = st.columns(3)
    with button_row_1[0]:
        profile_clicked = st.button("Profile System", use_container_width=True)
    with button_row_1[1]:
        setup_clicked = st.button("Setup Environment", use_container_width=True)
    with button_row_1[2]:
        generate_scripts_clicked = st.button("Generate Scripts", use_container_width=True)

    button_row_2 = st.columns(2)
    with button_row_2[0]:
        smoke_clicked = st.button("Run Smoke Test", use_container_width=True)
    with button_row_2[1]:
        main_clicked = st.button("Run Main Experiments", use_container_width=True)

    workspace_path = ""
    if runtime_agent.workspace_manager.workspace_path:
        workspace_path = str(runtime_agent.workspace_manager.workspace_path)
    elif workspace_from_pipeline:
        workspace_path = workspace_from_pipeline

    st.write(f"Workspace 路径: `{workspace_path or '尚未创建'}`")
    if artifacts.get("experiment_plan_path"):
        st.caption(f"已从 Pipeline 读取 experiment_plan：`{artifacts['experiment_plan_path']}`")

    if load_clicked:
        if not existing_workspace_path.strip():
            st.error("请填写 existing_workspace_path。")
        else:
            resolved_workspace = normalize_user_path(
                existing_workspace_path, base_dir=_path_base()
            )
            if not resolved_workspace.is_dir():
                st.error(f"Workspace 目录不存在: {resolved_workspace}")
            else:
                with st.spinner("正在加载已有 workspace..."):
                    try:
                        result = runtime_agent.load_workspace(resolved_workspace)
                        if experiment_plan_path.strip():
                            runtime_agent.load_experiment_plan(
                                resolve_json_path(experiment_plan_path, default_plan)
                            )
                        if repo_analysis_path.strip():
                            runtime_agent.load_repo_analysis(
                                resolve_json_path(repo_analysis_path, default_repo_analysis)
                            )
                        if dataset_summary_path.strip():
                            runtime_agent.load_dataset_summary(
                                resolve_json_path(dataset_summary_path, default_dataset_summary)
                            )
                    except Exception as exc:
                        st.exception(exc)
                    else:
                        st.success("Workspace 已加载。")
                        st.json(result)

    if create_clicked:
        repo_errors = validate_repo_path(local_repo_path)
        if not project_name.strip():
            st.error("请填写 project_name。")
        elif repo_errors:
            for err in repo_errors:
                st.error(err)
        else:
            dataset_errors = validate_dataset_path(local_dataset_path) if local_dataset_path.strip() else []
            if dataset_errors:
                for err in dataset_errors:
                    st.error(err)
            else:
                resolved_repo_path = normalize_user_path(local_repo_path, base_dir=_path_base())
                resolved_dataset_path = (
                    normalize_user_path(local_dataset_path, base_dir=_path_base())
                    if local_dataset_path.strip()
                    else None
                )
                with st.spinner("正在创建 workspace 并复制 repo..."):
                    try:
                        result = runtime_agent.prepare_workspace(
                            project_name=project_name,
                            repo_path=resolved_repo_path,
                            dataset_path=resolved_dataset_path,
                        )
                        if experiment_plan_path.strip():
                            runtime_agent.load_experiment_plan(
                                resolve_json_path(experiment_plan_path, default_plan)
                            )
                        if repo_analysis_path.strip():
                            runtime_agent.load_repo_analysis(
                                resolve_json_path(repo_analysis_path, default_repo_analysis)
                            )
                        if dataset_summary_path.strip():
                            runtime_agent.load_dataset_summary(
                                resolve_json_path(dataset_summary_path, default_dataset_summary)
                            )
                    except Exception as exc:
                        st.exception(exc)
                    else:
                        st.success("Workspace 已创建。")
                        st.json(result)

    if profile_clicked:
        if not workspace_path:
            st.error("请先 Create Workspace。")
        else:
            with st.spinner("正在检测 CPU/GPU 环境..."):
                profile = runtime_agent.profile_system()
                runtime_agent.save_runtime_summary()
                st.success("system_profile 已生成。")
                st.json(profile)

    if setup_clicked:
        if not workspace_path:
            st.error("请先 Create Workspace。")
        else:
            with st.spinner("正在 workspace/venv 中安装依赖..."):
                result = runtime_agent.setup_environment()
                runtime_agent.save_runtime_summary()
                if result.success:
                    st.success("依赖安装完成。")
                else:
                    st.error("依赖安装失败，请查看 install.log 与 log diagnosis。")
                st.write(f"安装日志: `{result.install_log_path}`")
                st.json(
                    {
                        "success": result.success,
                        "dependency_files": result.dependency_files,
                        "venv_python": result.venv_python,
                        "suggestions": result.suggestions,
                        "error": result.error,
                    }
                )
                if runtime_agent.latest_diagnosis:
                    st.markdown("### log diagnosis")
                    st.json(runtime_agent.latest_diagnosis)

    if generate_scripts_clicked:
        if not workspace_path:
            st.error("请先 Create Workspace。")
        elif not repo_analysis_path.strip():
            st.error("请填写 repo_analysis_path。")
        else:
            with st.spinner("正在生成 workspace/generated_scripts/ 下的执行脚本..."):
                try:
                    runtime_agent.load_repo_analysis(
                        resolve_json_path(repo_analysis_path, default_repo_analysis)
                    )
                    if dataset_summary_path.strip():
                        runtime_agent.load_dataset_summary(
                            resolve_json_path(dataset_summary_path, default_dataset_summary)
                        )
                    if experiment_plan_path.strip():
                        runtime_agent.load_experiment_plan(
                            resolve_json_path(experiment_plan_path, default_plan)
                        )
                    build_result = runtime_agent.generate_scripts()
                    runtime_agent.save_runtime_summary()
                except Exception as exc:
                    st.exception(exc)
                else:
                    st.success("脚本生成完成。")
                    st.json(build_result.get("manifest", {}))
                    if runtime_agent.experiment_plan.get("generated_scripts"):
                        st.markdown("### generated_scripts")
                        st.json(runtime_agent.experiment_plan["generated_scripts"])

    if smoke_clicked:
        if not workspace_path:
            st.error("请先 Create Workspace。")
        elif not experiment_plan_path.strip():
            st.error("请填写 experiment_plan_path。")
        else:
            with st.spinner("正在执行 smoke test..."):
                runtime_agent.load_experiment_plan(
                    resolve_json_path(experiment_plan_path, default_plan)
                )
                summary = runtime_agent.run_smoke_test()
                runtime_agent.save_runtime_summary()
                if summary.get("passed", 0) > 0:
                    st.success("Smoke test 通过。")
                else:
                    st.error("Smoke test 失败。")
                st.json(summary)
                if runtime_agent.latest_diagnosis:
                    st.markdown("### log diagnosis")
                    st.json(runtime_agent.latest_diagnosis)

    if main_clicked:
        if not workspace_path:
            st.error("请先 Create Workspace。")
        elif not experiment_plan_path.strip():
            st.error("请填写 experiment_plan_path。")
        else:
            with st.spinner("正在执行 main experiments..."):
                runtime_agent.load_experiment_plan(
                    resolve_json_path(experiment_plan_path, default_plan)
                )
                summary = runtime_agent.run_main_experiments()
                runtime_agent.save_runtime_summary()
                if summary.get("passed", 0) > 0:
                    st.success("Main experiment 命令执行成功。")
                else:
                    st.error("Main experiment 执行失败。")
                st.json(summary)
                if runtime_agent.latest_diagnosis:
                    st.markdown("### log diagnosis")
                    st.json(runtime_agent.latest_diagnosis)

    if runtime_agent.system_profile:
        st.markdown("### system_profile")
        st.json(runtime_agent.system_profile)

    if runtime_agent.environment_result is not None:
        st.markdown("### dependency install status")
        st.json(
            {
                "success": runtime_agent.environment_result.success,
                "dependency_files": runtime_agent.environment_result.dependency_files,
                "install_log_path": runtime_agent.environment_result.install_log_path,
            }
        )

    if runtime_agent.smoke_test_results:
        st.markdown("### smoke test status")
        st.json(runtime_agent.smoke_test_results)

    if runtime_agent.main_experiment_results:
        st.markdown("### main experiment status")
        st.json(runtime_agent.main_experiment_results)

    if runtime_agent.script_manifest:
        st.markdown("### script manifest")
        st.json(runtime_agent.script_manifest)

    summary_path = (
        runtime_agent.workspace_manager.get_outputs_dir() / "runtime_summary.json"
        if workspace_path
        else None
    )
    if summary_path and summary_path.is_file():
        st.markdown("### runtime_summary")
        st.json(json.loads(summary_path.read_text(encoding="utf-8")))


def main() -> None:
    """Streamlit 主页面。"""
    st.set_page_config(page_title="ReproAgent", page_icon="🔬", layout="wide")
    st.title("ReproAgent")
    st.caption("面向顶会 AI/ML 论文的最小主实验复现工作流智能体")

    llm_status = describe_llm_status()
    if llm_status.get("llm_client_ready"):
        st.success(
            f"LLM 已就绪：provider=`{llm_status['llm_provider']}` | model=`{llm_status['model_name']}`"
        )
    else:
        st.info(
            "LLM 未配置或未就绪，将使用 rule-based 回退逻辑。"
            "请在 `.env` 中配置 API key 与 MODEL_NAME。"
        )

    pipeline_tab, planning_tab, runtime_tab, debug_tab = st.tabs(
        [
            "Reproduction Pipeline",
            "Planning Debug",
            "Workspace Runtime",
            "Command Debug / Developer Tools",
        ]
    )
    with pipeline_tab:
        render_reproduction_pipeline()
    with planning_tab:
        render_planning_workflow()
    with runtime_tab:
        render_runtime_workflow()
    with debug_tab:
        render_command_debug_tools()


def render_command_debug_tools() -> None:
    """Command Debug / Developer Tools 页面。"""
    settings = get_settings()
    artifacts = get_pipeline_artifacts()
    st.markdown("---")
    st.subheader("Command Debug / Developer Tools")
    st.warning(
        "在原始 repo 目录中手动执行 experiment_plan 命令，用于开发调试。"
        "正式复现请使用 Reproduction Pipeline 或 Workspace Runtime。"
    )

    default_experiment_plan_json = settings.experiment_plans_dir / "experiment_plan.json"
    default_plan_from_pipeline = resolve_artifact_path("experiment_plan_path", default_experiment_plan_json)
    exec_repo_path = st.text_input(
        "repo_path（命令 working directory）",
        value=artifacts.get("local_repo_path", ""),
        key="exec_repo_path",
    )
    exec_plan_json_path = st.text_input(
        "experiment_plan.json 路径",
        value=default_plan_from_pipeline or str(default_experiment_plan_json),
        key="exec_plan_json_path",
    )

    experiment_plan: dict = {}
    plan_commands: list[dict[str, str]] = []
    if default_experiment_plan_json.is_file() or normalize_user_path(
        exec_plan_json_path, base_dir=_path_base()
    ).is_file():
        try:
            plan_path = resolve_json_path(exec_plan_json_path, default_experiment_plan_json)
            if plan_path.is_file():
                experiment_plan = json.loads(plan_path.read_text(encoding="utf-8"))
                plan_commands = extract_plan_commands(experiment_plan)
        except Exception:
            plan_commands = []

    if plan_commands:
        command_labels = [f"{item['label']} | {item['command'][:80]}" for item in plan_commands]
        selected_index = st.selectbox(
            "选择 experiment_plan 中的命令",
            range(len(command_labels)),
            format_func=lambda i: command_labels[i],
            key="selected_command_index",
        )
        selected_command = plan_commands[selected_index]["command"]
        selected_source = plan_commands[selected_index]["source"]

        st.markdown("### 待执行命令预览")
        st.code(selected_command)
        st.caption(f"命令来源: {selected_source}")
        st.caption(f"Working directory: `{exec_repo_path}`")

        runner_preview = CommandRunner(work_dir=exec_repo_path)
        preview_safe, preview_reason = runner_preview.is_safe_command(selected_command)
        if preview_safe:
            st.success("命令已通过安全检查。")
        else:
            st.error(f"命令未通过安全检查：{preview_reason}")

        confirm_execute = st.checkbox(
            "我已确认该命令和工作目录，同意执行",
            value=False,
            key="confirm_execute",
        )
        execute_clicked = st.button("Execute Command", type="primary", use_container_width=True)

        if execute_clicked:
            repo_errors = validate_repo_path(exec_repo_path)
            if repo_errors:
                for err in repo_errors:
                    st.error(err)
            elif not confirm_execute:
                st.error("请先勾选确认框，再执行命令。")
            else:
                with st.spinner("正在安全执行命令并诊断日志..."):
                    try:
                        exec_results = run_selected_command(
                            repo_path=exec_repo_path,
                            command=selected_command,
                            experiment_plan=experiment_plan,
                        )
                    except CommandWorkdirError as exc:
                        st.error(str(exc))
                    except Exception as exc:
                        st.exception(exc)
                    else:
                        command_result = exec_results["command_result"]
                        diagnosis = exec_results["diagnosis"]["diagnosis"]

                        if not exec_results.get("safe", True):
                            st.error(f"命令被拒绝：{exec_results.get('rejection_reason')}")
                        elif command_result.get("status") == "success":
                            st.success("命令执行完成。")
                        elif command_result.get("status") == "timeout":
                            st.warning("命令执行超时。")
                        else:
                            st.error("命令执行失败，请查看日志诊断。")

                        st.write(f"日志文件: `{exec_results['log_paths']['log_path']}`")
                        st.write(f"诊断报告: `{exec_results['diagnosis']['output_path']}`")
                        st.write(
                            f"状态: `{command_result.get('status')}` | "
                            f"返回码: `{command_result.get('return_code')}` | "
                            f"耗时: `{command_result.get('duration', 0):.2f}s`"
                        )

                        col_out, col_err = st.columns(2)
                        with col_out:
                            st.markdown("### STDOUT")
                            st.text_area(
                                label="stdout",
                                value=command_result.get("stdout", ""),
                                height=240,
                                label_visibility="collapsed",
                            )
                        with col_err:
                            st.markdown("### STDERR")
                            st.text_area(
                                label="stderr",
                                value=command_result.get("stderr", ""),
                                height=240,
                                label_visibility="collapsed",
                            )

                        st.markdown("### 日志诊断")
                        st.write(f"错误类型: **{diagnosis.get('error_type', 'unknown')}**")
                        st.write(diagnosis.get("summary", ""))
                        for step in diagnosis.get("minimal_fix_steps", []):
                            st.info(step)
                        st.json(diagnosis)
    else:
        st.info("请先生成 experiment_plan.json，或填写有效的 plan 文件路径。")


def render_planning_workflow() -> None:
    """Planning Debug 页面。"""
    st.markdown("---")
    st.subheader("Planning Debug")
    st.caption("逐步调试 Planning 阶段各模块；正式一键复现请使用 Reproduction Pipeline。")

    st.markdown("---")
    st.subheader("论文 PDF 解析")
    st.info("读取本地 PDF，生成结构化论文摘要。")

    paper_pdf_path = st.text_input(
        "paper_pdf_path",
        placeholder="相对或绝对路径，如 ./paper/your_paper.pdf",
        key="paper_pdf_path",
    )
    parse_clicked = st.button("Parse Paper", type="primary", use_container_width=True)

    if parse_clicked:
        errors = validate_paper_path(paper_pdf_path)
        if errors:
            for err in errors:
                st.error(err)
        else:
            with st.spinner("正在读取 PDF 并生成论文摘要..."):
                try:
                    results = run_paper_parsing(paper_pdf_path)
                except (PDFPathNotFoundError, PDFInvalidFormatError, PDFReadError) as exc:
                    st.error(str(exc))
                except ImportError as exc:
                    st.error(str(exc))
                except Exception as exc:
                    st.exception(exc)
                else:
                    st.success("论文解析完成。")
                    st.write(f"文本总长度: {results['text_length']} 字符")
                    st.write(f"原始文本已保存: `{results['raw_text_path']}`")
                    st.write(f"结构化摘要已保存: `{results['output_path']}`")
                    st.markdown("### 文本预览（前 3000 字）")
                    st.text_area(
                        label="paper_text_preview",
                        value=results["preview"],
                        height=280,
                        disabled=True,
                        label_visibility="collapsed",
                    )
                    st.markdown("### paper_summary.json")
                    st.json(results["summary"])

    st.markdown("---")
    st.subheader("代码仓库结构分析")
    st.info("仅进行静态扫描，不会运行或修改仓库代码。")

    repo_path = st.text_input(
        "repo_path",
        placeholder="相对或绝对路径，如 ./repo/official_repo 或 C:/path/to/repo",
        key="repo_path",
    )
    scan_clicked = st.button("Scan Repo", type="primary", use_container_width=True)

    if scan_clicked:
        errors = validate_repo_path(repo_path)
        if errors:
            for err in errors:
                st.error(err)
        else:
            with st.spinner("正在扫描仓库结构并生成分析结果..."):
                try:
                    results = run_repo_analysis(repo_path)
                except RepoPathNotFoundError as exc:
                    st.error(str(exc))
                except Exception as exc:
                    st.exception(exc)
                else:
                    analysis = results["repo_analysis"]
                    st.success("仓库分析完成。")
                    st.write(f"分析结果已保存: `{results['output_path']}`")
                    st.write(
                        f"扫描统计: {analysis['scan_stats']['total_files']} 个文件, "
                        f"{analysis['scan_stats']['total_dirs']} 个目录, "
                        f"{analysis['scan_stats']['python_file_count']} 个 Python 文件"
                    )

                    col1, col2 = st.columns(2)
                    with col1:
                        st.markdown("### 最可能入口")
                        st.code(analysis.get("likely_main_entry") or "未识别")
                        st.markdown("### 候选运行命令")
                        commands = analysis.get("likely_training_commands", [])
                        if commands:
                            st.code("\n".join(commands))
                        else:
                            st.write("未识别到明确命令。")
                    with col2:
                        st.markdown("### 复现风险")
                        for risk in analysis.get("repo_risks", []):
                            st.warning(risk)

                    st.markdown("### repo_analysis.json")
                    st.json(analysis)

                    with st.expander("查看原始扫描摘要"):
                        st.json(results["repo_summary"])

    st.markdown("---")
    st.subheader("论文-Repo 一致性检查")
    st.info("读取 paper_summary.json 与 repo_analysis.json，核对论文描述与 repo 实现是否一致。本阶段不运行实验。")

    settings = get_settings()
    default_paper_json = settings.paper_summary_dir / "paper_summary.json"
    default_repo_json = settings.repo_summary_dir / "repo_analysis.json"

    col_paper, col_repo = st.columns(2)
    with col_paper:
        paper_summary_json_path = st.text_input(
            "paper_summary.json 路径",
            value=str(default_paper_json),
            placeholder=str(default_paper_json),
            key="paper_summary_json_path",
        )
    with col_repo:
        repo_analysis_json_path = st.text_input(
            "repo_analysis.json 路径",
            value=str(default_repo_json),
            placeholder=str(default_repo_json),
            key="repo_analysis_json_path",
        )

    check_clicked = st.button("Check Consistency", type="primary", use_container_width=True)

    if check_clicked:
        paper_json = resolve_json_path(paper_summary_json_path, default_paper_json)
        repo_json = resolve_json_path(repo_analysis_json_path, default_repo_json)

        errors: list[str] = []
        errors.extend(validate_json_path(paper_json, "paper_summary.json"))
        errors.extend(validate_json_path(repo_json, "repo_analysis.json"))

        if errors:
            for err in errors:
                st.error(err)
        else:
            with st.spinner("正在执行论文-repo 一致性检查..."):
                try:
                    results = run_consistency_check(paper_json, repo_json)
                except (FileNotFoundError, ValueError) as exc:
                    st.error(str(exc))
                except Exception as exc:
                    st.exception(exc)
                else:
                    report = results["check_result"]
                    st.success("一致性检查完成。")
                    st.write(f"报告已保存: `{results['output_path']}`")
                    render_status_badge(report.get("overall_status", "unknown"))

                    col_a, col_b = st.columns(2)
                    with col_a:
                        st.markdown("### 一致项")
                        matched = report.get("matched_items", [])
                        if matched:
                            for item in matched:
                                st.write(f"- {item}")
                        else:
                            st.write("无")

                        st.markdown("### 以 repo 为准")
                        repo_ref = report.get("repo_as_reference_items", [])
                        if repo_ref:
                            for item in repo_ref:
                                st.info(item)
                        else:
                            st.write("无特别说明")
                    with col_b:
                        st.markdown("### 不一致项")
                        mismatched = report.get("mismatched_items", [])
                        if mismatched:
                            for item in mismatched:
                                st.warning(item)
                        else:
                            st.write("无")

                        st.markdown("### 缺失项")
                        missing = report.get("missing_items", [])
                        if missing:
                            for item in missing:
                                st.error(item)
                        else:
                            st.write("无")

                    st.markdown("### 需要人工确认")
                    manual_items = report.get("manual_check_required", [])
                    if manual_items:
                        for item in manual_items:
                            st.warning(item)
                    else:
                        st.write("无")

                    st.markdown("### 最终复现策略")
                    st.write(report.get("final_reproduction_policy", ""))

                    if report.get("reproduction_target"):
                        st.markdown("### 最小主实验目标")
                        st.code(report["reproduction_target"])

                    st.markdown("### consistency_report.json")
                    st.json(report)

                    with st.expander("查看维度检查详情"):
                        st.json(report.get("dimension_checks", {}))

    st.markdown("---")
    st.subheader("数据集扫描与最小实验选择")
    st.info("扫描本地数据集目录，选择最小主实验集合与冒烟测试文件。本阶段不训练模型。")

    default_consistency_json = settings.consistency_check_dir / "consistency_report.json"

    dataset_path = st.text_input(
        "dataset_path",
        placeholder="相对或绝对路径，如 ./datasets 或 ./datasets/benchmark_subset",
        key="dataset_path",
    )
    use_prior_outputs = st.checkbox(
        "使用已有 paper_summary.json 和 consistency_report.json 辅助选择",
        value=True,
        key="use_prior_outputs",
    )

    dataset_clicked = st.button("Scan Dataset", type="primary", use_container_width=True)

    if dataset_clicked:
        errors = validate_dataset_path(dataset_path)
        if errors:
            for err in errors:
                st.error(err)
        else:
            paper_json = default_paper_json if use_prior_outputs else None
            consistency_json = default_consistency_json if use_prior_outputs else None

            with st.spinner("正在扫描数据集并生成实验选择方案..."):
                try:
                    results = run_dataset_selection(
                        dataset_path=dataset_path,
                        paper_summary_path=paper_json,
                        consistency_report_path=consistency_json,
                    )
                except DatasetPathNotFoundError as exc:
                    st.error(str(exc))
                except Exception as exc:
                    st.exception(exc)
                else:
                    dataset_summary = results["dataset_summary"]
                    minimal_set = results["minimal_experiment_set"]
                    smoke_plan = results["smoke_test_plan"]

                    st.success("数据集扫描完成。")
                    st.write(f"dataset_summary.json: `{results['dataset_summary_path']}`")
                    st.write(f"minimal_experiment_set.json: `{results['minimal_experiment_set_path']}`")
                    st.write(f"smoke_test_plan.json: `{results['smoke_test_plan_path']}`")

                    st.markdown("### 扫描概览")
                    st.write(f"数据文件数量: **{dataset_summary.get('total_files', 0)}**")
                    st.write(f"文件类型分布: `{dataset_summary.get('file_type_counts', {})}`")

                    st.markdown("### 数据集分组")
                    groups = dataset_summary.get("dataset_groups", [])
                    if groups:
                        for group in groups[:8]:
                            st.write(
                                f"- **{group.get('group_name')}** ({group.get('group_type')}): "
                                f"{group.get('file_count')} 个文件"
                            )
                    else:
                        st.write("未识别到数据集分组。")

                    st.markdown("### 推荐冒烟测试文件")
                    smoke_file = dataset_summary.get("recommended_smoke_test_file")
                    if smoke_file:
                        st.code(
                            f"{smoke_file.get('relative_path')}\n"
                            f"rows={smoke_file.get('num_rows')}, "
                            f"label_columns={smoke_file.get('possible_label_columns')}"
                        )
                        st.caption(smoke_file.get("selection_reason", ""))
                    else:
                        st.write("未找到合适的 CSV 冒烟测试文件。")

                    st.markdown("### 推荐最小主实验集合")
                    st.json(minimal_set)

                    st.markdown("### 冒烟测试方案")
                    st.json(smoke_plan)

                    with st.expander("查看 CSV 文件摘要"):
                        st.json(dataset_summary.get("csv_summaries", []))

    st.markdown("---")
    st.subheader("最小主实验复现计划")
    st.info("读取前几个阶段的 JSON 文件，生成可执行的 experiment_plan.json。本阶段不运行训练。")

    default_dataset_json = settings.experiment_plans_dir / "dataset_summary.json"

    col_plan1, col_plan2 = st.columns(2)
    with col_plan1:
        plan_paper_json = st.text_input(
            "paper_summary.json",
            value=str(default_paper_json),
            key="plan_paper_json",
        )
        plan_repo_json = st.text_input(
            "repo_analysis.json",
            value=str(default_repo_json),
            key="plan_repo_json",
        )
    with col_plan2:
        plan_consistency_json = st.text_input(
            "consistency_report.json",
            value=str(default_consistency_json),
            key="plan_consistency_json",
        )
        plan_dataset_json = st.text_input(
            "dataset_summary.json",
            value=str(default_dataset_json),
            key="plan_dataset_json",
        )

    plan_clicked = st.button("Generate Experiment Plan", type="primary", use_container_width=True)

    if plan_clicked:
        paper_json = resolve_json_path(plan_paper_json, default_paper_json)
        repo_json = resolve_json_path(plan_repo_json, default_repo_json)
        consistency_json = resolve_json_path(plan_consistency_json, default_consistency_json)
        dataset_json = resolve_json_path(plan_dataset_json, default_dataset_json)

        errors: list[str] = []
        errors.extend(validate_json_path(paper_json, "paper_summary.json"))
        errors.extend(validate_json_path(repo_json, "repo_analysis.json"))
        errors.extend(validate_json_path(consistency_json, "consistency_report.json"))
        errors.extend(validate_json_path(dataset_json, "dataset_summary.json"))

        if errors:
            for err in errors:
                st.error(err)
        else:
            with st.spinner("正在生成最小主实验复现计划..."):
                try:
                    results = run_experiment_plan_generation(
                        paper_json,
                        repo_json,
                        consistency_json,
                        dataset_json,
                    )
                except (FileNotFoundError, ValueError) as exc:
                    st.error(str(exc))
                except Exception as exc:
                    st.exception(exc)
                else:
                    plan = results["experiment_plan"]
                    st.success("复现计划生成完成。")
                    st.write(f"experiment_plan.json: `{results['output_path']}`")

                    st.markdown("### 复现范围")
                    st.write(plan.get("reproduction_scope", ""))

                    col_env, col_data = st.columns(2)
                    with col_env:
                        st.markdown("### 环境安装")
                        for step in plan.get("environment_setup", []):
                            st.write(f"- **{step.get('step')}**")
                            if step.get("command"):
                                st.code(step["command"])
                            st.caption(f"来源: {step.get('source', 'unknown')}")
                    with col_data:
                        st.markdown("### 数据准备")
                        for step in plan.get("data_preparation", []):
                            st.write(f"- **{step.get('step')}**")
                            if step.get("path"):
                                st.code(step["path"])
                            st.caption(step.get("notes", ""))

                    st.markdown("### 冒烟测试")
                    smoke = plan.get("smoke_test", {})
                    if smoke.get("selected_file"):
                        st.write(f"文件: `{smoke['selected_file'].get('relative_path', '')}`")
                    for candidate in smoke.get("command_candidates", []):
                        st.code(candidate.get("command", ""))
                        st.caption(
                            f"来源: {candidate.get('source')} | "
                            f"需人工确认: {candidate.get('requires_manual_confirmation', False)}"
                        )

                    st.markdown("### 主实验")
                    main_exp = plan.get("main_experiments", {})
                    st.write(f"数据集: **{main_exp.get('dataset', 'unknown')}**")
                    st.write(f"期望指标: `{main_exp.get('expected_metrics', [])}`")
                    for candidate in main_exp.get("command_candidates", []):
                        st.code(candidate.get("command", ""))
                        st.caption(f"来源: {candidate.get('source')} | {candidate.get('basis', '')}")

                    st.markdown("### 风险提示")
                    for warning in plan.get("risk_warnings", []):
                        st.warning(warning)

                    st.markdown("### 人工确认点")
                    for point in plan.get("manual_confirmation_points", []):
                        st.info(point)

                    st.markdown("### experiment_plan.json")
                    st.json(plan)

    st.markdown("---")
    st.subheader("生成复现报告")
    st.info("读取实验输出目录或结果文件，并汇总前序阶段 JSON 生成最终报告。")

    default_log_diagnosis_json = settings.logs_dir / "log_diagnosis.json"
    default_experiment_plan_json = settings.experiment_plans_dir / "experiment_plan.json"

    result_path = st.text_input(
        "result_path",
        value=str(settings.logs_dir),
        placeholder="相对或绝对路径，如 ./outputs/logs 或 ./workspaces/<project>/repo/eval",
        key="result_path",
    )
    use_report_context = st.checkbox(
        "自动加载前序阶段 JSON 作为报告上下文",
        value=True,
        key="use_report_context",
    )

    report_clicked = st.button("Generate Report", type="primary", use_container_width=True)

    if report_clicked:
        errors = validate_result_path(result_path)
        if errors:
            for err in errors:
                st.error(err)
        else:
            paper_json = default_paper_json if use_report_context else None
            repo_json = default_repo_json if use_report_context else None
            consistency_json = default_consistency_json if use_report_context else None
            plan_json = default_experiment_plan_json if use_report_context else None
            diagnosis_json = default_log_diagnosis_json if use_report_context else None

            with st.spinner("正在解析实验结果并生成复现报告..."):
                try:
                    report_results = run_report_generation(
                        result_path=result_path,
                        paper_summary_path=paper_json,
                        repo_analysis_path=repo_json,
                        consistency_report_path=consistency_json,
                        experiment_plan_path=plan_json,
                        log_diagnosis_path=diagnosis_json,
                    )
                except ResultPathNotFoundError as exc:
                    st.error(str(exc))
                except Exception as exc:
                    st.exception(exc)
                else:
                    report = report_results["report"]
                    context = report_results["context"]
                    paths = report_results["paths"]

                    st.success("复现报告生成完成。")
                    st.write(f"Markdown 报告: `{paths['markdown_path']}`")
                    st.write(f"LaTeX 表格: `{paths['latex_path']}`")
                    st.write(f"结果摘要: `{paths['result_summary_path']}`")
                    st.write(f"复现状态: **{report_results['reproduction_status']}**")

                    col_metrics, col_gap = st.columns(2)
                    with col_metrics:
                        st.markdown("### 解析到的指标")
                        metrics = report.result_summary.get("metrics", {})
                        if metrics:
                            st.json(metrics)
                        else:
                            st.write("未解析到数值型指标。")
                    with col_gap:
                        st.markdown("### 与论文目标差异")
                        for gap in context.get("metric_gap_analysis", []):
                            st.warning(gap)

                    st.markdown("### reproduction_report.md 预览")
                    st.markdown(report.markdown)

                    with st.expander("查看 metrics_table.tex"):
                        st.code(report.latex_table, language="latex")

                    with st.expander("查看 result_summary.json"):
                        st.json(report.result_summary)

    if (
        not parse_clicked
        and not scan_clicked
        and not check_clicked
        and not dataset_clicked
        and not plan_clicked
        and not report_clicked
    ):
        st.write(
            "填写本地路径后，可依次使用 **Parse Paper**、**Scan Repo**、"
            "**Check Consistency**、**Scan Dataset**、**Generate Experiment Plan**、"
            "**Generate Report**。命令调试请前往 **Command Debug / Developer Tools** 标签页。"
        )


if __name__ == "__main__":
    main()
