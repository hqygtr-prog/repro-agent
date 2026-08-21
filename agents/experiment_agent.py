"""实验计划与冒烟测试 Agent。"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from config.settings import Settings, get_settings
from config.logger import log_phase
from tools.command_runner import CommandResult, CommandRunner
from tools.dataset_scanner import DatasetScanner
from tools.llm_context import (
    build_llm_json_block,
    compact_dataset_summary_for_llm,
    compact_paper_summary_for_llm,
    compact_repo_analysis_for_llm,
    truncate_prompt_text,
)
from tools.script_builder import ScriptBuilder, decide_execution_strategy


@dataclass
class ExperimentPlan:
    """实验计划结构化结果。"""

    structured: dict[str, Any]
    smoke_test_command: str = ""


@dataclass
class ExperimentRunResult:
    """实验执行结果。"""

    plan: ExperimentPlan
    command_result: Optional[CommandResult]
    log_path: Optional[str]


class ExperimentAgent:
    """生成最小主实验复现计划、数据集选择与冒烟测试方案。"""

    PROMPT_FILE = "experiment_plan_prompt.txt"

    def __init__(
        self,
        llm_client: Optional[Any] = None,
        settings: Optional[Settings] = None,
    ) -> None:
        self.llm_client = llm_client
        self.settings = settings or get_settings()

    def load_json(self, path: str | Path) -> dict[str, Any]:
        """加载 JSON 文件，兼容 structured 包装结构。"""
        json_path = Path(path)
        if not json_path.is_file():
            raise FileNotFoundError(f"JSON file not found: {json_path}")

        data = json.loads(json_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"JSON root must be an object: {json_path}")

        if "structured" in data and isinstance(data["structured"], dict):
            merged = dict(data["structured"])
            for key in ("source_path", "source_pdf", "source_repo"):
                if key in data:
                    merged[key] = data[key]
            return merged
        return data

    def build_reproduction_context(
        self,
        paper_summary: dict[str, Any],
        repo_analysis: dict[str, Any],
        consistency_report: dict[str, Any],
        dataset_summary: dict[str, Any],
    ) -> dict[str, Any]:
        """整合四份输入，构建复现规划上下文。"""
        minimal_set = self.build_minimal_experiment_set(
            paper_summary,
            dataset_summary,
            consistency_report,
        )
        smoke_file = dataset_summary.get("recommended_smoke_test_file") or {}
        main_file = self._select_main_experiment_file(minimal_set, smoke_file)
        command_inventory = self.infer_commands_from_repo(repo_analysis, dataset_summary)

        return {
            "paper_summary": paper_summary,
            "repo_analysis": repo_analysis,
            "consistency_report": consistency_report,
            "dataset_summary": dataset_summary,
            "minimal_experiment_set": minimal_set,
            "reproduction_target": (
                consistency_report.get("reproduction_target")
                or paper_summary.get("reproduction_target")
                or minimal_set.get("objective")
                or "Reproduce the main experiment described in the paper body."
            ),
            "method_name": paper_summary.get("method_name", ""),
            "paper_datasets": self._to_string_list(paper_summary.get("datasets", [])),
            "paper_metrics": self._to_string_list(paper_summary.get("metrics", [])),
            "consistency_status": consistency_report.get("overall_status", "unknown"),
            "repo_path": repo_analysis.get("source_repo", ""),
            "smoke_test_file": smoke_file,
            "main_experiment_file": main_file,
            "command_inventory": command_inventory,
        }

    def infer_commands_from_repo(
        self,
        repo_analysis: dict[str, Any],
        dataset_summary: dict[str, Any],
    ) -> list[dict[str, Any]]:
        """从 repo 分析结果推断命令候选，并标注来源。"""
        candidates: list[dict[str, Any]] = []
        seen_commands: set[str] = set()

        smoke_file = dataset_summary.get("recommended_smoke_test_file") or {}
        smoke_stem = Path(smoke_file.get("file_name", "")).stem
        smoke_relative = str(smoke_file.get("relative_path", "")).replace("\\", "/")
        dataset_subdir = ""
        if smoke_relative and "/" in smoke_relative:
            dataset_subdir = smoke_relative.split("/", 1)[0]
        else:
            dataset_name = dataset_summary.get("dataset_name", "")
            if dataset_name and dataset_name not in {"datasets", "dataset", "data"}:
                dataset_subdir = dataset_name
        entry = repo_analysis.get("likely_main_entry", "")

        for command in repo_analysis.get("likely_training_commands", []):
            self._add_command_candidate(
                candidates,
                seen_commands,
                command=command.strip(),
                source="README",
                basis="Extracted from repository README examples.",
                requires_manual_confirmation=False,
            )
            if smoke_stem and "--filename" in command:
                adapted = re.sub(r"(--filename\s+)(\S+)", rf"\1{smoke_stem}", command)
                self._add_command_candidate(
                    candidates,
                    seen_commands,
                    command=adapted,
                    source="README",
                    basis=(
                        "Adapted README example by replacing filename with selected "
                        f"smoke test stem '{smoke_stem}'."
                    ),
                    requires_manual_confirmation=True,
                )

        if entry and smoke_stem:
            readme_has_commands = bool(repo_analysis.get("likely_training_commands"))
            if not readme_has_commands:
                method_hint = self._guess_method_flag(repo_analysis)
                inferred = f"python {entry} --filename {smoke_stem}"
                if method_hint:
                    inferred = f"python {entry} {method_hint} --filename {smoke_stem}"
                self._add_command_candidate(
                    candidates,
                    seen_commands,
                    command=inferred,
                    source="likely_main_entry",
                    basis=(
                        f"Inferred from entry script '{entry}' and dataset file stem; "
                        "exact CLI flags require manual confirmation."
                    ),
                    requires_manual_confirmation=True,
                )

            if dataset_subdir:
                data_direc_command = f"python {entry} --data_direc {dataset_subdir} --filename {smoke_stem}"
                if "--data_direc" in " ".join(repo_analysis.get("likely_training_commands", [])):
                    self._add_command_candidate(
                        candidates,
                        seen_commands,
                        command=data_direc_command,
                        source="README",
                        basis="Combines README data_direc pattern with selected dataset folder.",
                        requires_manual_confirmation=True,
                    )

        for script in repo_analysis.get("train_eval_scripts", []):
            if script == entry:
                continue
            self._add_command_candidate(
                candidates,
                seen_commands,
                command=f"python {script}",
                source="train_eval_script",
                basis=f"Train/eval related script detected in repo: {script}.",
                requires_manual_confirmation=True,
            )

        for config_file in repo_analysis.get("config_files", []):
            candidates.append(
                {
                    "command": "",
                    "source": "config_file",
                    "basis": f"Review configuration file before running experiments: {config_file}",
                    "requires_manual_confirmation": True,
                    "config_file": config_file,
                }
            )

        hp_files = [
            path for path in repo_analysis.get("model_related_files", [])
            if "hp" in path.lower() or "config" in path.lower()
        ]
        for config_file in hp_files:
            candidates.append(
                {
                    "command": "",
                    "source": "config_file",
                    "basis": f"Hyperparameter defaults may be defined in: {config_file}",
                    "requires_manual_confirmation": True,
                    "config_file": config_file,
                }
            )

        return candidates

    def decide_script_generation_strategy(
        self,
        repo_analysis: dict[str, Any],
        consistency_report: Optional[dict[str, Any]] = None,
        dataset_summary: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        """决定脚本生成策略（A/B/C/D）。"""
        strategy = decide_execution_strategy(repo_analysis, dataset_summary)
        if consistency_report:
            status = consistency_report.get("overall_status", "")
            if status in {"weakly_aligned", "abnormal_paper_or_repo"}:
                strategy["manual_check_required"] = True
                strategy.setdefault("strategy_notes", []).append(
                    f"Consistency status is {status}; generated scripts require manual review."
                )
        return strategy

    def generate_execution_scripts(
        self,
        workspace_manager: Any,
        repo_analysis: dict[str, Any],
        dataset_summary: Optional[dict[str, Any]] = None,
        consistency_report: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        """在 workspace 中生成执行脚本与 manifest。"""
        _ = consistency_report
        builder = ScriptBuilder(
            workspace_manager=workspace_manager,
            repo_analysis=repo_analysis,
            dataset_summary=dataset_summary or {},
        )
        result = builder.build_all()
        result["manifest"]["manifest_path"] = str(
            workspace_manager.get_generated_scripts_dir() / "script_manifest.json"
        )
        return result

    def update_experiment_plan_with_generated_scripts(
        self,
        experiment_plan: dict[str, Any],
        script_manifest: dict[str, Any],
    ) -> dict[str, Any]:
        """将 generated_scripts 写入 experiment_plan 并更新命令候选。"""
        scripts = script_manifest.get("scripts", [])
        experiment_plan["generated_scripts"] = [
            {
                "script_name": item.get("script_name", ""),
                "script_path": item.get("script_path", ""),
                "purpose": item.get("purpose", ""),
                "execution_mode": item.get("execution_mode", script_manifest.get("execution_mode", "")),
                "recommended_command": item.get("recommended_command", ""),
                "manual_check_required": item.get(
                    "manual_check_required",
                    script_manifest.get("manual_check_required", True),
                ),
            }
            for item in scripts
        ]
        manifest_path = script_manifest.get("manifest_path") or ""
        experiment_plan["script_generation"] = {
            "execution_mode": script_manifest.get("execution_mode", ""),
            "manual_check_required": script_manifest.get("manual_check_required", True),
            "strategy_notes": script_manifest.get("strategy_notes", []),
            "manifest_path": manifest_path,
        }

        smoke_commands = [
            item["recommended_command"]
            for item in experiment_plan["generated_scripts"]
            if item.get("purpose") == "smoke_test" and item.get("recommended_command")
        ]
        main_commands = [
            item["recommended_command"]
            for item in experiment_plan["generated_scripts"]
            if item.get("purpose") == "main_experiment" and item.get("recommended_command")
        ]
        module_test_commands = [
            item["recommended_command"]
            for item in experiment_plan["generated_scripts"]
            if item.get("purpose") == "module_import_test" and item.get("recommended_command")
        ]

        if smoke_commands:
            experiment_plan.setdefault("smoke_test", {})["command_candidates"] = [
                {
                    "command": command,
                    "source": "generated_scripts",
                    "basis": "Auto-generated smoke test script in workspace/generated_scripts/.",
                    "requires_manual_confirmation": script_manifest.get("manual_check_required", True),
                }
                for command in smoke_commands
            ]
        elif module_test_commands:
            experiment_plan.setdefault("smoke_test", {})["command_candidates"] = [
                {
                    "command": command,
                    "source": "generated_scripts",
                    "basis": "Auto-generated module import test script.",
                    "requires_manual_confirmation": True,
                }
                for command in module_test_commands
            ]

        if main_commands:
            experiment_plan.setdefault("main_experiments", {})["command_candidates"] = [
                {
                    "command": command,
                    "source": "generated_scripts",
                    "basis": "Auto-generated main experiment script in workspace/generated_scripts/.",
                    "requires_manual_confirmation": script_manifest.get("manual_check_required", True),
                }
                for command in main_commands
            ]

        return experiment_plan

    def generate_smoke_test_plan(self, context: dict[str, Any]) -> dict[str, Any]:
        """生成 smoke test 计划片段。"""
        smoke_file = context.get("smoke_test_file") or {}
        command_candidates = self._select_command_candidates(
            context.get("command_inventory", []),
            selected_file=smoke_file,
            purpose="smoke_test",
        )

        return {
            "selected_file": smoke_file,
            "purpose": (
                "Run a minimal end-to-end sanity check on the smallest clear sample file "
                "before attempting the main experiment."
            ),
            "command_candidates": command_candidates,
            "expected_outputs": self._infer_smoke_expected_outputs(context),
        }

    def generate_main_experiment_plan(self, context: dict[str, Any]) -> dict[str, Any]:
        """生成主实验计划片段。"""
        main_file = context.get("main_experiment_file") or context.get("smoke_test_file") or {}
        dataset_name = self._resolve_main_dataset(context)
        command_candidates = self._select_command_candidates(
            context.get("command_inventory", []),
            selected_file=main_file,
            purpose="main_experiment",
        )

        return {
            "dataset": dataset_name,
            "selected_file": main_file,
            "command_candidates": command_candidates,
            "expected_metrics": context.get("paper_metrics", []),
            "expected_output_files": self._infer_expected_output_files(context),
        }

    def build_experiment_plan(self, context: dict[str, Any]) -> dict[str, Any]:
        """基于上下文生成完整 experiment_plan.json 结构。"""
        if self.llm_client is not None:
            try:
                llm_plan = self._build_plan_with_llm(context)
                if llm_plan:
                    normalized = self._normalize_experiment_plan(llm_plan, context)
                    normalized["plan_generation_mode"] = "llm"
                    return normalized
            except Exception as exc:
                log_phase(
                    "Generate Experiment Plan",
                    "WARNING",
                    f"LLM plan failed, falling back to rule-based mode: {exc}",
                )

        plan = self._build_plan_with_rules(context)
        plan["plan_generation_mode"] = "rule_based"
        return plan

    def save_experiment_plan(
        self,
        plan: dict[str, Any],
        output_dir: str | Path,
        filename: str = "experiment_plan.json",
    ) -> Path:
        """保存 experiment_plan.json。"""
        return self.save_json(plan, output_dir, filename)

    def process_reproduction_plan(
        self,
        paper_summary_path: str | Path,
        repo_analysis_path: str | Path,
        consistency_report_path: str | Path,
        dataset_summary_path: str | Path,
        output_dir: Optional[str | Path] = None,
    ) -> dict[str, Any]:
        """读取前阶段 JSON 并生成完整复现计划。"""
        paper_summary = self.load_json(paper_summary_path)
        repo_analysis = self.load_json(repo_analysis_path)
        consistency_report = self.load_json(consistency_report_path)
        dataset_summary = self.load_json(dataset_summary_path)

        context = self.build_reproduction_context(
            paper_summary,
            repo_analysis,
            consistency_report,
            dataset_summary,
        )
        plan = self.build_experiment_plan(context)
        plan["input_files"] = {
            "paper_summary": str(Path(paper_summary_path)),
            "repo_analysis": str(Path(repo_analysis_path)),
            "consistency_report": str(Path(consistency_report_path)),
            "dataset_summary": str(Path(dataset_summary_path)),
        }
        plan["extraction_mode"] = plan.get("plan_generation_mode", "rule_based")

        target_dir = Path(output_dir) if output_dir else self.settings.experiment_plans_dir
        output_path = self.save_experiment_plan(plan, target_dir)

        smoke_command = ""
        smoke_candidates = plan.get("smoke_test", {}).get("command_candidates", [])
        for candidate in smoke_candidates:
            if candidate.get("command"):
                smoke_command = candidate["command"]
                break

        return {
            "experiment_plan": plan,
            "output_path": str(output_path),
            "smoke_test_command": smoke_command,
        }

    def build_minimal_experiment_set(
        self,
        paper_summary: dict[str, Any],
        dataset_summary: dict[str, Any],
        consistency_report: dict[str, Any],
    ) -> dict[str, Any]:
        """根据论文目标与数据集扫描结果，选择最小主实验集合。"""
        paper_datasets = self._to_string_list(paper_summary.get("datasets", []))
        reproduction_target = (
            consistency_report.get("reproduction_target")
            or paper_summary.get("reproduction_target")
            or "Reproduce the main experiment described in the paper body."
        )
        overall_status = consistency_report.get("overall_status", "unknown")

        selected_groups = self._select_dataset_groups(paper_datasets, dataset_summary)
        selected_files = self._select_minimal_files(
            paper_datasets,
            dataset_summary,
            selected_groups,
            max_files=3,
        )
        smoke_test_file = dataset_summary.get("recommended_smoke_test_file") or {}

        return {
            "objective": reproduction_target,
            "paper_datasets": paper_datasets,
            "selected_dataset_groups": selected_groups,
            "selected_files": selected_files,
            "recommended_smoke_test_file": smoke_test_file,
            "consistency_status": overall_status,
            "selection_policy": (
                "Current version reproduces only the main experiment from the paper body. "
                "When paper scope is larger than local data, prefer matched dataset groups "
                "and the smallest clear sample files."
            ),
            "excluded_scope": (
                "Full benchmark sweep and all CSV files in the dataset folder are out of scope."
            ),
            "rationale": self._build_selection_rationale(
                paper_datasets, selected_groups, selected_files, smoke_test_file
            ),
        }

    def build_smoke_test_plan(self, dataset_summary: dict[str, Any]) -> dict[str, Any]:
        """基于数据集摘要生成独立冒烟测试方案（第五阶段产物）。"""
        smoke_file = dataset_summary.get("recommended_smoke_test_file") or {}
        if not smoke_file:
            return {
                "status": "incomplete",
                "smoke_test_file": None,
                "suggested_steps": [
                    "Scan dataset directory and ensure at least one CSV file is available.",
                ],
                "suggested_command_template": "",
                "success_criteria": [],
                "notes": ["No smoke test file selected."],
            }

        filename_stem = Path(smoke_file["file_name"]).stem
        relative_path = smoke_file.get("relative_path", "")
        dataset_root = dataset_summary.get("dataset_name", "")

        return {
            "status": "ready",
            "smoke_test_file": smoke_file,
            "dataset_root": dataset_summary.get("dataset_path", ""),
            "expected_columns": smoke_file.get("column_names", []),
            "expected_label_columns": smoke_file.get("possible_label_columns", []),
            "suggested_steps": [
                f"Verify smoke test file exists: {relative_path}",
                f"Confirm label columns are present: {smoke_file.get('possible_label_columns', [])}",
                "Check repo README for the exact filename argument format.",
                f"Prepare a minimal run using filename stem '{filename_stem}'.",
            ],
            "suggested_command_template": f"python main.py --filename {filename_stem}",
            "alternative_command_templates": [
                f"python main.py --data_direc {dataset_root} --filename {filename_stem}",
            ],
            "success_criteria": [
                "Data file is successfully located by the repo script.",
                "Script passes initial argument parsing and dataset loading stage.",
                "No immediate file-not-found or column-missing error appears.",
            ],
            "notes": [
                smoke_file.get("selection_reason", ""),
                "This is a planning artifact only; model training is not executed in this phase.",
            ],
        }

    def save_json(self, payload: dict[str, Any], output_dir: str | Path, filename: str) -> Path:
        """保存 JSON 文件到指定目录。"""
        output_directory = Path(output_dir)
        output_directory.mkdir(parents=True, exist_ok=True)
        output_path = output_directory / filename
        output_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return output_path

    def process_dataset_selection(
        self,
        dataset_path: str | Path,
        paper_summary: Optional[dict[str, Any]] = None,
        consistency_report: Optional[dict[str, Any]] = None,
        output_dir: Optional[str | Path] = None,
        max_csv_files: int = 20,
    ) -> dict[str, Any]:
        """扫描数据集并生成实验选择方案。"""
        scanner = DatasetScanner(dataset_path)
        target_dir = Path(output_dir) if output_dir else self.settings.experiment_plans_dir

        dataset_summary_path = scanner.save_dataset_summary(
            target_dir,
            max_csv_files=max_csv_files,
            max_listed_files=self.settings.dataset_scanned_files_limit,
        )
        dataset_summary = json.loads(dataset_summary_path.read_text(encoding="utf-8"))

        paper_summary = paper_summary or {}
        consistency_report = consistency_report or {}

        minimal_experiment_set = self.build_minimal_experiment_set(
            paper_summary,
            dataset_summary,
            consistency_report,
        )
        smoke_test_plan = self.build_smoke_test_plan(dataset_summary)

        minimal_path = self.save_json(
            minimal_experiment_set,
            target_dir,
            "minimal_experiment_set.json",
        )
        smoke_plan_path = self.save_json(
            smoke_test_plan,
            target_dir,
            "smoke_test_plan.json",
        )

        return {
            "dataset_summary": dataset_summary,
            "minimal_experiment_set": minimal_experiment_set,
            "smoke_test_plan": smoke_test_plan,
            "dataset_summary_path": str(dataset_summary_path),
            "minimal_experiment_set_path": str(minimal_path),
            "smoke_test_plan_path": str(smoke_plan_path),
        }

    def generate_plan(
        self,
        paper_summary: dict[str, Any],
        repo_analysis: dict[str, Any],
        consistency_result: dict[str, Any],
        dataset_summary: Optional[dict[str, Any]] = None,
        dataset_path: Optional[str | Path] = None,
    ) -> ExperimentPlan:
        """生成最小主实验复现计划。"""
        if dataset_summary is None and dataset_path:
            scanner = DatasetScanner(dataset_path)
            dataset_summary = scanner.build_summary(max_csv_files=10)

        dataset_summary = dataset_summary or {}
        context = self.build_reproduction_context(
            paper_summary,
            repo_analysis,
            consistency_result,
            dataset_summary,
        )
        structured = self.build_experiment_plan(context)
        smoke_command = ""
        for candidate in structured.get("smoke_test", {}).get("command_candidates", []):
            if candidate.get("command"):
                smoke_command = candidate["command"]
                break
        return ExperimentPlan(structured=structured, smoke_test_command=smoke_command)

    def save_plan(self, plan: ExperimentPlan | dict[str, Any], output_name: str = "experiment_plan.json") -> Path:
        """将实验计划保存到 outputs/experiment_plans/。"""
        payload = plan.structured if isinstance(plan, ExperimentPlan) else plan
        return self.save_experiment_plan(payload, self.settings.experiment_plans_dir, output_name)

    def run_smoke_test(
        self,
        plan: ExperimentPlan,
        repo_path: str | Path,
    ) -> ExperimentRunResult:
        """在仓库目录下执行冒烟测试命令。"""
        runner = CommandRunner(repo_path)
        command_result = None
        log_path = None

        if plan.smoke_test_command:
            command_result = runner.run_smoke_test(plan.smoke_test_command)
            log_paths = runner.save_log(command_result, self.settings.logs_dir)
            log_path = log_paths["log_path"]

        return ExperimentRunResult(
            plan=plan,
            command_result=command_result,
            log_path=log_path,
        )

    def run(
        self,
        paper_summary: dict[str, Any],
        repo_analysis: dict[str, Any],
        consistency_result: dict[str, Any],
        repo_path: str | Path,
        dataset_summary: Optional[dict[str, Any]] = None,
        dataset_path: Optional[str | Path] = None,
        execute: bool = False,
    ) -> ExperimentRunResult | ExperimentPlan:
        """执行计划生成，可选执行冒烟测试。"""
        plan = self.generate_plan(
            paper_summary,
            repo_analysis,
            consistency_result,
            dataset_summary=dataset_summary,
            dataset_path=dataset_path,
        )
        self.save_plan(plan)
        if execute:
            return self.run_smoke_test(plan, repo_path)
        return plan

    def _build_plan_with_rules(self, context: dict[str, Any]) -> dict[str, Any]:
        """无 LLM 时使用规则生成完整复现计划。"""
        repo_analysis = context["repo_analysis"]
        consistency_report = context["consistency_report"]
        paper_summary = context["paper_summary"]
        minimal_set = context["minimal_experiment_set"]

        smoke_test = self.generate_smoke_test_plan(context)
        main_experiments = self.generate_main_experiment_plan(context)

        manual_points = self._collect_manual_confirmation_points(
            smoke_test,
            main_experiments,
            consistency_report,
            repo_analysis,
        )
        risk_warnings = self._collect_risk_warnings(
            paper_summary,
            consistency_report,
            repo_analysis,
            smoke_test,
        )

        return self._normalize_experiment_plan(
            {
                "reproduction_scope": self._build_reproduction_scope(context, minimal_set),
                "environment_setup": self._build_environment_setup(repo_analysis),
                "data_preparation": self._build_data_preparation(context),
                "smoke_test": smoke_test,
                "main_experiments": main_experiments,
                "risk_warnings": risk_warnings,
                "manual_confirmation_points": manual_points,
            },
            context,
        )

    def _build_plan_with_llm(self, context: dict[str, Any]) -> Optional[dict[str, Any]]:
        """调用 LLM 生成复现计划（自动压缩上下文，避免 prompt 过大）。"""
        template = self.settings.load_prompt(self.PROMPT_FILE)
        llm_context = self._compact_context_for_llm(context)
        prompt = (
            template.replace("{paper_summary}", build_llm_json_block(llm_context["paper_summary"]))
            .replace("{repo_analysis}", build_llm_json_block(llm_context["repo_analysis"]))
            .replace("{consistency_report}", build_llm_json_block(llm_context["consistency_report"]))
            .replace("{dataset_summary}", build_llm_json_block(llm_context["dataset_summary"]))
        )
        prompt = truncate_prompt_text(prompt, self.settings.llm_max_prompt_chars)
        log_phase(
            "Generate Experiment Plan",
            "RUNNING",
            f"LLM prompt_chars={len(prompt)} max={self.settings.llm_max_prompt_chars}",
        )
        response = self._invoke_llm(prompt)
        return self._parse_llm_json(response)

    def _compact_context_for_llm(self, context: dict[str, Any]) -> dict[str, Any]:
        """为 LLM 构造压缩版上下文，完整 JSON 仍保留在 outputs/ 供人工查看。"""
        listed_limit = self.settings.dataset_scanned_files_limit
        return {
            "paper_summary": compact_paper_summary_for_llm(context["paper_summary"]),
            "repo_analysis": compact_repo_analysis_for_llm(context["repo_analysis"]),
            "consistency_report": context["consistency_report"],
            "dataset_summary": compact_dataset_summary_for_llm(
                context["dataset_summary"],
                max_scanned_files=listed_limit,
            ),
        }

    def _normalize_experiment_plan(
        self,
        plan: dict[str, Any],
        context: dict[str, Any],
    ) -> dict[str, Any]:
        """补齐 experiment_plan 字段。"""
        smoke_test = plan.get("smoke_test") or self.generate_smoke_test_plan(context)
        main_experiments = plan.get("main_experiments") or self.generate_main_experiment_plan(context)

        return {
            "reproduction_scope": plan.get("reproduction_scope") or self._build_reproduction_scope(
                context, context.get("minimal_experiment_set", {})
            ),
            "environment_setup": plan.get("environment_setup") or self._build_environment_setup(context["repo_analysis"]),
            "data_preparation": plan.get("data_preparation") or self._build_data_preparation(context),
            "smoke_test": smoke_test,
            "main_experiments": main_experiments,
            "risk_warnings": self._to_string_list(plan.get("risk_warnings", [])),
            "manual_confirmation_points": self._to_string_list(plan.get("manual_confirmation_points", [])),
        }

    def _build_reproduction_scope(
        self,
        context: dict[str, Any],
        minimal_set: dict[str, Any],
    ) -> str:
        """生成复现范围说明。"""
        target = context.get("reproduction_target", "main experiment")
        excluded = minimal_set.get("excluded_scope", "Full benchmark reproduction is out of scope.")
        consistency_status = context.get("consistency_status", "unknown")
        return (
            f"Minimal main experiment reproduction only. Target: {target}. "
            f"Consistency status: {consistency_status}. "
            f"When paper and repo disagree, follow repo scripts and README. {excluded}"
        )

    def _build_environment_setup(self, repo_analysis: dict[str, Any]) -> list[dict[str, Any]]:
        """生成环境安装步骤。"""
        steps: list[dict[str, Any]] = []
        dependency_files = repo_analysis.get("dependency_files", [])

        if any("requirements.txt" in path for path in dependency_files):
            steps.append(
                {
                    "step": "Install Python dependencies",
                    "command": "pip install -r requirements.txt",
                    "source": "dependency_files",
                    "notes": "Run inside the official repo root directory.",
                }
            )
        elif any("environment.yml" in path for path in dependency_files):
            steps.append(
                {
                    "step": "Create conda environment",
                    "command": "conda env create -f environment.yml",
                    "source": "dependency_files",
                    "notes": "Use the detected environment.yml from repo scan.",
                }
            )
        elif any("pyproject.toml" in path for path in dependency_files):
            steps.append(
                {
                    "step": "Install project dependencies",
                    "command": "pip install -e .",
                    "source": "dependency_files",
                    "notes": "Inferred from pyproject.toml presence; confirm install method manually.",
                }
            )
        else:
            steps.append(
                {
                    "step": "Install dependencies",
                    "command": "",
                    "source": "repo_analysis",
                    "notes": "No standard dependency file detected; check README manually.",
                }
            )

        if repo_analysis.get("readme_files"):
            steps.append(
                {
                    "step": "Review README installation section",
                    "command": "",
                    "source": "README",
                    "notes": f"README files: {', '.join(repo_analysis.get('readme_files', []))}",
                }
            )

        return steps

    def _build_data_preparation(self, context: dict[str, Any]) -> list[dict[str, Any]]:
        """生成数据准备步骤。"""
        dataset_summary = context["dataset_summary"]
        smoke_file = context.get("smoke_test_file") or {}
        main_file = context.get("main_experiment_file") or {}

        steps = [
            {
                "step": "Verify local dataset directory",
                "path": dataset_summary.get("dataset_path", ""),
                "source": "dataset_summary",
                "notes": f"Detected {dataset_summary.get('total_files', 0)} data files.",
            }
        ]

        if smoke_file:
            steps.append(
                {
                    "step": "Confirm smoke test file exists",
                    "path": smoke_file.get("relative_path", ""),
                    "source": "dataset_summary",
                    "notes": (
                        f"Label columns: {smoke_file.get('possible_label_columns', [])}; "
                        f"rows: {smoke_file.get('num_rows', 'unknown')}."
                    ),
                }
            )

        if main_file and main_file.get("relative_path") != smoke_file.get("relative_path"):
            steps.append(
                {
                    "step": "Confirm main experiment file exists",
                    "path": main_file.get("relative_path", ""),
                    "source": "minimal_experiment_set",
                    "notes": "Selected as the primary file for the minimal main experiment.",
                }
            )

        repo_path = context.get("repo_path")
        if repo_path:
            steps.append(
                {
                    "step": "Ensure repo can access the dataset path",
                    "path": repo_path,
                    "source": "repo_analysis",
                    "notes": "Confirm relative/absolute dataset path expected by repo scripts.",
                }
            )

        return steps

    def _select_command_candidates(
        self,
        inventory: list[dict[str, Any]],
        selected_file: dict[str, Any],
        purpose: str,
    ) -> list[dict[str, Any]]:
        """从命令清单中挑选适用于 smoke/main 的候选命令。"""
        stem = Path(selected_file.get("file_name", "")).stem
        adapted_inventory = self._adapt_commands_for_file(inventory, stem)
        executable = [item for item in adapted_inventory if item.get("command")]
        if not executable:
            return []

        prioritized: list[dict[str, Any]] = []

        for item in executable:
            candidate = dict(item)
            if purpose == "smoke_test" and item.get("requires_manual_confirmation"):
                candidate["basis"] = f"[smoke test] {candidate.get('basis', '')}".strip()
            if purpose == "main_experiment":
                candidate["basis"] = f"[main experiment] {candidate.get('basis', '')}".strip()
            prioritized.append(candidate)

        return prioritized[:5]

    def _adapt_commands_for_file(
        self,
        inventory: list[dict[str, Any]],
        filename_stem: str,
    ) -> list[dict[str, Any]]:
        """将命令清单中的 filename 参数替换为指定文件 stem。"""
        if not filename_stem:
            return list(inventory)

        adapted: list[dict[str, Any]] = []
        seen: set[str] = set()

        for item in inventory:
            adapted.append(dict(item))
            command = item.get("command", "")
            if command and "--filename" in command:
                new_command = re.sub(r"(--filename\s+)(\S+)", rf"\1{filename_stem}", command)
                if new_command not in seen and new_command != command:
                    seen.add(new_command)
                    adapted.append(
                        {
                            **item,
                            "command": new_command,
                            "basis": (
                                f"{item.get('basis', '')} Adapted to filename stem '{filename_stem}'."
                            ).strip(),
                            "requires_manual_confirmation": True,
                        }
                    )
        return adapted

    def _infer_smoke_expected_outputs(self, context: dict[str, Any]) -> list[str]:
        """推断 smoke test 期望输出。"""
        outputs = [
            "Process starts without immediate import or argument parsing errors.",
            "Dataset file is loaded successfully.",
        ]
        repo_analysis = context["repo_analysis"]
        if repo_analysis.get("train_eval_scripts"):
            outputs.append("Training/evaluation loop begins or reaches first epoch/log checkpoint.")
        if any("eval" in path for path in repo_analysis.get("train_eval_scripts", [])):
            outputs.append("Evaluation script emits initial metric logs.")
        return outputs

    def _infer_expected_output_files(self, context: dict[str, Any]) -> list[str]:
        """谨慎推断主实验输出文件，避免编造。"""
        outputs: list[str] = []
        repo_analysis = context["repo_analysis"]
        entry = repo_analysis.get("likely_main_entry", "")

        if entry == "main.py" or "main.py" in repo_analysis.get("candidate_entry_scripts", []):
            outputs.extend(
                [
                    "result.csv (mentioned in main entry workflow; confirm manually)",
                    "eval/<method_name>.csv (if save_dir defaults are used)",
                    "plots_results/ (if plotting is enabled)",
                ]
            )

        if repo_analysis.get("train_eval_scripts"):
            outputs.append(
                "Metric logs or CSV outputs produced by detected evaluation scripts."
            )

        if not outputs:
            outputs.append("No output files could be inferred confidently from repo scan.")

        deduped: list[str] = []
        for item in outputs:
            if item not in deduped:
                deduped.append(item)
        return deduped

    def _collect_manual_confirmation_points(
        self,
        smoke_test: dict[str, Any],
        main_experiments: dict[str, Any],
        consistency_report: dict[str, Any],
        repo_analysis: dict[str, Any],
    ) -> list[str]:
        """汇总需要人工确认的事项。"""
        points: list[str] = []
        points.extend(self._to_string_list(consistency_report.get("manual_check_required", [])))

        for section in (smoke_test, main_experiments):
            for candidate in section.get("command_candidates", []):
                if candidate.get("requires_manual_confirmation"):
                    command = candidate.get("command") or candidate.get("config_file", "")
                    points.append(
                        f"Confirm command/configuration before execution: {command} "
                        f"(source: {candidate.get('source', 'unknown')})."
                    )

        if not repo_analysis.get("likely_training_commands"):
            points.append("Repo README did not provide explicit runnable commands; verify CLI arguments manually.")

        if not repo_analysis.get("likely_main_entry"):
            points.append("No main entry script detected; identify the correct run entry manually.")

        deduped: list[str] = []
        for point in points:
            if point and point not in deduped:
                deduped.append(point)
        return deduped

    def _collect_risk_warnings(
        self,
        paper_summary: dict[str, Any],
        consistency_report: dict[str, Any],
        repo_analysis: dict[str, Any],
        smoke_test: dict[str, Any],
    ) -> list[str]:
        """汇总风险提示。"""
        warnings = (
            self._to_string_list(paper_summary.get("potential_risks", []))
            + self._to_string_list(repo_analysis.get("repo_risks", []))
            + self._to_string_list(consistency_report.get("risk_warnings", []))
        )

        if consistency_report.get("overall_status") in {"weakly_aligned", "abnormal_paper_or_repo"}:
            warnings.append(
                "Paper-repo consistency is limited; strict adherence to repo behavior is required."
            )
        if not smoke_test.get("selected_file"):
            warnings.append("No smoke test file selected; reproduction plan may not be runnable.")
        if not smoke_test.get("command_candidates"):
            warnings.append("No executable smoke test command candidates were inferred.")

        deduped: list[str] = []
        for warning in warnings:
            if warning and warning not in deduped:
                deduped.append(warning)
        return deduped

    def _select_main_experiment_file(
        self,
        minimal_set: dict[str, Any],
        smoke_file: dict[str, Any],
    ) -> dict[str, Any]:
        """选择主实验文件，优先于 smoke test 使用稍大但仍较小的样本。"""
        selected_files = minimal_set.get("selected_files", [])
        if len(selected_files) >= 2:
            return selected_files[1]
        if selected_files:
            return selected_files[0]
        return smoke_file

    def _resolve_main_dataset(self, context: dict[str, Any]) -> str:
        """解析主实验数据集名称。"""
        paper_datasets = context.get("paper_datasets", [])
        if paper_datasets:
            return paper_datasets[0]

        minimal_groups = context.get("minimal_experiment_set", {}).get("selected_dataset_groups", [])
        if minimal_groups:
            return minimal_groups[0]

        return context.get("dataset_summary", {}).get("dataset_name", "")

    def _guess_method_flag(self, repo_analysis: dict[str, Any]) -> str:
        """从 README 命令中猜测方法参数片段，如 --AD_Name GBOC。"""
        for command in repo_analysis.get("likely_training_commands", []):
            match = re.search(r"(--AD_Name\s+\S+)", command)
            if match:
                return match.group(1)
        repo_name = repo_analysis.get("repo_name", "")
        if repo_name:
            token = repo_name.split("-")[0].upper()
            if token:
                return f"--AD_Name {token}"
        return ""

    def _add_command_candidate(
        self,
        candidates: list[dict[str, Any]],
        seen_commands: set[str],
        command: str,
        source: str,
        basis: str,
        requires_manual_confirmation: bool,
    ) -> None:
        """添加去重后的命令候选。"""
        normalized = command.strip()
        if not normalized or normalized in seen_commands:
            return
        seen_commands.add(normalized)
        candidates.append(
            {
                "command": normalized,
                "source": source,
                "basis": basis,
                "requires_manual_confirmation": requires_manual_confirmation,
            }
        )

    def _select_dataset_groups(
        self,
        paper_datasets: list[str],
        dataset_summary: dict[str, Any],
    ) -> list[str]:
        """选择与论文数据集最匹配的分组。"""
        groups = dataset_summary.get("dataset_groups", [])
        if not groups:
            return []

        if not paper_datasets:
            folder_groups = [
                group["group_name"]
                for group in groups
                if group.get("group_type") == "folder" and group.get("group_name") != "root"
            ]
            return folder_groups[:2]

        matched: list[str] = []
        for paper_dataset in paper_datasets:
            normalized = paper_dataset.lower().replace("_", "-")
            for group in groups:
                group_name = str(group.get("group_name", ""))
                if normalized in group_name.lower().replace("_", "-"):
                    if group_name not in matched:
                        matched.append(group_name)

        if matched:
            return matched

        folder_groups = [
            group["group_name"]
            for group in groups
            if group.get("group_type") == "folder" and group.get("group_name") != "root"
        ]
        return folder_groups[:1]

    def _select_minimal_files(
        self,
        paper_datasets: list[str],
        dataset_summary: dict[str, Any],
        selected_groups: list[str],
        max_files: int = 3,
    ) -> list[dict[str, Any]]:
        """从匹配分组中选择最小实验文件集合。"""
        csv_summaries = dataset_summary.get("csv_summaries", [])
        if not csv_summaries:
            return []

        candidates = csv_summaries
        if selected_groups:
            filtered: list[dict[str, Any]] = []
            for summary in csv_summaries:
                relative_path = summary.get("relative_path", "")
                if any(group in relative_path for group in selected_groups):
                    filtered.append(summary)
            if filtered:
                candidates = filtered

        if paper_datasets:
            paper_filtered: list[dict[str, Any]] = []
            for summary in candidates:
                relative_path = summary.get("relative_path", "").lower()
                if any(
                    item.lower().replace("_", "-") in relative_path.replace("_", "-")
                    for item in paper_datasets
                ):
                    paper_filtered.append(summary)
            if paper_filtered:
                candidates = paper_filtered

        candidates.sort(
            key=lambda item: (
                len(item.get("possible_label_columns", [])) == 0,
                item.get("num_rows", 10**9),
                item.get("size_bytes", 10**9),
                item.get("relative_path", ""),
            )
        )

        selected: list[dict[str, Any]] = []
        for summary in candidates[:max_files]:
            selected.append(
                {
                    "file_name": summary.get("file_name"),
                    "relative_path": summary.get("relative_path"),
                    "num_rows": summary.get("num_rows"),
                    "possible_label_columns": summary.get("possible_label_columns", []),
                    "reason": "Selected as a small, clearly labeled candidate for minimal reproduction.",
                }
            )
        return selected

    def _build_selection_rationale(
        self,
        paper_datasets: list[str],
        selected_groups: list[str],
        selected_files: list[dict[str, Any]],
        smoke_test_file: dict[str, Any],
    ) -> str:
        """生成最小实验集合选择理由。"""
        paper_part = ", ".join(paper_datasets) if paper_datasets else "paper main experiment"
        group_part = ", ".join(selected_groups) if selected_groups else "available local folders"
        file_part = ", ".join(item.get("file_name", "") for item in selected_files) or "none"
        smoke_part = smoke_test_file.get("file_name", "none")
        return (
            f"Based on paper datasets ({paper_part}), selected local groups ({group_part}), "
            f"and prioritized small labeled files ({file_part}). "
            f"Recommended smoke test file: {smoke_part}."
        )

    def _invoke_llm(self, prompt: str) -> str:
        """兼容多种 LLM 客户端调用方式。"""
        client = self.llm_client
        if client is None:
            raise ValueError("llm_client is not configured.")

        for attr in ("generate", "complete", "chat", "invoke"):
            method = getattr(client, attr, None)
            if callable(method):
                result = method(prompt)
                return result if isinstance(result, str) else str(result)

        if callable(client):
            result = client(prompt)
            return result if isinstance(result, str) else str(result)

        raise TypeError("Unsupported llm_client: expected callable or generate/complete method.")

    def _parse_llm_json(self, response_text: str) -> Optional[dict[str, Any]]:
        """从 LLM 响应中提取 JSON 对象。"""
        response_text = response_text.strip()
        if not response_text:
            return None

        try:
            data = json.loads(response_text)
            return data if isinstance(data, dict) else None
        except json.JSONDecodeError:
            pass

        match = re.search(r"\{.*\}", response_text, flags=re.DOTALL)
        if not match:
            return None

        try:
            data = json.loads(match.group(0))
            return data if isinstance(data, dict) else None
        except json.JSONDecodeError:
            return None

    def _to_string_list(self, value: Any) -> list[str]:
        """统一为字符串列表。"""
        if value is None:
            return []
        if isinstance(value, str):
            items = re.split(r"[\n;]+", value)
            return [item.strip(" -\t").strip() for item in items if item.strip()]
        if isinstance(value, list):
            return [str(item).strip() for item in value if str(item).strip()]
        return [str(value).strip()]
