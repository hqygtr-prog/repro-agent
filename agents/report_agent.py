"""复现报告生成 Agent。"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from config.settings import Settings, get_settings
from tools.result_parser import ResultParser, ResultPathNotFoundError


@dataclass
class ReproductionReport:
    """复现报告产物。"""

    markdown: str
    latex_table: str
    result_summary: dict[str, Any]
    markdown_path: str = ""
    latex_path: str = ""
    result_summary_path: str = ""


class ReportAgent:
    """汇总各阶段结果，生成最终复现报告。"""

    PROMPT_FILE = "report_generation_prompt.txt"

    REPRODUCTION_STATUSES = (
        "reproduced",
        "partially_reproduced",
        "failed",
    )

    def __init__(
        self,
        llm_client: Optional[Any] = None,
        settings: Optional[Settings] = None,
    ) -> None:
        self.llm_client = llm_client
        self.settings = settings or get_settings()

    def load_json(self, path: str | Path) -> dict[str, Any]:
        """加载 JSON 文件。"""
        json_path = Path(path)
        if not json_path.is_file():
            raise FileNotFoundError(f"JSON file not found: {json_path}")
        data = json.loads(json_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"JSON root must be an object: {json_path}")
        if "structured" in data and isinstance(data["structured"], dict):
            return dict(data["structured"])
        return data

    def build_report_context(
        self,
        paper_summary: dict[str, Any],
        repo_analysis: dict[str, Any],
        consistency_report: dict[str, Any],
        experiment_plan: dict[str, Any],
        result_summary: dict[str, Any],
        log_diagnosis: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        """整合报告生成所需的全部上下文。"""
        log_diagnosis = log_diagnosis or {}
        reproduction_status = self._determine_reproduction_status(
            result_summary,
            log_diagnosis,
            experiment_plan,
        )
        paper_metrics = self._to_string_list(paper_summary.get("metrics", []))
        observed_metrics = result_summary.get("metrics", {})

        return {
            "paper_summary": paper_summary,
            "repo_analysis": repo_analysis,
            "consistency_report": consistency_report,
            "experiment_plan": experiment_plan,
            "result_summary": result_summary,
            "log_diagnosis": log_diagnosis,
            "reproduction_status": reproduction_status,
            "paper_metrics": paper_metrics,
            "observed_metrics": observed_metrics,
            "metric_gap_analysis": self._analyze_metric_gaps(paper_metrics, observed_metrics),
            "smoke_test_summary": self._summarize_smoke_test(experiment_plan, log_diagnosis),
            "main_experiment_summary": self._summarize_main_experiment(
                experiment_plan,
                result_summary,
            ),
        }

    def generate_markdown_report(self, context: dict[str, Any]) -> str:
        """生成 Markdown 复现报告。"""
        if self.llm_client is not None:
            prompt = self._build_prompt(context)
            llm_report = self._invoke_llm(prompt)
            if llm_report.strip():
                return llm_report.strip()

        return self._generate_markdown_with_rules(context)

    def generate_latex_table(self, result_summary: dict[str, Any]) -> str:
        """根据结果摘要生成 LaTeX 表格草稿。"""
        metrics = result_summary.get("metrics", {})
        if not metrics:
            return "\n".join(
                [
                    "% No metrics detected in result files.",
                    "\\begin{table}[ht]",
                    "\\centering",
                    "\\caption{Reproduction Metrics (No Results Detected)}",
                    "\\begin{tabular}{lc}",
                    "\\hline",
                    "Metric & Value \\\\",
                    "\\hline",
                    "N/A & N/A \\\\",
                    "\\hline",
                    "\\end{tabular}",
                    "\\end{table}",
                ]
            )

        lines = [
            "\\begin{table}[ht]",
            "\\centering",
            "\\caption{Reproduction Metrics}",
            "\\begin{tabular}{lc}",
            "\\hline",
            "Metric & Value \\\\",
            "\\hline",
        ]
        for metric_name, metric_value in sorted(metrics.items()):
            formatted_value = self._format_metric_value(metric_value)
            lines.append(f"{self._latex_escape(metric_name)} & {formatted_value} \\\\")
        lines.extend(["\\hline", "\\end{tabular}", "\\end{table}"])
        return "\n".join(lines)

    def save_report(self, report: ReproductionReport, output_dir: str | Path) -> dict[str, str]:
        """保存报告相关文件。"""
        output_directory = Path(output_dir)
        output_directory.mkdir(parents=True, exist_ok=True)

        markdown_path = output_directory / "reproduction_report.md"
        latex_path = output_directory / "metrics_table.tex"
        summary_path = output_directory / "result_summary.json"

        markdown_path.write_text(report.markdown, encoding="utf-8")
        latex_path.write_text(report.latex_table, encoding="utf-8")
        summary_path.write_text(
            json.dumps(report.result_summary, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        report.markdown_path = str(markdown_path)
        report.latex_path = str(latex_path)
        report.result_summary_path = str(summary_path)

        return {
            "markdown_path": str(markdown_path),
            "latex_path": str(latex_path),
            "result_summary_path": str(summary_path),
        }

    def process_report(
        self,
        result_path: str | Path,
        paper_summary_path: Optional[str | Path] = None,
        repo_analysis_path: Optional[str | Path] = None,
        consistency_report_path: Optional[str | Path] = None,
        experiment_plan_path: Optional[str | Path] = None,
        log_diagnosis_path: Optional[str | Path] = None,
        output_dir: Optional[str | Path] = None,
    ) -> dict[str, Any]:
        """从结果路径与前阶段 JSON 生成完整报告。"""
        parser = ResultParser(result_path)
        result_summary = parser.build_summary()

        paper_summary = self._load_optional_json(paper_summary_path)
        repo_analysis = self._load_optional_json(repo_analysis_path)
        consistency_report = self._load_optional_json(consistency_report_path)
        experiment_plan = self._load_optional_json(experiment_plan_path)
        log_diagnosis = self._load_optional_json(log_diagnosis_path)

        context = self.build_report_context(
            paper_summary,
            repo_analysis,
            consistency_report,
            experiment_plan,
            result_summary,
            log_diagnosis,
        )

        markdown = self.generate_markdown_report(context)
        latex_table = self.generate_latex_table(result_summary)
        report = ReproductionReport(
            markdown=markdown,
            latex_table=latex_table,
            result_summary=result_summary,
        )

        target_dir = Path(output_dir) if output_dir else self.settings.reports_dir
        paths = self.save_report(report, target_dir)

        return {
            "report": report,
            "context": context,
            "paths": paths,
            "reproduction_status": context["reproduction_status"],
        }

    def run(
        self,
        paper_summary: dict[str, Any],
        repo_analysis: dict[str, Any],
        consistency_report: dict[str, Any],
        experiment_plan: dict[str, Any],
        result_summary: dict[str, Any],
        log_diagnosis: Optional[dict[str, Any]] = None,
        output_dir: Optional[str | Path] = None,
    ) -> ReproductionReport:
        """执行完整报告生成流程。"""
        context = self.build_report_context(
            paper_summary,
            repo_analysis,
            consistency_report,
            experiment_plan,
            result_summary,
            log_diagnosis,
        )
        markdown = self.generate_markdown_report(context)
        latex_table = self.generate_latex_table(result_summary)
        report = ReproductionReport(
            markdown=markdown,
            latex_table=latex_table,
            result_summary=result_summary,
        )
        self.save_report(report, output_dir or self.settings.reports_dir)
        return report

    def _generate_markdown_with_rules(self, context: dict[str, Any]) -> str:
        """无 LLM 时使用规则生成 Markdown 报告。"""
        paper = context["paper_summary"]
        repo = context["repo_analysis"]
        consistency = context["consistency_report"]
        plan = context["experiment_plan"]
        result = context["result_summary"]
        diagnosis = context["log_diagnosis"]
        status = context["reproduction_status"]
        metric_gaps = context["metric_gap_analysis"]

        lines = [
            "# ReproAgent 最小主实验复现报告",
            "",
            "## 1. 复现结论",
            f"- **复现状态**: `{status}`",
            f"- **说明**: {self._status_description(status)}",
            "",
            "## 2. 论文与方法信息",
            f"- **论文标题**: {paper.get('paper_title', 'N/A')}",
            f"- **任务类型**: {paper.get('task_type', 'N/A')}",
            f"- **方法名称**: {paper.get('method_name', 'N/A')}",
            f"- **论文数据集**: {', '.join(self._to_string_list(paper.get('datasets', []))) or 'N/A'}",
            f"- **论文指标**: {', '.join(context.get('paper_metrics', [])) or 'N/A'}",
            "",
            "## 3. Repo 与数据集信息",
            f"- **Repo 名称**: {repo.get('repo_name', 'N/A')}",
            f"- **主入口**: {repo.get('likely_main_entry', 'N/A')}",
            f"- **依赖文件**: {', '.join(repo.get('dependency_files', [])) or 'N/A'}",
            f"- **结果路径**: {result.get('result_path', 'N/A')}",
            f"- **检测到结果文件数**: {result.get('file_count', 0)}",
            "",
            "## 4. 最小复现范围说明",
            plan.get(
                "reproduction_scope",
                consistency.get(
                    "reproduction_target",
                    paper.get("reproduction_target", "Minimal main experiment only."),
                ),
            ),
            "",
            "## 5. 冒烟测试结果",
            context.get("smoke_test_summary", "No smoke test information available."),
            "",
            "## 6. 主实验结果",
            context.get("main_experiment_summary", "No main experiment results detected."),
            "",
            "### 6.1 解析到的指标",
        ]

        metrics = result.get("metrics", {})
        if metrics:
            for name, value in sorted(metrics.items()):
                lines.append(f"- **{name}**: {self._format_metric_value(value)}")
        else:
            lines.append("- 未从结果目录中解析到数值型指标。")

        lines.extend(
            [
                "",
                "## 7. 与原论文实验目标的差异",
            ]
        )
        if metric_gaps:
            for gap in metric_gaps:
                lines.append(f"- {gap}")
        else:
            lines.append("- 当前缺少足够结果，无法与论文原始数值进行可靠对比。")

        lines.extend(
            [
                "",
                "## 8. 错误诊断",
                f"- **日志状态**: {diagnosis.get('status', 'unknown')}",
                f"- **错误类型**: {diagnosis.get('error_type', 'unknown')}",
                f"- **摘要**: {diagnosis.get('summary', 'No log diagnosis available.')}",
            ]
        )
        for suggestion in diagnosis.get("minimal_fix_steps", [])[:5]:
            lines.append(f"- 建议: {suggestion}")

        lines.extend(
            [
                "",
                "## 9. 当前复现限制",
                "- 当前版本仅覆盖最小主实验，不包含完整 benchmark sweep。",
                "- 报告基于本地静态扫描、计划文件与结果目录自动生成。",
                f"- 一致性状态: `{consistency.get('overall_status', 'unknown')}`",
            ]
        )
        for warning in plan.get("risk_warnings", [])[:5]:
            lines.append(f"- {warning}")

        lines.extend(
            [
                "",
                "## 10. 下一步建议",
            ]
        )
        for step in self._next_steps(status, diagnosis, result):
            lines.append(f"- {step}")

        return "\n".join(lines)

    def _determine_reproduction_status(
        self,
        result_summary: dict[str, Any],
        log_diagnosis: dict[str, Any],
        experiment_plan: dict[str, Any],
    ) -> str:
        """判定复现状态。"""
        log_status = log_diagnosis.get("status", "")
        has_metrics = bool(result_summary.get("metrics"))
        command_status = log_diagnosis.get("command_ref", {}).get("status", "")

        if log_status == "failed" or command_status in {"failed", "rejected", "timeout"}:
            return "failed"
        if has_metrics and log_status in {"success", ""}:
            return "reproduced"
        if has_metrics or log_status == "partial" or experiment_plan:
            return "partially_reproduced"
        return "failed"

    def _analyze_metric_gaps(
        self,
        paper_metrics: list[str],
        observed_metrics: dict[str, Any],
    ) -> list[str]:
        """分析与论文目标的指标差异。"""
        gaps: list[str] = []
        if not paper_metrics:
            gaps.append("Paper summary did not specify target metrics for direct comparison.")
            return gaps

        observed_keys = {key.lower() for key in observed_metrics.keys()}
        for metric in paper_metrics:
            normalized = metric.lower().replace("-", "_")
            aliases = {normalized, normalized.replace("_", "")}
            if normalized.startswith("f1"):
                aliases.add("f1")
            if not any(alias in observed_keys for alias in aliases):
                gaps.append(f"Paper metric '{metric}' was not found in parsed reproduction outputs.")

        if observed_metrics and not gaps:
            gaps.append(
                "Some paper metrics were detected locally, but numeric comparison against original paper tables was not performed."
            )
        elif not observed_metrics:
            gaps.append("No parsed metrics available; reproduction cannot be compared against paper results yet.")

        return gaps

    def _summarize_smoke_test(
        self,
        experiment_plan: dict[str, Any],
        log_diagnosis: dict[str, Any],
    ) -> str:
        """总结冒烟测试情况。"""
        smoke = experiment_plan.get("smoke_test", {})
        selected = smoke.get("selected_file", {})
        command_ref = log_diagnosis.get("command_ref", {})
        if not smoke and not command_ref:
            return "No smoke test plan or execution record found."

        parts = []
        if selected:
            parts.append(
                f"Planned smoke test file: `{selected.get('relative_path', selected.get('file_name', 'N/A'))}`."
            )
        if command_ref.get("command"):
            parts.append(
                f"Executed command: `{command_ref.get('command')}` with status `{command_ref.get('status', 'unknown')}`."
            )
        if log_diagnosis.get("summary"):
            parts.append(log_diagnosis["summary"])
        return " ".join(parts)

    def _summarize_main_experiment(
        self,
        experiment_plan: dict[str, Any],
        result_summary: dict[str, Any],
    ) -> str:
        """总结主实验结果。"""
        main_exp = experiment_plan.get("main_experiments", {})
        dataset = main_exp.get("dataset", "N/A")
        metrics = result_summary.get("metrics", {})
        if metrics:
            metric_text = ", ".join(
                f"{name}={self._format_metric_value(value)}"
                for name, value in sorted(metrics.items())
            )
            return f"Main experiment target dataset: `{dataset}`. Parsed metrics: {metric_text}."
        return (
            f"Main experiment target dataset: `{dataset}`. "
            "No metric values were parsed from the provided result path."
        )

    def _next_steps(
        self,
        status: str,
        log_diagnosis: dict[str, Any],
        result_summary: dict[str, Any],
    ) -> list[str]:
        """生成下一步建议。"""
        if status == "reproduced":
            return [
                "Archive the current result files and compare key metrics against the paper table manually.",
                "If gaps remain, rerun only the missing dataset or metric configuration.",
                "Attach `metrics_table.tex` to your experiment notes or README.",
            ]
        if status == "partially_reproduced":
            steps = [
                "Review parsed metrics and confirm they correspond to the intended main experiment.",
                "If metrics are missing, rerun the main experiment command and regenerate the report.",
            ]
            steps.extend(log_diagnosis.get("minimal_fix_steps", [])[:2])
            return steps
        steps = log_diagnosis.get("minimal_fix_steps", []) or [
            "Fix the latest execution error and rerun the smoke test command.",
            "Regenerate experiment_plan.json if the repo command format changed.",
        ]
        if not result_summary.get("metrics"):
            steps.append("Ensure result CSV/log files are exported to the selected result_path.")
        return steps[:5]

    def _status_description(self, status: str) -> str:
        """返回复现状态说明。"""
        mapping = {
            "reproduced": "关键流程已运行且检测到结果指标，但仍需与论文原始表格人工核对。",
            "partially_reproduced": "部分步骤或指标已得到，尚未形成完整、可对照的主实验复现。",
            "failed": "执行失败或未解析到有效结果，当前不能认定为成功复现。",
        }
        return mapping.get(status, "Status unknown.")

    def _format_metric_value(self, value: Any) -> str:
        """格式化指标值。"""
        if isinstance(value, float):
            return f"{value:.6g}"
        return str(value)

    def _latex_escape(self, text: str) -> str:
        """转义 LaTeX 特殊字符。"""
        replacements = {
            "_": r"\_",
            "%": r"\%",
            "&": r"\&",
        }
        escaped = text
        for key, replacement in replacements.items():
            escaped = escaped.replace(key, replacement)
        return escaped

    def _load_optional_json(self, path: Optional[str | Path]) -> dict[str, Any]:
        """可选加载 JSON。"""
        if not path:
            return {}
        json_path = Path(path)
        if not json_path.is_file():
            return {}
        return self.load_json(json_path)

    def _build_prompt(self, context: dict[str, Any]) -> str:
        """构造 LLM 报告提示词。"""
        template = self.settings.load_prompt(self.PROMPT_FILE)
        return (
            template.replace("{paper_summary}", json.dumps(context["paper_summary"], ensure_ascii=False, indent=2))
            .replace("{repo_analysis}", json.dumps(context["repo_analysis"], ensure_ascii=False, indent=2))
            .replace("{consistency_report}", json.dumps(context["consistency_report"], ensure_ascii=False, indent=2))
            .replace("{experiment_plan}", json.dumps(context["experiment_plan"], ensure_ascii=False, indent=2))
            .replace("{result_summary}", json.dumps(context["result_summary"], ensure_ascii=False, indent=2))
            .replace("{log_diagnosis}", json.dumps(context["log_diagnosis"], ensure_ascii=False, indent=2))
            .replace("{reproduction_status}", context["reproduction_status"])
        )

    def _invoke_llm(self, prompt: str) -> str:
        """兼容多种 LLM 客户端调用方式。"""
        client = self.llm_client
        if client is None:
            return ""

        for attr in ("generate", "complete", "chat", "invoke"):
            method = getattr(client, attr, None)
            if callable(method):
                result = method(prompt)
                return result if isinstance(result, str) else str(result)

        if callable(client):
            result = client(prompt)
            return result if isinstance(result, str) else str(result)

        return ""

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
