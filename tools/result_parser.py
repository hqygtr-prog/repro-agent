"""实验结果与日志解析工具。"""

from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional


class ResultParserError(Exception):
    """结果解析相关基础异常。"""


class ResultPathNotFoundError(ResultParserError):
    """结果路径不存在。"""


@dataclass
class ParsedMetrics:
    """从日志或结果文件中解析出的指标。"""

    metrics: dict[str, Any] = field(default_factory=dict)
    raw_matches: list[str] = field(default_factory=list)


@dataclass
class LogParseResult:
    """日志解析结果。"""

    has_errors: bool = False
    error_lines: list[str] = field(default_factory=list)
    warning_lines: list[str] = field(default_factory=list)
    metrics: ParsedMetrics = field(default_factory=ParsedMetrics)
    summary: str = ""


METRIC_NAMES = (
    "accuracy",
    "f1",
    "precision",
    "recall",
    "auc",
    "mse",
    "mae",
    "rmse",
    "mape",
    "r2",
    "loss",
)

METRIC_ALIASES = {
    "f1": ("f1", "f1-score", "f1_score"),
    "accuracy": ("accuracy", "acc"),
    "precision": ("precision", "prec"),
    "recall": ("recall", "rec"),
    "auc": ("auc", "auc-roc", "auc-pr", "auroc", "auprc"),
    "mse": ("mse", "mean_squared_error"),
    "mae": ("mae", "mean_absolute_error"),
    "rmse": ("rmse",),
    "mape": ("mape",),
    "r2": ("r2", "r2_score"),
    "loss": ("loss", "train_loss", "val_loss", "test_loss"),
}

RESULT_EXTENSIONS = {".csv", ".json", ".log", ".txt"}

LOG_METRIC_PATTERN = re.compile(
    r"(?P<name>accuracy|acc|f1(?:-score)?|precision|prec|recall|rec|auc(?:-?(?:roc|pr))?|"
    r"mse|mae|rmse|mape|r2(?:_score)?|loss)\s*[:=]\s*"
    r"(?P<value>-?\d+(?:\.\d+)?(?:e[+-]?\d+)?)",
    re.IGNORECASE,
)


class ResultParser:
    """解析实验输出目录、CSV 与日志中的结果指标。"""

    ERROR_KEYWORDS = ("error", "exception", "traceback", "failed")
    WARNING_KEYWORDS = ("warning", "warn")

    def __init__(self, result_path: str | Path | None = None) -> None:
        self.result_path = Path(result_path).expanduser() if result_path is not None else None

    def validate_path(self) -> bool:
        """检查结果路径是否存在。"""
        return self.result_path is not None and self.result_path.exists()

    def _ensure_valid_path(self) -> None:
        """校验路径，不存在时抛出异常。"""
        if self.result_path is None:
            raise ResultPathNotFoundError("Result path is not configured.")
        if not self.result_path.exists():
            raise ResultPathNotFoundError(f"Result path not found: {self.result_path}")

    def find_result_files(self) -> list[str]:
        """查找目录或单文件下的结果文件。"""
        self._ensure_valid_path()
        files: list[Path] = []

        if self.result_path.is_file():
            if self.result_path.suffix.lower() in RESULT_EXTENSIONS:
                files.append(self.result_path)
        else:
            for path in self.result_path.rglob("*"):
                if not path.is_file():
                    continue
                if path.suffix.lower() in RESULT_EXTENSIONS:
                    files.append(path)

        files.sort(key=lambda item: (item.suffix.lower(), item.stat().st_size, str(item)))
        return [path.as_posix() for path in files]

    def parse_csv_results(self) -> list[dict[str, Any]]:
        """解析 CSV 结果文件。"""
        csv_records: list[dict[str, Any]] = []

        for file_path in self.find_result_files():
            path = Path(file_path)
            if path.suffix.lower() != ".csv":
                continue

            try:
                with path.open("r", encoding="utf-8", errors="ignore", newline="") as handle:
                    reader = csv.DictReader(handle)
                    rows = list(reader)
            except OSError:
                continue

            metric_columns = self._detect_metric_columns(reader.fieldnames or [])
            for row_index, row in enumerate(rows):
                metrics = self._extract_metrics_from_mapping(row, metric_columns)
                csv_records.append(
                    {
                        "file_path": path.as_posix(),
                        "row_index": row_index,
                        "raw_row": row,
                        "metrics": metrics,
                    }
                )

        return csv_records

    def parse_log_metrics(self) -> list[dict[str, Any]]:
        """从日志文件中提取指标。"""
        log_metrics: list[dict[str, Any]] = []

        for file_path in self.find_result_files():
            path = Path(file_path)
            if path.suffix.lower() not in {".log", ".txt"}:
                continue

            try:
                text = path.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue

            parsed = self.extract_metrics(text)
            if parsed.metrics or parsed.raw_matches:
                log_metrics.append(
                    {
                        "file_path": path.as_posix(),
                        "metrics": parsed.metrics,
                        "raw_matches": parsed.raw_matches,
                    }
                )

        return log_metrics

    def summarize_metrics(self) -> dict[str, Any]:
        """汇总所有来源的指标。"""
        csv_results = self.parse_csv_results()
        log_metrics = self.parse_log_metrics()
        json_metrics = self._parse_json_results()

        aggregated: dict[str, Any] = {}
        sources: list[dict[str, Any]] = []

        for record in csv_results:
            for metric_name, metric_value in record.get("metrics", {}).items():
                aggregated.setdefault(metric_name, metric_value)
                sources.append(
                    {
                        "metric": metric_name,
                        "value": metric_value,
                        "source_file": record.get("file_path"),
                        "source_type": "csv",
                    }
                )

        for record in log_metrics:
            for metric_name, metric_value in record.get("metrics", {}).items():
                aggregated.setdefault(metric_name, metric_value)
                sources.append(
                    {
                        "metric": metric_name,
                        "value": metric_value,
                        "source_file": record.get("file_path"),
                        "source_type": "log",
                    }
                )

        for record in json_metrics:
            for metric_name, metric_value in record.get("metrics", {}).items():
                aggregated.setdefault(metric_name, metric_value)
                sources.append(
                    {
                        "metric": metric_name,
                        "value": metric_value,
                        "source_file": record.get("file_path"),
                        "source_type": "json",
                    }
                )

        return {
            "result_path": str(self.result_path),
            "metric_count": len(aggregated),
            "metrics": aggregated,
            "metric_sources": sources,
            "csv_results": csv_results,
            "log_metrics": log_metrics,
            "json_metrics": json_metrics,
        }

    def build_summary(self) -> dict[str, Any]:
        """构建完整结果摘要。"""
        result_files = self.find_result_files()
        summary = self.summarize_metrics()
        summary["result_files"] = result_files
        summary["file_count"] = len(result_files)
        summary["has_results"] = bool(summary.get("metrics"))
        return summary

    def save_result_summary(self, output_dir: str | Path) -> Path:
        """保存 result_summary.json。"""
        output_directory = Path(output_dir)
        output_directory.mkdir(parents=True, exist_ok=True)
        output_path = output_directory / "result_summary.json"
        output_path.write_text(
            json.dumps(self.build_summary(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return output_path

    def parse_log_text(self, log_text: str) -> LogParseResult:
        """从日志文本中提取错误、警告与指标线索。"""
        lines = log_text.splitlines()
        errors = [
            line for line in lines
            if any(keyword in line.lower() for keyword in self.ERROR_KEYWORDS)
        ]
        warnings = [
            line for line in lines
            if any(keyword in line.lower() for keyword in self.WARNING_KEYWORDS)
        ]
        parsed_metrics = self.extract_metrics(log_text)
        return LogParseResult(
            has_errors=bool(errors),
            error_lines=errors,
            warning_lines=warnings,
            metrics=parsed_metrics,
            summary=(
                f"Found {len(errors)} error(s), {len(warnings)} warning(s), "
                f"{len(parsed_metrics.metrics)} metric(s)."
            ),
        )

    def parse_log_file(self, log_path: str | Path) -> LogParseResult:
        """从日志文件解析。"""
        path = Path(log_path)
        if not path.is_file():
            raise FileNotFoundError(f"Log file not found: {path}")
        return self.parse_log_text(path.read_text(encoding="utf-8", errors="ignore"))

    def parse_json_result(self, json_path: str | Path) -> dict[str, Any]:
        """读取 JSON 格式的实验结果文件。"""
        path = Path(json_path)
        if not path.is_file():
            raise FileNotFoundError(f"Result file not found: {path}")
        return json.loads(path.read_text(encoding="utf-8"))

    def extract_metrics(self, text: str, patterns: Optional[list[str]] = None) -> ParsedMetrics:
        """从文本中按模式提取指标。"""
        _ = patterns
        metrics: dict[str, Any] = {}
        raw_matches: list[str] = []

        for match in LOG_METRIC_PATTERN.finditer(text):
            normalized_name = self._normalize_metric_name(match.group("name"))
            if not normalized_name:
                continue
            try:
                value = float(match.group("value"))
            except ValueError:
                continue
            metrics[normalized_name] = value
            raw_matches.append(match.group(0))

        return ParsedMetrics(metrics=metrics, raw_matches=raw_matches)

    def to_diagnosis_context(self, parse_result: LogParseResult) -> str:
        """将解析结果转为供日志诊断 Agent 使用的上下文。"""
        return parse_result.summary

    def _parse_json_results(self) -> list[dict[str, Any]]:
        """解析 JSON 结果文件中的指标。"""
        records: list[dict[str, Any]] = []

        for file_path in self.find_result_files():
            path = Path(file_path)
            if path.suffix.lower() != ".json":
                continue

            try:
                payload = json.loads(path.read_text(encoding="utf-8", errors="ignore"))
            except (OSError, json.JSONDecodeError):
                continue

            metrics = self._extract_metrics_from_json(payload)
            if metrics:
                records.append(
                    {
                        "file_path": path.as_posix(),
                        "metrics": metrics,
                        "raw_payload_keys": list(payload.keys()) if isinstance(payload, dict) else [],
                    }
                )

        return records

    def _extract_metrics_from_json(self, payload: Any) -> dict[str, Any]:
        """从 JSON 对象中提取指标。"""
        metrics: dict[str, Any] = {}

        if isinstance(payload, dict):
            if "metrics" in payload and isinstance(payload["metrics"], dict):
                metrics.update(self._normalize_metric_mapping(payload["metrics"]))
            metrics.update(self._normalize_metric_mapping(payload))

        return metrics

    def _detect_metric_columns(self, fieldnames: list[str]) -> dict[str, str]:
        """识别 CSV 列名中的指标字段。"""
        mapping: dict[str, str] = {}
        for column in fieldnames:
            normalized = self._normalize_metric_name(column)
            if normalized:
                mapping[column] = normalized
        return mapping

    def _extract_metrics_from_mapping(
        self,
        row: dict[str, Any],
        metric_columns: dict[str, str],
    ) -> dict[str, Any]:
        """从 CSV 行中提取指标。"""
        metrics: dict[str, Any] = {}
        for column, metric_name in metric_columns.items():
            value = row.get(column)
            if value in (None, ""):
                continue
            parsed_value = self._parse_numeric(value)
            if parsed_value is not None:
                metrics[metric_name] = parsed_value
        return metrics

    def _normalize_metric_mapping(self, mapping: dict[str, Any]) -> dict[str, Any]:
        """标准化字典中的指标键名。"""
        metrics: dict[str, Any] = {}
        for key, value in mapping.items():
            normalized = self._normalize_metric_name(str(key))
            if not normalized:
                continue
            parsed_value = self._parse_numeric(value)
            if parsed_value is not None:
                metrics[normalized] = parsed_value
        return metrics

    def _normalize_metric_name(self, name: str) -> str:
        """将列名或日志指标名归一化。"""
        normalized = name.strip().lower().replace("-", "_")
        for canonical, aliases in METRIC_ALIASES.items():
            alias_set = {alias.lower().replace("-", "_") for alias in aliases}
            if normalized in alias_set or normalized == canonical:
                return canonical
        if normalized in METRIC_NAMES:
            return normalized
        return ""

    def _parse_numeric(self, value: Any) -> Optional[float]:
        """尝试将值解析为浮点数。"""
        if isinstance(value, (int, float)):
            return float(value)
        if isinstance(value, str):
            cleaned = value.strip().replace("%", "")
            try:
                return float(cleaned)
            except ValueError:
                return None
        return None
