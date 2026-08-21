"""本地数据集扫描工具。"""

from __future__ import annotations

import csv
import json
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional


class DatasetScannerError(Exception):
    """数据集扫描相关基础异常。"""


class DatasetPathNotFoundError(DatasetScannerError):
    """数据集路径不存在或不是目录。"""


SUPPORTED_EXTENSIONS = {".csv", ".npy", ".npz", ".txt", ".pkl"}

LABEL_COLUMN_KEYWORDS = ("label", "anomaly", "is_anomaly", "target", "y", "class")
TIME_COLUMN_KEYWORDS = ("time", "timestamp", "date", "datetime", "index")


@dataclass
class DatasetFileRecord:
    """单个数据文件记录。"""

    file_name: str
    relative_path: str
    extension: str
    size_bytes: int


@dataclass
class CSVFileSummary:
    """CSV 文件摘要。"""

    file_name: str
    relative_path: str
    num_rows: int
    num_columns: int
    column_names: list[str]
    possible_label_columns: list[str]
    possible_time_columns: list[str]
    size_bytes: int = 0


@dataclass
class DatasetGroup:
    """数据集分组信息。"""

    group_name: str
    group_type: str
    file_count: int
    sample_files: list[str] = field(default_factory=list)
    notes: str = ""


class DatasetScanner:
    """扫描本地数据集目录，识别文件结构并推荐冒烟测试数据。"""

    SOURCE_PREFIX_PATTERN = re.compile(r"^\d+_([A-Z]+)_id_")

    def __init__(self, dataset_path: str | Path) -> None:
        self.dataset_path = Path(dataset_path).expanduser().resolve()
        self._scanned_files: list[DatasetFileRecord] = []
        self._csv_summaries: list[CSVFileSummary] = []

    def validate_path(self) -> bool:
        """检查数据集路径是否存在且为目录。"""
        return self.dataset_path.is_dir()

    def _ensure_valid_path(self) -> None:
        """校验路径，不合法时抛出异常。"""
        if not self.dataset_path.exists():
            raise DatasetPathNotFoundError(f"Dataset path not found: {self.dataset_path}")
        if not self.dataset_path.is_dir():
            raise DatasetPathNotFoundError(f"Dataset path is not a directory: {self.dataset_path}")

    def scan_dataset_files(self) -> list[DatasetFileRecord]:
        """递归扫描支持的数据文件。"""
        self._ensure_valid_path()
        records: list[DatasetFileRecord] = []

        for file_path in self.dataset_path.rglob("*"):
            if not file_path.is_file():
                continue
            if any(part.startswith(".") for part in file_path.parts):
                continue

            extension = file_path.suffix.lower()
            if extension not in SUPPORTED_EXTENSIONS:
                continue

            records.append(
                DatasetFileRecord(
                    file_name=file_path.name,
                    relative_path=file_path.relative_to(self.dataset_path).as_posix(),
                    extension=extension,
                    size_bytes=file_path.stat().st_size,
                )
            )

        records.sort(key=lambda item: item.relative_path)
        self._scanned_files = records
        return records

    def summarize_csv_files(self, max_files: int = 20) -> list[CSVFileSummary]:
        """读取 CSV 前几行并生成摘要，优先处理较小文件。"""
        if not self._scanned_files:
            self.scan_dataset_files()

        csv_files = [record for record in self._scanned_files if record.extension == ".csv"]
        csv_files.sort(key=lambda item: (item.size_bytes, item.relative_path))
        selected_files = csv_files[:max_files]

        summaries: list[CSVFileSummary] = []
        for record in selected_files:
            file_path = self.dataset_path / record.relative_path
            summaries.append(self._summarize_single_csv(file_path, record))

        self._csv_summaries = summaries
        return summaries

    def infer_dataset_groups(self) -> list[dict[str, Any]]:
        """根据文件夹名称、文件名前缀和 id 编号粗略分组。"""
        if not self._scanned_files:
            self.scan_dataset_files()

        folder_groups: dict[str, list[str]] = defaultdict(list)
        source_groups: dict[str, list[str]] = defaultdict(list)

        for record in self._scanned_files:
            relative = Path(record.relative_path)
            if len(relative.parts) > 1:
                folder_groups[relative.parts[0]].append(record.relative_path)
            else:
                folder_groups["root"].append(record.relative_path)

            source_match = self.SOURCE_PREFIX_PATTERN.match(record.file_name)
            if source_match:
                source_groups[source_match.group(1)].append(record.relative_path)

        groups: list[dict[str, Any]] = []

        for group_name, files in sorted(folder_groups.items()):
            groups.append(
                {
                    "group_name": group_name,
                    "group_type": "folder",
                    "file_count": len(files),
                    "sample_files": files[:5],
                    "notes": f"Files under subfolder '{group_name}'.",
                }
            )

        for group_name, files in sorted(source_groups.items()):
            groups.append(
                {
                    "group_name": group_name,
                    "group_type": "filename_prefix",
                    "file_count": len(files),
                    "sample_files": files[:5],
                    "notes": f"Files with source prefix '{group_name}' in filename.",
                }
            )

        return groups

    def select_smoke_test_file(self) -> Optional[dict[str, Any]]:
        """选择最适合冒烟测试的数据文件。"""
        if not self._csv_summaries:
            self.summarize_csv_files(max_files=50)

        if not self._csv_summaries:
            return None

        best_summary = max(self._csv_summaries, key=self._score_smoke_test_candidate)
        return {
            "file_name": best_summary.file_name,
            "relative_path": best_summary.relative_path,
            "num_rows": best_summary.num_rows,
            "num_columns": best_summary.num_columns,
            "column_names": best_summary.column_names,
            "possible_label_columns": best_summary.possible_label_columns,
            "possible_time_columns": best_summary.possible_time_columns,
            "size_bytes": best_summary.size_bytes,
            "selection_reason": self._build_selection_reason(best_summary),
        }

    def build_summary(self, max_csv_files: int = 20, max_listed_files: int | None = None) -> dict[str, Any]:
        """构建完整数据集摘要。"""
        files = self.scan_dataset_files()
        csv_summaries = self.summarize_csv_files(max_files=max_csv_files)
        groups = self.infer_dataset_groups()
        smoke_test_file = self.select_smoke_test_file()

        extension_counts: dict[str, int] = defaultdict(int)
        total_size_bytes = 0
        for record in files:
            extension_counts[record.extension] += 1
            total_size_bytes += record.size_bytes

        listed_limit = max_listed_files if max_listed_files is not None else len(files)
        listed_limit = max(0, listed_limit)
        listed_records = files[:listed_limit] if listed_limit else []

        summary: dict[str, Any] = {
            "dataset_path": str(self.dataset_path),
            "dataset_name": self.dataset_path.name,
            "total_files": len(files),
            "total_size_bytes": total_size_bytes,
            "file_type_counts": dict(sorted(extension_counts.items())),
            "scanned_files": [
                {
                    "file_name": record.file_name,
                    "relative_path": record.relative_path,
                    "extension": record.extension,
                    "size_bytes": record.size_bytes,
                }
                for record in listed_records
            ],
            "csv_summaries": [
                {
                    "file_name": summary.file_name,
                    "relative_path": summary.relative_path,
                    "num_rows": summary.num_rows,
                    "num_columns": summary.num_columns,
                    "column_names": summary.column_names,
                    "possible_label_columns": summary.possible_label_columns,
                    "possible_time_columns": summary.possible_time_columns,
                    "size_bytes": summary.size_bytes,
                }
                for summary in csv_summaries
            ],
            "dataset_groups": groups,
            "recommended_smoke_test_file": smoke_test_file,
        }
        if len(files) > len(listed_records):
            summary["scanned_files_truncated"] = True
            summary["scanned_files_total"] = len(files)
            summary["scanned_files_note"] = (
                f"Only first {len(listed_records)} of {len(files)} files are listed. "
                "See total_files and dataset_groups for full coverage."
            )
        return summary

    def save_dataset_summary(
        self,
        output_dir: str | Path,
        max_csv_files: int = 20,
        max_listed_files: int | None = None,
    ) -> Path:
        """保存 dataset_summary.json。"""
        output_directory = Path(output_dir)
        output_directory.mkdir(parents=True, exist_ok=True)
        summary = self.build_summary(
            max_csv_files=max_csv_files,
            max_listed_files=max_listed_files,
        )
        output_path = output_directory / "dataset_summary.json"
        output_path.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return output_path

    def _summarize_single_csv(
        self,
        file_path: Path,
        record: DatasetFileRecord,
    ) -> CSVFileSummary:
        """读取单个 CSV 并生成摘要。"""
        column_names: list[str] = []
        preview_rows: list[list[str]] = []

        try:
            with file_path.open("r", encoding="utf-8", errors="ignore", newline="") as handle:
                reader = csv.reader(handle)
                for row_index, row in enumerate(reader):
                    if row_index == 0:
                        column_names = [cell.strip() for cell in row]
                        continue
                    if row:
                        preview_rows.append(row)
                    if row_index >= 5:
                        break
        except OSError as exc:
            raise DatasetScannerError(f"Failed to read CSV: {file_path}. Reason: {exc}") from exc

        num_rows = self._count_csv_rows(file_path)
        possible_label_columns = self._detect_columns(column_names, LABEL_COLUMN_KEYWORDS)
        possible_time_columns = self._detect_columns(column_names, TIME_COLUMN_KEYWORDS)

        return CSVFileSummary(
            file_name=record.file_name,
            relative_path=record.relative_path,
            num_rows=num_rows,
            num_columns=len(column_names),
            column_names=column_names,
            possible_label_columns=possible_label_columns,
            possible_time_columns=possible_time_columns,
            size_bytes=record.size_bytes,
        )

    def _count_csv_rows(self, file_path: Path) -> int:
        """统计 CSV 行数（不含表头）。"""
        try:
            with file_path.open("r", encoding="utf-8", errors="ignore") as handle:
                line_count = sum(1 for _ in handle)
            return max(line_count - 1, 0)
        except OSError:
            return 0

    def _detect_columns(self, column_names: list[str], keywords: tuple[str, ...]) -> list[str]:
        """根据列名关键词识别候选列。"""
        matched: list[str] = []
        for column in column_names:
            normalized = column.strip().lower()
            if any(keyword in normalized for keyword in keywords):
                matched.append(column)
        return matched

    def _score_smoke_test_candidate(self, summary: CSVFileSummary) -> float:
        """为冒烟测试候选文件打分，分数越高越优先。"""
        score = 0.0

        if summary.possible_label_columns:
            score += 50
        if summary.num_columns >= 2:
            score += 10
        if summary.num_rows > 0:
            score += 5

        if summary.num_rows <= 800:
            score += 25
        elif summary.num_rows <= 2000:
            score += 10
        else:
            score -= min(summary.num_rows / 5000, 20)

        if summary.size_bytes <= 100_000:
            score += 20
        elif summary.size_bytes <= 500_000:
            score += 10
        else:
            score -= min(summary.size_bytes / 1_000_000, 15)

        filename_lower = summary.file_name.lower()
        if "tr_500" in filename_lower or "_500_" in filename_lower:
            score += 15
        if summary.possible_time_columns:
            score += 5

        return score

    def _build_selection_reason(self, summary: CSVFileSummary) -> str:
        """生成冒烟测试文件选择理由。"""
        reasons: list[str] = []
        if summary.possible_label_columns:
            reasons.append(f"contains label columns {summary.possible_label_columns}")
        if summary.num_rows <= 800:
            reasons.append(f"relatively small row count ({summary.num_rows})")
        if summary.size_bytes <= 100_000:
            reasons.append(f"small file size ({summary.size_bytes} bytes)")
        if summary.num_columns >= 2:
            reasons.append("clear tabular format")
        if not reasons:
            reasons.append("best available candidate among scanned CSV files")
        return "; ".join(reasons)
