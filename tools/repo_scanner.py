"""代码仓库结构扫描工具。"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, Optional


class RepoScannerError(Exception):
    """仓库扫描相关基础异常。"""


class RepoPathNotFoundError(RepoScannerError):
    """仓库路径不存在或不是目录。"""


@dataclass
class RepoFileInfo:
    """单个文件/目录信息。"""

    relative_path: str
    is_dir: bool
    size_bytes: int = 0
    depth: int = 0


@dataclass
class RepoScanSummary:
    """仓库扫描汇总结果。"""

    repo_path: str
    repo_name: str
    file_tree: list[RepoFileInfo] = field(default_factory=list)
    total_files: int = 0
    total_dirs: int = 0
    dependency_files: list[str] = field(default_factory=list)
    readme_files: list[str] = field(default_factory=list)
    config_files: list[str] = field(default_factory=list)
    candidate_entry_scripts: list[str] = field(default_factory=list)
    dataset_related_files: list[str] = field(default_factory=list)
    model_related_files: list[str] = field(default_factory=list)
    train_eval_scripts: list[str] = field(default_factory=list)
    python_files: list[str] = field(default_factory=list)
    readme_preview: str = ""


class RepoScanner:
    """扫描本地代码仓库结构，识别复现相关文件。"""

    IGNORE_DIRS = {
        ".git",
        "__pycache__",
        ".venv",
        "venv",
        "node_modules",
        ".idea",
        ".vscode",
        "dist",
        "build",
        ".pytest_cache",
        ".mypy_cache",
    }

    DEPENDENCY_FILENAMES = {
        "requirements.txt",
        "environment.yml",
        "pyproject.toml",
        "setup.py",
    }

    README_FILENAMES = {
        "readme.md",
        "readme.rst",
        "readme.txt",
    }

    CONFIG_EXTENSIONS = {".yaml", ".yml", ".json", ".toml", ".ini"}

    ENTRY_SCRIPT_NAMES = {
        "main.py",
        "train.py",
        "run.py",
        "test.py",
        "eval.py",
    }

    DATASET_KEYWORDS = ("data", "dataset", "dataloader", "loader")
    MODEL_KEYWORDS = ("model", "network", "net", "architecture")
    TRAIN_EVAL_KEYWORDS = ("train", "test", "eval", "experiment")

    CODE_LIKE_EXTENSIONS = {
        ".py", ".sh", ".yaml", ".yml", ".json", ".toml", ".ini", ".txt", ".md", ".cfg", ".conf",
    }

    def __init__(self, repo_path: str | Path) -> None:
        self.repo_path = Path(repo_path).expanduser().resolve()

    def validate_path(self) -> bool:
        """检查仓库路径是否存在且为目录。"""
        return self.repo_path.is_dir()

    def _ensure_valid_path(self) -> None:
        """校验路径，不合法时抛出异常。"""
        if not self.repo_path.exists():
            raise RepoPathNotFoundError(f"Repository path not found: {self.repo_path}")
        if not self.repo_path.is_dir():
            raise RepoPathNotFoundError(f"Repository path is not a directory: {self.repo_path}")

    def _iter_entries(self, max_depth: Optional[int] = None) -> Iterator[tuple[Path, int]]:
        """递归遍历仓库内文件与目录。"""
        self._ensure_valid_path()

        for root, dirnames, filenames in os.walk(self.repo_path):
            root_path = Path(root)
            depth = len(root_path.relative_to(self.repo_path).parts)

            if max_depth is not None and depth > max_depth:
                dirnames[:] = []
                continue

            dirnames[:] = sorted(
                name for name in dirnames
                if name not in self.IGNORE_DIRS and not name.startswith(".")
            )

            yield root_path, depth

            if max_depth is not None and depth >= max_depth:
                dirnames[:] = []
                continue

            for filename in sorted(filenames):
                if filename.startswith("."):
                    continue
                file_path = root_path / filename
                file_depth = len(file_path.relative_to(self.repo_path).parts) - 1
                if max_depth is None or file_depth <= max_depth:
                    yield file_path, file_depth

    def _relative_path(self, path: Path) -> str:
        """转换为 POSIX 风格相对路径。"""
        return path.relative_to(self.repo_path).as_posix()

    def scan_tree(self, max_depth: int = 4) -> list[RepoFileInfo]:
        """扫描目录树并返回文件/目录列表。"""
        if max_depth < 0:
            raise ValueError("max_depth must be non-negative.")

        tree: list[RepoFileInfo] = []
        seen_dirs: set[str] = set()

        for path, depth in self._iter_entries(max_depth=max_depth):
            relative = self._relative_path(path)
            if path == self.repo_path:
                continue

            if path.is_dir():
                if relative not in seen_dirs:
                    tree.append(
                        RepoFileInfo(
                            relative_path=relative,
                            is_dir=True,
                            depth=depth,
                        )
                    )
                    seen_dirs.add(relative)
            else:
                tree.append(
                    RepoFileInfo(
                        relative_path=relative,
                        is_dir=False,
                        size_bytes=path.stat().st_size,
                        depth=depth,
                    )
                )

        return tree

    def _collect_files(self, max_depth: Optional[int] = None) -> list[Path]:
        """收集仓库内所有文件路径。"""
        files: list[Path] = []
        for path, _depth in self._iter_entries(max_depth=max_depth):
            if path.is_file():
                files.append(path)
        return files

    def find_dependency_files(self, max_depth: Optional[int] = None) -> list[str]:
        """查找依赖声明文件。"""
        matches: list[str] = []
        for file_path in self._collect_files(max_depth=max_depth):
            if file_path.name in self.DEPENDENCY_FILENAMES:
                matches.append(self._relative_path(file_path))
        return sorted(matches)

    def find_readme_files(self, max_depth: Optional[int] = None) -> list[str]:
        """查找 README 文件。"""
        matches: list[str] = []
        for file_path in self._collect_files(max_depth=max_depth):
            if file_path.name.lower() in self.README_FILENAMES:
                matches.append(self._relative_path(file_path))
        return sorted(matches)

    def find_config_files(self, max_depth: Optional[int] = None) -> list[str]:
        """查找配置文件（按扩展名识别）。"""
        matches: list[str] = []
        for file_path in self._collect_files(max_depth=max_depth):
            if file_path.suffix.lower() in self.CONFIG_EXTENSIONS:
                matches.append(self._relative_path(file_path))
        return sorted(matches)

    def find_candidate_entry_scripts(self, max_depth: Optional[int] = None) -> list[str]:
        """查找候选入口脚本。"""
        matches: list[str] = []
        for file_path in self._collect_files(max_depth=max_depth):
            relative = self._relative_path(file_path)
            if file_path.name in self.ENTRY_SCRIPT_NAMES:
                matches.append(relative)
                continue
            if file_path.suffix.lower() == ".py" and relative.startswith("scripts/"):
                matches.append(relative)
        return sorted(set(matches))

    def _is_code_like_file(self, file_path: Path) -> bool:
        """判断文件是否可能为代码或配置，避免匹配图片等资源文件。"""
        return file_path.suffix.lower() in self.CODE_LIKE_EXTENSIONS

    def find_dataset_related_files(self, max_depth: Optional[int] = None) -> list[str]:
        """查找与数据集/数据加载相关的文件。"""
        matches: list[str] = []
        for file_path in self._collect_files(max_depth=max_depth):
            if not self._is_code_like_file(file_path):
                continue
            stem = file_path.stem.lower()
            if any(keyword in stem for keyword in self.DATASET_KEYWORDS):
                matches.append(self._relative_path(file_path))
        return sorted(matches)

    def find_model_related_files(self, max_depth: Optional[int] = None) -> list[str]:
        """查找与模型定义相关的文件。"""
        matches: list[str] = []
        for file_path in self._collect_files(max_depth=max_depth):
            if not self._is_code_like_file(file_path):
                continue
            stem = file_path.stem.lower()
            if any(keyword in stem for keyword in self.MODEL_KEYWORDS):
                matches.append(self._relative_path(file_path))
        return sorted(matches)

    def find_train_eval_scripts(self, max_depth: Optional[int] = None) -> list[str]:
        """查找训练/评估相关脚本。"""
        matches: list[str] = []
        for file_path in self._collect_files(max_depth=max_depth):
            if file_path.suffix.lower() != ".py":
                continue
            stem = file_path.stem.lower()
            if any(keyword in stem for keyword in self.TRAIN_EVAL_KEYWORDS):
                matches.append(self._relative_path(file_path))
        return sorted(matches)

    def read_readme_preview(self, max_chars: int = 2000) -> str:
        """读取首个 README 文件的内容预览。"""
        readme_files = self.find_readme_files()
        if not readme_files:
            return ""

        readme_path = self.repo_path / readme_files[0]
        try:
            content = readme_path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            return ""

        if len(content) <= max_chars:
            return content
        return content[:max_chars] + "\n\n[... truncated ...]"

    def summarize_repo(self, max_depth: int = 4) -> RepoScanSummary:
        """汇总仓库扫描结果。"""
        self._ensure_valid_path()

        file_tree = self.scan_tree(max_depth=max_depth)
        dependency_files = self.find_dependency_files()
        readme_files = self.find_readme_files()
        config_files = self.find_config_files()
        candidate_entry_scripts = self.find_candidate_entry_scripts()
        dataset_related_files = self.find_dataset_related_files()
        model_related_files = self.find_model_related_files()
        train_eval_scripts = self.find_train_eval_scripts()
        python_files = sorted(
            self._relative_path(path)
            for path in self._collect_files()
            if path.suffix.lower() == ".py"
        )

        return RepoScanSummary(
            repo_path=str(self.repo_path),
            repo_name=self.repo_path.name,
            file_tree=file_tree,
            total_files=sum(1 for item in file_tree if not item.is_dir),
            total_dirs=sum(1 for item in file_tree if item.is_dir),
            dependency_files=dependency_files,
            readme_files=readme_files,
            config_files=config_files,
            candidate_entry_scripts=candidate_entry_scripts,
            dataset_related_files=dataset_related_files,
            model_related_files=model_related_files,
            train_eval_scripts=train_eval_scripts,
            python_files=python_files,
            readme_preview=self.read_readme_preview(),
        )

    def to_dict(self, summary: Optional[RepoScanSummary] = None) -> dict:
        """将扫描摘要转为字典，供 Agent 使用。"""
        summary = summary or self.summarize_repo()
        return {
            "repo_path": summary.repo_path,
            "repo_name": summary.repo_name,
            "total_files": summary.total_files,
            "total_dirs": summary.total_dirs,
            "dependency_files": summary.dependency_files,
            "readme_files": summary.readme_files,
            "config_files": summary.config_files,
            "candidate_entry_scripts": summary.candidate_entry_scripts,
            "dataset_related_files": summary.dataset_related_files,
            "model_related_files": summary.model_related_files,
            "train_eval_scripts": summary.train_eval_scripts,
            "python_files": summary.python_files,
            "file_tree": [
                {
                    "relative_path": item.relative_path,
                    "is_dir": item.is_dir,
                    "size_bytes": item.size_bytes,
                    "depth": item.depth,
                }
                for item in summary.file_tree
            ],
            "readme_preview": summary.readme_preview,
        }
