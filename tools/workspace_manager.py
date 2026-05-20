"""Workspace 隔离管理工具。"""

from __future__ import annotations

import json
import os
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from tools.dataset_layout import ensure_repo_dataset_links, infer_dataset_subdirs


class WorkspaceError(Exception):
    """Workspace 相关异常。"""


class WorkspacePathError(WorkspaceError):
    """路径不在 workspace 内或非法。"""


IGNORE_COPY_DIRS = {
    ".git",
    "__pycache__",
    ".venv",
    "venv",
    "repro_env",
    "node_modules",
    ".idea",
    ".vscode",
    "workspaces",
}


class WorkspaceManager:
    """创建并管理隔离的复现实验 workspace。"""

    def __init__(self, base_dir: str | Path = "workspaces") -> None:
        self.base_dir = Path(base_dir).expanduser().resolve()
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.workspace_path: Optional[Path] = None
        self.project_name: str = ""
        self.source_repo_path: Optional[Path] = None
        self.dataset_path: Optional[Path] = None
        self.metadata: dict[str, Any] = {}

    def create_workspace(self, project_name: str) -> Path:
        """创建临时工作目录 workspaces/<project_name>_<timestamp>/。"""
        safe_name = re.sub(r"[^\w\-]+", "_", project_name.strip()) or "repro_project"
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        workspace_path = self.base_dir / f"{safe_name}_{timestamp}"
        workspace_path.mkdir(parents=True, exist_ok=False)

        for subdir in ("repo", "venv", "logs", "outputs", "generated_scripts", "patches", "metadata"):
            (workspace_path / subdir).mkdir(parents=True, exist_ok=True)

        self.workspace_path = workspace_path.resolve()
        self.project_name = safe_name
        self.metadata = {
            "project_name": safe_name,
            "workspace_path": str(self.workspace_path),
            "created_at": datetime.now(timezone.utc).isoformat(),
            "source_repo": "",
            "dataset_path": "",
            "dataset_mapping": "",
        }
        self.save_workspace_metadata()
        return self.workspace_path

    def copy_repo_to_workspace(self, source_repo_path: str | Path) -> Path:
        """复制官方 repo 到 workspace/repo，不修改原始 repo。"""
        self._ensure_workspace()
        source = Path(source_repo_path).expanduser().resolve()
        if not source.is_dir():
            raise WorkspaceError(f"Source repo not found: {source}")

        destination = self.get_repo_dir()
        if destination.exists() and any(destination.iterdir()):
            raise WorkspaceError(f"Workspace repo directory is not empty: {destination}")

        shutil.copytree(
            source,
            destination,
            ignore=shutil.ignore_patterns(*IGNORE_COPY_DIRS),
            dirs_exist_ok=True,
        )

        self.source_repo_path = source
        self.metadata["source_repo"] = str(source)
        self.save_workspace_metadata()
        return destination

    def map_dataset_path(self, dataset_path: str | Path) -> dict[str, Any]:
        """记录数据集路径，并尝试在 workspace 内创建映射。"""
        self._ensure_workspace()
        dataset = Path(dataset_path).expanduser().resolve()
        if not dataset.exists():
            raise WorkspaceError(f"Dataset path not found: {dataset}")

        self.dataset_path = dataset
        mapping_info: dict[str, Any] = {
            "dataset_path": str(dataset),
            "mapping_type": "config",
            "workspace_link": "",
        }

        link_path = self.get_repo_dir() / "datasets"
        try:
            if link_path.exists() or link_path.is_symlink():
                if link_path.is_symlink() or link_path.is_file():
                    link_path.unlink()
                else:
                    mapping_info["mapping_type"] = "existing_repo_dir"
                    mapping_info["workspace_link"] = str(link_path)
            if not link_path.exists():
                os.symlink(dataset, link_path, target_is_directory=dataset.is_dir())
                mapping_info["mapping_type"] = "symlink"
                mapping_info["workspace_link"] = str(link_path)
        except OSError:
            config_path = self.get_outputs_dir() / "dataset_path.json"
            config_path.write_text(
                json.dumps({"dataset_path": str(dataset)}, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            mapping_info["mapping_type"] = "config_file"
            mapping_info["workspace_link"] = str(config_path)

        self.metadata["dataset_path"] = str(dataset)
        self.metadata["dataset_mapping"] = mapping_info
        self.save_workspace_metadata()
        return mapping_info

    def ensure_repo_dataset_layout(
        self,
        dataset_summary: Optional[dict[str, Any]] = None,
        required_subdirs: Optional[list[str]] = None,
    ) -> list[dict[str, Any]]:
        """Link dataset subfolders (e.g. TSB-AD-U) into workspace/repo for official entry scripts."""
        self._ensure_workspace()
        dataset_root = self._resolve_dataset_root()
        if dataset_root is None:
            return []

        subdirs = required_subdirs or infer_dataset_subdirs(dataset_summary, dataset_root)
        results = ensure_repo_dataset_links(
            repo_root=self.get_repo_dir(),
            dataset_root=dataset_root,
            dataset_summary=dataset_summary,
            required_subdirs=subdirs,
        )
        layout_path = self.get_outputs_dir() / "dataset_layout.json"
        layout_path.write_text(
            json.dumps(
                {
                    "dataset_root": str(dataset_root),
                    "required_subdirs": subdirs,
                    "links": results,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        return results

    def _resolve_dataset_root(self) -> Optional[Path]:
        if self.dataset_path and self.dataset_path.exists():
            return self.dataset_path

        metadata_path = self.metadata.get("dataset_path", "")
        if metadata_path:
            candidate = Path(metadata_path).expanduser()
            if candidate.exists():
                self.dataset_path = candidate.resolve()
                return self.dataset_path

        config_path = self.get_outputs_dir() / "dataset_path.json"
        if config_path.is_file():
            payload = json.loads(config_path.read_text(encoding="utf-8"))
            candidate = Path(payload.get("dataset_path", "")).expanduser()
            if candidate.exists():
                self.dataset_path = candidate.resolve()
                return self.dataset_path
        return None

    def get_repo_dir(self) -> Path:
        """返回 workspace/repo 路径。"""
        return self._require_subdir("repo")

    def get_venv_dir(self) -> Path:
        """返回 workspace/venv 路径。"""
        return self._require_subdir("venv")

    def get_logs_dir(self) -> Path:
        """返回 workspace/logs 路径。"""
        return self._require_subdir("logs")

    def get_outputs_dir(self) -> Path:
        """返回 workspace/outputs 路径。"""
        return self._require_subdir("outputs")

    def get_generated_scripts_dir(self) -> Path:
        """返回 workspace/generated_scripts 路径。"""
        return self._require_subdir("generated_scripts")

    def get_patches_dir(self) -> Path:
        """返回 workspace/patches 路径。"""
        return self._require_subdir("patches")

    def get_metadata_dir(self) -> Path:
        """返回 workspace/metadata 路径。"""
        return self._require_subdir("metadata")

    def is_path_inside_workspace(self, path: str | Path) -> bool:
        """判断路径是否在 workspace 内。"""
        if self.workspace_path is None:
            return False
        try:
            resolved = Path(path).expanduser().resolve()
            resolved.relative_to(self.workspace_path.resolve())
            return True
        except ValueError:
            return False

    def ensure_path_inside_workspace(self, path: str | Path) -> Path:
        """确保路径位于 workspace 内。"""
        resolved = Path(path).expanduser().resolve()
        if not self.is_path_inside_workspace(resolved):
            raise WorkspacePathError(f"Path escapes workspace boundary: {resolved}")
        return resolved

    def write_file(self, relative_path: str | Path, content: str) -> Path:
        """在 workspace 内写入文件。"""
        self._ensure_workspace()
        target = (self.workspace_path / relative_path).resolve()
        self.ensure_path_inside_workspace(target)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return target

    def save_workspace_metadata(self) -> Path:
        """保存 workspace 元数据。"""
        self._ensure_workspace()
        metadata_dir = self.get_metadata_dir()
        metadata_path = metadata_dir / "workspace_metadata.json"
        metadata_path.write_text(
            json.dumps(self.metadata, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        legacy_path = self.workspace_path / "workspace_metadata.json"
        legacy_path.write_text(
            json.dumps(self.metadata, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return metadata_path

    def load_existing_workspace(self, workspace_path: str | Path) -> Path:
        """加载已有 workspace。"""
        path = Path(workspace_path).expanduser().resolve()
        if not path.is_dir():
            raise WorkspaceError(f"Workspace not found: {path}")
        self.workspace_path = path
        metadata_path = path / "metadata" / "workspace_metadata.json"
        if not metadata_path.is_file():
            metadata_path = path / "workspace_metadata.json"
        if metadata_path.is_file():
            self.metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            self.project_name = self.metadata.get("project_name", path.name)
        else:
            self.project_name = path.name
            self.metadata = {"project_name": self.project_name, "workspace_path": str(path)}
        return path

    def _require_subdir(self, name: str) -> Path:
        self._ensure_workspace()
        path = (self.workspace_path / name).resolve()
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _ensure_workspace(self) -> None:
        if self.workspace_path is None or not self.workspace_path.exists():
            raise WorkspaceError("Workspace has not been created yet.")
