"""Resolve dataset layout and link dataset folders into workspace/repo."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Any, Optional


def infer_dataset_subdirs(
    dataset_summary: Optional[dict[str, Any]] = None,
    dataset_root: Optional[Path] = None,
) -> list[str]:
    """Infer top-level dataset folders such as TSB-AD-U from scan results."""
    subdirs: set[str] = set()
    summary = dataset_summary or {}

    smoke_file = summary.get("recommended_smoke_test_file") or {}
    smoke_relative = str(smoke_file.get("relative_path", "")).replace("\\", "/")
    if smoke_relative and "/" in smoke_relative:
        subdirs.add(smoke_relative.split("/", 1)[0])

    for item in summary.get("selected_files") or []:
        relative_path = str(item.get("relative_path", "")).replace("\\", "/")
        if relative_path and "/" in relative_path:
            subdirs.add(relative_path.split("/", 1)[0])

    for item in summary.get("scanned_files") or []:
        relative_path = str(item.get("relative_path", "")).replace("\\", "/")
        if relative_path and "/" in relative_path:
            subdirs.add(relative_path.split("/", 1)[0])

    if dataset_root and dataset_root.is_dir() and not subdirs:
        for child in sorted(dataset_root.iterdir()):
            if child.is_dir():
                subdirs.add(child.name)

    return sorted(subdirs)


def resolve_data_direc(
    repo_root: Path,
    dataset_root: Optional[Path],
    subdir: str,
) -> str:
    """Return the data_direc value GBOC-style repos should use."""
    repo_root = repo_root.resolve()
    if dataset_root:
        absolute_dir = (dataset_root / subdir).resolve()
        if absolute_dir.is_dir():
            ensure_repo_dataset_link(repo_root, subdir, absolute_dir)
            return str(absolute_dir)

    repo_relative = repo_root / subdir
    if repo_relative.is_dir():
        return subdir
    return subdir


def ensure_repo_dataset_link(repo_root: Path, subdir: str, source_dir: Path) -> dict[str, Any]:
    """Create repo/<subdir> symlink/junction pointing to the real dataset folder."""
    repo_root = repo_root.resolve()
    source_dir = source_dir.resolve()
    link_path = repo_root / subdir

    if link_path.exists() or link_path.is_symlink():
        return {
            "subdir": subdir,
            "status": "exists",
            "link_path": str(link_path),
            "source_path": str(source_dir),
        }

    if not source_dir.is_dir():
        return {
            "subdir": subdir,
            "status": "missing_source",
            "link_path": str(link_path),
            "source_path": str(source_dir),
        }

    try:
        os.symlink(source_dir, link_path, target_is_directory=True)
        return {
            "subdir": subdir,
            "status": "symlink",
            "link_path": str(link_path),
            "source_path": str(source_dir),
        }
    except OSError:
        pass

    if os.name == "nt":
        proc = subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(link_path), str(source_dir)],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0 and link_path.exists():
            return {
                "subdir": subdir,
                "status": "junction",
                "link_path": str(link_path),
                "source_path": str(source_dir),
            }
        return {
            "subdir": subdir,
            "status": "failed",
            "link_path": str(link_path),
            "source_path": str(source_dir),
            "error": (proc.stderr or proc.stdout or "mklink failed").strip(),
        }

    return {
        "subdir": subdir,
        "status": "failed",
        "link_path": str(link_path),
        "source_path": str(source_dir),
        "error": "symlink unavailable",
    }


def ensure_repo_dataset_links(
    repo_root: Path,
    dataset_root: Path,
    dataset_summary: Optional[dict[str, Any]] = None,
    required_subdirs: Optional[list[str]] = None,
) -> list[dict[str, Any]]:
    """Link all required dataset subfolders into workspace/repo."""
    subdirs = required_subdirs or infer_dataset_subdirs(dataset_summary, dataset_root)
    results: list[dict[str, Any]] = []
    for subdir in subdirs:
        source_dir = dataset_root / subdir
        if not source_dir.is_dir():
            results.append(
                {
                    "subdir": subdir,
                    "status": "missing_source",
                    "link_path": str(repo_root / subdir),
                    "source_path": str(source_dir),
                }
            )
            continue
        results.append(ensure_repo_dataset_link(repo_root, subdir, source_dir))
    return results
