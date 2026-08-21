"""LLM 上下文压缩：避免超大 JSON 撑爆 prompt。"""

from __future__ import annotations

import copy
import json
from typing import Any


def compact_dataset_summary_for_llm(
    dataset_summary: dict[str, Any],
    *,
    max_scanned_files: int = 40,
    max_csv_summaries: int = 20,
    max_dataset_groups: int = 30,
) -> dict[str, Any]:
    """压缩 dataset_summary，保留统计与 smoke test 关键信息。"""
    compact = copy.deepcopy(dataset_summary)
    scanned = list(compact.get("scanned_files") or [])
    total_scanned = len(scanned)
    if total_scanned > max_scanned_files:
        compact["scanned_files"] = scanned[:max_scanned_files]
        compact["scanned_files_truncated"] = True
        compact["scanned_files_total"] = total_scanned
        compact["scanned_files_note"] = (
            f"Listing truncated to first {max_scanned_files} of {total_scanned} files. "
            "Use total_files, dataset_groups, csv_summaries, and recommended_smoke_test_file."
        )
    else:
        compact["scanned_files_truncated"] = False
        compact["scanned_files_total"] = total_scanned

    csv_summaries = list(compact.get("csv_summaries") or [])
    if len(csv_summaries) > max_csv_summaries:
        compact["csv_summaries"] = csv_summaries[:max_csv_summaries]
        compact["csv_summaries_truncated"] = True
        compact["csv_summaries_total"] = len(csv_summaries)

    groups = list(compact.get("dataset_groups") or [])
    if len(groups) > max_dataset_groups:
        compact["dataset_groups"] = groups[:max_dataset_groups]
        compact["dataset_groups_truncated"] = True
        compact["dataset_groups_total"] = len(groups)

    return compact


def compact_paper_summary_for_llm(
    paper_summary: dict[str, Any],
    *,
    max_field_chars: int = 4000,
) -> dict[str, Any]:
    """截断论文摘要中的超长文本字段。"""
    compact = copy.deepcopy(paper_summary)
    for key, value in list(compact.items()):
        if isinstance(value, str) and len(value) > max_field_chars:
            compact[key] = value[:max_field_chars] + "\n\n[... truncated for LLM ...]"
    return compact


def compact_repo_analysis_for_llm(
    repo_analysis: dict[str, Any],
    *,
    max_list_items: int = 40,
) -> dict[str, Any]:
    """压缩 repo 分析中的长列表。"""
    compact = copy.deepcopy(repo_analysis)
    for key in ("python_files", "entry_scripts", "config_files", "dependency_files"):
        items = compact.get(key)
        if isinstance(items, list) and len(items) > max_list_items:
            compact[key] = items[:max_list_items]
            compact[f"{key}_truncated"] = True
            compact[f"{key}_total"] = len(items)
    readme = compact.get("readme_preview")
    if isinstance(readme, str) and len(readme) > 6000:
        compact["readme_preview"] = readme[:6000] + "\n\n[... truncated ...]"
    return compact


def build_llm_json_block(data: dict[str, Any]) -> str:
    """序列化为 LLM prompt 中的 JSON 文本块。"""
    return json.dumps(data, ensure_ascii=False, indent=2)


def truncate_prompt_text(prompt: str, max_chars: int) -> str:
    """截断超长 prompt，保留尾部指令空间。"""
    if len(prompt) <= max_chars:
        return prompt
    marker = "\n\n[... prompt truncated due to LLM_MAX_PROMPT_CHARS ...]\n\n"
    keep_head = max(1000, (max_chars - len(marker)) // 2)
    keep_tail = max_chars - len(marker) - keep_head
    if keep_tail < 500:
        return prompt[:max_chars] + "\n\n[... truncated ...]"
    return prompt[:keep_head] + marker + prompt[-keep_tail:]
