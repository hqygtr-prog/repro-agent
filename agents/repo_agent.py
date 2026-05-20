"""仓库结构分析 Agent。"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Optional

from config.settings import Settings, get_settings
from tools.repo_scanner import RepoPathNotFoundError, RepoScanner, RepoScanSummary

ANALYSIS_FIELDS = (
    "repo_name",
    "dependency_files",
    "readme_files",
    "config_files",
    "candidate_entry_scripts",
    "dataset_related_files",
    "model_related_files",
    "train_eval_scripts",
    "likely_main_entry",
    "likely_training_commands",
    "repo_risks",
)

ENTRY_PRIORITY = {
    "main.py": 100,
    "train.py": 90,
    "run.py": 80,
    "eval.py": 70,
    "test.py": 60,
}


class RepoAgent:
    """分析本地代码仓库结构，识别复现入口与风险。"""

    PROMPT_FILE = "repo_scan_prompt.txt"

    def __init__(
        self,
        llm_client: Optional[Any] = None,
        settings: Optional[Settings] = None,
    ) -> None:
        self.llm_client = llm_client
        self.settings = settings or get_settings()

    def build_prompt(self, repo_summary: dict[str, Any], max_chars: int = 12000) -> str:
        """基于提示词模板构造 LLM 输入。"""
        template = self.settings.load_prompt(self.PROMPT_FILE)
        summary_text = json.dumps(repo_summary, ensure_ascii=False, indent=2)
        if len(summary_text) > max_chars:
            summary_text = summary_text[:max_chars] + "\n\n[... truncated ...]"
        return template.replace("{repo_summary}", summary_text)

    def analyze_repo(self, repo_summary: dict[str, Any]) -> dict[str, Any]:
        """
        基于仓库扫描摘要生成结构化分析。

        若提供 llm_client，则优先调用 LLM；否则使用规则推断。
        """
        if self.llm_client is not None:
            prompt = self.build_prompt(repo_summary)
            llm_result = self._extract_with_llm(prompt)
            if llm_result:
                return self._normalize_analysis(llm_result, repo_summary)

        return self._analyze_with_rules(repo_summary)

    def infer_reproduction_entry(self, repo_summary: dict[str, Any]) -> dict[str, Any]:
        """推断最可能的主入口脚本与训练命令。"""
        candidate_entries = repo_summary.get("candidate_entry_scripts", [])
        readme_preview = repo_summary.get("readme_preview", "")

        likely_main_entry = self._rank_entry_scripts(candidate_entries)
        likely_training_commands = self._extract_commands_from_readme(readme_preview)

        if not likely_training_commands and likely_main_entry:
            likely_training_commands = [f"python {likely_main_entry}"]

        return {
            "likely_main_entry": likely_main_entry,
            "likely_training_commands": likely_training_commands,
        }

    def save_repo_summary(
        self,
        repo_analysis: dict[str, Any],
        output_dir: str | Path,
    ) -> Path:
        """将仓库分析结果保存为 repo_analysis.json。"""
        output_directory = Path(output_dir)
        output_directory.mkdir(parents=True, exist_ok=True)
        output_path = output_directory / "repo_analysis.json"
        output_path.write_text(
            json.dumps(repo_analysis, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return output_path

    def process_repo(
        self,
        repo_path: str | Path,
        output_dir: Optional[str | Path] = None,
        max_depth: int = 4,
    ) -> dict[str, Any]:
        """扫描仓库、分析结构并保存结果。"""
        scanner = RepoScanner(repo_path)
        scan_summary = scanner.summarize_repo(max_depth=max_depth)
        repo_summary = scanner.to_dict(scan_summary)
        repo_analysis = self.analyze_repo(repo_summary)
        repo_analysis["source_repo"] = str(Path(repo_path))
        repo_analysis["scan_stats"] = {
            "total_files": scan_summary.total_files,
            "total_dirs": scan_summary.total_dirs,
            "python_file_count": len(scan_summary.python_files),
        }
        repo_analysis["extraction_mode"] = "llm" if self.llm_client else "rule_based"

        target_dir = Path(output_dir) if output_dir else self.settings.repo_summary_dir
        output_path = self.save_repo_summary(repo_analysis, target_dir)

        return {
            "repo_summary": repo_summary,
            "repo_analysis": repo_analysis,
            "output_path": str(output_path),
        }

    def _analyze_with_rules(self, repo_summary: dict[str, Any]) -> dict[str, Any]:
        """无 LLM 时的规则化仓库分析。"""
        entry_info = self.infer_reproduction_entry(repo_summary)
        repo_risks = self._infer_repo_risks(repo_summary, entry_info)

        analysis = {
            "repo_name": repo_summary.get("repo_name", ""),
            "dependency_files": repo_summary.get("dependency_files", []),
            "readme_files": repo_summary.get("readme_files", []),
            "config_files": repo_summary.get("config_files", []),
            "candidate_entry_scripts": repo_summary.get("candidate_entry_scripts", []),
            "dataset_related_files": repo_summary.get("dataset_related_files", []),
            "model_related_files": repo_summary.get("model_related_files", []),
            "train_eval_scripts": repo_summary.get("train_eval_scripts", []),
            "likely_main_entry": entry_info["likely_main_entry"],
            "likely_training_commands": entry_info["likely_training_commands"],
            "repo_risks": repo_risks,
        }
        return self._normalize_analysis(analysis, repo_summary)

    def _normalize_analysis(
        self,
        analysis: dict[str, Any],
        repo_summary: dict[str, Any],
    ) -> dict[str, Any]:
        """补齐字段并统一列表类型。"""
        normalized = self._empty_analysis(repo_summary.get("repo_name", ""))

        list_fields = {
            "dependency_files",
            "readme_files",
            "config_files",
            "candidate_entry_scripts",
            "dataset_related_files",
            "model_related_files",
            "train_eval_scripts",
            "likely_training_commands",
            "repo_risks",
        }

        for field in ANALYSIS_FIELDS:
            value = analysis.get(field, normalized[field])
            if field in list_fields:
                normalized[field] = self._to_string_list(value)
            else:
                normalized[field] = str(value).strip() if value is not None else ""

        if not normalized["repo_name"]:
            normalized["repo_name"] = repo_summary.get("repo_name", "")

        return normalized

    def _empty_analysis(self, repo_name: str = "") -> dict[str, Any]:
        """返回空分析模板。"""
        return {
            "repo_name": repo_name,
            "dependency_files": [],
            "readme_files": [],
            "config_files": [],
            "candidate_entry_scripts": [],
            "dataset_related_files": [],
            "model_related_files": [],
            "train_eval_scripts": [],
            "likely_main_entry": "",
            "likely_training_commands": [],
            "repo_risks": [],
        }

    def _to_string_list(self, value: Any) -> list[str]:
        """将多种输入格式统一为字符串列表。"""
        if value is None:
            return []
        if isinstance(value, str):
            items = re.split(r"[\n;]+", value)
            return [item.strip(" -\t").strip() for item in items if item.strip()]
        if isinstance(value, list):
            return [str(item).strip() for item in value if str(item).strip()]
        return [str(value).strip()]

    def _rank_entry_scripts(self, candidate_entries: list[str]) -> str:
        """按优先级选择最可能的入口脚本。"""
        if not candidate_entries:
            return ""

        def score(path: str) -> tuple[int, int, str]:
            filename = Path(path).name
            name_score = ENTRY_PRIORITY.get(filename, 10)
            depth_penalty = path.count("/")
            scripts_bonus = 5 if path.startswith("scripts/") else 0
            return (name_score + scripts_bonus, -depth_penalty, path)

        return sorted(candidate_entries, key=score, reverse=True)[0]

    def _extract_commands_from_readme(self, readme_preview: str) -> list[str]:
        """从 README 预览中提取 bash/python 运行命令。"""
        if not readme_preview.strip():
            return []

        commands: list[str] = []
        code_blocks = re.findall(r"```(?:bash|sh|shell|console)?\s*(.*?)```", readme_preview, flags=re.DOTALL | re.IGNORECASE)

        for block in code_blocks:
            for line in block.splitlines():
                cleaned = line.strip()
                if not cleaned or cleaned.startswith("#"):
                    continue
                if cleaned.startswith(("python", "pip install", "./", "bash ", "sh ")):
                    commands.append(cleaned)

        deduped: list[str] = []
        for command in commands:
            if command not in deduped:
                deduped.append(command)
        return deduped[:5]

    def _infer_repo_risks(
        self,
        repo_summary: dict[str, Any],
        entry_info: dict[str, Any],
    ) -> list[str]:
        """推断静态扫描下的复现风险。"""
        risks: list[str] = []

        if not repo_summary.get("dependency_files"):
            risks.append("No standard dependency file detected (requirements/environment/pyproject/setup).")
        if not repo_summary.get("readme_files"):
            risks.append("No README file detected; run instructions may be unclear.")
        if not repo_summary.get("candidate_entry_scripts"):
            risks.append("No obvious entry script (main/train/run/test/eval) detected.")
        if len(repo_summary.get("candidate_entry_scripts", [])) > 1:
            risks.append("Multiple candidate entry scripts found; manual confirmation is recommended.")
        if not repo_summary.get("dataset_related_files"):
            risks.append("No dataset/data loader module detected from filename heuristics.")
        if not repo_summary.get("model_related_files"):
            risks.append("No model definition file detected from filename heuristics.")
        if not repo_summary.get("config_files"):
            risks.append("No common config file (*.yaml/json/toml/ini) detected.")
        if not entry_info.get("likely_training_commands"):
            risks.append("Could not infer a training command from README or entry script heuristics.")

        risks.append("Static scan only; runtime dependencies and dataset paths still need manual verification.")
        return risks

    def _extract_with_llm(self, prompt: str) -> Optional[dict[str, Any]]:
        """调用 LLM 并解析 JSON 结果。"""
        response_text = self._invoke_llm(prompt)
        return self._parse_llm_json(response_text)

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
