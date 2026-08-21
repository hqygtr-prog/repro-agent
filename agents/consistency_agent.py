"""论文-仓库一致性检查 Agent。"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Optional

from config.settings import Settings, get_settings

REPORT_FIELDS = (
    "overall_status",
    "matched_items",
    "mismatched_items",
    "missing_items",
    "repo_as_reference_items",
    "manual_check_required",
    "final_reproduction_policy",
)

CHECK_DIMENSIONS = (
    "method_name",
    "datasets",
    "metrics",
    "baselines",
    "main_experiments",
    "paper_claims",
    "repo_documentation",
)


class ConsistencyAgent:
    """对比论文摘要与仓库分析，生成一致性检查报告。"""

    PROMPT_FILE = "consistency_check_prompt.txt"

    STATUS_ALIGNED = "aligned"
    STATUS_PARTIALLY_ALIGNED = "partially_aligned"
    STATUS_WEAKLY_ALIGNED = "weakly_aligned"
    STATUS_ABNORMAL = "abnormal_paper_or_repo"

    def __init__(
        self,
        llm_client: Optional[Any] = None,
        settings: Optional[Settings] = None,
    ) -> None:
        self.llm_client = llm_client
        self.settings = settings or get_settings()

    def load_json(self, path: str | Path) -> dict[str, Any]:
        """加载 JSON 文件，兼容顶层对象或含 structured 字段的包装结构。"""
        json_path = Path(path)
        if not json_path.is_file():
            raise FileNotFoundError(f"JSON file not found: {json_path}")

        try:
            data = json.loads(json_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON file: {json_path}") from exc

        if not isinstance(data, dict):
            raise ValueError(f"JSON root must be an object: {json_path}")

        if "structured" in data and isinstance(data["structured"], dict):
            merged = dict(data["structured"])
            for key in ("source_path", "source_pdf", "source_repo"):
                if key in data:
                    merged[key] = data[key]
            return merged

        return data

    def build_prompt(
        self,
        paper_summary: dict[str, Any],
        repo_analysis: dict[str, Any],
        max_chars: int = 12000,
    ) -> str:
        """基于提示词模板构造 LLM 输入。"""
        template = self.settings.load_prompt(self.PROMPT_FILE)
        paper_text = json.dumps(paper_summary, ensure_ascii=False, indent=2)
        repo_text = json.dumps(repo_analysis, ensure_ascii=False, indent=2)
        if len(paper_text) > max_chars // 2:
            paper_text = paper_text[: max_chars // 2] + "\n\n[... truncated ...]"
        if len(repo_text) > max_chars // 2:
            repo_text = repo_text[: max_chars // 2] + "\n\n[... truncated ...]"
        return (
            template.replace("{paper_summary}", paper_text).replace(
                "{repo_analysis}", repo_text
            )
        )

    def check_consistency(
        self,
        paper_summary: dict[str, Any],
        repo_analysis: dict[str, Any],
    ) -> dict[str, Any]:
        """
        执行论文-repo 一致性检查。

        若提供 llm_client，则优先调用 LLM；否则使用规则检查。
        """
        if self.llm_client is not None:
            try:
                prompt = self.build_prompt(paper_summary, repo_analysis)
                llm_result = self._extract_with_llm(prompt)
                if llm_result:
                    normalized = self._normalize_report(llm_result)
                    normalized["overall_status"] = self.classify_consistency_level(normalized)
                    normalized["dimension_checks"] = self._build_dimension_checks(
                        paper_summary, repo_analysis, normalized
                    )
                    return normalized
            except Exception:
                pass

        return self._check_with_rules(paper_summary, repo_analysis)

    def classify_consistency_level(self, check_result: dict[str, Any]) -> str:
        """根据检查结果判定总体一致性等级。"""
        matched_count = len(check_result.get("matched_items", []))
        mismatched_count = len(check_result.get("mismatched_items", []))
        missing_count = len(check_result.get("missing_items", []))
        manual_count = len(check_result.get("manual_check_required", []))

        total_checks = matched_count + mismatched_count + missing_count
        if total_checks == 0:
            return self.STATUS_ABNORMAL

        match_ratio = matched_count / total_checks
        has_critical_gap = any(
            "entry" in item.lower() or "入口" in item
            for item in check_result.get("missing_items", []) + check_result.get("manual_check_required", [])
        )

        if mismatched_count >= 3 and match_ratio < 0.35:
            return self.STATUS_ABNORMAL
        if has_critical_gap and match_ratio < 0.5:
            return self.STATUS_ABNORMAL
        if match_ratio >= 0.75 and mismatched_count <= 1 and missing_count <= 1:
            return self.STATUS_ALIGNED
        if match_ratio >= 0.45:
            return self.STATUS_PARTIALLY_ALIGNED
        if matched_count >= 1:
            return self.STATUS_WEAKLY_ALIGNED
        if manual_count >= 2 and matched_count == 0:
            return self.STATUS_ABNORMAL
        return self.STATUS_WEAKLY_ALIGNED

    def save_check_report(
        self,
        check_result: dict[str, Any],
        output_dir: str | Path,
    ) -> Path:
        """保存 consistency_report.json。"""
        output_directory = Path(output_dir)
        output_directory.mkdir(parents=True, exist_ok=True)
        output_path = output_directory / "consistency_report.json"
        output_path.write_text(
            json.dumps(check_result, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return output_path

    def process_check(
        self,
        paper_summary_path: str | Path,
        repo_analysis_path: str | Path,
        output_dir: Optional[str | Path] = None,
    ) -> dict[str, Any]:
        """从 JSON 文件加载输入并执行完整一致性检查流程。"""
        paper_summary = self.load_json(paper_summary_path)
        repo_analysis = self.load_json(repo_analysis_path)
        check_result = self.check_consistency(paper_summary, repo_analysis)
        check_result["input_files"] = {
            "paper_summary": str(Path(paper_summary_path)),
            "repo_analysis": str(Path(repo_analysis_path)),
        }
        check_result["extraction_mode"] = "llm" if self.llm_client else "rule_based"

        target_dir = Path(output_dir) if output_dir else self.settings.consistency_check_dir
        output_path = self.save_check_report(check_result, target_dir)

        return {
            "check_result": check_result,
            "output_path": str(output_path),
        }

    def _check_with_rules(
        self,
        paper_summary: dict[str, Any],
        repo_analysis: dict[str, Any],
    ) -> dict[str, Any]:
        """无 LLM 时的规则化一致性检查。"""
        corpus = self._build_repo_corpus(repo_analysis)
        dimension_checks = self._evaluate_dimensions(paper_summary, repo_analysis, corpus)

        matched_items: list[str] = []
        mismatched_items: list[str] = []
        missing_items: list[str] = []
        repo_as_reference_items: list[str] = []
        manual_check_required: list[str] = []

        for dimension, result in dimension_checks.items():
            status = result["status"]
            detail = result["detail"]
            if status == "matched":
                matched_items.append(f"[{dimension}] {detail}")
            elif status == "mismatched":
                mismatched_items.append(f"[{dimension}] {detail}")
                if result.get("repo_reference"):
                    repo_as_reference_items.append(result["repo_reference"])
            elif status == "missing":
                missing_items.append(f"[{dimension}] {detail}")
            if result.get("manual_check"):
                manual_check_required.append(result["manual_check"])

        reproduction_target = self._select_reproduction_target(paper_summary, repo_analysis)
        final_policy = self._build_final_policy(
            paper_summary,
            repo_analysis,
            reproduction_target,
            matched_items,
            mismatched_items,
            missing_items,
        )

        check_result = self._normalize_report(
            {
                "overall_status": self.STATUS_PARTIALLY_ALIGNED,
                "matched_items": matched_items,
                "mismatched_items": mismatched_items,
                "missing_items": missing_items,
                "repo_as_reference_items": repo_as_reference_items,
                "manual_check_required": manual_check_required,
                "final_reproduction_policy": final_policy,
                "dimension_checks": dimension_checks,
                "reproduction_target": reproduction_target,
            }
        )
        check_result["overall_status"] = self.classify_consistency_level(check_result)
        return check_result

    def _evaluate_dimensions(
        self,
        paper_summary: dict[str, Any],
        repo_analysis: dict[str, Any],
        corpus: str,
    ) -> dict[str, dict[str, Any]]:
        """逐维度评估论文与仓库的一致性。"""
        return {
            "method_name": self._check_method_name(paper_summary, repo_analysis, corpus),
            "datasets": self._check_list_field(
                paper_summary.get("datasets", []),
                corpus,
                repo_analysis.get("dataset_related_files", []),
                dimension="datasets",
                repo_hint="Follow dataset paths and README examples in repo.",
            ),
            "metrics": self._check_list_field(
                paper_summary.get("metrics", []),
                corpus,
                repo_analysis.get("train_eval_scripts", []),
                dimension="metrics",
                repo_hint="Use evaluation scripts detected in repo as metric implementation reference.",
            ),
            "baselines": self._check_list_field(
                paper_summary.get("baselines", []),
                corpus,
                repo_analysis.get("train_eval_scripts", []),
                dimension="baselines",
                repo_hint="Reproduce repo-supported baselines only.",
            ),
            "main_experiments": self._check_main_experiments(paper_summary, repo_analysis),
            "paper_claims": self._check_paper_claims(paper_summary, repo_analysis),
            "repo_documentation": self._check_repo_documentation(repo_analysis),
        }

    def _check_method_name(
        self,
        paper_summary: dict[str, Any],
        repo_analysis: dict[str, Any],
        corpus: str,
    ) -> dict[str, Any]:
        """检查方法名是否能在 repo 中找到线索。"""
        method_name = str(paper_summary.get("method_name", "")).strip()
        if not method_name:
            return {
                "status": "missing",
                "detail": "Paper method_name is empty.",
                "manual_check": "Confirm the proposed method name from the paper manually.",
            }

        method_tokens = self._tokenize_identifier(method_name)
        search_paths = (
            repo_analysis.get("model_related_files", [])
            + repo_analysis.get("candidate_entry_scripts", [])
            + [repo_analysis.get("likely_main_entry", "")]
            + [repo_analysis.get("repo_name", "")]
        )
        path_hits = [
            path for path in search_paths
            if path and any(token.lower() in path.lower() for token in method_tokens)
        ]
        corpus_hit = any(token.lower() in corpus.lower() for token in method_tokens)

        if path_hits or corpus_hit:
            evidence = ", ".join(path_hits[:3]) if path_hits else "README/repo text"
            return {
                "status": "matched",
                "detail": f"Method '{method_name}' found repo evidence: {evidence}.",
            }

        return {
            "status": "mismatched",
            "detail": f"Method '{method_name}' not clearly mapped to repo files or README.",
            "repo_reference": (
                f"When paper method name differs from repo naming, use repo entry "
                f"'{repo_analysis.get('likely_main_entry', 'unknown')}' as reproduction standard."
            ),
            "manual_check": f"Verify whether '{method_name}' corresponds to repo implementation naming.",
        }

    def _check_list_field(
        self,
        paper_items: Any,
        corpus: str,
        repo_files: list[str],
        dimension: str,
        repo_hint: str,
    ) -> dict[str, Any]:
        """检查列表型字段在 repo 中是否有对应线索。"""
        items = self._to_string_list(paper_items)
        if not items:
            return {
                "status": "missing",
                "detail": f"Paper {dimension} list is empty.",
            }

        matched: list[str] = []
        missing: list[str] = []
        for item in items:
            if self._item_in_corpus(item, corpus, repo_files):
                matched.append(item)
            else:
                missing.append(item)

        if len(matched) == len(items):
            return {
                "status": "matched",
                "detail": f"All paper {dimension} found repo clues: {', '.join(matched)}.",
            }
        if matched:
            return {
                "status": "mismatched",
                "detail": (
                    f"Partial {dimension} match. Matched: {', '.join(matched)}; "
                    f"Missing: {', '.join(missing)}."
                ),
                "repo_reference": repo_hint,
                "manual_check": f"Confirm missing {dimension} manually: {', '.join(missing)}.",
            }

        return {
            "status": "mismatched",
            "detail": f"No repo clues found for paper {dimension}: {', '.join(items)}.",
            "repo_reference": repo_hint,
            "manual_check": f"Paper {dimension} not found in repo scan; verify manually.",
        }

    def _check_main_experiments(
        self,
        paper_summary: dict[str, Any],
        repo_analysis: dict[str, Any],
    ) -> dict[str, Any]:
        """检查主实验是否能映射到训练/评估脚本。"""
        main_experiments = self._to_string_list(paper_summary.get("main_experiments", []))
        entry = repo_analysis.get("likely_main_entry", "")
        train_eval_scripts = repo_analysis.get("train_eval_scripts", [])
        commands = repo_analysis.get("likely_training_commands", [])

        if not main_experiments:
            return {
                "status": "missing",
                "detail": "Paper main_experiments is empty.",
            }

        if not entry and not train_eval_scripts:
            return {
                "status": "missing",
                "detail": "Repo lacks clear training/evaluation entry scripts.",
                "manual_check": "Repo missing key run entry; manual check required before reproduction.",
            }

        mapped_to = entry or (train_eval_scripts[0] if train_eval_scripts else "unknown")
        command_hint = commands[0] if commands else f"python {mapped_to}"
        return {
            "status": "matched" if entry or train_eval_scripts else "mismatched",
            "detail": (
                f"Paper main experiment can map to repo entry '{mapped_to}'. "
                f"Suggested command: {command_hint}"
            ),
            "repo_reference": (
                "Current version reproduces only the main experiment described in paper body, "
                f"using repo entry '{mapped_to}'."
            ),
        }

    def _check_paper_claims(
        self,
        paper_summary: dict[str, Any],
        repo_analysis: dict[str, Any],
    ) -> dict[str, Any]:
        """检查论文 claim 是否有实验脚本支持。"""
        claims = self._to_string_list(paper_summary.get("claimed_contributions", []))
        if not claims:
            return {
                "status": "missing",
                "detail": "Paper claimed_contributions is empty.",
            }

        supported_scripts = (
            repo_analysis.get("train_eval_scripts", [])
            + repo_analysis.get("candidate_entry_scripts", [])
        )
        if not supported_scripts:
            return {
                "status": "missing",
                "detail": "Repo lacks scripts to support paper claims.",
                "manual_check": "Paper claims cannot be mapped to repo scripts yet.",
            }

        return {
            "status": "matched",
            "detail": (
                f"Repo provides {len(supported_scripts)} script(s) that may support paper claims; "
                f"primary entry: {repo_analysis.get('likely_main_entry', 'unknown')}."
            ),
        }

    def _check_repo_documentation(self, repo_analysis: dict[str, Any]) -> dict[str, Any]:
        """检查 repo 是否缺少关键复现说明。"""
        missing_docs: list[str] = []
        if not repo_analysis.get("readme_files"):
            missing_docs.append("README")
        if not repo_analysis.get("dependency_files"):
            missing_docs.append("dependency file")
        if not repo_analysis.get("likely_main_entry"):
            missing_docs.append("main entry script")

        if not missing_docs:
            return {
                "status": "matched",
                "detail": "Repo contains README, dependency files, and a likely main entry.",
            }

        joined = ", ".join(missing_docs)
        result: dict[str, Any] = {
            "status": "missing" if "main entry script" in missing_docs else "mismatched",
            "detail": f"Repo missing key reproduction docs: {joined}.",
        }
        if "main entry script" in missing_docs:
            result["manual_check"] = "Repo missing key run entry; manual check required."
        return result

    def _build_repo_corpus(self, repo_analysis: dict[str, Any]) -> str:
        """构建用于关键词匹配的 repo 语料。"""
        chunks: list[str] = []

        def add_value(value: Any) -> None:
            if isinstance(value, str):
                chunks.append(value)
            elif isinstance(value, list):
                chunks.extend(str(item) for item in value)

        for key, value in repo_analysis.items():
            if key.endswith("_files") or key.endswith("_scripts") or key in {
                "repo_name",
                "likely_main_entry",
                "likely_training_commands",
            }:
                add_value(value)

        source_repo = repo_analysis.get("source_repo")
        if source_repo:
            readme_text = self._read_repo_readme(Path(source_repo))
            if readme_text:
                chunks.append(readme_text)

        return "\n".join(chunks).lower()

    def _read_repo_readme(self, repo_path: Path) -> str:
        """读取 repo 根目录 README 内容。"""
        if not repo_path.is_dir():
            return ""
        for name in ("README.md", "Readme.md", "README.rst", "readme.md"):
            readme_path = repo_path / name
            if readme_path.is_file():
                try:
                    return readme_path.read_text(encoding="utf-8", errors="ignore")[:5000]
                except OSError:
                    return ""
        return ""

    def _item_in_corpus(self, item: str, corpus: str, repo_files: list[str]) -> bool:
        """判断论文条目是否在 repo 语料或文件路径中出现。"""
        item_lower = item.lower().strip()
        if not item_lower:
            return False

        normalized_variants = {item_lower, item_lower.replace("_", "-"), item_lower.replace("-", "_")}
        for variant in normalized_variants:
            if variant in corpus:
                return True
            for path in repo_files:
                if variant in path.lower():
                    return True

        tokens = [token for token in re.split(r"[\s/+-]+", item_lower) if len(token) >= 3]
        if tokens and all(token in corpus for token in tokens[:2]):
            return True
        return False

    def _select_reproduction_target(
        self,
        paper_summary: dict[str, Any],
        repo_analysis: dict[str, Any],
    ) -> str:
        """选择正文主实验作为当前版本 reproduction target。"""
        if paper_summary.get("reproduction_target"):
            return str(paper_summary["reproduction_target"])

        main_experiments = self._to_string_list(paper_summary.get("main_experiments", []))
        if main_experiments:
            return main_experiments[0]

        entry = repo_analysis.get("likely_main_entry", "main entry")
        datasets = self._to_string_list(paper_summary.get("datasets", []))
        dataset_text = datasets[0] if datasets else "primary dataset"
        return (
            f"Reproduce the main experiment in paper body on {dataset_text} "
            f"using repo entry '{entry}'."
        )

    def _build_final_policy(
        self,
        paper_summary: dict[str, Any],
        repo_analysis: dict[str, Any],
        reproduction_target: str,
        matched_items: list[str],
        mismatched_items: list[str],
        missing_items: list[str],
    ) -> str:
        """生成最终复现策略说明。"""
        method_name = paper_summary.get("method_name", "paper method")
        repo_entry = repo_analysis.get("likely_main_entry", "repo entry")
        proceed = "可以继续" if matched_items else "建议谨慎继续"

        policy_lines = [
            "复现标准：当论文与 repo 不一致时，以 repo 为准。",
            f"当前最小主实验目标：{reproduction_target}",
            f"优先使用 repo 入口：{repo_entry}。",
            f"论文方法名 '{method_name}' 仅作参考，实际执行以 repo 脚本与 README 为准。",
        ]

        if mismatched_items or missing_items:
            policy_lines.append(
                "检测到论文描述与 repo 实现存在差异；不要强行按论文臆造 repo 中不存在的步骤。"
            )
        else:
            policy_lines.append("论文与 repo 在关键维度上基本一致，可进入下一步实验计划。")

        policy_lines.append(f"是否适合继续复现：{proceed}。")
        return " ".join(policy_lines)

    def _build_dimension_checks(
        self,
        paper_summary: dict[str, Any],
        repo_analysis: dict[str, Any],
        report: dict[str, Any],
    ) -> dict[str, Any]:
        """在 LLM 结果缺少维度细节时补全。"""
        if "dimension_checks" in report:
            return report["dimension_checks"]
        corpus = self._build_repo_corpus(repo_analysis)
        return self._evaluate_dimensions(paper_summary, repo_analysis, corpus)

    def _normalize_report(self, report: dict[str, Any]) -> dict[str, Any]:
        """补齐报告字段并统一格式。"""
        normalized: dict[str, Any] = {
            "overall_status": report.get("overall_status", self.STATUS_WEAKLY_ALIGNED),
            "matched_items": self._to_string_list(report.get("matched_items", [])),
            "mismatched_items": self._to_string_list(report.get("mismatched_items", [])),
            "missing_items": self._to_string_list(report.get("missing_items", [])),
            "repo_as_reference_items": self._to_string_list(report.get("repo_as_reference_items", [])),
            "manual_check_required": self._to_string_list(report.get("manual_check_required", [])),
            "final_reproduction_policy": str(report.get("final_reproduction_policy", "")).strip(),
        }

        allowed_status = {
            self.STATUS_ALIGNED,
            self.STATUS_PARTIALLY_ALIGNED,
            self.STATUS_WEAKLY_ALIGNED,
            self.STATUS_ABNORMAL,
        }
        if normalized["overall_status"] not in allowed_status:
            normalized["overall_status"] = self.classify_consistency_level(normalized)

        if "dimension_checks" in report:
            normalized["dimension_checks"] = report["dimension_checks"]
        if "reproduction_target" in report:
            normalized["reproduction_target"] = report["reproduction_target"]

        if not normalized["final_reproduction_policy"]:
            normalized["final_reproduction_policy"] = (
                "When paper and repo disagree, follow repo scripts and README as the reproduction standard."
            )

        return normalized

    def _tokenize_identifier(self, text: str) -> list[str]:
        """拆分方法名/标识符。"""
        parts = re.split(r"[\s\-_/]+", text.strip())
        tokens = [part for part in parts if len(part) >= 2]
        return tokens or [text.strip()]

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
