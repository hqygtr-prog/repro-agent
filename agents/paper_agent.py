"""论文信息抽取 Agent。"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Optional

from config.settings import Settings, get_settings
from tools.pdf_reader import PDFReader

SUMMARY_FIELDS = (
    "paper_title",
    "task_type",
    "method_name",
    "claimed_contributions",
    "datasets",
    "baselines",
    "metrics",
    "main_experiments",
    "reproduction_target",
    "potential_risks",
)

TASK_KEYWORDS = {
    "anomaly detection": "time series anomaly detection",
    "time series": "time series analysis",
    "classification": "classification",
    "segmentation": "segmentation",
    "forecasting": "forecasting",
    "detection": "detection",
    "recognition": "recognition",
    "generation": "generation",
    "recommendation": "recommendation",
}

DATASET_PATTERNS = (
    r"\bTSB-AD(?:-U|-M)?\b",
    r"\bUCR\b",
    r"\bYahoo\b",
    r"\bNAB\b",
    r"\bIOPS\b",
    r"\bSMD\b",
    r"\bSWaT\b",
    r"\bWSD\b",
    r"\bExathlon\b",
    r"\bCIFAR-?\d+\b",
    r"\bImageNet\b",
    r"\bMNIST\b",
    r"\bCOCO\b",
    r"\bPascal VOC\b",
    r"\bKITTI\b",
)

BASELINE_PATTERNS = (
    r"\b(?:IF|Isolation Forest)\b",
    r"\bLOF\b",
    r"\bOC-SVM\b",
    r"\bDAGMM\b",
    r"\bLSTM(?:-?ED)?\b",
    r"\bTranAD\b",
    r"\bAnomaly Transformer\b",
    r"\bTimesNet\b",
    r"\bGPT\b",
    r"\bBERT\b",
    r"\bResNet(?:-?\d+)?\b",
    r"\bViT\b",
)

METRIC_PATTERNS = (
    r"\bF1(?:-score)?\b",
    r"\bAUC-?PR\b",
    r"\bAUC-?ROC\b",
    r"\bVUS-?PR\b",
    r"\bVUS-?ROC\b",
    r"\bPrecision\b",
    r"\bRecall\b",
    r"\bAccuracy\b",
    r"\bmAP\b",
    r"\bMSE\b",
    r"\bMAE\b",
    r"\bRMSE\b",
)


class PaperAgent:
    """从本地 PDF 或论文文本中抽取最小主实验复现所需信息。"""

    PROMPT_FILE = "paper_extract_prompt.txt"

    def __init__(
        self,
        llm_client: Optional[Any] = None,
        settings: Optional[Settings] = None,
    ) -> None:
        self.llm_client = llm_client
        self.settings = settings or get_settings()

    def build_prompt(self, paper_text: str, max_chars: int = 12000) -> str:
        """基于提示词模板构造 LLM 输入。"""
        template = self.settings.load_prompt(self.PROMPT_FILE)
        truncated_text = paper_text[:max_chars]
        if len(paper_text) > max_chars:
            truncated_text += "\n\n[... truncated ...]"
        return template.replace("{paper_text}", truncated_text)

    def extract_paper_info(self, paper_text: str) -> dict[str, Any]:
        """
        从论文文本中抽取结构化信息。

        若提供 llm_client，则优先调用 LLM；否则使用规则占位逻辑。
        """
        if not paper_text.strip():
            return self._empty_summary(note="Paper text is empty.")

        if self.llm_client is not None:
            prompt = self.build_prompt(paper_text)
            return self._extract_with_llm(prompt)

        return self._extract_with_rules(paper_text)

    def save_summary(self, summary_dict: dict[str, Any], output_dir: str | Path) -> Path:
        """将结构化摘要保存为 paper_summary.json。"""
        output_directory = Path(output_dir)
        output_directory.mkdir(parents=True, exist_ok=True)
        output_path = output_directory / "paper_summary.json"
        output_path.write_text(
            json.dumps(summary_dict, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return output_path

    def process_pdf(
        self,
        pdf_path: str | Path,
        output_dir: Optional[str | Path] = None,
        preview_chars: int = 3000,
        analysis_pages: Optional[int] = None,
    ) -> dict[str, Any]:
        """
        读取 PDF、抽取信息并保存摘要。

        Returns:
            包含 preview、summary、output_path 等字段的结果字典。
        """
        reader = PDFReader(pdf_path)
        paper_text = (
            reader.extract_text(max_pages=analysis_pages)
            if analysis_pages
            else reader.extract_text()
        )
        preview = paper_text[:preview_chars]
        summary = self.extract_paper_info(paper_text)
        summary["source_pdf"] = str(Path(pdf_path))
        summary["text_length"] = len(paper_text)
        summary["extraction_mode"] = "llm" if self.llm_client else "rule_based"

        target_dir = Path(output_dir) if output_dir else self.settings.paper_summary_dir
        output_path = self.save_summary(summary, target_dir)

        return {
            "preview": preview,
            "summary": summary,
            "output_path": str(output_path),
            "paper_text": paper_text,
        }

    def _extract_with_llm(self, prompt: str) -> dict[str, Any]:
        """调用 LLM 客户端并解析 JSON 结果。"""
        response_text = self._invoke_llm(prompt)
        parsed = self._parse_llm_json(response_text)
        if parsed:
            return self._normalize_summary(parsed)

        fallback = self._empty_summary(note="Failed to parse LLM JSON response.")
        fallback["raw_llm_response"] = response_text
        return fallback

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

    def _extract_with_rules(self, paper_text: str) -> dict[str, Any]:
        """无 LLM 时的规则化信息抽取。"""
        lines = [line.strip() for line in paper_text.splitlines() if line.strip()]
        abstract = self._extract_section(paper_text, "abstract")
        introduction = self._extract_section(paper_text, "introduction")
        experiment_section = self._extract_section(paper_text, "experiment")

        title = self._guess_title(lines)
        task_type = self._guess_task_type(paper_text)
        method_name = self._guess_method_name(paper_text, title)
        contributions = self._guess_contributions(paper_text, abstract, introduction)
        datasets = self._find_unique_matches(paper_text, DATASET_PATTERNS)
        baselines = self._find_unique_matches(paper_text, BASELINE_PATTERNS)
        metrics = self._find_unique_matches(paper_text, METRIC_PATTERNS)
        main_experiments = self._guess_main_experiments(experiment_section or paper_text)
        reproduction_target = self._guess_reproduction_target(
            task_type, datasets, metrics, main_experiments
        )
        potential_risks = self._guess_potential_risks(paper_text, datasets)

        return self._normalize_summary(
            {
                "paper_title": title,
                "task_type": task_type,
                "method_name": method_name,
                "claimed_contributions": contributions,
                "datasets": datasets,
                "baselines": baselines,
                "metrics": metrics,
                "main_experiments": main_experiments,
                "reproduction_target": reproduction_target,
                "potential_risks": potential_risks,
            }
        )

    def _normalize_summary(self, summary: dict[str, Any]) -> dict[str, Any]:
        """补齐字段并统一列表类型。"""
        normalized = self._empty_summary()
        for field in SUMMARY_FIELDS:
            value = summary.get(field, normalized[field])
            if field in {
                "claimed_contributions",
                "datasets",
                "baselines",
                "metrics",
                "main_experiments",
                "potential_risks",
            }:
                normalized[field] = self._to_string_list(value)
            else:
                normalized[field] = str(value).strip() if value is not None else ""
        return normalized

    def _empty_summary(self, note: str = "") -> dict[str, Any]:
        """返回空摘要模板。"""
        summary: dict[str, Any] = {
            "paper_title": "",
            "task_type": "",
            "method_name": "",
            "claimed_contributions": [],
            "datasets": [],
            "baselines": [],
            "metrics": [],
            "main_experiments": [],
            "reproduction_target": "",
            "potential_risks": [],
        }
        if note:
            summary["potential_risks"] = [note]
        return summary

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

    def _extract_section(self, paper_text: str, section_name: str) -> str:
        """粗略提取章节文本。"""
        pattern = rf"(?is)\b{section_name}\b(.*?)(?=\n\s*(?:\d+\s+)?[A-Z][A-Za-z\- ]{{3,}}\b|\Z)"
        match = re.search(pattern, paper_text)
        return match.group(1).strip() if match else ""

    def _guess_title(self, lines: list[str]) -> str:
        """根据前几行猜测论文标题。"""
        skip_patterns = (
            r"@",
            r"university",
            r"laboratory",
            r"proceedings",
            r"copyright",
            r"arxiv",
            r"doi",
            r"^\d+$",
            r"^\*",
        )
        for line in lines[:20]:
            if len(line) < 8 or len(line) > 180:
                continue
            lower_line = line.lower()
            if any(re.search(pattern, lower_line) for pattern in skip_patterns):
                continue
            if re.fullmatch(r"[A-Z0-9 ,:\-()]+", line) and " " not in line:
                continue
            return line
        return lines[0] if lines else ""

    def _guess_task_type(self, paper_text: str) -> str:
        """根据关键词猜测任务类型。"""
        lower_text = paper_text.lower()
        matched: list[str] = []
        for keyword, label in TASK_KEYWORDS.items():
            if keyword in lower_text and label not in matched:
                matched.append(label)
        return matched[0] if matched else "unknown"

    def _guess_method_name(self, paper_text: str, title: str) -> str:
        """猜测方法名或模型缩写。"""
        candidates: list[str] = []

        acronym_patterns = [
            r"\b([A-Z]{2,}(?:-[A-Z]+)?)\b",
            r"\b([A-Z][a-z]+(?:-[A-Z][a-z]+)+)\b",
        ]
        for pattern in acronym_patterns:
            for match in re.findall(pattern, paper_text[:4000]):
                if match not in {"PDF", "URL", "GPU", "CPU", "AUC", "F1"}:
                    candidates.append(match)

        title_words = re.findall(r"\b[A-Z][A-Za-z\-]+\b", title)
        candidates.extend(title_words)

        for candidate in candidates:
            if 2 <= len(candidate) <= 30:
                return candidate
        return title.split()[0] if title else ""

    def _guess_contributions(
        self,
        paper_text: str,
        abstract: str,
        introduction: str,
    ) -> list[str]:
        """从摘要和引言中提取贡献点。"""
        source = abstract or introduction or paper_text[:5000]
        contributions: list[str] = []

        bullet_matches = re.findall(r"(?:^|\n)\s*(?:[-*•]|\d+\.)\s*(.+)", source)
        for item in bullet_matches:
            cleaned = item.strip()
            if 20 <= len(cleaned) <= 240:
                contributions.append(cleaned)

        if not contributions:
            sentences = re.split(r"(?<=[.!?])\s+", source)
            for sentence in sentences:
                lower_sentence = sentence.lower()
                if any(keyword in lower_sentence for keyword in ("propose", "introduce", "present", "develop")):
                    cleaned = sentence.strip()
                    if 20 <= len(cleaned) <= 240:
                        contributions.append(cleaned)

        deduped: list[str] = []
        for item in contributions:
            if item not in deduped:
                deduped.append(item)
        return deduped[:5]

    def _find_unique_matches(self, paper_text: str, patterns: tuple[str, ...]) -> list[str]:
        """按正则模式提取唯一匹配项。"""
        found: list[str] = []
        for pattern in patterns:
            for match in re.findall(pattern, paper_text, flags=re.IGNORECASE):
                normalized = match.strip()
                if normalized and normalized not in found:
                    found.append(normalized)
        return found

    def _guess_main_experiments(self, experiment_text: str) -> list[str]:
        """提取主实验描述。"""
        if not experiment_text.strip():
            return ["Main experiment section not clearly detected."]

        snippets: list[str] = []
        keywords = ("experiment", "evaluation", "dataset", "baseline", "result", "compare")
        sentences = re.split(r"(?<=[.!?])\s+", experiment_text)
        for sentence in sentences:
            lower_sentence = sentence.lower()
            if any(keyword in lower_sentence for keyword in keywords):
                cleaned = re.sub(r"\s+", " ", sentence).strip()
                if 30 <= len(cleaned) <= 260 and cleaned not in snippets:
                    snippets.append(cleaned)
            if len(snippets) >= 5:
                break

        return snippets or ["Experiment details require manual confirmation."]

    def _guess_reproduction_target(
        self,
        task_type: str,
        datasets: list[str],
        metrics: list[str],
        main_experiments: list[str],
    ) -> str:
        """生成最小复现目标描述。"""
        dataset_text = ", ".join(datasets[:3]) if datasets else "primary dataset mentioned in paper"
        metric_text = ", ".join(metrics[:3]) if metrics else "core metrics reported in paper"
        experiment_hint = main_experiments[0] if main_experiments else "main benchmark experiment"
        return (
            f"Reproduce the minimal main experiment for {task_type or 'the target task'} "
            f"on {dataset_text}, focusing on {metric_text}. "
            f"Priority scenario: {experiment_hint}"
        )

    def _guess_potential_risks(self, paper_text: str, datasets: list[str]) -> list[str]:
        """给出复现风险占位判断。"""
        risks = [
            "Rule-based extraction may miss details buried in tables or appendices.",
            "Environment dependencies and random seeds may affect reproducibility.",
        ]
        lower_text = paper_text.lower()
        if "code" not in lower_text and "github" not in lower_text:
            risks.append("Paper may not clearly reference official code availability.")
        if not datasets:
            risks.append("Dataset names were not confidently detected from text.")
        if "appendix" in lower_text:
            risks.append("Important hyperparameters may only appear in the appendix.")
        return risks
