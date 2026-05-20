"""日志诊断 Agent。"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Optional

from config.settings import Settings, get_settings
from tools.result_parser import LogParseResult, ResultParser

ERROR_TYPES = (
    "dependency_error",
    "cuda_error",
    "path_error",
    "dataset_format_error",
    "version_conflict",
    "missing_file",
    "import_error",
    "permission_error",
    "oom_error",
    "timeout_error",
    "runtime_error",
    "unknown_error",
)

ERROR_TYPE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "cuda_error",
        re.compile(
            r"cuda|cudnn|gpu|torch\.cuda|device-side assert|no kernel image",
            re.IGNORECASE,
        ),
    ),
    (
        "import_error",
        re.compile(r"ImportError|ModuleNotFoundError|No module named", re.IGNORECASE),
    ),
    (
        "dependency_error",
        re.compile(
            r"ModuleNotFoundError|No module named|pip install|requirements? not satisfied|PackageNotFoundError",
            re.IGNORECASE,
        ),
    ),
    (
        "missing_file",
        re.compile(
            r"FileNotFoundError|No such file or directory|cannot find file|ENOENT",
            re.IGNORECASE,
        ),
    ),
    (
        "path_error",
        re.compile(
            r"Invalid path|path does not exist|working directory|cannot access path|FileNotFoundError",
            re.IGNORECASE,
        ),
    ),
    (
        "dataset_format_error",
        re.compile(
            r"column|csv|parse|parser|shape|dimension|dtype|label|dataframe|empty file",
            re.IGNORECASE,
        ),
    ),
    (
        "version_conflict",
        re.compile(
            r"incompatible|version conflict|requires .*? but|ImportError: .* version",
            re.IGNORECASE,
        ),
    ),
    (
        "runtime_error",
        re.compile(
            r"RuntimeError|ValueError|KeyError|IndexError|TypeError|Traceback|Exception",
            re.IGNORECASE,
        ),
    ),
    (
        "permission_error",
        re.compile(
            r"PermissionError|Access is denied|Operation not permitted|WinError 5|errno 13",
            re.IGNORECASE,
        ),
    ),
    (
        "oom_error",
        re.compile(
            r"out of memory|CUDA out of memory|MemoryError|Cannot allocate memory|Killed process",
            re.IGNORECASE,
        ),
    ),
    (
        "timeout_error",
        re.compile(
            r"timed out after|TimeoutExpired|deadline exceeded|Command timed out",
            re.IGNORECASE,
        ),
    ),
)


class LogAgent:
    """分析实验执行日志，诊断失败原因并给出修复建议。"""

    PROMPT_FILE = "log_diagnosis_prompt.txt"

    def __init__(
        self,
        llm_client: Optional[Any] = None,
        settings: Optional[Settings] = None,
    ) -> None:
        self.llm_client = llm_client
        self.settings = settings or get_settings()
        self.parser = ResultParser()

    def build_prompt(self, log_result: dict[str, Any], experiment_plan: Optional[dict[str, Any]] = None) -> str:
        """构造 LLM 诊断提示词。"""
        template = self.settings.load_prompt(self.PROMPT_FILE)
        log_text = self._compose_log_text(log_result)
        plan_text = json.dumps(experiment_plan or {}, ensure_ascii=False, indent=2)
        if len(log_text) > 12000:
            log_text = log_text[:12000] + "\n\n[... truncated ...]"
        return template.replace("{execution_log}", log_text).replace("{experiment_plan}", plan_text)

    def diagnose_runtime_failure(
        self,
        log_result: dict[str, Any],
        experiment_plan: Optional[dict[str, Any]] = None,
        failure_stage: str = "unknown",
        install_log_text: str = "",
        system_profile: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        """面向 workspace runtime 的失败诊断。"""
        combined_log = self._compose_runtime_log_text(log_result, install_log_text)
        diagnosis = self.diagnose_log(
            {
                **log_result,
                "stdout": combined_log,
                "stderr": log_result.get("stderr", ""),
            },
            experiment_plan=experiment_plan,
        )
        diagnosis["failure_stage"] = failure_stage
        diagnosis["runtime_context"] = self._build_runtime_context(
            failure_stage=failure_stage,
            system_profile=system_profile or {},
            install_log_text=install_log_text,
        )
        diagnosis["fix_suggestions"] = self._merge_runtime_suggestions(
            diagnosis.get("error_type", "unknown_error"),
            diagnosis.get("fix_suggestions", []),
            failure_stage=failure_stage,
            system_profile=system_profile or {},
        )
        diagnosis["minimal_fix_steps"] = diagnosis["fix_suggestions"][:3]
        return diagnosis

    def diagnose_log(
        self,
        log_result: dict[str, Any],
        experiment_plan: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        """诊断命令执行日志。"""
        if log_result.get("status") == "rejected":
            return self._diagnose_rejected_command(log_result)

        log_text = self._compose_log_text(log_result)
        if self.llm_client is not None:
            prompt = self.build_prompt(log_result, experiment_plan)
            llm_result = self._extract_with_llm(prompt)
            if llm_result:
                return self._normalize_diagnosis(llm_result, log_result, log_text)

        return self._diagnose_with_rules(log_result, log_text)

    def classify_error(self, log_text: str) -> str:
        """根据日志文本分类错误类型。"""
        if not log_text.strip():
            return "unknown_error"

        lowered = log_text.lower()
        if "command rejected by safety policy" in lowered:
            return "runtime_error"

        if "timed out" in lowered or "timeout" in lowered:
            return "timeout_error"

        matched_types: list[str] = []
        for error_type, pattern in ERROR_TYPE_PATTERNS:
            if pattern.search(log_text):
                matched_types.append(error_type)

        if not matched_types:
            return "unknown_error"

        priority = [
            "timeout_error",
            "oom_error",
            "permission_error",
            "cuda_error",
            "import_error",
            "dependency_error",
            "missing_file",
            "path_error",
            "dataset_format_error",
            "version_conflict",
            "runtime_error",
        ]
        for error_type in priority:
            if error_type in matched_types:
                return error_type
        return matched_types[0]

    def suggest_fix(self, error_type: str, log_text: str) -> list[str]:
        """根据错误类型给出最小修复建议。"""
        suggestions = {
            "dependency_error": [
                "Check whether the repo dependency file matches the current environment.",
                "Run `pip install -r requirements.txt` inside the repo root if packages are missing.",
                "Verify the missing module name shown in the traceback and install only that package if needed.",
            ],
            "cuda_error": [
                "Confirm CUDA/cuDNN version compatibility with the installed PyTorch build.",
                "If GPU is unavailable, rerun with CPU-only settings or disable CUDA in repo config.",
                "Check whether the command accidentally assumes a GPU device index that does not exist.",
            ],
            "path_error": [
                "Verify the working directory is the official repo root.",
                "Check whether dataset_path, save_dir, or filename arguments point to existing local paths.",
                "Confirm relative paths in the command match the repo README examples.",
            ],
            "dataset_format_error": [
                "Open the selected CSV and verify required columns such as Data/Label exist.",
                "Confirm the filename stem passed to the repo command matches an existing local file.",
                "Check whether the repo expects a directory name via --data_direc rather than a full file path.",
            ],
            "version_conflict": [
                "Compare installed package versions with requirements.txt or README dependency pins.",
                "Create a clean virtual environment and reinstall the pinned dependencies.",
                "Check for mixed conda/pip installations causing incompatible binary packages.",
            ],
            "missing_file": [
                "Verify the referenced file or directory exists under the repo or dataset path.",
                "Check whether the command omitted required arguments such as --filename or --data_direc.",
                "Ensure generated output directories exist or can be created by the repo script.",
            ],
            "import_error": [
                "Install the missing Python module reported in the traceback.",
                "Run the command from the repo root so local package imports resolve correctly.",
                "Check whether PYTHONPATH needs to include the repo root for local modules.",
            ],
            "runtime_error": [
                "Inspect the last traceback frame to identify the failing repo line.",
                "Reduce the run to the smoke-test file before retrying the main experiment.",
                "Check whether required config files such as HP_list.py or config files need editing.",
            ],
            "permission_error": [
                "Ensure the command only writes inside workspace/outputs or workspace/logs.",
                "Avoid modifying files outside the isolated workspace boundary.",
                "On Windows, run the workspace runtime with write access to the workspace directory.",
            ],
            "oom_error": [
                "Reduce batch size, sequence length, or model size for the smoke test.",
                "Close other GPU/CPU intensive processes before retrying.",
                "If GPU memory is insufficient, switch to CPU-only execution for validation.",
            ],
            "timeout_error": [
                "Increase CommandRunner timeout for long-running training jobs if appropriate.",
                "Start with a smaller smoke-test subset before running the full main experiment.",
                "Check whether the command is waiting on missing input paths or interactive prompts.",
            ],
            "unknown_error": [
                "Review stderr lines near the final traceback for the first concrete failure message.",
                "Retry with the smallest smoke-test command from experiment_plan.json.",
                "Compare the failed command against README examples and confirm each argument manually.",
            ],
        }

        base = list(suggestions.get(error_type, suggestions["unknown_error"]))

        module_match = re.search(r"No module named ['\"]([^'\"]+)['\"]", log_text)
        if module_match:
            module_name = module_match.group(1)
            base.insert(0, f"Install missing module explicitly: pip install {module_name}")

        file_match = re.search(r"No such file or directory: ['\"]([^'\"]+)['\"]", log_text)
        if file_match:
            missing_path = file_match.group(1)
            base.insert(0, f"Create or correct the missing path: {missing_path}")

        return base[:5]

    def save_diagnosis(self, diagnosis: dict[str, Any], output_dir: str | Path) -> Path:
        """保存 log_diagnosis.json。"""
        output_directory = Path(output_dir)
        output_directory.mkdir(parents=True, exist_ok=True)
        output_path = output_directory / "log_diagnosis.json"
        output_path.write_text(json.dumps(diagnosis, ensure_ascii=False, indent=2), encoding="utf-8")
        return output_path

    def process_diagnosis(
        self,
        log_result: dict[str, Any],
        experiment_plan: Optional[dict[str, Any]] = None,
        output_dir: Optional[str | Path] = None,
    ) -> dict[str, Any]:
        """执行诊断并保存结果。"""
        diagnosis = self.diagnose_log(log_result, experiment_plan)
        target_dir = Path(output_dir) if output_dir else self.settings.logs_dir
        output_path = self.save_diagnosis(diagnosis, target_dir)
        return {
            "diagnosis": diagnosis,
            "output_path": str(output_path),
        }

    def diagnose_from_log(
        self,
        log_path: str | Path,
        experiment_plan: dict[str, Any],
    ) -> dict[str, Any]:
        """从日志 JSON 或文本文件读取并诊断。"""
        path = Path(log_path)
        if path.suffix.lower() == ".json":
            log_result = json.loads(path.read_text(encoding="utf-8"))
        else:
            log_text = path.read_text(encoding="utf-8", errors="ignore")
            log_result = {
                "command": "",
                "stdout": log_text,
                "stderr": "",
                "return_code": -1,
                "status": "failed",
            }
        return self.diagnose_log(log_result, experiment_plan)

    def run(
        self,
        log_result: dict[str, Any],
        experiment_plan: Optional[dict[str, Any]] = None,
        output_dir: Optional[str | Path] = None,
    ) -> dict[str, Any]:
        """执行完整日志诊断流程。"""
        return self.process_diagnosis(log_result, experiment_plan, output_dir)

    def _diagnose_with_rules(self, log_result: dict[str, Any], log_text: str) -> dict[str, Any]:
        """无 LLM 时使用规则诊断。"""
        parse_result = self.parser.parse_log_text(log_text)
        error_type = self.classify_error(log_text)
        fix_suggestions = self.suggest_fix(error_type, log_text)
        status = self._resolve_status(log_result, parse_result)

        return self._normalize_diagnosis(
            {
                "status": status,
                "error_type": error_type,
                "summary": self._build_summary(log_result, parse_result, error_type),
                "errors": parse_result.error_lines[:20],
                "warnings": parse_result.warning_lines[:20],
                "root_causes": self._infer_root_causes(error_type, log_text),
                "fix_suggestions": fix_suggestions,
                "minimal_fix_steps": fix_suggestions[:3],
            },
            log_result,
            log_text,
        )

    def _diagnose_rejected_command(self, log_result: dict[str, Any]) -> dict[str, Any]:
        """诊断被安全策略拒绝的命令。"""
        reason = log_result.get("rejection_reason", "Command rejected by safety policy.")
        return {
            "status": "failed",
            "error_type": "runtime_error",
            "summary": f"Command was not executed: {reason}",
            "errors": [log_result.get("stderr", reason)],
            "warnings": [],
            "root_causes": ["Command failed ReproAgent safety checks before execution."],
            "fix_suggestions": [
                "Review the command and remove host-destructive operations such as sudo or rm -rf /.",
                "Use workspace venv python/pip instead of modifying the system Python environment.",
                "Regenerate a safer command candidate from experiment_plan.json.",
            ],
            "minimal_fix_steps": [
                "Select a Python command from experiment_plan.json command_candidates.",
                "Remove sudo, rm -rf /, chmod -R 777 /, or remote pipe-to-shell patterns.",
            ],
            "command_ref": {
                "command": log_result.get("command", ""),
                "status": log_result.get("status", "rejected"),
                "work_dir": log_result.get("work_dir", ""),
            },
            "extraction_mode": "rule_based",
        }

    def _normalize_diagnosis(
        self,
        diagnosis: dict[str, Any],
        log_result: dict[str, Any],
        log_text: str,
    ) -> dict[str, Any]:
        """补齐诊断字段。"""
        return {
            "status": diagnosis.get("status", "unknown"),
            "error_type": diagnosis.get("error_type", self.classify_error(log_text)),
            "summary": diagnosis.get("summary", ""),
            "errors": diagnosis.get("errors", []),
            "warnings": diagnosis.get("warnings", []),
            "root_causes": diagnosis.get("root_causes", []),
            "fix_suggestions": diagnosis.get("fix_suggestions", []),
            "minimal_fix_steps": diagnosis.get(
                "minimal_fix_steps",
                diagnosis.get("fix_suggestions", [])[:3],
            ),
            "command_ref": {
                "command": log_result.get("command", ""),
                "return_code": log_result.get("return_code"),
                "status": log_result.get("status", ""),
                "duration": log_result.get("duration"),
                "work_dir": log_result.get("work_dir", ""),
            },
            "extraction_mode": "llm" if self.llm_client else "rule_based",
        }

    def _compose_log_text(self, log_result: dict[str, Any]) -> str:
        """组合 stdout/stderr 供诊断使用。"""
        parts = [
            f"Command: {log_result.get('command', '')}",
            f"Status: {log_result.get('status', '')}",
            f"Return Code: {log_result.get('return_code', '')}",
            "",
            "--- STDOUT ---",
            log_result.get("stdout", ""),
            "",
            "--- STDERR ---",
            log_result.get("stderr", ""),
        ]
        return "\n".join(parts)

    def _compose_runtime_log_text(self, log_result: dict[str, Any], install_log_text: str) -> str:
        """组合 runtime 执行日志与 install.log。"""
        parts = [self._compose_log_text(log_result)]
        if install_log_text.strip():
            parts.extend(["", "--- INSTALL LOG ---", install_log_text])
        return "\n".join(parts)

    def _build_runtime_context(
        self,
        failure_stage: str,
        system_profile: dict[str, Any],
        install_log_text: str,
    ) -> dict[str, Any]:
        """构建 runtime 诊断上下文。"""
        nvidia = system_profile.get("nvidia_smi") or {}
        torch_info = system_profile.get("torch") or {}
        recommendations = system_profile.get("recommendations") or []
        return {
            "failure_stage": failure_stage,
            "has_install_log": bool(install_log_text.strip()),
            "gpu_detected": bool(nvidia.get("available")),
            "torch_cuda_available": bool(torch_info.get("cuda_available")),
            "recommendations": recommendations,
            "stage_interpretation": self._interpret_failure_stage(
                failure_stage,
                nvidia=nvidia,
                torch_info=torch_info,
            ),
        }

    def _interpret_failure_stage(
        self,
        failure_stage: str,
        nvidia: dict[str, Any],
        torch_info: dict[str, Any],
    ) -> str:
        """解释失败阶段。"""
        if failure_stage == "environment_setup":
            return "Environment installation failed inside workspace/venv."
        if failure_stage == "smoke_test":
            return "Smoke test failed before main experiments were attempted."
        if failure_stage == "main_experiments":
            if nvidia.get("available") and torch_info.get("installed") and not torch_info.get("cuda_available"):
                return "Main experiment failed; GPU driver exists but framework CUDA is unavailable, CPU fallback may still work."
            return "Main experiment command failed after smoke testing."
        return "Runtime failure stage is unknown."

    def _merge_runtime_suggestions(
        self,
        error_type: str,
        base_suggestions: list[str],
        failure_stage: str,
        system_profile: dict[str, Any],
    ) -> list[str]:
        """合并 runtime 场景建议。"""
        suggestions = list(base_suggestions)
        nvidia = system_profile.get("nvidia_smi") or {}
        torch_info = system_profile.get("torch") or {}

        if failure_stage == "environment_setup":
            suggestions.insert(0, "Inspect workspace/logs/install.log for the first pip/venv failure.")
        elif failure_stage == "smoke_test":
            suggestions.insert(0, "Fix smoke test before running main experiment commands.")
        elif failure_stage == "main_experiments":
            suggestions.insert(0, "Compare the failed main command against README examples and smoke test arguments.")

        if error_type == "cuda_error" and nvidia.get("available") and not torch_info.get("cuda_available"):
            suggestions.insert(0, "CUDA driver is present but PyTorch GPU support is unavailable; retry with CPU-only settings.")

        if error_type == "path_error":
            suggestions.insert(0, "Verify dataset_path mapping under workspace/repo/datasets or outputs/dataset_path.json.")

        deduped: list[str] = []
        for item in suggestions:
            if item not in deduped:
                deduped.append(item)
        return deduped[:6]

    def _resolve_status(self, log_result: dict[str, Any], parse_result: LogParseResult) -> str:
        """判定执行状态。"""
        if log_result.get("status") == "success" and log_result.get("return_code") == 0:
            return "success"
        if log_result.get("status") == "timeout":
            return "partial"
        if parse_result.has_errors or log_result.get("return_code") not in (0, None):
            return "failed"
        return "success"

    def _build_summary(
        self,
        log_result: dict[str, Any],
        parse_result: LogParseResult,
        error_type: str,
    ) -> str:
        """生成诊断摘要。"""
        command = log_result.get("command", "")
        status = log_result.get("status", "unknown")
        return (
            f"Command `{command}` finished with status `{status}` and error_type `{error_type}`. "
            f"{parse_result.summary}"
        )

    def _infer_root_causes(self, error_type: str, log_text: str) -> list[str]:
        """推断根因列表。"""
        causes = {
            "dependency_error": ["Required Python package is missing from the current environment."],
            "cuda_error": ["GPU/CUDA environment is unavailable or incompatible with installed binaries."],
            "path_error": ["Repo command points to a non-existent local path or wrong working directory."],
            "dataset_format_error": ["Selected dataset file format or columns do not match repo expectations."],
            "version_conflict": ["Installed package versions conflict with repo dependency pins."],
            "missing_file": ["A required input/output file path referenced by the repo does not exist."],
            "import_error": ["Local module import failed, often due to missing dependency or wrong cwd."],
            "permission_error": ["Process attempted to write or access a protected path."],
            "oom_error": ["Process exceeded available CPU/GPU memory during execution."],
            "timeout_error": ["Command exceeded the configured execution timeout."],
            "runtime_error": ["Repo script raised a runtime exception during execution."],
            "unknown_error": ["Failure signature is unclear from the current log excerpt."],
        }
        result = list(causes.get(error_type, causes["unknown_error"]))

        if "Traceback" in log_text:
            result.append("Python traceback detected; inspect the last stack frame for the first failing line.")
        return result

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
