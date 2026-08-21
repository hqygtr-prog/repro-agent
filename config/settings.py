"""ReproAgent 全局配置。"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

PROMPTS_DIR = PROJECT_ROOT / "config" / "prompts"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

PROVIDER_KEY_ENV_MAP: dict[str, str] = {
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "deepseek": "DEEPSEEK_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
}

PROVIDER_DEFAULT_BASE_URL: dict[str, str] = {
    "openai": "https://api.openai.com/v1",
    "anthropic": "https://api.anthropic.com",
    "deepseek": "https://api.deepseek.com/v1",
    "openrouter": "https://openrouter.ai/api/v1",
    "local": "http://localhost:8000/v1",
}


def _env_str(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def resolve_llm_api_key(provider: str, llm_api_key: str = "") -> str:
    """解析 LLM API Key；LLM_API_KEY 为空时按 provider 回退。"""
    if llm_api_key.strip():
        return llm_api_key.strip()

    provider_key = PROVIDER_KEY_ENV_MAP.get(provider.lower())
    if provider_key:
        provider_value = _env_str(provider_key)
        if provider_value:
            return provider_value

    if provider.lower() == "local":
        return _env_str("LLM_API_KEY", "EMPTY") or "EMPTY"

    return ""


def resolve_llm_base_url(provider: str, llm_base_url: str = "") -> str:
    """解析 LLM Base URL。"""
    if llm_base_url.strip():
        return llm_base_url.strip()

    if provider.lower() == "local":
        return _env_str("LOCAL_LLM_BASE_URL") or PROVIDER_DEFAULT_BASE_URL["local"]

    return PROVIDER_DEFAULT_BASE_URL.get(provider.lower(), "")


def mask_secret(value: str) -> str:
    """掩码敏感字符串，避免日志泄露真实 API key。"""
    if not value:
        return "(empty)"
    if value.upper() == "EMPTY":
        return "EMPTY"
    if len(value) <= 8:
        return "***"
    return f"{value[:4]}...{value[-4:]}"


@dataclass
class Settings:
    """应用运行配置。"""

    project_root: Path = PROJECT_ROOT
    prompts_dir: Path = PROMPTS_DIR
    outputs_dir: Path = OUTPUTS_DIR

    paper_summary_dir: Path = field(default_factory=lambda: OUTPUTS_DIR / "paper_summary")
    repo_summary_dir: Path = field(default_factory=lambda: OUTPUTS_DIR / "repo_summary")
    consistency_check_dir: Path = field(
        default_factory=lambda: OUTPUTS_DIR / "consistency_check"
    )
    experiment_plans_dir: Path = field(
        default_factory=lambda: OUTPUTS_DIR / "experiment_plans"
    )
    logs_dir: Path = field(default_factory=lambda: OUTPUTS_DIR / "logs")
    reports_dir: Path = field(default_factory=lambda: OUTPUTS_DIR / "reports")
    workspaces_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "workspaces")

    llm_provider: str = field(default_factory=lambda: _env_str("LLM_PROVIDER", "openai"))
    model_name: str = field(
        default_factory=lambda: _env_str("MODEL_NAME") or _env_str("LLM_MODEL")
    )
    llm_base_url: str = field(default_factory=lambda: _env_str("LLM_BASE_URL"))
    llm_api_key: str = field(default_factory=lambda: _env_str("LLM_API_KEY"))

    openai_api_key: str = field(default_factory=lambda: _env_str("OPENAI_API_KEY"))
    anthropic_api_key: str = field(default_factory=lambda: _env_str("ANTHROPIC_API_KEY"))
    deepseek_api_key: str = field(default_factory=lambda: _env_str("DEEPSEEK_API_KEY"))
    openrouter_api_key: str = field(default_factory=lambda: _env_str("OPENROUTER_API_KEY"))
    local_llm_base_url: str = field(
        default_factory=lambda: _env_str("LOCAL_LLM_BASE_URL", "http://localhost:8000/v1")
    )

    max_tokens: int = field(default_factory=lambda: _env_int("MAX_TOKENS", 8192))
    temperature: float = field(default_factory=lambda: _env_float("TEMPERATURE", 0.2))
    request_timeout: int = field(default_factory=lambda: _env_int("REQUEST_TIMEOUT", 120))
    llm_max_prompt_chars: int = field(
        default_factory=lambda: _env_int("LLM_MAX_PROMPT_CHARS", 60000)
    )
    llm_retry_count: int = field(default_factory=lambda: _env_int("LLM_RETRY_COUNT", 2))
    dataset_scanned_files_limit: int = field(
        default_factory=lambda: _env_int("DATASET_SCANNED_FILES_LIMIT", 50)
    )

    llm_model: str = field(default_factory=lambda: _env_str("LLM_MODEL"))

    def __post_init__(self) -> None:
        """统一解析 LLM 配置与 provider fallback。"""
        if not self.model_name and self.llm_model:
            self.model_name = self.llm_model
        if not self.llm_model and self.model_name:
            self.llm_model = self.model_name

        self.llm_api_key = resolve_llm_api_key(self.llm_provider, self.llm_api_key)
        self.llm_base_url = resolve_llm_base_url(self.llm_provider, self.llm_base_url)

    def has_llm_credentials(self) -> bool:
        """是否配置了可用的 LLM 凭证。"""
        if self.llm_provider.lower() == "local":
            return bool(self.llm_base_url)
        return bool(self.llm_api_key)

    def masked_llm_config(self) -> dict[str, str | int | float | bool]:
        """返回可安全写入日志的 LLM 配置摘要（不含真实 key）。"""
        return {
            "llm_provider": self.llm_provider,
            "model_name": self.model_name,
            "llm_base_url": self.llm_base_url,
            "llm_api_key": mask_secret(self.llm_api_key),
            "openai_api_key": mask_secret(self.openai_api_key),
            "anthropic_api_key": mask_secret(self.anthropic_api_key),
            "deepseek_api_key": mask_secret(self.deepseek_api_key),
            "openrouter_api_key": mask_secret(self.openrouter_api_key),
            "local_llm_base_url": self.local_llm_base_url,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "request_timeout": self.request_timeout,
            "llm_max_prompt_chars": self.llm_max_prompt_chars,
            "llm_retry_count": self.llm_retry_count,
            "dataset_scanned_files_limit": self.dataset_scanned_files_limit,
            "has_llm_credentials": self.has_llm_credentials(),
        }

    def effective_max_tokens(self) -> int:
        """推理模型需要更大的输出 token 预算，避免 content 为空。"""
        if "reasoner" in self.model_name.lower():
            return max(self.max_tokens, 16384)
        return self.max_tokens

    def ensure_output_dirs(self) -> None:
        """确保所有输出目录存在。"""
        for path in (
            self.paper_summary_dir,
            self.repo_summary_dir,
            self.consistency_check_dir,
            self.experiment_plans_dir,
            self.logs_dir,
            self.reports_dir,
            self.workspaces_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)

    def load_prompt(self, prompt_name: str) -> str:
        """从 prompts 目录加载提示词模板。"""
        prompt_path = self.prompts_dir / prompt_name
        if not prompt_path.exists():
            raise FileNotFoundError(f"Prompt file not found: {prompt_path}")
        return prompt_path.read_text(encoding="utf-8")


def get_settings() -> Settings:
    """获取默认配置实例。"""
    settings = Settings()
    settings.ensure_output_dirs()
    return settings
