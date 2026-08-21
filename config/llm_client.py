"""LLM 客户端：基于 Settings 调用 OpenAI-compatible / Anthropic API。"""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from typing import Any, Optional

from config.logger import log_phase
from config.settings import Settings, get_settings, mask_secret


class LLMClientError(Exception):
    """LLM 调用失败。"""


class LLMClient:
    """统一 LLM 调用客户端，兼容 agents 中的 invoke/chat/generate 接口。"""

    ANTHROPIC_VERSION = "2023-06-01"

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        if not settings.model_name:
            raise LLMClientError("MODEL_NAME is not configured.")
        if not settings.has_llm_credentials():
            raise LLMClientError("LLM credentials are not configured.")

    def invoke(self, prompt: str) -> str:
        """发送 prompt 并返回模型文本响应。"""
        prompt = prompt.strip()
        if not prompt:
            raise LLMClientError("Prompt is empty.")

        provider = self.settings.llm_provider.lower()
        model = self.settings.model_name
        prompt_chars = len(prompt)
        log_phase("LLM", "RUNNING", f"provider={provider} model={model} prompt_chars={prompt_chars}")
        started = time.perf_counter()

        attempts = max(1, self.settings.llm_retry_count)
        last_error: Exception | None = None
        for attempt in range(1, attempts + 1):
            try:
                if provider == "anthropic":
                    response = self._invoke_anthropic(prompt)
                else:
                    response = self._invoke_openai_compatible(prompt)
                elapsed = time.perf_counter() - started
                log_phase(
                    "LLM",
                    "SUCCESS",
                    f"provider={provider} model={model} duration={elapsed:.2f}s "
                    f"response_chars={len(response)} attempt={attempt}/{attempts}",
                )
                return response
            except Exception as exc:
                last_error = exc
                elapsed = time.perf_counter() - started
                if attempt < attempts:
                    log_phase(
                        "LLM",
                        "WARNING",
                        f"provider={provider} model={model} attempt={attempt}/{attempts} "
                        f"duration={elapsed:.2f}s error={exc}; retrying",
                    )
                    time.sleep(min(2 * attempt, 5))
                    continue
                log_phase(
                    "LLM",
                    "FAILED",
                    f"provider={provider} model={model} duration={elapsed:.2f}s error={exc}",
                )
                raise

        if last_error:
            raise last_error
        raise LLMClientError("LLM invoke failed without a captured error.")

    def chat(self, prompt: str) -> str:
        return self.invoke(prompt)

    def generate(self, prompt: str) -> str:
        return self.invoke(prompt)

    def complete(self, prompt: str) -> str:
        return self.invoke(prompt)

    def __call__(self, prompt: str) -> str:
        return self.invoke(prompt)

    def _invoke_openai_compatible(self, prompt: str) -> str:
        base_url = self._normalize_base_url(self.settings.llm_base_url)
        url = f"{base_url}/chat/completions"
        payload = {
            "model": self.settings.model_name,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": self.settings.effective_max_tokens(),
            "temperature": self.settings.temperature,
        }
        headers = {"Content-Type": "application/json"}
        api_key = self.settings.llm_api_key
        if api_key and api_key.upper() != "EMPTY":
            headers["Authorization"] = f"Bearer {api_key}"

        response_data = self._post_json(url, payload, headers)
        choices = response_data.get("choices") or []
        if not choices:
            raise LLMClientError(f"LLM response missing choices: {self._safe_response_preview(response_data)}")
        choice = choices[0]
        message = choice.get("message") or {}
        content = self._extract_message_text(message)
        if not content.strip():
            finish_reason = choice.get("finish_reason", "unknown")
            raise LLMClientError(
                f"LLM returned empty content (finish_reason={finish_reason}). "
                f"Preview: {self._safe_response_preview(response_data)}"
            )
        return content

    @staticmethod
    def _extract_message_text(message: dict[str, Any]) -> str:
        """从 OpenAI-compatible message 提取文本，兼容 reasoning 模型。"""
        content = message.get("content", "")
        if isinstance(content, list):
            text_parts = [
                part.get("text", "")
                for part in content
                if isinstance(part, dict) and part.get("type") == "text"
            ]
            content = "\n".join(text_parts)
        content = str(content).strip()
        if content:
            return content

        reasoning = str(message.get("reasoning_content", "")).strip()
        if not reasoning:
            return ""

        json_match = re.search(r"\{.*\}", reasoning, flags=re.DOTALL)
        if json_match:
            return json_match.group(0).strip()
        return reasoning

    def _invoke_anthropic(self, prompt: str) -> str:
        base_url = self._normalize_base_url(self.settings.llm_base_url or "https://api.anthropic.com")
        url = f"{base_url}/v1/messages"
        payload = {
            "model": self.settings.model_name,
            "max_tokens": self.settings.max_tokens,
            "temperature": self.settings.temperature,
            "messages": [{"role": "user", "content": prompt}],
        }
        headers = {
            "Content-Type": "application/json",
            "x-api-key": self.settings.llm_api_key,
            "anthropic-version": self.ANTHROPIC_VERSION,
        }
        response_data = self._post_json(url, payload, headers)
        content_blocks = response_data.get("content") or []
        text_parts = [
            block.get("text", "")
            for block in content_blocks
            if isinstance(block, dict) and block.get("type") == "text"
        ]
        content = "\n".join(part for part in text_parts if part).strip()
        if not content:
            raise LLMClientError(f"Anthropic response missing text: {self._safe_response_preview(response_data)}")
        return content

    def _post_json(self, url: str, payload: dict[str, Any], headers: dict[str, str]) -> dict[str, Any]:
        body = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=self.settings.request_timeout) as response:
                raw = response.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            error_body = exc.read().decode("utf-8", errors="replace")
            raise LLMClientError(
                f"LLM HTTP {exc.code} for provider `{self.settings.llm_provider}`: {error_body[:1000]}"
            ) from exc
        except urllib.error.URLError as exc:
            raise LLMClientError(
                f"LLM network error for `{self.settings.llm_base_url}`: {exc.reason}"
            ) from exc

        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise LLMClientError(f"LLM returned non-JSON response: {raw[:500]}") from exc

        if isinstance(data, dict) and data.get("error"):
            raise LLMClientError(f"LLM API error: {data['error']}")
        if not isinstance(data, dict):
            raise LLMClientError("LLM response root is not a JSON object.")
        return data

    @staticmethod
    def _normalize_base_url(base_url: str) -> str:
        return base_url.rstrip("/")

    @staticmethod
    def _safe_response_preview(response_data: dict[str, Any]) -> str:
        preview = json.dumps(response_data, ensure_ascii=False)[:500]
        return preview


def get_llm_client(settings: Optional[Settings] = None) -> Optional[LLMClient]:
    """根据 Settings 创建 LLM 客户端；配置不完整时返回 None。"""
    resolved = settings or get_settings()
    if not resolved.has_llm_credentials():
        return None
    if not resolved.model_name:
        return None
    try:
        return LLMClient(resolved)
    except LLMClientError:
        return None


def describe_llm_status(settings: Optional[Settings] = None) -> dict[str, Any]:
    """返回可安全展示的 LLM 状态，不包含真实 key。"""
    resolved = settings or get_settings()
    client = get_llm_client(resolved)
    return {
        **resolved.masked_llm_config(),
        "llm_client_ready": client is not None,
    }
