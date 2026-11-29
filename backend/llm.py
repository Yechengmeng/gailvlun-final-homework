"""Local configuration and shared OpenAI-compatible client helpers."""

import re
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import dotenv_values
from openai import APIStatusError, OpenAI

DOTENV = Path(__file__).resolve().parents[1] / ".env"


@dataclass(frozen=True)
class LLMConfig:
    base_url: str = field(repr=False)
    api_key: str = field(repr=False)
    model: str


def load_config(path: Path = DOTENV):
    values = dotenv_values(path, interpolate=False) if path.is_file() else {}
    base_url, api_key, model = (
        (values.get(name) or "").strip()
        for name in ("LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL")
    )
    if not all((base_url, api_key, model)):
        return None
    return LLMConfig(base_url, api_key, model)


def make_client(config: LLMConfig, *, timeout: float = 45):
    return OpenAI(base_url=config.base_url, api_key=config.api_key, timeout=timeout, max_retries=0)


def safe_error(error: Exception, config: LLMConfig) -> str:
    if isinstance(error, APIStatusError):
        body = error.body
        if isinstance(body, dict):
            body = body.get("error", body)
        message = body.get("message", "") if isinstance(body, dict) else str(body or "")
        message = re.sub(r"(?i)(bearer\s+)[^\s,\"']+", r"\1[REDACTED]", str(message))
        message = message.replace(config.api_key, "[REDACTED]")
        message = message.replace(config.base_url, "[BASE_URL]")
        return f"{type(error).__name__} (HTTP {error.status_code}): {message[:420]}"
    return type(error).__name__


def assistant_message(message):
    payload = {"role": "assistant", "content": message.content}
    if message.tool_calls:
        payload["tool_calls"] = [call.model_dump(exclude_none=True) for call in message.tool_calls]
    # Some compatible reasoning models require this field on tool-call continuation.
    reasoning = getattr(message, "reasoning_content", None)
    if reasoning is not None:
        payload["reasoning_content"] = reasoning
    return payload
