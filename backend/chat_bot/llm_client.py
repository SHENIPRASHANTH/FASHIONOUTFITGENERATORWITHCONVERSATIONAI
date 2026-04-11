import os
from pathlib import Path

import requests
from dotenv import find_dotenv, load_dotenv
from groq import Groq


DEFAULT_GROQ_MODEL = "llama-3.3-70b-versatile"
DEFAULT_HF_FALLBACK_MODELS = [
    "Qwen/Qwen2.5-7B-Instruct",
    "meta-llama/Llama-3.1-8B-Instruct",
    "Qwen/Qwen2.5-72B-Instruct",
    "deepseek-ai/DeepSeek-V3-0324",
]
HF_ROUTER_URL = "https://router.huggingface.co/v1/chat/completions"


class LLMProviderError(RuntimeError):
    pass


def _load_environment():
    backend_env = Path(__file__).resolve().parents[1] / ".env"
    if backend_env.exists():
        load_dotenv(backend_env, override=False)

    cwd_env = find_dotenv(usecwd=True)
    if cwd_env:
        load_dotenv(cwd_env, override=False)

    discovered_env = find_dotenv()
    if discovered_env:
        load_dotenv(discovered_env, override=False)


_load_environment()


def _env_flag(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _split_models(raw_value: str | None) -> list[str]:
    if not raw_value:
        return []
    return [model.strip() for model in raw_value.split(",") if model.strip()]


def _extract_content(payload: dict) -> str:
    choices = payload.get("choices") or []
    if not choices:
        raise LLMProviderError("LLM response did not contain any choices.")

    message = choices[0].get("message") or {}
    content = message.get("content")

    if isinstance(content, str):
        return content

    if isinstance(content, list):
        text_parts = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                text_parts.append(item.get("text", ""))
        joined = "".join(text_parts).strip()
        if joined:
            return joined

    raise LLMProviderError("LLM response did not contain text content.")


def get_groq_model() -> str:
    return os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL)


def get_hf_fallback_models() -> list[str]:
    configured = _split_models(os.getenv("HF_FALLBACK_MODELS"))
    return configured or DEFAULT_HF_FALLBACK_MODELS


def get_hf_token() -> str | None:
    return (
        os.getenv("HF_TOKEN")
        or os.getenv("HUGGINGFACEHUB_API_TOKEN")
        or os.getenv("HUGGING_FACE_HUB_TOKEN")
    )


def _call_groq(messages: list[dict]) -> tuple[str, dict]:
    groq_api_key = os.getenv("GROQ_API_KEY")
    if not groq_api_key:
        raise LLMProviderError("GROQ_API_KEY is not configured.")

    client = Groq(api_key=groq_api_key)
    model = get_groq_model()
    response = client.chat.completions.create(
        model=model,
        messages=messages,
    )

    content = response.choices[0].message.content
    if not content:
        raise LLMProviderError("Groq returned an empty response.")

    return content, {"provider": "groq", "model": model}


def _call_huggingface(messages: list[dict], model: str) -> tuple[str, dict]:
    hf_token = get_hf_token()
    if not hf_token:
        raise LLMProviderError("HF_TOKEN is not configured.")

    timeout = int(os.getenv("HF_TIMEOUT_SECONDS", "45"))
    max_tokens = int(os.getenv("HF_MAX_TOKENS", "512"))
    response = requests.post(
        HF_ROUTER_URL,
        headers={
            "Authorization": f"Bearer {hf_token}",
            "Content-Type": "application/json",
        },
        json={
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": 0,
        },
        timeout=timeout,
    )
    response.raise_for_status()
    payload = response.json()
    return _extract_content(payload), {"provider": "huggingface", "model": model}


def complete_chat(messages: list[dict]) -> tuple[str, dict]:
    errors: list[str] = []

    if _env_flag("GROQ_ENABLED", True):
        try:
            return _call_groq(messages)
        except Exception as exc:
            errors.append(f"groq: {exc}")

    if _env_flag("HF_FALLBACK_ENABLED", True):
        for model in get_hf_fallback_models():
            try:
                return _call_huggingface(messages, model)
            except Exception as exc:
                errors.append(f"huggingface[{model}]: {exc}")

    joined_errors = " | ".join(errors) if errors else "No providers were enabled."
    raise LLMProviderError(f"All configured LLM providers failed. {joined_errors}")
