"""Unified LLM client supporting Google Gemini and OpenAI APIs."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

from config import (
    DEFAULT_MAX_TOKENS,
    DEFAULT_TEMPERATURE,
    DEFAULT_TIMEOUT_SECONDS,
    PROVIDER_GEMINI,
    PROVIDER_OPENAI,
    SUPPORTED_PROVIDERS,
    get_api_key,
    get_default_model,
    get_openai_base_url,
    validate_temperature,
    validate_top_p,
)

GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta"


class ProviderError(RuntimeError):
    """Actionable error raised when an LLM provider request fails."""


@dataclass(frozen=True)
class GenerationRequest:
    """Normalized request payload sent to either Gemini or OpenAI."""

    provider: str
    model: str
    system_prompt: str
    user_prompt: str
    temperature: float = DEFAULT_TEMPERATURE
    max_tokens: int = DEFAULT_MAX_TOKENS
    top_p: Optional[float] = None
    json_mode: bool = False
    timeout: int = DEFAULT_TIMEOUT_SECONDS


@dataclass(frozen=True)
class GenerationResponse:
    """Normalized response returned from an LLM provider."""

    text: str
    provider: str
    model: str
    temperature: float
    finish_reason: Optional[str] = None
    usage: Dict[str, Any] = field(default_factory=dict)


def _model_disallows_temperature(model: str) -> bool:
    """Detect OpenAI reasoning models that reject custom temperature values."""
    lower = model.strip().lower()
    return lower.startswith(("o1", "o3", "o4"))


def build_gemini_payload(request: GenerationRequest) -> Dict[str, Any]:
    """Build a Gemini REST generateContent payload."""
    generation_config: Dict[str, Any] = {
        "temperature": validate_temperature(request.temperature),
        "maxOutputTokens": int(request.max_tokens),
    }
    if request.top_p is not None:
        generation_config["topP"] = validate_top_p(request.top_p)
    if request.json_mode:
        generation_config["responseMimeType"] = "application/json"

    payload: Dict[str, Any] = {
        "contents": [
            {
                "role": "user",
                "parts": [{"text": request.user_prompt}],
            }
        ],
        "generationConfig": generation_config,
    }
    if request.system_prompt.strip():
        payload["systemInstruction"] = {
            "parts": [{"text": request.system_prompt.strip()}],
        }
    return payload


def build_openai_payload(request: GenerationRequest) -> Dict[str, Any]:
    """Build an OpenAI Chat Completions REST payload."""
    messages = []
    if request.system_prompt.strip():
        messages.append({"role": "system", "content": request.system_prompt.strip()})
    messages.append({"role": "user", "content": request.user_prompt})

    payload: Dict[str, Any] = {
        "model": request.model,
        "messages": messages,
    }
    if not _model_disallows_temperature(request.model):
        payload["temperature"] = validate_temperature(request.temperature)
        if request.top_p is not None:
            payload["top_p"] = validate_top_p(request.top_p)
        payload["max_tokens"] = int(request.max_tokens)
    else:
        payload["max_completion_tokens"] = int(request.max_tokens)

    if request.json_mode:
        payload["response_format"] = {"type": "json_object"}
    return payload


def _http_post_json(
    url: str,
    payload: Dict[str, Any],
    headers: Dict[str, str],
    timeout: int,
    provider_name: str,
) -> Dict[str, Any]:
    """Send a JSON POST request using stdlib urllib with helpful error messages."""
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        detail = _extract_http_error_detail(exc)
        hint = _status_hint(exc.code, provider_name)
        raise ProviderError(f"{provider_name} API error (HTTP {exc.code}): {detail}{hint}") from exc
    except urllib.error.URLError as exc:
        raise ProviderError(f"Network error contacting {provider_name}: {exc.reason}") from exc
    except TimeoutError as exc:
        raise ProviderError(f"Request to {provider_name} timed out after {timeout}s.") from exc

    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ProviderError(f"{provider_name} returned invalid JSON.") from exc


def _extract_http_error_detail(exc: urllib.error.HTTPError) -> str:
    try:
        raw = exc.read().decode("utf-8", errors="replace")
        data = json.loads(raw)
        if isinstance(data, dict) and "error" in data:
            err = data["error"]
            if isinstance(err, dict):
                return str(err.get("message") or err)
            return str(err)
        return raw[:300]
    except Exception:
        return exc.reason or "Unknown error"


def _status_hint(code: int, provider_name: str) -> str:
    if code == 401 or code == 403:
        return f" Check your {provider_name} API key."
    if code == 404:
        return " Verify the selected model name is available for your account."
    if code == 429:
        return " Rate limit or quota exceeded — retry shortly or check billing."
    return ""


def _parse_gemini_response(data: Dict[str, Any], model: str, temperature: float) -> GenerationResponse:
    candidates = data.get("candidates") or []
    if not candidates:
        feedback = data.get("promptFeedback")
        raise ProviderError(f"Gemini returned no candidates. Details: {feedback or 'empty response'}")

    first = candidates[0]
    parts = (first.get("content") or {}).get("parts") or []
    text = "".join(str(p.get("text", "")) for p in parts if isinstance(p, dict)).strip()
    if not text:
        finish = first.get("finishReason")
        raise ProviderError(f"Gemini returned an empty response (finishReason={finish}).")

    usage_meta = data.get("usageMetadata") or {}
    usage = {
        "prompt_tokens": usage_meta.get("promptTokenCount"),
        "completion_tokens": usage_meta.get("candidatesTokenCount"),
        "total_tokens": usage_meta.get("totalTokenCount"),
    }
    return GenerationResponse(
        text=text,
        provider=PROVIDER_GEMINI,
        model=model,
        temperature=temperature,
        finish_reason=first.get("finishReason"),
        usage={k: v for k, v in usage.items() if v is not None},
    )


def _parse_openai_response(data: Dict[str, Any], model: str, temperature: float) -> GenerationResponse:
    choices = data.get("choices") or []
    if not choices:
        raise ProviderError("OpenAI returned no choices.")

    first = choices[0]
    message = first.get("message") or {}
    content = message.get("content")
    if isinstance(content, list):
        text = "".join(
            str(part.get("text", "")) for part in content if isinstance(part, dict)
        ).strip()
    else:
        text = str(content or "").strip()

    if not text:
        raise ProviderError(f"OpenAI returned an empty response (finish_reason={first.get('finish_reason')}).")

    usage_raw = data.get("usage") or {}
    usage = {
        "prompt_tokens": usage_raw.get("prompt_tokens"),
        "completion_tokens": usage_raw.get("completion_tokens"),
        "total_tokens": usage_raw.get("total_tokens"),
    }
    return GenerationResponse(
        text=text,
        provider=PROVIDER_OPENAI,
        model=str(data.get("model") or model),
        temperature=temperature,
        finish_reason=first.get("finish_reason"),
        usage={k: v for k, v in usage.items() if v is not None},
    )


def _generate_with_gemini_sdk(request: GenerationRequest, api_key: str) -> Optional[GenerationResponse]:
    """Use the official google-genai SDK if installed; return None to fall back to REST."""
    try:
        from google import genai
        from google.genai import types
    except ImportError:
        return None

    try:
        client = genai.Client(api_key=api_key)
        cfg_kwargs: Dict[str, Any] = {
            "temperature": validate_temperature(request.temperature),
            "max_output_tokens": int(request.max_tokens),
        }
        if request.system_prompt.strip():
            cfg_kwargs["system_instruction"] = request.system_prompt.strip()
        if request.top_p is not None:
            cfg_kwargs["top_p"] = validate_top_p(request.top_p)
        if request.json_mode:
            cfg_kwargs["response_mime_type"] = "application/json"

        response = client.models.generate_content(
            model=request.model,
            contents=request.user_prompt,
            config=types.GenerateContentConfig(**cfg_kwargs),
        )
    except Exception as exc:
        msg = str(exc)
        if "API_KEY_INVALID" in msg or "API key not valid" in msg:
            raise ProviderError(
                "Gemini rejected the API key (API_KEY_INVALID). "
                "Paste a valid key from Google AI Studio (https://aistudio.google.com/apikey) — "
                "check for missing characters, accidental quotes, or pasting an OpenAI 'sk-...' key by mistake."
            ) from exc
        if "NOT_FOUND" in msg or "no longer available" in msg:
            raise ProviderError(
                f"Gemini model '{request.model}' is unavailable (404 NOT_FOUND). "
                "Choose another model preset (such as 'gemini-3.5-flash-lite') or enter a custom model ID in the sidebar. "
                f"Details: {msg}"
            ) from exc
        raise ProviderError(f"Gemini SDK error: {msg}") from exc

    text = (getattr(response, "text", None) or "").strip()
    if not text:
        raise ProviderError("Gemini returned an empty response.")

    usage_meta = getattr(response, "usage_metadata", None)
    usage: Dict[str, Any] = {}
    if usage_meta is not None:
        for src, dst in (
            ("prompt_token_count", "prompt_tokens"),
            ("candidates_token_count", "completion_tokens"),
            ("total_token_count", "total_tokens"),
        ):
            val = getattr(usage_meta, src, None)
            if val is not None:
                usage[dst] = val

    finish_reason = None
    candidates = getattr(response, "candidates", None) or []
    if candidates:
        finish_reason = str(getattr(candidates[0], "finish_reason", "") or "") or None

    return GenerationResponse(
        text=text,
        provider=PROVIDER_GEMINI,
        model=request.model,
        temperature=request.temperature,
        finish_reason=finish_reason,
        usage=usage,
    )


def generate_text(
    provider: str,
    system_prompt: str,
    user_prompt: str,
    *,
    model: Optional[str] = None,
    api_key: Optional[str] = None,
    temperature: float = DEFAULT_TEMPERATURE,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    top_p: Optional[float] = None,
    json_mode: bool = False,
    timeout: int = DEFAULT_TIMEOUT_SECONDS,
    prefer_sdk: bool = True,
) -> GenerationResponse:
    """Generate text using either Google Gemini or OpenAI."""
    provider_key = provider.strip().lower()
    if provider_key not in SUPPORTED_PROVIDERS:
        raise ValueError(f"Unsupported provider {provider!r}. Choose from: {', '.join(SUPPORTED_PROVIDERS)}.")

    resolved_key = get_api_key(provider_key, explicit_key=api_key)
    if not resolved_key:
        env_hint = "GEMINI_API_KEY" if provider_key == PROVIDER_GEMINI else "OPENAI_API_KEY"
        raise ProviderError(
            f"Missing API key for {provider_key}. Set {env_hint} in your environment/.env file or enter it in the sidebar."
        )

    resolved_model = (model or get_default_model(provider_key)).strip()
    validated_temp = validate_temperature(temperature)
    validated_top_p = validate_top_p(top_p)

    request = GenerationRequest(
        provider=provider_key,
        model=resolved_model,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        temperature=validated_temp,
        max_tokens=int(max_tokens),
        top_p=validated_top_p,
        json_mode=json_mode,
        timeout=timeout,
    )

    if provider_key == PROVIDER_GEMINI:
        if prefer_sdk:
            sdk_result = _generate_with_gemini_sdk(request, resolved_key)
            if sdk_result is not None:
                return sdk_result

        url = f"{GEMINI_API_BASE}/models/{request.model}:generateContent"
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": resolved_key,
        }
        payload = build_gemini_payload(request)
        data = _http_post_json(url, payload, headers, request.timeout, "Gemini")
        return _parse_gemini_response(data, request.model, validated_temp)

    # PROVIDER_OPENAI (works with OpenAI and OpenAI-compatible endpoints via REST)
    url = f"{get_openai_base_url()}/chat/completions"
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {resolved_key}",
    }
    payload = build_openai_payload(request)
    data = _http_post_json(url, payload, headers, request.timeout, "OpenAI")
    return _parse_openai_response(data, request.model, validated_temp)
