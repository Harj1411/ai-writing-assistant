"""Configuration, environment loading, and model/temperature defaults."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_ENV_PATH = BASE_DIR / ".env"
DEFAULT_HISTORY_PATH = BASE_DIR / ".writing_history.json"

PROVIDER_GEMINI = "gemini"
PROVIDER_OPENAI = "openai"
SUPPORTED_PROVIDERS: tuple[str, ...] = (PROVIDER_GEMINI, PROVIDER_OPENAI)

PROVIDER_LABELS: Dict[str, str] = {
    PROVIDER_GEMINI: "Google Gemini",
    PROVIDER_OPENAI: "OpenAI",
}

DEFAULT_MODELS: Dict[str, str] = {
    PROVIDER_GEMINI: "gemini-3.5-flash-lite",
    PROVIDER_OPENAI: "gpt-4o-mini",
}

MODEL_PRESETS: Dict[str, List[str]] = {
    PROVIDER_GEMINI: [
        "gemini-3.5-flash-lite",
        "gemini-helium",
        "gemini-4-neon",
        "gemini-4-carbon",
    ],
    PROVIDER_OPENAI: [
        "gpt-4o-mini",
        "gpt-4o",
        "gpt-4.1-mini",
        "gpt-4.1",
    ],
}

TEMPERATURE_MIN = 0.0
TEMPERATURE_MAX = 2.0
DEFAULT_TEMPERATURE = 0.7
DEFAULT_TOP_P = 0.95
DEFAULT_MAX_TOKENS = 2048
DEFAULT_TIMEOUT_SECONDS = 60


@dataclass(frozen=True)
class TemperaturePreset:
    """Named temperature setting with guidance for users."""

    label: str
    value: float
    description: str


TEMPERATURE_PRESETS: tuple[TemperaturePreset, ...] = (
    TemperaturePreset(
        label="Precise",
        value=0.2,
        description="Deterministic, factual, and focused — ideal for code explanations and technical docs.",
    ),
    TemperaturePreset(
        label="Balanced",
        value=0.6,
        description="Natural phrasing with reliable structure — great for emails and everyday writing.",
    ),
    TemperaturePreset(
        label="Expressive",
        value=0.9,
        description="Engaging and varied vocabulary — works well for blogs and storytelling.",
    ),
    TemperaturePreset(
        label="Creative",
        value=1.2,
        description="Bold, punchy, and exploratory — useful for brainstorming and social hooks.",
    ),
)


def describe_temperature(value: float) -> str:
    """Return a concise explanation of how a temperature value affects output."""
    temp = validate_temperature(value)
    if temp <= 0.3:
        return "Very focused & deterministic (best for accuracy and repeatability)."
    if temp <= 0.7:
        return "Balanced clarity & natural flow (best for emails and polished drafts)."
    if temp <= 1.1:
        return "Engaging & varied (best for blogs, narratives, and fresh angles)."
    if temp <= 1.5:
        return "Highly creative & unexpected (best for brainstorming and social posts)."
    return "Experimental & wild (output may lose coherence or drift off-topic)."


def validate_temperature(value: float) -> float:
    """Validate and return a temperature float within [0.0, 2.0]."""
    try:
        temp = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Temperature must be a number between {TEMPERATURE_MIN} and {TEMPERATURE_MAX}.") from exc
    if not (TEMPERATURE_MIN <= temp <= TEMPERATURE_MAX):
        raise ValueError(
            f"Temperature {temp} is out of range. Choose a value between {TEMPERATURE_MIN} and {TEMPERATURE_MAX}."
        )
    return round(temp, 2)


def validate_top_p(value: Optional[float]) -> Optional[float]:
    """Validate optional top_p within (0.0, 1.0]."""
    if value is None:
        return None
    try:
        top_p = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("top_p must be a number in the range (0.0, 1.0].") from exc
    if not (0.0 < top_p <= 1.0):
        raise ValueError(f"top_p {top_p} is out of range. Choose a value in (0.0, 1.0].")
    return round(top_p, 2)


def load_dotenv_file(path: Path = DEFAULT_ENV_PATH, override: bool = False) -> Dict[str, str]:
    """Load simple KEY=VALUE pairs from a .env file into os.environ (stdlib only)."""
    loaded: Dict[str, str] = {}
    if not path.is_file():
        return loaded

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if not key:
            continue
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ('"', "'"):
            value = value[1:-1]
        loaded[key] = value
        if override or not os.environ.get(key):
            os.environ[key] = value
    return loaded


def _get_streamlit_secret(name: str) -> Optional[str]:
    """Read an optional key from Streamlit Cloud secrets without failing outside Streamlit."""
    import sys

    st = sys.modules.get("streamlit")
    if st is None:
        return None
    try:
        runtime = getattr(st, "runtime", None)
        if runtime is not None and not runtime.exists():
            return None
        value = st.secrets.get(name)
        if value:
            return str(value).strip()
    except Exception:
        return None
    return None


def get_api_key(provider: str, explicit_key: Optional[str] = None) -> Optional[str]:
    """Resolve an API key from explicit input, environment variables, or Streamlit secrets."""
    if explicit_key and explicit_key.strip():
        cleaned = explicit_key.strip()
        if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in ('"', "'"):
            cleaned = cleaned[1:-1].strip()
        return cleaned or None

    provider_key = provider.strip().lower()
    if provider_key == PROVIDER_GEMINI:
        for env_name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
            val = (os.getenv(env_name) or _get_streamlit_secret(env_name) or "").strip()
            if val:
                return val
        return None
    if provider_key == PROVIDER_OPENAI:
        val = (os.getenv("OPENAI_API_KEY") or _get_streamlit_secret("OPENAI_API_KEY") or "").strip()
        return val or None
    raise ValueError(f"Unsupported provider: {provider!r}. Expected one of {SUPPORTED_PROVIDERS}.")


def get_openai_base_url() -> str:
    """Return the OpenAI API base URL (supports OpenAI-compatible endpoints)."""
    base = (os.getenv("OPENAI_BASE_URL") or "https://api.openai.com/v1").strip()
    return base.rstrip("/")


def get_default_model(provider: str) -> str:
    """Resolve default model for a provider, honoring environment overrides."""
    provider_key = provider.strip().lower()
    if provider_key == PROVIDER_GEMINI:
        return (os.getenv("GEMINI_MODEL") or DEFAULT_MODELS[PROVIDER_GEMINI]).strip()
    if provider_key == PROVIDER_OPENAI:
        return (os.getenv("OPENAI_MODEL") or DEFAULT_MODELS[PROVIDER_OPENAI]).strip()
    raise ValueError(f"Unsupported provider: {provider!r}. Expected one of {SUPPORTED_PROVIDERS}.")


def get_default_provider() -> str:
    """Determine the preferred default provider based on env configuration."""
    configured = (os.getenv("AI_PROVIDER") or "").strip().lower()
    if configured in SUPPORTED_PROVIDERS:
        return configured
    if get_api_key(PROVIDER_GEMINI):
        return PROVIDER_GEMINI
    if get_api_key(PROVIDER_OPENAI):
        return PROVIDER_OPENAI
    return PROVIDER_GEMINI
