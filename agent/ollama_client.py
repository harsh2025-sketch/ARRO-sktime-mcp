"""Minimal Ollama HTTP client for ARRO."""

from __future__ import annotations

import re

import requests

FALLBACK_TEXT = (
    "Based on the hardware and data profile, I will select "
    "the most appropriate model for this configuration."
)

_RESOLVED_MODEL: str | None = None


def _clamp_llm_text(text: str) -> str:
    """Enforce strict professional tone and maximum sentence count."""
    if not text:
        return FALLBACK_TEXT

    clean = text.replace("!", ".")

    banned_patterns = [
        r"\bdon'?t worry\b",
        r"\bno worries\b",
        r"\brest assured\b",
        r"\bI apologize\b",
        r"\bsorry\b",
    ]
    for pattern in banned_patterns:
        clean = re.sub(pattern, "", clean, flags=re.IGNORECASE)

    clean = re.sub(r"\s+", " ", clean).strip()
    if not clean:
        return FALLBACK_TEXT

    # Keep at most first 3 sentences.
    parts = re.split(r"(?<=[.!?])\s+", clean)
    first_three = [p.strip() for p in parts if p.strip()][:3]
    clamped = " ".join(first_three).strip()
    if not clamped:
        return FALLBACK_TEXT

    return clamped


def _resolve_model(preferred_model: str) -> str:
    """Resolve a working local Ollama model name from installed tags."""
    global _RESOLVED_MODEL

    if _RESOLVED_MODEL is not None:
        return _RESOLVED_MODEL

    try:
        response = requests.get("http://localhost:11434/api/tags", timeout=5)
        response.raise_for_status()
        data = response.json()
        models = data.get("models", [])
        names = [m.get("name") for m in models if isinstance(m, dict) and m.get("name")]
        if not names:
            _RESOLVED_MODEL = preferred_model
            return _RESOLVED_MODEL

        # Prefer the requested model if a tag prefix matches, else known defaults, else first installed.
        preferred_order = [
            preferred_model,
            "llama3",
            "llama3.2",
            "mistral",
            "qwen",
            "gemma",
        ]

        for pref in preferred_order:
            for name in names:
                if name == pref or name.startswith(f"{pref}:"):
                    _RESOLVED_MODEL = name
                    return _RESOLVED_MODEL

        _RESOLVED_MODEL = names[0]
        return _RESOLVED_MODEL
    except Exception:
        _RESOLVED_MODEL = preferred_model
        return _RESOLVED_MODEL


def call_ollama(prompt: str, model: str = "llama3") -> str:
    """Call local Ollama generate endpoint and return plain response text."""
    try:
        resolved_model = _resolve_model(model)
        payload = {"model": resolved_model, "prompt": prompt, "stream": False}
        response = requests.post(
            "http://localhost:11434/api/generate",
            json=payload,
            timeout=30,
        )
        response.raise_for_status()
        data = response.json()
        raw = str(data.get("response", "")).strip() or FALLBACK_TEXT
        return _clamp_llm_text(raw)
    except requests.exceptions.ConnectionError:
        return FALLBACK_TEXT
    except Exception:
        return FALLBACK_TEXT


def check_ollama_running() -> bool:
    """Check whether local Ollama server is available."""
    try:
        response = requests.get("http://localhost:11434/api/tags", timeout=5)
        return response.status_code == 200
    except Exception:
        return False
