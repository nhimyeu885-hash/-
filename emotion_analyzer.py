"""
Emotion analyzer using OpenAI-compatible chat completion API.
"""

from __future__ import annotations

import json
import os
import re
from typing import Dict

import requests

EMOTION_TAGS = (
    "calm",
    "joy",
    "warm",
    "serious",
    "sad",
    "angry",
    "surprised",
    "neutral",
)


def normalize_emotion(value: str, default: str = "calm") -> str:
    raw = (value or "").strip().lower()
    if raw in EMOTION_TAGS:
        return raw
    return default


def _resolve_config() -> Dict[str, str]:
    base_url = (
        os.getenv("EMOTION_BASE_URL", "").strip()
        or os.getenv("OPENAI_BASE_URL", "").strip()
        or "https://api.openai.com/v1"
    )
    api_key = (
        os.getenv("EMOTION_API_KEY", "").strip()
        or os.getenv("OPENAI_API_KEY", "").strip()
        or os.getenv("AUDIO_TRANSCRIBE_API_KEY", "").strip()
    )
    model = os.getenv("EMOTION_MODEL", "gpt-4o-mini").strip()
    return {
        "base_url": base_url.rstrip("/"),
        "api_key": api_key,
        "model": model,
    }


def _extract_tag(raw: str) -> str:
    clean = (raw or "").strip()
    if not clean:
        return "calm"

    try:
        data = json.loads(clean)
        if isinstance(data, dict):
            if "emotion" in data:
                return normalize_emotion(str(data.get("emotion", "")))
            if "label" in data:
                return normalize_emotion(str(data.get("label", "")))
    except Exception:
        pass

    fenced = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", clean, flags=re.IGNORECASE)
    if fenced:
        return _extract_tag(fenced.group(1))

    lower = clean.lower()
    for tag in EMOTION_TAGS:
        if re.search(rf"\b{re.escape(tag)}\b", lower):
            return tag
    return "calm"


def analyze_emotion(text: str) -> Dict[str, str]:
    """
    Analyze emotion from text and return normalized emotion tag.

    Returns:
        {"emotion": "...", "error": "..."}
    """
    content = (text or "").strip()
    if not content:
        return {"emotion": "calm", "error": "empty-input"}

    cfg = _resolve_config()
    if not cfg["api_key"]:
        return {"emotion": "calm", "error": "missing-api-key"}

    endpoint = f"{cfg['base_url']}/chat/completions"
    system_prompt = (
        "You classify user emotion. Reply with strict JSON only: "
        '{"emotion":"one_of(calm,joy,warm,serious,sad,angry,surprised,neutral)"}'
    )
    user_prompt = (
        "Classify the dominant emotion tag from this text. "
        "Choose one tag only.\n\n"
        f"Text:\n{content[:4000]}"
    )
    payload = {
        "model": cfg["model"],
        "temperature": 0,
        "max_tokens": 48,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }

    try:
        response = requests.post(
            endpoint,
            headers={
                "Authorization": f"Bearer {cfg['api_key']}",
                "Content-Type": "application/json",
            },
            json=payload,
            timeout=45,
        )
        response.raise_for_status()
        data = response.json()
        raw = ""
        choices = data.get("choices") if isinstance(data, dict) else None
        if isinstance(choices, list) and choices:
            message = choices[0].get("message", {})
            if isinstance(message, dict):
                raw = str(message.get("content", "")).strip()
        return {"emotion": _extract_tag(raw), "error": ""}
    except Exception as e:
        return {"emotion": "calm", "error": str(e)}

