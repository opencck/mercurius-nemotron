"""Settings from the environment, checked once at start: a bad value stops the service, the message names the variable
and never its value."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass

_LANGUAGE = re.compile(r"^[a-z]{2,3}$")

# The models the service can load: the name it answers by -> the repository of the ONNX files and its pinned revision.
# The files are the export of nvidia/nemotron-3.5-asr-streaming-0.6b for sherpa-onnx (int8, a chunk of 560 ms).
MODELS: dict[str, tuple[str, str]] = {
    "asr-streaming-0.6b": (
        "csukuangfj2/sherpa-onnx-nemotron-3.5-asr-streaming-0.6b-560ms-int8-2026-06-11",
        "ab43d895f5985b1bbab8b6eac8607fcdc05343f3",
    ),
}

# The languages the model takes as a prompt; another code is recognised with the language detected (auto)
LANGUAGES = frozenset({
    "en", "es", "de", "fr", "it", "ar", "ja", "ko", "pt", "ru", "hi", "zh", "vi", "he", "nl", "cs", "da", "pl", "no",
    "sv", "th", "tr", "bg", "el", "et", "fi", "hr", "hu", "lt", "lv", "ro", "sk", "uk", "mt", "sl",
})


class ConfigError(ValueError):
    """A setting is missing or out of range."""


def _int(env: Mapping[str, str], name: str, default: int, low: int, high: int) -> int:
    raw = env.get(name, "").strip()
    if raw == "":
        return default
    try:
        value = int(raw)
    except ValueError:
        raise ConfigError(f"{name} must be a whole number from {low} to {high}") from None
    if not low <= value <= high:
        raise ConfigError(f"{name} must be a whole number from {low} to {high}")
    return value


def normalize_language(value: str | None) -> str | None:
    """A language the model knows (ru, en, zh…) from ru, RU, ru-RU or ru_RU; None for auto, empty or unknown."""
    if value is None:
        return None
    raw = value.strip().lower().replace("_", "-").split("-", 1)[0]
    return raw if _LANGUAGE.match(raw) and raw in LANGUAGES else None


@dataclass(frozen=True)
class Settings:
    token: str
    model: str = "asr-streaming-0.6b"
    language: str | None = None
    threads: int = 4
    streams: int = 2
    stream_seconds: int = 300
    idle: int = 20
    max_bytes: int = 25 * 1024 * 1024
    timeout: int = 300
    concurrency: int = 1
    queue: int = 8
    port: int = 8000
    models_dir: str = "/models"

    @classmethod
    def from_env(cls, env: Mapping[str, str]) -> Settings:
        token = env.get("NEMOTRON_TOKEN", "").strip()
        if len(token) < 16:
            raise ConfigError("NEMOTRON_TOKEN must be at least 16 characters (openssl rand -hex 24)")
        model = env.get("NEMOTRON_MODEL", "").strip() or cls.model
        if model not in MODELS:
            raise ConfigError(f"NEMOTRON_MODEL must be one of: {', '.join(MODELS)}")
        raw_language = env.get("NEMOTRON_LANGUAGE", "").strip()
        language = normalize_language(raw_language)
        if language is None and raw_language.lower() not in ("", "auto"):
            raise ConfigError("NEMOTRON_LANGUAGE must be auto or a language the model knows (ru, en, zh…)")
        return cls(
            token=token,
            model=model,
            language=language,
            threads=_int(env, "NEMOTRON_THREADS", cls.threads, 1, 64),
            streams=_int(env, "NEMOTRON_STREAMS", cls.streams, 1, 32),
            stream_seconds=_int(env, "NEMOTRON_STREAM_SECONDS", cls.stream_seconds, 10, 3600),
            idle=_int(env, "NEMOTRON_IDLE", cls.idle, 5, 600),
            max_bytes=_int(env, "NEMOTRON_MAX_MB", 25, 1, 500) * 1024 * 1024,
            timeout=_int(env, "NEMOTRON_TIMEOUT", cls.timeout, 10, 3600),
            concurrency=_int(env, "NEMOTRON_CONCURRENCY", cls.concurrency, 1, 16),
            queue=_int(env, "NEMOTRON_QUEUE", cls.queue, 0, 256),
            port=_int(env, "NEMOTRON_PORT", cls.port, 1, 65535),
            models_dir=env.get("NEMOTRON_MODELS_DIR", "").strip() or cls.models_dir,
        )
