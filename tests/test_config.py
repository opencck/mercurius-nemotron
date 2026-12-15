import pytest

from mercurius_nemotron.config import MODELS, ConfigError, Settings, normalize_language

TOKEN = "t" * 24


def test_defaults():
    s = Settings.from_env({"NEMOTRON_TOKEN": TOKEN})
    assert s.token == TOKEN
    assert s.model == "asr-streaming-0.6b"
    assert s.language is None
    assert (s.threads, s.streams, s.stream_seconds, s.idle) == (4, 2, 300, 20)
    assert (s.max_bytes, s.timeout, s.concurrency, s.queue) == (25 * 1024 * 1024, 300, 1, 8)
    assert (s.port, s.models_dir) == (8000, "/models")


def test_values():
    s = Settings.from_env({
        "NEMOTRON_TOKEN": TOKEN,
        "NEMOTRON_LANGUAGE": "RU",
        "NEMOTRON_THREADS": "2",
        "NEMOTRON_STREAMS": "4",
        "NEMOTRON_STREAM_SECONDS": "60",
        "NEMOTRON_IDLE": "10",
        "NEMOTRON_MAX_MB": "10",
        "NEMOTRON_TIMEOUT": "60",
        "NEMOTRON_CONCURRENCY": "2",
        "NEMOTRON_QUEUE": "0",
    })
    assert (s.language, s.threads, s.streams, s.stream_seconds, s.idle) == ("ru", 2, 4, 60, 10)
    assert (s.max_bytes, s.timeout, s.concurrency, s.queue) == (10 * 1024 * 1024, 60, 2, 0)


def test_the_models_are_pinned_to_a_revision():
    for repo, revision in MODELS.values():
        assert "/" in repo
        assert len(revision) == 40


@pytest.mark.parametrize(("value", "expected"), [
    ("ru", "ru"), ("RU", "ru"), ("ru-RU", "ru"), ("zh_CN", "zh"), ("auto", None), ("", None), (None, None),
    ("tlh", None), ("russian", None),
])
def test_normalize_language(value, expected):
    assert normalize_language(value) == expected


def test_short_token_is_refused():
    with pytest.raises(ConfigError, match="NEMOTRON_TOKEN"):
        Settings.from_env({"NEMOTRON_TOKEN": "short"})


def test_missing_token_is_refused():
    with pytest.raises(ConfigError, match="NEMOTRON_TOKEN"):
        Settings.from_env({})


@pytest.mark.parametrize(("name", "value"), [
    ("NEMOTRON_THREADS", "0"),
    ("NEMOTRON_THREADS", "x"),
    ("NEMOTRON_STREAMS", "0"),
    ("NEMOTRON_STREAM_SECONDS", "5"),
    ("NEMOTRON_IDLE", "1"),
    ("NEMOTRON_MAX_MB", "501"),
    ("NEMOTRON_TIMEOUT", "5"),
    ("NEMOTRON_CONCURRENCY", "0"),
    ("NEMOTRON_QUEUE", "-1"),
    ("NEMOTRON_LANGUAGE", "russian"),
    ("NEMOTRON_MODEL", "small"),
])
def test_bad_values_are_refused(name, value):
    with pytest.raises(ConfigError, match=name):
        Settings.from_env({"NEMOTRON_TOKEN": TOKEN, name: value})


def test_the_message_does_not_carry_the_value():
    with pytest.raises(ConfigError) as caught:
        Settings.from_env({"NEMOTRON_TOKEN": "secret-short"})
    assert "secret" not in str(caught.value)
