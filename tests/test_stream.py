import json
import threading

import pytest
from wsclient import Client

from mercurius_nemotron.config import Settings
from mercurius_nemotron.recognizer import NotReady
from mercurius_nemotron.server import make_server
from mercurius_nemotron.ws import accept_key

TOKEN = "t" * 24
SECOND = b"\x01\x00" * 16000


class FakeSession:
    """A word for every whole second of sound."""

    def __init__(self, language):
        self.language = language
        self.bytes = 0
        self.finished = False

    def push(self, pcm):
        self.bytes += len(pcm)
        return self._text()

    def finish(self):
        self.finished = True
        return (self._text() + " конец").strip()

    def _text(self):
        return " ".join(["слово"] * (self.bytes // 32000))


class FakeRecognizer:
    def __init__(self):
        self.state = "ready"
        self.error = None
        self.sessions = []
        self.raise_ = None

    def open(self, language=None):
        if self.raise_ is not None:
            raise self.raise_
        self.sessions.append(FakeSession(language))
        return self.sessions[-1]


@pytest.fixture
def env():
    settings = Settings.from_env({"NEMOTRON_TOKEN": TOKEN, "NEMOTRON_STREAMS": "1", "NEMOTRON_STREAM_SECONDS": "10",
                                  "NEMOTRON_IDLE": "5"})
    fake = FakeRecognizer()
    server = make_server(settings, fake, host="127.0.0.1", port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server.server_address[1], fake, server
    server.shutdown()
    server.server_close()


def free(server):
    for _ in range(250):
        if server.streaming == 0:
            return True
        threading.Event().wait(0.02)
    return False


def test_a_speech_gives_partials_and_the_final_text(env):
    port, fake, server = env
    c = Client(port, TOKEN)
    assert c.status == 101
    assert c.headers["sec-websocket-accept"] == accept_key(c.key)
    c.text({"type": "start", "language": "ru"})
    c.binary(SECOND[:16000])  # half a second: nothing heard yet, nothing sent
    c.binary(SECOND[:16000])
    assert c.event() == {"type": "partial", "text": "слово"}
    c.binary(SECOND)
    assert c.event() == {"type": "partial", "text": "слово слово"}
    c.text({"type": "end"})
    assert c.event() == {"type": "final", "text": "слово слово конец"}
    assert c.event() == {"closed": 1000}
    assert fake.sessions[0].language == "ru"
    assert fake.sessions[0].finished
    c.close()
    assert free(server)


def test_an_end_without_sound_gives_an_empty_text(env):
    port, fake, _ = env
    c = Client(port, TOKEN)
    c.text({"type": "end"})
    assert c.event() == {"type": "final", "text": ""}
    assert fake.sessions == []
    c.close()


def test_the_language_is_taken_only_before_the_sound(env):
    port, fake, _ = env
    c = Client(port, TOKEN)
    c.binary(SECOND)
    c.event()
    c.text({"type": "start", "language": "en"})
    c.send(1, b"not json")
    c.text(["start"])
    c.text({"type": "end"})
    assert c.event()["type"] == "final"
    assert fake.sessions[0].language is None
    c.close()


@pytest.mark.parametrize("token", [None, "wrong-token-wrong-token"])
def test_token_is_required(env, token):
    port, fake, _ = env
    c = Client(port, token)
    assert c.status == 401
    c.close()


@pytest.mark.parametrize("headers", [{"Upgrade": None}, {"Sec-WebSocket-Key": None}, {"Sec-WebSocket-Version": "8"}])
def test_a_plain_request_is_no_stream(env, headers):
    port, _, server = env
    c = Client(port, TOKEN, headers=headers)
    assert c.status == 400
    c.close()
    assert server.streaming == 0


def test_streams_at_once_are_bounded(env):
    port, _, server = env
    first = Client(port, TOKEN)
    assert first.status == 101
    second = Client(port, TOKEN)
    assert second.status == 503
    assert second.headers["retry-after"] == "10"
    second.close()
    first.close()
    # the place of a client that went away is given back
    assert free(server)
    third = Client(port, TOKEN)
    assert third.status == 101
    third.close()


def test_a_model_that_is_not_ready(env):
    port, fake, _ = env
    fake.state = "loading"
    c = Client(port, TOKEN)
    assert c.status == 503
    c.close()
    fake.state, fake.raise_ = "ready", NotReady("failed")
    c = Client(port, TOKEN)
    c.binary(SECOND)
    assert c.event()["type"] == "error"
    assert c.event() == {"closed": 1013}
    c.close()


def test_a_speech_over_the_limit_is_ended(env):
    port, _, server = env
    c = Client(port, TOKEN)
    for _ in range(11):
        c.binary(SECOND)
    events = []
    while (event := c.event()) is not None:
        events.append(event)
    assert {"type": "error", "message": "the speech is over 10 s"} in events
    assert events[-1] == {"closed": 1009}
    c.close()
    assert free(server)


def test_a_broken_frame_ends_the_link(env):
    port, _, server = env
    c = Client(port, TOKEN)
    c.send(2, b"xx", mask=False)
    assert c.event()["type"] == "error"
    assert c.event() == {"closed": 1002}
    c.close()
    assert free(server)


def test_a_silent_client_is_dropped(env):
    port, _, server = env
    server.settings = Settings.from_env({"NEMOTRON_TOKEN": TOKEN, "NEMOTRON_IDLE": "5"})
    object.__setattr__(server.settings, "idle", 0.2)
    c = Client(port, TOKEN)
    assert c.event() == {"type": "error", "message": "no sound for 0.2 s"}
    assert c.event() == {"closed": 1001}
    c.close()
    assert free(server)


def test_ping_is_answered(env):
    port, _, _ = env
    c = Client(port, TOKEN)
    c.send(9, b"hi")
    assert c.event() == {"pong": b"hi"}
    c.close()


def test_a_failure_of_the_model_says_no_details(env):
    port, fake, _ = env
    fake.raise_ = RuntimeError("secret detail")
    c = Client(port, TOKEN)
    c.binary(SECOND)
    event = c.event()
    assert event == {"type": "error", "message": "the recognition failed"}
    assert "secret" not in json.dumps(event)
    c.close()
