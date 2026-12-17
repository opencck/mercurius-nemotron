import json
import threading

import numpy as np
import pytest

from mercurius_nemotron.config import Settings
from mercurius_nemotron.recognizer import AudioError, FifoGate, NotReady, Recognizer, TimedOut, words_of

TOKEN = "t" * 24


class FakeStream:
    def __init__(self):
        self.samples = 0
        self.options = {}
        self.finished = False
        self.decoded = 0

    def set_option(self, name, value):
        self.options[name] = value

    def accept_waveform(self, rate, samples):
        assert rate == 16000
        assert samples.dtype == np.float32
        self.samples += len(samples)

    def input_finished(self):
        self.finished = True


class FakeModel:
    """Gives a word for every second of sound it decoded, a step of decoding is half a second."""

    def __init__(self):
        self.streams = []

    def create_stream(self):
        self.streams.append(FakeStream())
        return self.streams[-1]

    def is_ready(self, stream):
        return stream.samples - stream.decoded >= 8000

    def decode_stream(self, stream):
        stream.decoded += 8000

    def get_result(self, stream):
        return "  ".join(["слово"] * (stream.decoded // 16000)) + " "

    def get_result_as_json_string(self, stream):
        # a word of two pieces for every second decoded: "\u2581сло" at the second, "во" a third later
        n = stream.decoded // 16000
        tokens, times = [], []
        for i in range(n):
            tokens += ["\u2581сло", "во"]
            times += [float(i), i + 0.33]
        return json.dumps({"text": "", "tokens": tokens, "timestamps": times})


def recognizer(env=None, **kwargs):
    model = FakeModel()
    settings = Settings.from_env({"NEMOTRON_TOKEN": TOKEN, **(env or {})})
    r = Recognizer(settings, load_model=lambda s: model, **kwargs)
    r.load()
    return r, model


def test_a_file_gives_its_words_with_their_time():
    r, _ = recognizer()
    session = r.open()
    session.feed(np.zeros(32000, dtype=np.float32))
    assert [(w.word, w.start, w.end) for w in session.words()] == [("слово", 0.0, 1.0), ("слово", 1.0, 1.63)]
    words = words_of(["\u2581при", "вет", "\u2581мир", " ", 5], [0.0, 0.2, 0.8, 0.9, 1.0])
    assert [(w.word, w.start, w.end) for w in words] == [("привет", 0.0, 0.8), ("мир", 0.8, 1.1)]
    assert words_of([], []) == ()
    # the model of the service gives the space as a token of its own before a word
    tokens = [" ", "I", "t", " is", " ", "a", " very", " ", "ol", "d", ","]
    words = words_of(tokens, [0.5, 0.5, 0.6, 0.7, 0.8, 0.8, 0.9, 1.3, 1.3, 1.4, 1.5])
    assert [w.word for w in words] == ["It", "is", "a", "very", "old,"]
    assert (words[-1].start, words[-1].end) == (1.3, 1.8)


def pcm(seconds):
    return (np.ones(int(16000 * seconds)) * 1000).astype("<i2").tobytes()


def test_not_ready_until_loaded():
    r = Recognizer(Settings.from_env({"NEMOTRON_TOKEN": TOKEN}), load_model=lambda s: FakeModel())
    assert r.state == "loading"
    with pytest.raises(NotReady):
        r.open()
    r.load()
    assert r.state == "ready"


def test_failed_load_keeps_the_class_of_the_error():
    def boom(settings):
        raise RuntimeError("a path with a secret")

    r = Recognizer(Settings.from_env({"NEMOTRON_TOKEN": TOKEN}), load_model=boom)
    r.load()
    assert (r.state, r.error) == ("failed", "RuntimeError")


def test_a_session_gives_the_text_as_it_hears():
    r, model = recognizer()
    session = r.open("ru-RU")
    assert model.streams[0].options == {"language": "ru"}
    assert session.push(pcm(0.25)) == ""
    assert session.push(pcm(0.75)) == "слово"
    assert session.push(pcm(1)) == "слово слово"
    # the end adds a second of silence so that the model gives its last word
    assert session.finish() == "слово слово слово"
    assert model.streams[0].finished
    assert session.samples == 32000


def test_nothing_is_fed_after_the_end():
    r, model = recognizer()
    session = r.open()
    session.finish()
    session.push(pcm(1))
    assert model.streams[0].samples == 16000


def test_an_odd_piece_waits_for_its_other_byte():
    r, model = recognizer()
    session = r.open()
    data = pcm(1)
    session.push(data[:1001])
    assert model.streams[0].samples == 500
    session.push(data[1001:])
    assert model.streams[0].samples == 16000


@pytest.mark.parametrize(("requested", "default", "expected"), [
    (None, "", "auto"), ("auto", "ru", "auto"), ("en-US", "ru", "en"), ("xx", "ru", "ru"), ("tlh", "", "auto"),
    (None, "zh", "zh"),
])
def test_language(requested, default, expected):
    r, model = recognizer({"NEMOTRON_LANGUAGE": default})
    r.open(requested)
    assert model.streams[0].options["language"] == expected


def test_transcribes_a_file():
    r, model = recognizer(decode=lambda data: np.zeros(40000, dtype=np.float32))
    result = r.transcribe(b"voice", "ru")
    assert (result.text, result.language, result.seconds) == ("слово слово слово", "ru", 2.5)


def test_what_is_not_audio():
    def decode(data):
        raise ValueError("Invalid data found when processing input")

    r, _ = recognizer(decode=decode)
    with pytest.raises(AudioError, match="Invalid data"):
        r.transcribe(b"text")


def test_a_fault_of_the_program_is_not_a_fault_of_the_file():
    def decode(data):
        raise TypeError("bug")

    r, _ = recognizer(decode=decode)
    with pytest.raises(TypeError):
        r.transcribe(b"x")


def test_a_file_over_the_timeout_is_cut():
    now = [0.0]

    def clock():
        now[0] += 6
        return now[0]

    r, model = recognizer({"NEMOTRON_TIMEOUT": "10"}, decode=lambda data: np.zeros(16000 * 60, dtype=np.float32),
                          clock=clock)
    with pytest.raises(TimedOut):
        r.transcribe(b"long")
    assert model.streams[0].samples < 16000 * 60
    # the place of the file is given back: the next one is not stuck
    assert r._gate._busy == 0


def test_gate_lets_in_by_the_order_of_coming():
    gate = FifoGate(1)
    gate.enter()
    order = []
    threads = []
    for name in ("a", "b", "c"):
        def work(n=name):
            gate.enter()
            order.append(n)
            gate.leave()

        t = threading.Thread(target=work)
        t.start()
        threads.append(t)
        for _ in range(200):
            if len(gate._line) == len(threads):
                break
            threading.Event().wait(0.01)
    gate.leave()
    for t in threads:
        t.join(5)
    assert order == ["a", "b", "c"]
