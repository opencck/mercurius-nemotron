"""The streaming model: loaded once, fed 16 kHz sound by pieces, read as it hears. A session is one speech — a
dictation that goes on or a whole file. The model only adds to its text, it does not rewrite what it gave.

The decoding of all sessions goes through one lock: the model is one, and the steps of several speeches take turns.
"""

from __future__ import annotations

import io
import logging
import os
import re
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from .config import MODELS, Settings, normalize_language

logger = logging.getLogger("mercurius_nemotron")

SAMPLE_RATE = 16000
FILES = ("tokens.txt", "encoder.int8.onnx", "decoder.int8.onnx", "joiner.int8.onnx")
# the model hears with a delay of its chunk: silence after the last word lets it give the last word
_TAIL_SECONDS = 1.0
# a file is fed by seconds: the timeout is checked and the other sessions take their turns between them
_FILE_STEP = SAMPLE_RATE


class NotReady(RuntimeError):
    """The model is still loading or failed to load."""


class AudioError(ValueError):
    """The file is not audio the decoder can read."""


class TimedOut(RuntimeError):
    def __init__(self, limit: int) -> None:
        super().__init__(f"the recognition took over {limit} s")
        self.limit = limit


@dataclass(frozen=True)
class Result:
    text: str
    language: str | None
    seconds: float


class FifoGate:
    """Up to `size` holders at once; the others wait and come in by the order they came."""

    def __init__(self, size: int) -> None:
        self._size = size
        self._busy = 0
        self._line: deque[threading.Event] = deque()
        self._lock = threading.Lock()

    def enter(self) -> None:
        with self._lock:
            if self._busy < self._size and not self._line:
                self._busy += 1
                return
            turn = threading.Event()
            self._line.append(turn)
        turn.wait()  # leave() hands its place over: _busy stays counted for us

    def leave(self) -> None:
        with self._lock:
            if self._line:
                self._line.popleft().set()
            else:
                self._busy -= 1


def load_model(settings: Settings) -> Any:
    """The recognizer of sherpa-onnx over the files of the pinned revision; they are downloaded only when missing."""
    import sherpa_onnx  # imported here: the tests run without the model's libraries
    from huggingface_hub import snapshot_download

    repo, revision = MODELS[settings.model]
    kwargs: dict[str, Any] = {"repo_id": repo, "revision": revision, "allow_patterns": list(FILES),
                              "cache_dir": settings.models_dir}
    path: str | None = None
    try:
        path = snapshot_download(local_files_only=True, **kwargs)
    except OSError:  # not on disk (the Hub's LocalEntryNotFoundError is an OSError)
        path = None
    if path is None or not all(os.path.isfile(os.path.join(path, name)) for name in FILES):
        logger.info("model %s is not on disk, downloading it", settings.model)
        path = snapshot_download(**kwargs)
    tokens, encoder, decoder, joiner = (os.path.join(path, name) for name in FILES)
    return sherpa_onnx.OnlineRecognizer.from_transducer(
        tokens=tokens, encoder=encoder, decoder=decoder, joiner=joiner, num_threads=settings.threads,
        sample_rate=SAMPLE_RATE, feature_dim=80, decoding_method="greedy_search")


def decode_audio(data: bytes) -> Any:
    """Mono 16 kHz samples (float32, -1…1) of what PyAV (the FFmpeg libraries) reads: voice .oga/opus, mp3, m4a,
    wav… in memory: the audio is not written to disk."""
    import av
    import numpy as np

    parts: list[Any] = []
    with av.open(io.BytesIO(data), mode="r", metadata_errors="ignore") as container:
        stream = next((s for s in container.streams if s.type == "audio"), None)
        if stream is None:
            raise AudioError("no audio stream")
        resampler = av.AudioResampler(format="s16", layout="mono", rate=SAMPLE_RATE)
        for frame in container.decode(stream):
            parts.extend(out.to_ndarray().reshape(-1) for out in resampler.resample(frame))
        parts.extend(out.to_ndarray().reshape(-1) for out in resampler.resample(None))
    if not parts:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(parts).astype(np.float32) / 32768.0


def pcm_samples(pcm: bytes) -> Any:
    """Samples of the model (float32) from signed 16-bit little-endian PCM."""
    import numpy as np

    return np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0


def silence(seconds: float) -> Any:
    import numpy as np

    return np.zeros(int(SAMPLE_RATE * seconds), dtype=np.float32)


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


class Session:
    """One speech: sound in by pieces, the text heard so far out."""

    def __init__(self, model: Any, lock: threading.Lock, language: str | None) -> None:
        self._model = model
        self._lock = lock
        self._stream = model.create_stream()
        self._stream.set_option("language", language or "auto")
        self._odd = b""
        self._ended = False
        self.samples = 0

    def push(self, pcm: bytes) -> str:
        """More 16-bit PCM; a byte left over from an odd piece waits for the next one."""
        data = self._odd + pcm
        cut = len(data) - len(data) % 2
        self._odd = data[cut:]
        return self.feed(pcm_samples(data[:cut])) if cut else self.text()

    def feed(self, samples: Any) -> str:
        if self._ended:
            return self.text()
        self.samples += len(samples)
        self._stream.accept_waveform(SAMPLE_RATE, samples)
        return self._decode()

    def finish(self) -> str:
        """Ends the sound and gives the whole text."""
        if not self._ended:
            self._stream.accept_waveform(SAMPLE_RATE, silence(_TAIL_SECONDS))
            self._stream.input_finished()
            self._ended = True
        return self._decode()

    def text(self) -> str:
        return _clean(str(self._model.get_result(self._stream)))

    def _decode(self) -> str:
        while True:
            # one step under the lock: the steps of several speeches take turns
            with self._lock:
                if not self._model.is_ready(self._stream):
                    break
                self._model.decode_stream(self._stream)
        return self.text()


class Recognizer:
    def __init__(
        self,
        settings: Settings,
        load_model: Callable[[Settings], Any] = load_model,
        decode: Callable[[bytes], Any] = decode_audio,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._settings = settings
        self._load_model = load_model
        self._decode = decode
        self._clock = clock
        self._model: Any = None
        self._lock = threading.Lock()
        self._gate = FifoGate(settings.concurrency)
        self.state = "loading"
        self.error: str | None = None

    def load(self) -> None:
        """Load the model; the state becomes ready or failed (with the class of the error, not its text)."""
        try:
            self._model = self._load_model(self._settings)
        except Exception as exc:
            self.state, self.error = "failed", type(exc).__name__
            logger.error("model %s failed to load: %s", self._settings.model, type(exc).__name__)
            return
        self.state = "ready"
        logger.info("model %s is ready", self._settings.model)

    def language(self, requested: str | None) -> str | None:
        """The request's language when the model knows it; auto — detect; otherwise the language of the settings."""
        if requested is not None and requested.strip().lower() == "auto":
            return None
        return normalize_language(requested) or self._settings.language

    def open(self, language: str | None = None) -> Session:
        model = self._model
        if self.state != "ready" or model is None:
            raise NotReady(self.state)
        return Session(model, self._lock, self.language(language))

    def transcribe(self, data: bytes, language: str | None = None) -> Result:
        session = self.open(language)
        try:
            audio = self._decode(data)
        except AudioError:
            raise
        except (TypeError, AttributeError, ImportError, NameError):
            raise  # a fault of the program, not of the file
        except Exception as exc:  # the decoder's own errors (PyAV) say what is wrong with the file
            raise AudioError(str(exc)[:300] or type(exc).__name__) from None
        self._gate.enter()
        try:
            deadline = self._clock() + self._settings.timeout
            for at in range(0, len(audio), _FILE_STEP):
                if self._clock() > deadline:
                    raise TimedOut(self._settings.timeout)
                session.feed(audio[at:at + _FILE_STEP])
            text = session.finish()
        finally:
            self._gate.leave()
        return Result(text, self.language(language), round(len(audio) / SAMPLE_RATE, 2))
