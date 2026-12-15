**English** | [Русский](README.ru.md) | [中文](README.cn.md)

# mercurius-nemotron

A small service that turns speech into text **while it is spoken**, on the machine itself, on a CPU, without sending
the audio anywhere. It runs [NVIDIA Nemotron 3.5 ASR Streaming 0.6B](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b)
with [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx). It is an optional service of
[Mercurius](https://github.com/opencck/mercurius) and can be used on its own: besides the stream it answers the
speech-to-text route of the OpenAI API for whole files.

## API

Every route except `/health` needs `Authorization: Bearer <NEMOTRON_TOKEN>`.

| Route | Answer |
|---|---|
| `GET /health` | `200` `{"status":"ok","module":"nemotron","model":"asr-streaming-0.6b"}` once the model is loaded; `503` with `"status":"loading"` while it loads, `"failed"` when it did not load |
| `GET /v1/stream` | a WebSocket of one speech, see below |
| `POST /v1/audio/transcriptions` | multipart form: `file` (audio), optional `language`, `response_format` (`json` — default, `text`, `verbose_json`); `model` and `prompt` are accepted and not used. Answer `{"text": "…"}` |
| `GET /v1/models` | the loaded model |

### The stream

| Who | Message |
|---|---|
| client | `{"type":"start","language":"ru"}` — optional, before the sound; without it the language is detected |
| client | binary messages: 16 kHz mono signed 16-bit little-endian PCM, up to four seconds in one |
| service | `{"type":"partial","text":"…"}` — the whole text heard so far, each time it grows |
| client | `{"type":"end"}` |
| service | `{"type":"final","text":"…"}`, then the link is closed |
| service | `{"type":"error","message":"…"}` and a close — the speech is over the limit, the client is silent, a broken frame |

The model only adds to its text and does not rewrite what it gave, so a partial text can be shown as it is. The first
words come about a second and a half after the speech starts.

Voice messages of Telegram (OGG/Opus), MP3, M4A, WAV and other formats of whole files are decoded in memory by PyAV;
no ffmpeg in the system is needed.

Errors of the HTTP routes are in the form of the OpenAI API: `401` without the token, `413` for a file over the limit,
`422` when the audio cannot be read, `503` while the model is loading, when the queue is full or all streams are
taken, `504` when a file runs over the timeout.

## Settings

| Variable | Default | Meaning |
|---|---|---|
| `NEMOTRON_TOKEN` | — | required, 16+ characters (`openssl rand -hex 24`) |
| `NEMOTRON_MODEL` | `asr-streaming-0.6b` | the model; the only one for now |
| `NEMOTRON_LANGUAGE` | `auto` | the default language (`ru`, `en`, `zh`…); the request's language wins |
| `NEMOTRON_THREADS` | `4` | CPU threads of the model; more than 4 made it slower in our measurements |
| `NEMOTRON_STREAMS` | `2` | speeches streamed at once; the next one gets `503` |
| `NEMOTRON_STREAM_SECONDS` | `300` | the longest speech of a stream |
| `NEMOTRON_IDLE` | `20` | seconds a stream waits for its client |
| `NEMOTRON_MAX_MB` | `25` | the largest file |
| `NEMOTRON_TIMEOUT` | `300` | seconds for one file |
| `NEMOTRON_CONCURRENCY` | `1` | files recognized at once; the others wait in the order they came |
| `NEMOTRON_QUEUE` | `8` | files waiting beyond them; the next one gets `503` |
| `NEMOTRON_PORT` | `8000` | the port |

The model (about 0.7 GB, int8) is downloaded once into the volume `/models` from a pinned revision and loaded at
start; after that no network is needed. On four CPU threads of a desktop processor it recognizes speech about 3.5
times faster than it is spoken and takes about 1 GB of memory; two speeches at once keep up, four are at the edge.
Word error rate in our small check: Russian 15.7 %, English 13.3 %; Chinese 21.1 % of characters — close to
faster-whisper `small` on the same recordings. Numbers are written in words; speakers are not told apart.

## Run

```sh
docker build -t mercurius-nemotron .
export NEMOTRON_TOKEN=$(openssl rand -hex 24)
docker run --rm -e NEMOTRON_TOKEN -v $PWD/models:/models -p 8000:8000 mercurius-nemotron
curl -H "Authorization: Bearer $NEMOTRON_TOKEN" -F file=@voice.oga http://127.0.0.1:8000/v1/audio/transcriptions
```

Checks: `ruff check .`, `mypy`, `python -m pytest -q`.

## Use with Mercurius

The service runs in the compose profile `nemotron`; the profile and `NEMOTRON_TOKEN` are all it takes. While it
answers, the agent has the provider `nemotron` with a speech model that takes a stream: a dictation in the app is
recognised while the person speaks.

## License

MIT. sherpa-onnx: Apache-2.0. The model is NVIDIA's and comes under its own terms
([OpenMDW-1.1](https://openmdw.ai/license/1-1/)); its files are not part of this repository and are downloaded at the
first start.
