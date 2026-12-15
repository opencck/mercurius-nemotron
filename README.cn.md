[English](README.md) | [Русский](README.ru.md) | **中文**

# mercurius-nemotron

一个小型服务，在人**说话的同时**把语音转成文字：在本机、用 CPU 运行，音频不会发往任何地方。内部使用
[sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) 运行
[NVIDIA Nemotron 3.5 ASR Streaming 0.6B](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b)。它是
[Mercurius](https://github.com/opencck/mercurius) 的可选服务，也可以单独使用：除了流式识别，它还提供 OpenAI API
的语音转文字路由，用于整段文件。

## API

除 `/health` 外，所有路由都需要 `Authorization: Bearer <NEMOTRON_TOKEN>`。

| 路由 | 响应 |
|---|---|
| `GET /health` | 模型加载完成后返回 `200` `{"status":"ok","module":"nemotron","model":"asr-streaming-0.6b"}`；加载中返回 `503` 和 `"status":"loading"`，加载失败为 `"failed"` |
| `GET /v1/stream` | 一段语音的 WebSocket，见下文 |
| `POST /v1/audio/transcriptions` | multipart 表单：`file`（音频），可选 `language`、`response_format`（`json` 为默认，`text`，`verbose_json`）；`model` 和 `prompt` 会被接收但不使用。响应 `{"text": "…"}` |
| `GET /v1/models` | 已加载的模型 |

### 流

| 谁 | 消息 |
|---|---|
| 客户端 | `{"type":"start","language":"ru"}` —— 可选，在音频之前；不发送则自动检测语言 |
| 客户端 | 二进制消息：16 kHz 单声道有符号 16 位小端 PCM，每条最多四秒 |
| 服务 | `{"type":"partial","text":"…"}` —— 到目前为止听到的全部文字，每次文字变长时发送 |
| 客户端 | `{"type":"end"}` |
| 服务 | `{"type":"final","text":"…"}`，随后关闭连接 |
| 服务 | `{"type":"error","message":"…"}` 并关闭 —— 语音超过上限、客户端无声、帧损坏 |

模型只会追加文字，不会改写已经给出的内容，因此中间文字可以原样显示。开始说话后约一秒半出现最初的文字。

Telegram 语音消息（OGG/Opus）、MP3、M4A、WAV 等整段文件格式由 PyAV 在内存中解码；系统中不需要 ffmpeg。

HTTP 路由的错误采用 OpenAI API 的格式：`401` —— 没有令牌，`413` —— 文件超过上限，`422` —— 音频无法读取，
`503` —— 模型加载中、队列已满或所有流都被占用，`504` —— 文件识别超时。

## 设置

| 变量 | 默认值 | 含义 |
|---|---|---|
| `NEMOTRON_TOKEN` | — | 必填，16 个以上字符（`openssl rand -hex 24`） |
| `NEMOTRON_MODEL` | `asr-streaming-0.6b` | 模型；目前只有这一个 |
| `NEMOTRON_LANGUAGE` | `auto` | 默认语言（`ru`、`en`、`zh`…）；请求中的语言优先 |
| `NEMOTRON_THREADS` | `4` | 模型使用的 CPU 线程数；在我们的测量中超过 4 反而更慢 |
| `NEMOTRON_STREAMS` | `2` | 同时进行的流式语音数；下一个得到 `503` |
| `NEMOTRON_STREAM_SECONDS` | `300` | 一个流中语音的最长时间 |
| `NEMOTRON_IDLE` | `20` | 流等待客户端的秒数 |
| `NEMOTRON_MAX_MB` | `25` | 最大文件 |
| `NEMOTRON_TIMEOUT` | `300` | 单个文件的秒数上限 |
| `NEMOTRON_CONCURRENCY` | `1` | 同时识别的文件数；其余按到达顺序等待 |
| `NEMOTRON_QUEUE` | `8` | 额外等待的文件数；下一个得到 `503` |
| `NEMOTRON_PORT` | `8000` | 端口 |

模型（约 0.7 GB，int8）从固定的版本下载一次到卷 `/models`，并在启动时加载；之后不再需要网络。在桌面处理器的四个
CPU 线程上，它识别语音的速度约为说话速度的 3.5 倍，占用约 1 GB 内存；同时两段语音可以跟上，四段已到极限。
在我们的小规模检查中，词错误率：俄语 15.7 %，英语 13.3 %；中文字错误率 21.1 % —— 与 faster-whisper `small`
在相同录音上的结果接近。数字以文字写出；不区分说话人。

## 运行

```sh
docker build -t mercurius-nemotron .
export NEMOTRON_TOKEN=$(openssl rand -hex 24)
docker run --rm -e NEMOTRON_TOKEN -v $PWD/models:/models -p 8000:8000 mercurius-nemotron
curl -H "Authorization: Bearer $NEMOTRON_TOKEN" -F file=@voice.oga http://127.0.0.1:8000/v1/audio/transcriptions
```

检查：`ruff check .`、`mypy`、`python -m pytest -q`。

## 与 Mercurius 一起使用

服务运行在 compose 配置 `nemotron` 中；只需要该配置和 `NEMOTRON_TOKEN`。在它应答期间，智能体拥有提供方
`nemotron` 及其支持流的语音模型：应用中的听写在人说话的同时被识别。

## 许可证

MIT。sherpa-onnx：Apache-2.0。模型属于 NVIDIA，适用其自身条款
（[OpenMDW-1.1](https://openmdw.ai/license/1-1/)）；模型文件不包含在本仓库中，首次启动时下载。
