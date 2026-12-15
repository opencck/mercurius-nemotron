# Speech to text on this host while it is spoken: NVIDIA Nemotron 3.5 ASR Streaming 0.6B on the CPU (sherpa-onnx)
# behind a WebSocket and an OpenAI-compatible POST /v1/audio/transcriptions. One image for amd64 and arm64; audio
# files are decoded by PyAV in memory, no ffmpeg in the system. The model is downloaded once to /models.
# A module of the Mercurius agent: https://github.com/opencck/mercurius
FROM python:3.12-slim-bookworm
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HOME=/tmp \
    HF_HOME=/models/hub \
    HF_HUB_DISABLE_TELEMETRY=1 \
    HF_HUB_DISABLE_PROGRESS_BARS=1
COPY requirements.txt /app/requirements.txt
RUN pip install -r /app/requirements.txt \
    && useradd --system --uid 10080 --home /models nemotron \
    && mkdir -p /models && chown nemotron /models
COPY mercurius_nemotron /app/mercurius_nemotron
WORKDIR /app
USER nemotron
EXPOSE 8000
VOLUME /models
# 503 until the model is loaded (the first start downloads it): the start period covers the download
HEALTHCHECK --interval=30s --timeout=5s --start-period=900s --retries=3 \
    CMD ["python", "-c", "import sys,urllib.request;sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health',timeout=4).status==200 else 1)"]
ENTRYPOINT ["python", "-m", "mercurius_nemotron"]
