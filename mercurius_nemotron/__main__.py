"""Start: read the settings, load the model in the background (/health answers 503 until it is ready), serve.

Exit 78 — a bad setting (as the other modules of Mercurius). SIGTERM and SIGINT stop the server.
"""

from __future__ import annotations

import logging
import os
import signal
import sys
import threading

from .config import ConfigError, Settings
from .recognizer import Recognizer
from .server import make_server


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", stream=sys.stderr)
    # the Hub client logs every request of a download with its address; one line of our own is enough
    logging.getLogger("httpx").setLevel(logging.WARNING)
    log = logging.getLogger("mercurius_nemotron")
    try:
        settings = Settings.from_env(os.environ)
    except ConfigError as exc:
        log.error("%s", exc)
        return 78
    recognizer = Recognizer(settings)
    server = make_server(settings, recognizer)
    # the first start downloads the model, which takes minutes: the port is open at once, /health says "loading"
    threading.Thread(target=recognizer.load, name="load-model", daemon=True).start()

    def stop(signum: int, frame: object) -> None:
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    log.info("listening on :%d, model %s, language %s, %d threads, %d streams at once", settings.port,
             settings.model, settings.language or "auto", settings.threads, settings.streams)
    server.serve_forever()
    server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
