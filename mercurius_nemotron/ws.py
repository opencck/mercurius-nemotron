"""The server side of a WebSocket (RFC 6455) over the streams of an HTTP handler: the handshake key, whole messages
in (fragments joined, pings answered), text and close out. No extensions, no compression; a message over the limit
ends the link."""

from __future__ import annotations

import base64
import hashlib
import struct
from io import BufferedIOBase

_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
_TEXT, _BINARY, _CLOSE, _PING, _PONG = 0x1, 0x2, 0x8, 0x9, 0xA
# empty fragments cost no bytes of the limit: their number is bounded as well
_FRAGMENTS = 256


class ProtocolError(Exception):
    """The client broke the protocol or sent a message over the limit."""


def accept_key(key: str) -> str:
    """The Sec-WebSocket-Accept of a Sec-WebSocket-Key."""
    digest = hashlib.sha1((key + _GUID).encode("ascii", "replace"), usedforsecurity=False).digest()
    return base64.b64encode(digest).decode("ascii")


class WebSocket:
    def __init__(self, rfile: BufferedIOBase, wfile: BufferedIOBase, limit: int) -> None:
        self._rfile = rfile
        self._wfile = wfile
        self._limit = limit
        self.closed = False

    def recv(self) -> str | bytes | None:
        """The next message: text or bytes; None — the client closed the link or went away."""
        kind = 0
        parts: list[bytes] = []
        size = 0
        while True:
            head = self._rfile.read(2)
            if len(head) < 2:
                self.closed = True
                return None
            fin, opcode = head[0] & 0x80, head[0] & 0x0F
            if head[0] & 0x70 or not head[1] & 0x80:
                raise ProtocolError("a frame with an extension or without a mask")
            length = head[1] & 0x7F
            if length == 126:
                length = int(struct.unpack("!H", self._exact(2))[0])
            elif length == 127:
                length = int(struct.unpack("!Q", self._exact(8))[0])
            if length > self._limit or size + length > self._limit:
                raise ProtocolError("a message over the limit")
            mask = self._exact(4)
            payload = self._exact(length)
            payload = bytes(b ^ mask[i & 3] for i, b in enumerate(payload)) if length < 512 else _unmask(payload, mask)
            if opcode == _CLOSE:
                self.close(1000)
                return None
            if opcode == _PING:
                self._frame(_PONG, payload[:125])
                continue
            if opcode == _PONG:
                continue
            if opcode in (_TEXT, _BINARY):
                if parts:
                    raise ProtocolError("a new message inside a fragmented one")
                kind = opcode
            elif opcode != 0 or kind == 0:
                raise ProtocolError("an unknown frame")
            parts.append(payload)
            size += length
            if len(parts) > _FRAGMENTS:
                raise ProtocolError("a message in too many fragments")
            if fin:
                data = b"".join(parts)
                return data.decode("utf-8", "replace") if kind == _TEXT else data

    def send_text(self, text: str) -> None:
        self._frame(_TEXT, text.encode("utf-8"))

    def close(self, code: int = 1000) -> None:
        if self.closed:
            return
        self.closed = True
        try:
            self._frame(_CLOSE, struct.pack("!H", code))
        except OSError:
            pass  # the client is gone already

    def _exact(self, count: int) -> bytes:
        data = self._rfile.read(count) if count else b""
        if len(data) < count:
            raise ProtocolError("the link ended inside a frame")
        return data

    def _frame(self, opcode: int, payload: bytes) -> None:
        length = len(payload)
        if length < 126:
            head = struct.pack("!BB", 0x80 | opcode, length)
        elif length < 65536:
            head = struct.pack("!BBH", 0x80 | opcode, 126, length)
        else:
            head = struct.pack("!BBQ", 0x80 | opcode, 127, length)
        self._wfile.write(head + payload)
        self._wfile.flush()


def _unmask(payload: bytes, mask: bytes) -> bytes:
    """A long payload unmasked as one number: a loop over two seconds of sound byte by byte is too slow."""
    count = len(payload)
    key = (mask * (count // 4 + 1))[:count]
    return (int.from_bytes(payload, "big") ^ int.from_bytes(key, "big")).to_bytes(count, "big")
