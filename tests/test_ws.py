import io
import os
import struct

import pytest

from mercurius_nemotron.ws import ProtocolError, WebSocket, accept_key


def frame(opcode, payload, fin=True, mask=True, rsv=0):
    head = bytes([(0x80 if fin else 0) | rsv | opcode])
    size = len(payload)
    bit = 0x80 if mask else 0
    if size < 126:
        head += bytes([bit | size])
    elif size < 65536:
        head += bytes([bit | 126]) + struct.pack("!H", size)
    else:
        head += bytes([bit | 127]) + struct.pack("!Q", size)
    if mask:
        key = os.urandom(4)
        return head + key + bytes(b ^ key[i & 3] for i, b in enumerate(payload))
    return head + payload


def socket_of(*frames, limit=1000):
    out = io.BytesIO()
    return WebSocket(io.BytesIO(b"".join(frames)), out, limit), out


def test_accept_key_of_the_rfc():
    assert accept_key("dGhlIHNhbXBsZSBub25jZQ==") == "s3pPLMBiTxaQ9kYGzzhZRbK+xOo="


def test_text_and_binary_messages():
    ws, _ = socket_of(frame(1, "привет".encode()), frame(2, b"\x00\x01\x02"))
    assert ws.recv() == "привет"
    assert ws.recv() == b"\x00\x01\x02"
    assert ws.recv() is None
    assert ws.closed


def test_long_payloads_are_unmasked():
    data = os.urandom(70000)
    ws, _ = socket_of(frame(2, data[:600]), frame(2, data), limit=100000)
    assert ws.recv() == data[:600]
    assert ws.recv() == data


def test_fragments_are_joined():
    ws, _ = socket_of(frame(2, b"ab", fin=False), frame(0, b"cd", fin=False), frame(0, b"ef"))
    assert ws.recv() == b"abcdef"


def test_ping_is_answered_inside_a_message():
    ws, out = socket_of(frame(2, b"ab", fin=False), frame(9, b"hi"), frame(0, b"cd"))
    assert ws.recv() == b"abcd"
    assert out.getvalue() == bytes([0x8A, 2]) + b"hi"


def test_close_is_answered():
    ws, out = socket_of(frame(8, struct.pack("!H", 1000)))
    assert ws.recv() is None
    assert out.getvalue() == bytes([0x88, 2]) + struct.pack("!H", 1000)
    ws.close(1011)  # once is enough
    assert len(out.getvalue()) == 4


@pytest.mark.parametrize("frames", [
    [frame(2, b"x", mask=False)],
    [frame(2, b"x", rsv=0x40)],
    [frame(0, b"x")],
    [frame(2, b"a", fin=False), frame(2, b"b")],
    [frame(3, b"x")],
    [frame(2, b"x" * 1001)],
    [frame(2, b"x" * 600, fin=False), frame(0, b"x" * 600)],
    [frame(2, b"abcdef")[:5]],
    # empty fragments without end
    [frame(2, b"", fin=False)] + [frame(0, b"", fin=False)] * 300,
])
def test_broken_frames(frames):
    ws, _ = socket_of(*frames)
    with pytest.raises(ProtocolError):
        ws.recv()


def test_frames_out():
    ws, out = socket_of()
    ws.send_text("да")
    assert out.getvalue() == bytes([0x81, 4]) + "да".encode()
    out.seek(0)
    out.truncate()
    ws.send_text("x" * 300)
    assert out.getvalue()[:4] == bytes([0x81, 126]) + struct.pack("!H", 300)
